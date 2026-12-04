"""Exact history-state realization of LeWM's trained block transition.

For experimental autodiff controllers. The image encoder is evaluated once
outside this transition. State is newest-first embeddings followed by the
chronological executed blocks connecting those frames. This includes the
action history; the newest embedding alone is not a Markov state for LeWM.
During causal warm-up, zero storage slots are excluded from the predictor.
The known stage index determines the valid context length, exactly as in
LeWM.rollout; padded observations are never treated as real history.
"""
import torch


class LeWMHistoryDynamics:
    derivative_method='autodiff'
    stage_dependent=True

    def __init__(self,model,history_len,action_dim):
        if getattr(model,'extra_encoders',None) or hasattr(model.predictor,'dynamics'):
            raise ValueError('This adapter is only for unmodified LeWM')
        if model.training or any(m.training for m in model.modules()):
            raise ValueError('Planning requires eval mode, including predictor dropout')
        trained=getattr(model.predictor,'num_frames',history_len)
        if not 1<=history_len<=trained:
            raise ValueError('LeWM context exceeds the trained history')
        self.model,self.history_len,self.action_dim=model,trained,action_dim
        self.initial_history=history_len
        self.width=None

    def context_state(self,embeddings,past):
        b,h,d=embeddings.shape
        if h!=self.initial_history or past.shape!=(b,h-1,self.action_dim):
            raise ValueError('LeWM context and executed block history disagree')
        self.width=d
        padded=torch.nn.functional.pad(embeddings.flip(1),(0,0,0,self.history_len-h))
        padded_past=torch.nn.functional.pad(past,(0,0,self.history_len-h,0))
        return torch.cat((padded.flatten(1),padded_past.flatten(1)),-1).detach()

    def newest(self,state,action,stage=0):
        d,h,m=self.width,self.history_len,self.action_dim
        valid=min(h,self.initial_history+stage)
        frames=state[...,:valid*d].reshape(*state.shape[:-1],valid,d).flip(-2)
        past=state[...,h*d:].reshape(*state.shape[:-1],h-1,m)
        past=past[...,h-valid:,:]
        actions=torch.cat((past,action.unsqueeze(-2)),-2)
        prediction=self.model.predict(frames.reshape(-1,valid,d),
            self.model.action_encoder(actions.reshape(-1,valid,m)))[:,-1]
        return prediction.reshape(*state.shape[:-1],d)

    def __call__(self,state,action):
        return self.transition_at(0,state,action)

    def transition_at(self,stage,state,action):
        d,h,m=self.width,self.history_len,self.action_dim
        latest=self.newest(state,action,stage)
        older=state[...,:max(h-1,0)*d]
        past=state[...,h*d:].reshape(*state.shape[:-1],h-1,m)
        next_past=torch.cat((past[...,1:,:],action.unsqueeze(-2)),-2) if h>1 else past
        return torch.cat((latest,older,next_past.flatten(-2)),-1)

    @torch.inference_mode(False)
    def local_jacobians(self,state,action,stage=0):
        from torch.nn.attention import sdpa_kernel,SDPBackend
        with torch.enable_grad(),sdpa_kernel(SDPBackend.MATH):
            newest=lambda z,u:self.newest(z,u,stage)
            a,b=torch.func.vmap(torch.func.jacrev(newest,argnums=(0,1)))(state,action)
        d,h,m=self.width,self.history_len,self.action_dim
        n=state.shape[-1];batch=len(state)
        aa=state.new_zeros(batch,n,n);bb=state.new_zeros(batch,n,m)
        aa[:,:d]=a.detach();bb[:,:d]=b.detach()
        if h>1:
            aa[:,d:h*d,: (h-1)*d]=torch.eye((h-1)*d,device=state.device,dtype=state.dtype)
            if h>2:
                aa[:,h*d:h*d+(h-2)*m,h*d+m:]=torch.eye((h-2)*m,device=state.device,dtype=state.dtype)
            bb[:,-m:]=torch.eye(m,device=state.device,dtype=state.dtype)
        return aa,bb

    def trajectory_jacobians(self,states,actions,chunk):
        aa=[];bb=[]
        for k in range(actions.shape[1]):
            parts=[self.local_jacobians(states[i:i+chunk,k],actions[i:i+chunk,k],k)
                   for i in range(0,len(states),chunk)]
            aa.append(torch.cat([p[0] for p in parts]));bb.append(torch.cat([p[1] for p in parts]))
        return torch.stack(aa,1),torch.stack(bb,1)
