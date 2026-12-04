"""Measured-history TV-LQR at LeWM's trained action-block boundaries.

No intermediate latent state is interpolated or treated as a learned primitive
transition. A block command is corrected once, then its native commands execute
in order. Replanning at every block makes its initial tracking error zero.
"""
import time
import numpy as np
import torch
from .control import PrimitiveMPCPolicy
from .lewm_control import LeWMHistoryDynamics


@torch.inference_mode(False)
@torch.no_grad()
def block_feedback_plan(dynamics,initial,actions,q=1.,r=1.,terminal=1.,free_inputs=None):
    initial=initial.clone();actions=actions.clone()
    if min(q,r,terminal)<=0:raise ValueError('Positive tracking weights required')
    if actions.ndim!=2 or actions.shape[-1]!=dynamics.action_dim:
        raise ValueError('Feedback commands must retain the trained block width')
    states=[initial];aa=[];bb=[]
    for stage,u in enumerate(actions):
        a,b=dynamics.local_jacobians(states[-1][None],u[None],stage)
        aa.append(a[0].double());bb.append(b[0].double())
        states.append(dynamics.transition_at(stage,states[-1][None],u[None])[0])
    n=initial.numel();m=actions.shape[-1]
    eye=torch.eye(n,device=initial.device,dtype=torch.float64)
    penalty=torch.eye(m,device=initial.device,dtype=torch.float64)*r
    p=eye*terminal;gains=[]
    free=torch.ones(m,device=initial.device,dtype=torch.bool) if free_inputs is None else torch.as_tensor(free_inputs,device=initial.device,dtype=torch.bool)
    if free.shape!=(m,):raise ValueError('Free-input mask differs from block width')
    for a,b in zip(aa[::-1],bb[::-1]):
        k=torch.zeros(m,n,device=initial.device,dtype=torch.float64)
        bf=b[:,free]
        if bool(free.any()):
            k[free]=torch.linalg.solve(penalty[free][:,free]+bf.T@p@bf,bf.T@p@a)
        p=q*eye+a.T@p@(a-b@k);p=(p+p.T)*.5
        gains.append(k.to(initial.dtype))
    return torch.stack(states),torch.stack(gains[::-1])


class LeWMBlockFeedbackPolicy(PrimitiveMPCPolicy):
    """Exact causal block-history tracker; measured feedback every five commands."""
    def __init__(self,*args,feedback=False,**kwargs):
        if not feedback:raise ValueError('Block feedback policy requires an explicit feedback condition')
        super().__init__(*args,feedback=False,**kwargs)
        self.feedback_cadence_commands=self.cfg.action_block
        self.feedback_semantics='measured_history_at_trained_block_boundaries'
        self.block_trackers={};self.block_feedback_updates=0

    def reset(self):
        super().reset();self.block_trackers={};self.block_feedback_updates=0

    def _reset(self,i):
        super()._reset(i);self.block_trackers.pop(i,None)

    @torch.no_grad()
    def _measured_state(self,i,prepared):
        # Base get_action has already appended the current nominal command.
        # It has not executed yet and must not enter the measured past.
        pending=self.commands[i].pop()
        try:local=self._info(i,prepared)
        finally:self.commands[i].append(pending)
        model=self.solver.cost.model;device=next(model.parameters()).device
        encoded=model.encode({k:v.to(device) for k,v in local.items() if torch.is_tensor(v) and k not in {'action','action_history'}})['emb']
        block_width=self.cfg.action_block*self.env.single_action_space.shape[0]
        dyn=LeWMHistoryDynamics(model,encoded.shape[1],block_width)
        past=local.get('action_history',encoded.new_empty(1,0,block_width)).to(device)
        return dyn,dyn.context_state(encoded,past)[0]

    def get_action(self,info_dict,**kwargs):
        entire_started=time.perf_counter()
        previous_calls=self.plan_calls
        native=super().get_action(info_dict,**kwargs)
        base_seconds=self.timings['action_seconds'][-1]
        block=self.cfg.action_block;model=self.solver.cost.model;device=next(model.parameters()).device
        for i in range(self.env.num_envs):
            if np.asarray(info_dict.get('terminated',np.zeros(self.env.num_envs))).reshape(-1)[i]:continue
            pos=int(self.positions[i])-1
            if pos%block:continue
            encoded_at=time.perf_counter()
            clean={k:v for k,v in info_dict.items() if k!='_needs_flush'}
            dyn,state=self._measured_state(i,self._prepare_info(clean))
            if device.type=='cuda':torch.cuda.synchronize(device)
            self.timings['encoding_seconds'].append(time.perf_counter()-encoded_at)
            if i not in self.block_trackers or self.plan_calls!=previous_calls:
                gain_at=time.perf_counter()
                nominal=torch.as_tensor(self.plans[i],device=device,dtype=state.dtype).reshape(-1,dyn.action_dim)
                free=None
                solver=self._horizon_solvers[len(nominal)]
                if hasattr(solver,'lower'):free=(solver.lower<solver.upper).repeat(block)
                states,gains=block_feedback_plan(dyn,state,nominal,self.feedback_q,self.feedback_r,free_inputs=free)
                self.block_trackers[i]=(states,gains)
                if device.type=='cuda':torch.cuda.synchronize(device)
                self.timings['gain_seconds'].append(time.perf_counter()-gain_at)
            started=time.perf_counter();states,gains=self.block_trackers[i];k=pos//block
            correction=(gains[k]@(state-states[k])).detach().cpu().numpy().reshape(block,-1)
            self.plans[i][pos:pos+block]-=correction
            command=self.plans[i][pos]
            physical=self.process['action'].inverse_transform(command[None])[0]
            q=None
            if self.adapter and self.adapter.state_dependent:q=np.asarray(info_dict[self.adapter.spec.position_key])[i,-1]
            actual_native=self.adapter.to_native(physical,q) if self.adapter else physical
            clipped=np.clip(actual_native,self.env.single_action_space.low,self.env.single_action_space.high)
            self.clipped_actions+=int(np.any(clipped!=actual_native))
            actual=self.adapter.to_model(clipped,q) if self.adapter else clipped
            self.commands[i][-1]=self.process['action'].transform(actual[None])[0]
            native[i]=clipped;self.block_feedback_updates+=1
            if device.type=='cuda':torch.cuda.synchronize(device)
            self.timings['feedback_seconds'].append(time.perf_counter()-started)
        self.timings['action_seconds'][-1]=time.perf_counter()-entire_started
        return native
