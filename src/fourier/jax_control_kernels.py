"""Compiled analytical GN, control-limited iLQR and TV-LQR GPU kernels.

Keep FP32 model transitions and FP64 square-root value/box-QP algebra.
Analytical Fourier derivatives, hard command boxes and incumbent line search
match the Torch reference. No external tracking/replanning is added here.
"""
from itertools import product
from functools import lru_cache
import math
import jax
import jax.numpy as jnp
import jax.scipy.linalg as la

jax.config.update('jax_enable_x64', True)
jax.config.update('jax_default_matmul_precision', 'highest')


def transition(p, z, u):
    d, m = p['B'].shape
    n=z.shape[-1]
    control = p['B']
    value = z[...,:d] + z @ p['autonomous_matrix'].T
    if 'omega_f' in p:
        pf, pg = z @ p['omega_f'].T, z @ p['omega_g'].T
        ff = jnp.concatenate((jnp.sin(pf), jnp.cos(pf)), -1)
        fg = jnp.concatenate((jnp.sin(pg), jnp.cos(pg)), -1)
        value = value + ff @ p['fourier_f'].T
        control = control + (fg @ p['fourier_g'].T).reshape(*z.shape[:-1], d, m)
    if 'bilinear_control' in p:
        control = control + jnp.einsum('dmj,...j->...dm', p['bilinear_control'], z)
    value=value+(control @ u[..., None])[...,0]
    return jnp.concatenate((value,z[...,:-d]),-1) if d<n else value


def derivatives(p, z, u, compact=False):
    d,m=p['B'].shape;n=z.shape[-1]
    a=jnp.broadcast_to(jnp.eye(n,dtype=z.dtype)[:d]+p['autonomous_matrix'],(*z.shape[:-1],d,n))
    control=jnp.broadcast_to(p['B'],(*z.shape[:-1],d,m))
    if 'omega_f' in p:
        for suffix in ('f', 'g'):
            omega = p['omega_' + suffix]
            phase = z @ omega.T
            slope = jnp.concatenate((jnp.cos(phase), -jnp.sin(phase)), -1)
            weight = p['fourier_' + suffix]
            if suffix == 'g':
                weight = jnp.einsum('dmf,...m->...df', weight.reshape(d, m, -1), u)
                features = jnp.concatenate((jnp.sin(phase), jnp.cos(phase)), -1)
                control = control + (features @ p['fourier_g'].T).reshape(*z.shape[:-1], d, m)
            a = a + (weight * slope[..., None, :]) @ jnp.concatenate((omega, omega), 0)
    if 'bilinear_control' in p:
        a = a + jnp.einsum('dmj,...m->...dj', p['bilinear_control'], u)
        control = control + jnp.einsum('dmj,...j->...dm', p['bilinear_control'], z)
    if d<n and not compact:
        a=jnp.concatenate((a,jnp.broadcast_to(jnp.eye(n,dtype=z.dtype)[:-d],(*z.shape[:-1],n-d,n))),-2)
        control=jnp.concatenate((control,jnp.zeros((*z.shape[:-1],n-d,m),z.dtype)),-2)
    return a,control


def tangent_step(p, z, tangent, u):
    """Propagate action sensitivities without materializing a dense state A."""
    d,m=p['B'].shape;n=z.shape[-1]
    control=jnp.broadcast_to(p['B'],(*z.shape[:-1],d,m))
    next_z=z[...,:d]+z@p['autonomous_matrix'].T
    next_tangent=tangent[...,:d,:]+p['autonomous_matrix']@tangent
    if 'omega_f' in p:
        for suffix in ('f','g'):
            omega=p['omega_'+suffix];phase=z@omega.T
            features=jnp.concatenate((jnp.sin(phase),jnp.cos(phase)),-1)
            projected=omega@tangent
            slope=jnp.concatenate((jnp.cos(phase)[...,None]*projected,-jnp.sin(phase)[...,None]*projected),-2)
            if suffix=='f':
                next_z=next_z+features@p['fourier_f'].T
                next_tangent=next_tangent+p['fourier_f']@slope
            else:
                control=control+(features@p['fourier_g'].T).reshape(*z.shape[:-1],d,m)
                weight=jnp.einsum('dmf,...m->...df',p['fourier_g'].reshape(d,m,-1),u)
                next_tangent=next_tangent+weight@slope
    if 'bilinear_control' in p:
        control=control+jnp.einsum('dmj,...j->...dm',p['bilinear_control'],z)
        next_tangent=next_tangent+jnp.einsum('dmj,...m,...jk->...dk',p['bilinear_control'],u,tangent)
    next_z=next_z+(control@u[...,None])[...,0]
    if d<n:
        next_z=jnp.concatenate((next_z,z[...,:-d]),-1)
        next_tangent=jnp.concatenate((next_tangent,tangent[...,:-d,:]),-2)
        control=jnp.concatenate((control,jnp.zeros((*z.shape[:-1],n-d,m),z.dtype)),-2)
    return next_z,next_tangent,control


def box_qp_active(h,g,lo,hi,profile=False):
    """Check KKT before each factorization; reuse the gradient at the new point.

    The numerical update, working-set decisions and stopping tolerance match
    the reference. Moving the convergence check avoids its final unused solve.
    """
    batch,m=g.shape;eye=jnp.eye(m,dtype=h.dtype);rows=jnp.arange(batch)
    w=jnp.zeros_like(g,dtype=jnp.int8)
    w=jnp.where(lo==0,-1,w);w=jnp.where(hi==0,1,w);w=jnp.where(lo==hi,2,w)
    scale=1+jnp.max(jnp.abs(g),-1)
    def residual(x,w):
        grad=(h@x[...,None])[...,0]+g
        res=jnp.where(w==-1,jnp.minimum(grad,0),grad);res=jnp.where(w==1,jnp.maximum(grad,0),res)
        return grad,jnp.where(w==2,0.,res)
    x=jnp.zeros_like(g);grad,res=residual(x,w);done=jnp.max(jnp.abs(res),-1)<=1e-9*scale
    def condition(c):return (c[0]<8*m+50)&~c[3].all()
    def body(c):
        iteration,x,w,done,valid,grad,counts=c;counts=counts+(~done).astype(jnp.int32)
        free=(w==0)&~done[:,None];mask=free.astype(h.dtype)
        reduced=h*mask[:,:,None]*mask[:,None,:]+eye*(1-mask)[:,None,:]
        chol=jnp.linalg.cholesky(reduced);valid=valid&jnp.isfinite(chol).all()
        direction=la.solve_triangular(chol,(-grad*mask)[...,None],lower=True)
        direction=la.solve_triangular(chol.swapaxes(-1,-2),direction,lower=False)[...,0]
        stationary=jnp.max(jnp.abs(grad*mask),-1)<=1e-9*scale
        violation=jnp.where(w==-1,-grad,jnp.where(w==1,grad,0.));idx=jnp.argmax(violation,-1)
        release=stationary&~done&(violation[rows,idx]>1e-9*scale)
        w=w.at[rows,idx].set(jnp.where(release,0,w[rows,idx]))
        moving=~stationary&~done
        distance=jnp.where(direction>0,hi-x,lo-x)
        ratio=jnp.where(free&(direction!=0),distance/jnp.where(direction!=0,direction,1.),jnp.inf)
        blocker=jnp.argmin(ratio,-1);blocking=ratio[rows,blocker]
        alpha=jnp.where(moving,jnp.clip(blocking,0,1),0.);x=x+alpha[:,None]*direction
        hit=moving&(blocking<=1);upper=direction[rows,blocker]>0
        x=x.at[rows,blocker].set(jnp.where(hit,jnp.where(upper,hi[rows,blocker],lo[rows,blocker]),x[rows,blocker]))
        w=w.at[rows,blocker].set(jnp.where(hit,jnp.where(upper,1,-1),w[rows,blocker]))
        grad,res=residual(x,w);done=done|(jnp.max(jnp.abs(res),-1)<=1e-9*scale)
        return iteration+1,x,w,done,valid,grad,counts
    carry=jax.lax.while_loop(condition,body,(jnp.asarray(0),x,w,done,jnp.asarray(True),grad,jnp.zeros(batch,jnp.int32)))
    count,x,w,done,valid,grad,counts=carry;_,res=residual(x,w)
    valid=valid&jnp.isfinite(h).all()&jnp.isfinite(g).all()&jnp.isfinite(x).all()&(lo<=0).all()&(hi>=0).all()&(lo<=hi).all()&(x>=lo-1e-10).all()&(x<=hi+1e-10).all()
    cert=jnp.max(jnp.max(jnp.abs(res),-1)/scale)
    out=(x,jnp.where(valid,cert,jnp.inf))
    return (*out,jnp.concatenate((jnp.array([count,count]),counts))) if profile else out


def box_qp(h, g, lo, hi):
    """Enumerate faces for <=2 controls; use an active set above that size."""
    m = g.shape[-1]
    if m>2:return box_qp_active(h,g,lo,hi)
    if m < 1:
        raise ValueError('At least one control is required')
    faces = jnp.asarray(list(product((-1, 0, 1), repeat=m)), dtype=jnp.int8)
    free = (faces == 0).astype(h.dtype)
    fixed = jnp.where(faces[None] < 0, lo[:, None], jnp.where(faces[None] > 0, hi[:, None], 0.))
    matrix = h[:, None] * free[None, :, :, None] * free[None, :, None, :] + jnp.eye(m) * (1-free)[None, :, :, None]
    rhs = -(g[:, None] + (h[:, None] @ fixed[..., None])[..., 0]) * free
    chol = jnp.linalg.cholesky(matrix)
    delta = la.solve_triangular(chol, rhs[..., None], lower=True)
    delta = la.solve_triangular(jnp.swapaxes(chol, -1, -2), delta, lower=False)[..., 0]
    candidates = fixed + delta * free
    feasible = ((candidates >= lo[:, None]) & (candidates <= hi[:, None]) & jnp.isfinite(candidates)).all(-1)
    values = .5*jnp.einsum('bfm,bmn,bfn->bf', candidates, h, candidates) + jnp.sum(g[:, None]*candidates, -1)
    values = jnp.where(feasible, values, jnp.inf)
    choice = jnp.argmin(values, -1)
    rows = jnp.arange(len(g)); x = candidates[rows, choice]; selected = faces[choice]
    grad = (h @ x[..., None])[..., 0] + g
    residual = jnp.where(selected == -1, jnp.minimum(grad, 0), grad)
    residual = jnp.where(selected == 1, jnp.maximum(grad, 0), residual)
    residual = jnp.where(lo == hi, 0., residual)
    valid = (jnp.isfinite(values[rows, choice]) & (lo <= 0).all(-1) & (hi >= 0).all(-1)
             & jnp.isfinite(chol).all((-3, -2, -1)))
    certificate = jnp.max(jnp.abs(residual), -1)/(1+jnp.max(jnp.abs(g), -1))
    return x, jnp.max(jnp.where(valid, certificate, jnp.inf))


@lru_cache(maxsize=64)
def make_solver(*, iterations=10, smoothness=.1, magnitude=0., damping=.01,
                max_step=1., step_norm='none'):
    """Compile full multistart solve; caller synchronizes and checks certificate."""
    if iterations < 0 or min(damping, max_step) <= 0 or min(smoothness, magnitude) < 0:
        raise ValueError('Invalid optimizer settings')
    if step_norm not in ('linf', 'l2','none'):
        raise ValueError('Unknown step norm')

    def solve(p, state, initial, target, lower, upper):
        batch, horizon, m = initial.shape
        n = state.shape[-1]; width = target.shape[-1]
        slew = smoothness > 0 and horizon > 1
        augmented = n+m if slew else n
        start = jnp.concatenate((state, jnp.zeros((batch, m), state.dtype)), -1) if slew else state
        identity = jnp.eye(m, dtype=jnp.float64)
        rows = jnp.arange(batch)
        def objective(states, commands):
            value = jnp.mean((states[..., -1, :width]-target)**2, -1)
            if slew: value = value + smoothness*jnp.mean(jnp.diff(commands, axis=-2)**2, (-2, -1))
            return value + magnitude*jnp.mean(commands**2, (-2, -1))
        def advance(x, u):
            z = transition(p, x[..., :n], u)
            return jnp.concatenate((z, u), -1) if slew else z
        def simulate(u):
            def step(x, uk):
                nxt = advance(x, uk); return nxt, nxt
            _, xs = jax.lax.scan(step, start, jnp.swapaxes(u, 0, 1))
            return jnp.concatenate((start[:, None], jnp.swapaxes(xs, 0, 1)), 1)
        controls = jnp.clip(initial, lower, upper)
        states = simulate(controls); costs = objective(states, controls)
        initial_costs = costs
        reg = jnp.full((batch,), damping, jnp.float64)
        def iteration(carry, _):
            states, controls, costs, reg, cert, valid = carry
            d=p['B'].shape[0];adjacent=d<n
            aa, bb = derivatives(p, states[:, :-1, :n], controls,compact=True)
            if adjacent:bb=jnp.pad(bb,((0,0),(0,0),(0,n-d),(0,0)))
            residual = (states[:, -1, :width]-target).astype(jnp.float64)/math.sqrt(width)
            factor = jnp.broadcast_to(jnp.eye(augmented, dtype=jnp.float64)[:width]/math.sqrt(width), (batch, width, augmented))
            feeds=[]; gains=[]
            # Unroll the short backward horizon: square-root row count grows
            # with penalties, while optimizer iterations remain one device loop.
            for k in range(horizon-1, -1, -1):
                a, b = aa[:, k].astype(jnp.float64), bb[:, k].astype(jnp.float64)
                if slew:
                    a=jnp.pad(a,((0,0),(0,0 if adjacent else m),(0,m)))
                    b = jnp.concatenate((b, jnp.broadcast_to(identity, (batch,m,m))), -2)
                if adjacent:
                    dx=factor[...,:d]@a
                    dx=dx.at[...,:n-d].add(factor[...,d:n])
                else:dx=factor@a
                du=factor@b
                if magnitude > 0:
                    scale=math.sqrt(magnitude/(horizon*m))
                    residual=jnp.concatenate((residual,scale*controls[:,k].astype(jnp.float64)),-1)
                    dx=jnp.concatenate((dx,jnp.zeros((batch,m,augmented),jnp.float64)),-2)
                    du=jnp.concatenate((du,jnp.broadcast_to(scale*identity,(batch,m,m))),-2)
                if slew and k>0:
                    scale=math.sqrt(smoothness/((horizon-1)*m))
                    residual=jnp.concatenate((residual,scale*(controls[:,k]-states[:,k,n:]).astype(jnp.float64)),-1)
                    stage=jnp.zeros((batch,m,augmented),jnp.float64).at[...,-m:].set(-scale*identity)
                    dx=jnp.concatenate((dx,stage),-2);du=jnp.concatenate((du,jnp.broadcast_to(scale*identity,(batch,m,m))),-2)
                gradient=(jnp.swapaxes(du,-1,-2)@residual[...,None])[...,0]
                normal=jnp.swapaxes(du,-1,-2)@du+reg[:,None,None]*identity
                cross=jnp.swapaxes(du,-1,-2)@dx
                lo=(lower-controls[:,k]).astype(jnp.float64);hi=(upper-controls[:,k]).astype(jnp.float64)
                feed, proof=box_qp(normal,gradient,lo,hi);cert=jnp.maximum(cert,proof)
                free=(~(jnp.isclose(feed,lo,rtol=0,atol=1e-10)|jnp.isclose(feed,hi,rtol=0,atol=1e-10))).astype(jnp.float64)
                reduced=normal*free[:,:,None]*free[:,None,:]+identity*(1-free)[:,None,:]
                chol=jnp.linalg.cholesky(reduced);valid=valid & jnp.isfinite(chol).all()
                gain=la.solve_triangular(chol,-cross*free[:,:,None],lower=True)
                gain=la.solve_triangular(jnp.swapaxes(chol,-1,-2),gain,lower=False)
                residual=residual+(du@feed[...,None])[...,0];factor=dx+du@gain
                feeds.append(feed);gains.append(gain)
            feeds=jnp.stack(feeds[::-1],1);gains=jnp.stack(gains[::-1],1)
            size=jnp.max(jnp.abs(feeds),(-2,-1)) if step_norm=='linf' else jnp.linalg.norm(feeds.reshape(batch,-1),axis=-1)
            scale=jnp.ones_like(size) if step_norm=='none' else max_step/jnp.maximum(size,max_step)
            alphas=scale[:,None]*jnp.asarray([1.,.5,.25,.125],dtype=state.dtype)[None]
            def forward(x,k):
                deviation=(x-states[:,None,k]).astype(jnp.float64)
                inc=alphas[:,:,None].astype(jnp.float64)*feeds[:,None,k]+jnp.einsum('bmn,bwn->bwm',gains[:,k],deviation)
                u=jnp.clip((controls[:,None,k]+inc).astype(controls.dtype),lower,upper)
                nxt=advance(x,u);return nxt,(nxt,u)
            initial_trial=jnp.broadcast_to(start[:,None],(batch,4,augmented))
            _,(xx,uu)=jax.lax.scan(forward,initial_trial,jnp.arange(horizon))
            xs=jnp.concatenate((initial_trial[:,:,None],xx.transpose(1,2,0,3)),2);us=uu.transpose(1,2,0,3)
            # Broadcast goal across line-search candidates explicitly.
            val=jnp.mean((xs[:,:,-1,:width]-target[:,None])**2,-1)
            if slew:val=val+smoothness*jnp.mean(jnp.diff(us,axis=2)**2,(-2,-1))
            val=val+magnitude*jnp.mean(us**2,(-2,-1));val=jnp.where(jnp.isfinite(val),val,jnp.inf)
            # The incumbent is known already. Do not simulate a zero-feed
            # feedback rollout only to overwrite it with the incumbent.
            xs=jnp.concatenate((xs,states[:,None]),1)
            us=jnp.concatenate((us,controls[:,None]),1)
            val=jnp.concatenate((val,costs[:,None]),1)
            choice=jnp.argmin(val,-1);new=val[rows,choice]
            valid=valid & (new<=costs).all()
            improved=new<costs-1e-7*(1+jnp.abs(costs))
            reg=jnp.clip(jnp.where(improved,reg*.5,reg*10),1e-9,1e9)
            history=jnp.stack((costs.min(),new.min(),(new<costs).sum(),reg.min(),reg.max())).astype(jnp.float64)
            return (xs[rows,choice],us[rows,choice],new,reg,cert,valid),history
        carry,history=jax.lax.scan(iteration,(states,controls,costs,reg,jnp.asarray(0.,jnp.float64),jnp.asarray(True)),None,length=iterations)
        return carry[1],carry[2],carry[4],carry[5],history,initial_costs
    return jax.jit(solve)


@lru_cache(maxsize=64)
def make_gn(*, iterations=10, smoothness=.1, magnitude=0.,damping=.01, max_step=None,input_mode='box_qp',
            sensitivity_backend='contracted'):
    """Damped native-box GN; no extra step cap unless explicitly requested."""
    if input_mode != 'box_qp':raise ValueError('Compiled GN requires a native-box quadratic subproblem')
    if sensitivity_backend not in {'contracted','dense'}:raise ValueError('Unknown sensitivity backend')
    if iterations < 0 or damping <= 0 or min(smoothness,magnitude) < 0 or (max_step is not None and max_step <= 0):
        raise ValueError('Invalid optimizer settings')
    def solve(p, state, initial, target, lower, upper):
        batch,horizon,m=initial.shape;n=state.shape[-1];width=target.shape[-1];nu=horizon*m
        eye=jnp.eye(nu,dtype=jnp.float64);diff=eye[m:]-eye[:-m]
        penalty=smoothness/max((horizon-1)*m,1)*(diff.T@diff)
        if magnitude:penalty=penalty+magnitude/nu*eye
        def endpoint(commands,linearize=False):
            if linearize:
                tangent=jnp.zeros((batch,n,0),dtype=state.dtype);z=state
                for k in range(horizon):
                    if sensitivity_backend=='dense':
                        a,b=derivatives(p,z,commands[:,k])
                        z,tangent=transition(p,z,commands[:,k]),a@tangent
                    else:
                        z,tangent,b=tangent_step(p,z,tangent,commands[:,k])
                    tangent=jnp.concatenate((tangent,b),-1)
                return z,tangent
            def step(z,u):return transition(p,z,u),None
            z0=jnp.repeat(state,commands.shape[0]//batch,0)
            return jax.lax.scan(step,z0,commands.swapaxes(0,1))[0]
        def cost_from_endpoint(value,commands):
            goal=jnp.repeat(target,commands.shape[0]//batch,0)
            cost=jnp.mean((value[...,:width]-goal)**2,-1)
            if horizon>1:cost=cost+smoothness*jnp.mean(jnp.diff(commands,axis=1)**2,(-2,-1))
            if magnitude:cost=cost+magnitude*jnp.mean(commands**2,(-2,-1))
            return cost
        def objective(commands):return cost_from_endpoint(endpoint(commands),commands)
        def iteration(_,carry):
            controls,maximum_certificate=carry
            z,j=endpoint(controls,True);j=j[:,:width].astype(jnp.float64)
            residual=(z[:,:width]-target).astype(jnp.float64);flat=controls.reshape(batch,nu).astype(jnp.float64)
            normal=j.swapaxes(-1,-2)@j/width+penalty+damping*eye
            rhs=(j.swapaxes(-1,-2)@residual[...,None])[...,0]/width+flat@penalty
            # Subtract in solve precision. A FP32 difference followed by
            # FP32 step addition can place the next incumbent just outside
            # its native bound, making the next QP's zero step infeasible.
            lo=(lower.astype(jnp.float64)-controls.astype(jnp.float64)).reshape(batch,nu)
            hi=(upper.astype(jnp.float64)-controls.astype(jnp.float64)).reshape(batch,nu)
            step,certificate=box_qp_active(normal,rhs,lo,hi)
            delta=-step;maximum_certificate=jnp.maximum(maximum_certificate,certificate)
            if max_step is not None:
                size=jnp.max(jnp.abs(delta),-1,keepdims=True);delta=delta*(max_step/jnp.maximum(size,max_step))
            alphas=jnp.asarray([1.,.5,.25,.125],dtype=controls.dtype)
            trial=controls[:,None]-alphas[None,:,None,None]*delta.reshape(batch,1,horizon,m)
            excess=jnp.maximum(jnp.maximum(lower-trial,trial-upper),0.).max()
            maximum_certificate=jnp.where(excess<=1e-9,maximum_certificate,jnp.inf)
            # Repair only certified floating-point roundoff; the step was
            # already obtained from the bound-constrained QP.
            trial=jnp.clip(trial,lower,upper).astype(controls.dtype)
            values=objective(trial.reshape(batch*4,horizon,m)).reshape(batch,4)
            values=jnp.concatenate((values,cost_from_endpoint(z,controls)[:,None]),1)
            trial=jnp.concatenate((trial,controls[:,None]),1)
            return trial[jnp.arange(batch),jnp.argmin(values,-1)],maximum_certificate
        controls=jnp.clip(initial,lower,upper);initial_costs=objective(controls)
        controls,certificate=jax.lax.fori_loop(0,iterations,iteration,(controls,jnp.asarray(0.,jnp.float64)))
        return controls,objective(controls),certificate,initial_costs
    return jax.jit(solve)


@lru_cache(maxsize=64)
def make_feedback(q=1.,r=1.,terminal=1.,*,free_inputs=None):
    """Compiled TV-LQR with the same tracking weights as the Torch tracker."""
    if min(q,r,terminal)<=0:raise ValueError('Positive tracking weights required')
    def track(p,initial,actions):
        n=initial.shape[-1];d,m=p['B'].shape
        def forward(z,u):
            value=transition(p,z,u);return value,value
        _,states=jax.lax.scan(forward,initial,actions)
        states=jnp.concatenate((initial[None],states),0)
        aa,bb=derivatives(p,states[:-1],actions,compact=True)
        if free_inputs is not None:
            bb=bb*jnp.asarray(free_inputs,dtype=bb.dtype)
        def backward(value,item):
            a,b=item
            pb=value[:,:d]@b
            pa=value[:,:d]@a
            if d<n:pa=pa.at[:,:n-d].add(value[:,d:])
            s=r*jnp.eye(m,dtype=value.dtype)+b.T@pb[:d]
            k=jnp.linalg.solve(s,b.T@pa[:d])
            remainder=pa-pb@k
            updated=q*jnp.eye(n,dtype=value.dtype)+a.T@remainder[:d]
            if d<n:updated=updated.at[:n-d].add(remainder[d:])
            return (updated+updated.T)*.5,k
        _,gains=jax.lax.scan(backward,terminal*jnp.eye(n,dtype=initial.dtype),(aa[::-1],bb[::-1]))
        return states,gains[::-1]
    return jax.jit(track)
