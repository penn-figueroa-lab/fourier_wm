"""Independent numerical acceptance for the optional compiled controllers."""
import numpy as np
import pytest
import torch

jax=pytest.importorskip('jax')
import jax.numpy as jnp
from fourier.jax_control_kernels import box_qp,make_solver,make_gn,make_feedback,derivatives,transition
from fourier.predictor import FourierDynamics,AdjacentHistoryDynamics
from fourier.ilqr import ilqr_step


@pytest.mark.parametrize('width',[1,2,3,5,7])
def test_box_qp_matches_independent_diagonal_solution(width):
    h=np.diag(np.linspace(.2,2.,width))[None];g=np.linspace(-1.,1.,width)[None]
    lo=np.full((1,width),-.3);hi=-lo
    lo[0,0]=hi[0,0]=0
    x,certificate=box_qp(*map(jnp.asarray,[h,g,lo,hi]))
    np.testing.assert_allclose(x,np.clip(-g/np.diag(h[0]),lo,hi),atol=1e-10,rtol=1e-9)
    assert float(certificate)<=1e-9


def test_formal_gn_solves_box_subproblem_directly():
    p={'B':jnp.eye(2),'autonomous_matrix':jnp.zeros((2,2))}
    out=make_gn(iterations=1,smoothness=0.,damping=1e-12,max_step=1e6)(p,jnp.zeros((1,2)),jnp.zeros((1,1,2)),jnp.array([[1.,-.3]]),jnp.array([-.35,-.35]),jnp.array([.35,.35]))
    np.testing.assert_allclose(out[0],[[[.35,-.3]]],atol=1e-9,rtol=1e-8)
    assert float(out[2])<=1e-9


@pytest.mark.parametrize('factory',[make_gn,make_solver])
def test_box_solver_preserves_feasible_incumbent_at_float32_boundaries(factory):
    rng=np.random.default_rng(25)
    lo=-rng.uniform(.1,2,size=1).astype(np.float32);hi=rng.uniform(.1,2,size=1).astype(np.float32)
    initial=rng.uniform(float(lo[0]),float(hi[0]),size=(8,3,1)).astype(np.float32)
    out=factory(iterations=10,smoothness=.1,damping=.001)(
        {'B':jnp.ones((1,1),jnp.float32),'autonomous_matrix':jnp.zeros((1,1),jnp.float32)},
        jnp.zeros((8,1),jnp.float32),jnp.asarray(initial),jnp.full((8,1),10.,jnp.float32),jnp.asarray(lo),jnp.asarray(hi))
    assert float(out[2])<=1e-9
    assert np.all(np.asarray(out[0])>=lo) and np.all(np.asarray(out[0])<=hi)


@pytest.mark.parametrize('factory',[make_gn,make_solver])
def test_formal_defaults_have_no_artificial_unit_step_cap(factory):
    p={'B':jnp.ones((1,1)),'autonomous_matrix':jnp.zeros((1,1))}
    out=factory(iterations=1,smoothness=0.,damping=1e-12)(
        p,jnp.zeros((1,1)),jnp.zeros((1,1,1)),jnp.full((1,1),3.),jnp.array([-5.]),jnp.array([5.]))
    np.testing.assert_allclose(out[0],[[[3.]]],atol=1e-9)


@pytest.mark.parametrize('factory',[make_gn,make_solver])
def test_compiled_incumbent_cost_matches_independent_rollout(factory):
    p={'B':jnp.array([[.3],[-.2]]),'autonomous_matrix':jnp.array([[.01,.02],[-.03,.04]])}
    state=jnp.array([[.2,-.1],[.1,.4]]);u=jnp.array([[[.2],[-.1],[.3]],[[-.2],[.4],[.1]]])
    goal=jnp.array([[.7,-.1],[.1,.6]]);z=np.asarray(state).copy()
    a=np.eye(2)+np.asarray(p['autonomous_matrix']);b=np.asarray(p['B'])
    for k in range(3):z=z@a.T+np.asarray(u)[:,k]@b.T
    expected=np.mean((z-np.asarray(goal))**2,-1)+.1*np.mean(np.diff(np.asarray(u),axis=1)**2,axis=(1,2))
    out=factory(iterations=2)(p,state,u,goal,jnp.array([-.7]),jnp.array([.7]))
    initial=out[3] if factory is make_gn else out[5]
    np.testing.assert_allclose(initial,expected,rtol=1e-10,atol=1e-12)
    assert np.all(np.asarray(out[1])<=expected+1e-12)


def test_compiled_gn_rejects_legacy_projected_mode():
    with pytest.raises(ValueError,match='quadratic subproblem'):
        make_gn(input_mode='projected')


@pytest.mark.parametrize('adjacent',[False,True])
def test_dense_and_contracted_gn_preserve_objective_and_native_bounds(adjacent):
    torch.manual_seed(14)
    raw=FourierDynamics(latent_dim=6 if adjacent else 3,action_dim=2,num_frequencies=3,init_scale=.1)
    dyn=AdjacentHistoryDynamics(raw,2,'fourier') if adjacent else raw
    p={k:jnp.asarray(v.detach().numpy()) for k,v in dyn.state_dict().items()};p['B']=p.pop('control_raw')
    x=jnp.asarray((torch.randn(8,dyn.latent_dim)*.1).numpy());u=jnp.asarray((torch.randn(8,4,2)*.1).numpy())
    goal=jnp.asarray((torch.randn(8,2 if adjacent else 3)*.1).numpy())
    args=(p,x,u,goal,jnp.full((2,),-.7),jnp.full((2,),.7))
    a=make_gn(iterations=3,sensitivity_backend='contracted')(*args)
    b=make_gn(iterations=3,sensitivity_backend='dense')(*args)
    np.testing.assert_allclose(a[1],b[1],rtol=2e-5,atol=2e-7)
    np.testing.assert_allclose(a[0],b[0],rtol=5e-4,atol=5e-5)
    assert float(a[2])<=1e-9 and float(b[2])<=1e-9


@pytest.mark.parametrize('adjacent',[False,True])
def test_analytical_derivatives_and_ilqr_match_reference(adjacent):
    torch.manual_seed(2027)
    raw=FourierDynamics(latent_dim=6 if adjacent else 3,action_dim=2,num_frequencies=3,init_scale=.1)
    dyn=AdjacentHistoryDynamics(raw,2,'fourier') if adjacent else raw
    p={k:jnp.asarray(v.detach().numpy()) for k,v in dyn.state_dict().items()};p['B']=p.pop('control_raw')
    n=dyn.latent_dim;d=2 if adjacent else n
    x=torch.randn(2,n)*.1;u=torch.randn(2,4,2)*.1;goal=torch.randn(2,d)*.1
    args=(p,jnp.asarray(x.numpy()),jnp.asarray(u.numpy()),jnp.asarray(goal.numpy()),jnp.array([-.7,-.7],jnp.float32),jnp.array([.7,.7],jnp.float32))
    out=make_solver(iterations=2,smoothness=.1,damping=.001,step_norm='linf')(*args)
    ref=ilqr_step(dyn,x,u,goal,-.7,.7,iterations=2,smoothness=.1,damping=.001,step_norm='linf')
    np.testing.assert_allclose(out[0],ref[0].numpy(),atol=4e-5,rtol=4e-4)
    np.testing.assert_allclose(out[1],ref[1].numpy(),atol=1e-7,rtol=1e-4)
    assert float(out[2])<=1e-9 and bool(out[3])
    a,b=derivatives(p,args[1],args[2][:,0]);aa,bb=jax.vmap(jax.jacfwd(transition,argnums=(1,2)),in_axes=(None,0,0))(p,args[1],args[2][:,0])
    np.testing.assert_allclose(a,aa,atol=1e-6,rtol=1e-5);np.testing.assert_allclose(b,bb,atol=1e-6,rtol=1e-5)


@pytest.mark.parametrize('adjacent',[False,True])
def test_compiled_tvlqr_matches_independent_dense_riccati(adjacent):
    # This check builds full dense A and B independently from the compact
    # kernel's history-shift matrix products.
    n,d,m=(6,2,2) if adjacent else (3,3,2)
    rng=np.random.default_rng(4);a=(rng.normal(size=(d,n))*.01).astype(np.float32)
    b=(rng.normal(size=(d,m))*.1).astype(np.float32)
    params={'B':jnp.asarray(b),'autonomous_matrix':jnp.asarray(a)}
    initial=(rng.normal(size=n)*.1).astype(np.float32);actions=(rng.normal(size=(5,m))*.1).astype(np.float32)
    states,gains=make_feedback()(params,jnp.asarray(initial),jnp.asarray(actions))
    aa=np.concatenate((np.eye(n)[:d]+a,np.eye(n)[:-d]),0) if adjacent else np.eye(n)+a
    bb=np.concatenate((b,np.zeros((n-d,m))),0) if adjacent else b
    p=np.eye(n);expected=[]
    for _ in range(len(actions)):
        k=np.linalg.solve(np.eye(m)+bb.T@p@bb,bb.T@p@aa)
        p=np.eye(n)+aa.T@p@(aa-bb@k);p=(p+p.T)/2;expected.append(k)
    np.testing.assert_allclose(gains,np.stack(expected[::-1]),atol=2e-6,rtol=2e-5)
    assert np.asarray(states).shape==(6,n)


@pytest.mark.parametrize('compiled',[False,True])
def test_feedback_eliminates_fixed_input_instead_of_clipping_its_gain(compiled):
    from fourier.control import feedback_plan
    # A large fictitious fixed actuator would corrupt all other gains if it
    # participated in the Riccati solve before simply clipping its command.
    aa=np.array([[1.02,.01],[.03,.98]],np.float32)
    bb=np.array([[.2,10.],[.1,-8.]],np.float32)
    x=np.array([.1,.2],np.float32);u=np.zeros((5,2),np.float32)
    p=np.eye(2);expected=[]
    for _ in range(5):
        b=bb[:,:1];k=np.linalg.solve(np.eye(1)+b.T@p@b,b.T@p@aa)
        p=np.eye(2)+aa.T@p@(aa-b@k);p=(p+p.T)*.5
        expected.append(np.concatenate((k,np.zeros_like(k)),axis=0))
    if compiled:
        params={'B':jnp.asarray(bb),'autonomous_matrix':jnp.asarray(aa-np.eye(2,dtype=np.float32))}
        _,gains=make_feedback(free_inputs=(True,False))(params,jnp.asarray(x),jnp.asarray(u))
        gains=np.asarray(gains)
    else:
        class Dynamics:
            def rollout(self,z,actions):
                states=[]
                for action in actions:
                    z=torch.tensor(aa)@z+torch.tensor(bb)@action;states.append(z)
                return torch.stack(states)
            def local_jacobians(self,z,actions):
                return torch.tensor(aa).expand(len(z),-1,-1),torch.tensor(bb).expand(len(z),-1,-1)
        _,gains=feedback_plan(Dynamics(),torch.tensor(x),torch.tensor(u),free_inputs=[True,False])
        gains=gains.numpy()
    np.testing.assert_allclose(gains,np.stack(expected[::-1]),rtol=2e-5,atol=2e-6)
    np.testing.assert_array_equal(gains[:,1],np.zeros((5,2)))


@pytest.mark.parametrize('factory',[make_gn,make_solver])
def test_compiled_four_input_optimizer_preserves_inactive_vp2_input(factory):
    rng=np.random.default_rng(11)
    b=rng.normal(size=(3,4)).astype(np.float32)*.1
    p={'B':jnp.asarray(b),'autonomous_matrix':jnp.zeros((3,3),jnp.float32)}
    initial=rng.normal(size=(8,25,4)).astype(np.float32)*.1;initial[:,:,3]=0.
    lower=jnp.array([-1.,-1.,-1.,0.],jnp.float32);upper=jnp.array([1.,1.,1.,0.],jnp.float32)
    out=factory(iterations=2,smoothness=.1,damping=.001)(
        p,jnp.zeros((8,3),jnp.float32),jnp.asarray(initial),jnp.ones((8,3),jnp.float32),lower,upper)
    np.testing.assert_array_equal(np.asarray(out[0])[:,:,3],np.zeros((8,25)))
    assert float(out[2])<=1e-9


def test_active_qp_coupled_bounds_and_fixed_channel():
    from fourier.jax_control_kernels import box_qp_active
    h=jnp.array([[[4.,3.,0.,0.],[3.,4.,0.,0.],[0.,0.,1.,0.],[0.,0.,0.,1.]]],dtype=jnp.float64)
    g=jnp.array([[-8.,-4.,4.,-2.]],dtype=jnp.float64)
    x,certificate=box_qp_active(h,g,jnp.array([[-1.,-1.,0.,-.7]]),jnp.array([[1.,1.,0.,.7]]))
    # Free-coordinate stationarity with three bound/fixed coordinates.
    np.testing.assert_allclose(x,[[1.,.25,0.,.7]],atol=1e-10,rtol=1e-10)
    assert float(certificate)<=1e-9


def test_active_qp_already_optimal_and_fully_fixed_inputs():
    from fourier.jax_control_kernels import box_qp_active
    h=jnp.eye(4,dtype=jnp.float64)[None]
    for g,lo,hi in [(jnp.zeros((1,4)),-jnp.ones((1,4)),jnp.ones((1,4))),
                    (jnp.ones((1,4)),jnp.zeros((1,4)),jnp.zeros((1,4)))]:
        x,certificate=box_qp_active(h,g,lo,hi)
        np.testing.assert_array_equal(x,jnp.zeros((1,4)))
        assert float(certificate)==0


def test_active_qp_fixed_inputs_do_not_hide_nonfinite_model_matrix():
    from fourier.jax_control_kernels import box_qp_active
    h=jnp.full((1,4,4),jnp.nan,dtype=jnp.float64)
    _,certificate=box_qp_active(h,jnp.ones((1,4)),jnp.zeros((1,4)),jnp.zeros((1,4)))
    assert np.isinf(float(certificate))
