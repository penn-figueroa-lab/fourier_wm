import itertools
import numpy as np
import pytest
import torch
from fourier.box_qp import solve_box_qp


def enumerate_faces(hessian, gradient, lower, upper):
    best=None
    for status in itertools.product([-1,0,1],repeat=len(gradient)):
        status=np.array(status);fixed=status!=0;free=~fixed
        value=np.where(status==-1,lower,np.where(status==1,upper,0.))
        if free.any():value[free]=np.linalg.solve(hessian[np.ix_(free,free)],
            -gradient[free]-hessian[np.ix_(free,fixed)]@value[fixed])
        if np.any(value<lower-1e-9) or np.any(value>upper+1e-9):continue
        objective=.5*value@hessian@value+gradient@value
        if best is None or objective<best[0]:best=(objective,value.copy())
    return best[1]


def test_constrained_quadratic_step_is_not_clipped_unconstrained_step():
    h=torch.tensor([[[4.,3.],[3.,4.]]],dtype=torch.float64)
    g=torch.tensor([[-8.,-4.]],dtype=torch.float64)
    step,proof=solve_box_qp(h,g,torch.tensor(-1.),torch.tensor(1.))
    torch.testing.assert_close(step,torch.tensor([[1.,.25]],dtype=torch.float64))
    clipped=torch.linalg.solve(h,-g[...,None]).squeeze(-1).clamp(-1,1)
    assert not torch.allclose(step,clipped)
    assert proof['maximum_scaled_kkt_residual']<1e-9


def test_batched_qp_matches_exhaustive_independent_face_minima():
    rng=np.random.default_rng(52);a=rng.normal(size=(24,4,4))
    h=a.transpose(0,2,1)@a+.05*np.eye(4)
    g=4*rng.normal(size=(24,4));lo=-rng.uniform(.1,1.,size=(24,4));hi=rng.uniform(.1,1.,size=(24,4))
    lo[::2,0]=0;hi[1::2,1]=0;lo[::3,2]=hi[::3,2]=0
    result,proof=solve_box_qp(*(torch.tensor(v,dtype=torch.float64) for v in [h,g,lo,hi]))
    reference=np.stack([enumerate_faces(*args) for args in zip(h,g,lo,hi)])
    np.testing.assert_allclose(result.numpy(),reference,rtol=1e-7,atol=1e-8)
    assert proof['maximum_scaled_kkt_residual']<1e-9


def test_ill_scaled_spd_free_step_is_not_mistaken_for_stationarity():
    h=torch.tensor([[[1e10,0.],[0.,1.]]],dtype=torch.float64)
    g=torch.tensor([[1.,-2.]],dtype=torch.float64)
    result,_=solve_box_qp(h,g,torch.tensor(-1.),torch.tensor(1.))
    torch.testing.assert_close(result,torch.tensor([[-1e-10,1.]],dtype=torch.float64))


def test_infeasible_zero_and_nonconvergence_are_explicit_failures():
    h=torch.eye(2,dtype=torch.float64)[None];g=torch.tensor([[-2.,1.]],dtype=torch.float64)
    with pytest.raises(ValueError,match='feasible zero'):
        solve_box_qp(h,g,torch.tensor(.1),torch.tensor(1.))
    with pytest.raises(RuntimeError,match='KKT tolerance'):
        solve_box_qp(h,g,torch.tensor(-1.),torch.tensor(1.),max_iterations=1)


@pytest.mark.parametrize('width',[1,2,3,5])
def test_device_face_solver_matches_independent_numpy_enumeration(width):
    from fourier.box_qp import solve_box_qp_enumerated
    rng=np.random.default_rng(72+width);a=rng.normal(size=(9,width,width))
    h=a.transpose(0,2,1)@a+.03*np.eye(width)
    g=rng.normal(size=(9,width))*3;lo=-rng.uniform(.1,1.,size=(9,width));hi=rng.uniform(.1,1.,size=(9,width))
    lo[::2,0]=0;hi[1::2,0]=0;lo[::3,-1]=hi[::3,-1]=0
    x,certificate=solve_box_qp_enumerated(*(torch.tensor(v,dtype=torch.float64) for v in [h,g,lo,hi]))
    expected=np.stack([enumerate_faces(*args) for args in zip(h,g,lo,hi)])
    np.testing.assert_allclose(x.numpy(),expected,atol=1e-8,rtol=1e-7)
    assert certificate.ndim==0 and certificate.device==x.device and certificate<=1e-9


def test_face_solver_does_not_extract_device_scalars():
    from fourier.box_qp import solve_box_qp_enumerated
    h=torch.tensor([[[4.,3.],[3.,4.]]],dtype=torch.float64);g=torch.tensor([[-8.,-4.]],dtype=torch.float64)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        x,certificate=solve_box_qp_enumerated(h,g,torch.tensor(-1.),torch.tensor(1.))
    assert not any(event.key=='aten::_local_scalar_dense' for event in profile.key_averages())
    torch.testing.assert_close(x,torch.tensor([[1.,.25]],dtype=torch.float64))
    assert certificate<=1e-9


def test_face_solver_invalid_data_has_failed_device_certificate():
    from fourier.box_qp import solve_box_qp_enumerated
    h=torch.eye(2,dtype=torch.float64)[None];g=torch.ones(1,2,dtype=torch.float64)
    _,certificate=solve_box_qp_enumerated(h,g,torch.tensor(.1),torch.tensor(1.))
    assert torch.isinf(certificate)
