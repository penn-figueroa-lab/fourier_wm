import pytest
from fourier.controller_timing import planning_samples


def test_legacy_gain_compilation_cannot_be_subtracted_twice():
    result={'timing':{'plan_seconds':[10.,3.],'gain_seconds':[8.,1.],'compilation_seconds':[7.,0.]}}
    report=planning_samples(result)
    assert report['values']==[2.] and report['gain_values']==[1.] and report['excluded_legacy_compilation_calls']==1


def test_disjoint_schema_uses_solver_times_without_subtracting_gains():
    result={'timing_schema':'disjoint_solver_gain_v2','timing':{'plan_seconds':[2.,3.],'gain_seconds':[7.,1.],'compilation_seconds':[3.,0.]}}
    assert planning_samples(result)['values']==[2.,3.]


def test_legacy_calls_without_feedback_keep_their_reported_solver_times():
    assert planning_samples({'timing':{'plan_seconds':[1.,2.]}})['values']==[1.,2.]


def test_invalid_derived_timing_fails_instead_of_fabricating_zero_latency():
    with pytest.raises(ValueError,match='Invalid derived solver time'):
        planning_samples({'timing':{'plan_seconds':[1.],'gain_seconds':[2.],'compilation_seconds':[0.]}})


def test_horizon_25_samples_keep_original_indices_after_compilation_filter():
    result={'replan_horizons':[25,20,25],'timing':{'plan_seconds':[10.,3.,5.],
            'gain_seconds':[8.,1.,2.],'compilation_seconds':[7.,0.,0.]}}
    assert planning_samples(result)['horizon_25_values']==[3.]
