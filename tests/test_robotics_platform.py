import copy
import math
import numpy as np
import pytest
from fourier.robotics_platform import NativeCommandAudit,replay_is_finite
from fourier.replay_fidelity import audit_expert_replay


def report(time=0.):
    return dict(state=np.array([time,1.,0.]),
        command_calibration=dict(control_dt=.05,physics_dt=.002))


def test_correct_reset_and_exactly_one_native_command_are_separate_from_source_matching():
    audit=NativeCommandAudit(.05);a=report();b=report(.05)
    audit.reset(a,a['state'].copy());audit.step(a,b)
    assert audit.evidence()['resets']==1 and audit.evidence()['commands']==1
    # A contact-sensitive finite mismatch is diagnostic in the new protocol.
    replay=audit_expert_replay([dict(start=0,goal_index=25)],restore=lambda t:None,
        command=lambda t,i:0,step=lambda a:None,
        measure=lambda t,i:dict(object_position_error_m=.86,eef_position_error_m=.01))
    assert not replay['passed']  # Frozen legacy fidelity gate still fails.
    assert replay_is_finite(replay)
    replay['records'][0]['endpoint']['object_position_error_m']=math.nan
    assert not replay_is_finite(replay)


@pytest.mark.parametrize('fault',['reset','time','period','nan'])
def test_platform_errors_always_fail_closed(fault):
    audit=NativeCommandAudit(.05);a=report();b=copy.deepcopy(a)
    if fault=='reset':b['state'][1]+=.001
    if fault=='period':b['command_calibration']['control_dt']=1.
    if fault=='nan':b['state'][1]=math.nan
    with pytest.raises(ValueError):
        if fault=='time':audit.step(a,report(.25))
        else:audit.reset(b,a['state'])


def test_rgb_calibration_rejects_wrong_orientation_and_blank_source():
    audit=NativeCommandAudit(.05)
    pixels=np.zeros((84,84,3),np.uint8);pixels[:42]=255
    audit.reset_image(pixels.copy(),pixels)
    with pytest.raises(ValueError,match='camera convention'):audit.reset_image(pixels[::-1],pixels)
    with pytest.raises(ValueError,match='nonempty'):audit.reset_image(np.zeros_like(pixels),np.zeros_like(pixels))
