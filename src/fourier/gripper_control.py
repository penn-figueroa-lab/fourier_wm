"""Explicit continuous commanded target rate for Panda simulation experiments.

This is a new execution interface. The released sign controller remains the
benchmark default. Canonical -1/0/+1 commands have exactly the old target update;
intermediate magnitudes scale it continuously. It is not achieved finger speed.
"""
from types import MethodType
import numpy as np

CONTINUOUS_GRIPPER = 'panda_continuous_target_rate_v1'


def baseline_signed_channels(environment):
    """Match baseline candidate projection to the declared native interface."""
    interface = environment.get('gripper_interface')
    if interface not in (None, CONTINUOUS_GRIPPER):
        raise ValueError('Unknown gripper execution interface')
    if interface == CONTINUOUS_GRIPPER or environment['kwargs']['source_kind'] == 'vp2':
        return ()
    return (6,)


def require_differentiable_gripper(environment):
    """Active grippers need rate control; VP2 Push fixes its inactive input to zero."""
    if environment.get('gripper_interface') == CONTINUOUS_GRIPPER:
        return
    kwargs=environment.get('kwargs',{})
    if (kwargs.get('source_kind') == 'vp2' and kwargs.get('task') == 'PushCenterMulti'
            and len(environment.get('action',{}).get('kinds',[])) == 4):
        # make_policy applies fixed_native_channels before normalization. The
        # publisher adapter independently rejects any nonzero fourth command.
        return
    raise ValueError('Gradient/feedback comparisons require the explicitly validated continuous gripper interface or fixed-zero VP2 Push input')


def continuous_format_action(self, action):
    action=np.asarray(action)
    if action.shape!=(1,) or not np.isfinite(action).all() or np.abs(action).max()>1+1e-6:
        raise ValueError('One bounded finite normalized gripper target rate is required')
    self.current_action=np.clip(self.current_action+np.array([-1.,1.])*self.speed*np.clip(action,-1,1),-1.,1.)
    return self.current_action


def install_continuous_gripper(env, interface):
    if interface is None:return
    if interface!=CONTINUOUS_GRIPPER:raise ValueError('Unknown gripper execution interface')
    if len(env.robots)!=1:raise ValueError('Continuous Panda interface requires one robot')
    gripper=env.robots[0].gripper
    if isinstance(gripper,dict):gripper=gripper['right']
    if type(gripper).__name__!='PandaGripper' or gripper.dof!=1:
        raise ValueError('Only the validated Panda gripper is supported')
    if not hasattr(gripper,'_fourier_original_format_action'):
        gripper._fourier_original_format_action=gripper.format_action
    gripper.format_action=MethodType(continuous_format_action,gripper)
