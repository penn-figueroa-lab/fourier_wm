"""Matched front/wrist RGB and measured robot pose; no object-state inputs."""
import torch
from torch import nn
from stable_worldmodel.wm.lewm.lewm import LeWM

PROFILE = 'robot_front_wrist_proprio_v1'
KEYS = ('pixels', 'wrist_pixels', 'proprio')
PROPRIO_KEYS = ('robot0_eef_pos', 'robot0_eef_quat', 'robot0_gripper_qpos')


class WristImageTransform:
    """SWM permutes pixels*/goal* keys; a wrist key needs its own HWC adapter."""
    def __init__(self, transform):self.transform=transform

    def __call__(self, image):
        if image.ndim!=3 or image.shape[-1]!=3:raise ValueError('Native wrist RGB must be HWC')
        return self.transform(image.permute(2,0,1))


class RobotObservations:
    observation_keys = KEYS

    def __init__(self, *args, proprio_dim=9, vision_dim=192, proprio_mean=None, proprio_scale=None, **kwargs):
        super().__init__(*args, **kwargs)
        if proprio_dim != 9: raise ValueError('Robot pose observation has3+4+2 channels')
        self.wrist_projection = nn.Linear(vision_dim, vision_dim, bias=False)
        self.proprio_projection = nn.Linear(proprio_dim, vision_dim, bias=False)
        nn.init.normal_(self.wrist_projection.weight, std=.01)
        nn.init.normal_(self.proprio_projection.weight, std=.01)
        mean=torch.tensor(proprio_mean if proprio_mean is not None else [0.]*9, dtype=torch.float32)
        scale=torch.tensor(proprio_scale if proprio_scale is not None else [1.]*9, dtype=torch.float32)
        if mean.shape!=(9,) or scale.shape!=(9,) or not torch.isfinite(mean).all() or not torch.isfinite(scale).all() or not (scale>0).all():
            raise ValueError('Training-only measured proprioception normalization required')
        self.register_buffer('proprio_mean',mean);self.register_buffer('proprio_scale',scale)

    def encode(self, info):
        pixels,wrist=info['pixels'],info['wrist_pixels']
        if pixels.shape!=wrist.shape or pixels.ndim!=5: raise ValueError('Front and wrist observations must align')
        b,t=pixels.shape[:2]
        robot=info['proprio'].to(pixels)
        if robot.shape!=(b,t,9): raise ValueError('Measured robot pose must align with actual images')
        dtype=next(self.encoder.parameters()).dtype
        images=torch.cat([pixels.flatten(0,1),wrist.flatten(0,1)]).to(dtype)
        tokens=self.encoder(images,interpolate_pos_encoding=True).last_hidden_state[:,0]
        front,hand=tokens.chunk(2)
        normalized=(robot-self.proprio_mean)/self.proprio_scale
        fused=front+self.wrist_projection(hand)+self.proprio_projection(normalized.flatten(0,1))
        info['emb']=self.projector(fused).reshape(b,t,-1)
        if 'action' in info:info['act_emb']=self.action_encoder(info['action'])
        return info


class RobotLeWM(RobotObservations,LeWM):
    """Original LeWM predictor and objective, with an explicit observation ablation."""


class RobotFourier(RobotObservations,LeWM):
    """Original structured transition, with the same matched robot observations."""
