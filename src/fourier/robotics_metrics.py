"""Causal command history and simulator-only goal metrics."""
import numpy as np


def append_executed_prefix(policy, info, native_command):
    """Observe once and store the command that is about to be executed.

    Calling get_action and then overriding its output would falsely retain the
    proposed command. Here no solver is called and no future command is stored.
    """
    assert policy.env.num_envs==1 and policy.plans[0] is None
    assert not (policy.adapter and policy.adapter.state_dependent)
    native=np.asarray(native_command)
    assert native.shape==(7,) and np.isfinite(native).all() and np.abs(native).max()<=1+1e-6
    prepared=policy._prepare_info(info)
    model=policy.solver.cost.model
    keys={*getattr(model,'observation_keys',('pixels',)),
          *[k for k in getattr(model,'extra_encoders',{}) if k!='action']}
    policy.observations[0].append({k:v[:1].clone() for k,v in prepared.items() if k in keys})
    actual=policy.adapter.to_model(native) if policy.adapter else native
    policy.commands[0].append(policy.process['action'].transform(actual[None])[0])
    policy.observation_steps[0]+=1


def quaternion_angle(a,b):
    a,b=np.asarray(a,dtype=float),np.asarray(b,dtype=float)
    assert a.shape==b.shape==(4,) and np.isfinite(a).all() and np.isfinite(b).all()
    assert np.linalg.norm(a)>1e-8 and np.linalg.norm(b)>1e-8
    return float(2*np.arccos(np.clip(abs(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b))),0,1)))


def object_errors(state, target, layout):
    positions=[];angles=[]
    for joint in layout:
        a,b=np.asarray(state)[joint['start']:joint['stop']],np.asarray(target)[joint['start']:joint['stop']]
        assert a.shape==b.shape==(7,) and np.isfinite(a).all() and np.isfinite(b).all()
        positions.append(float(np.linalg.norm(a[:3]-b[:3])))
        angles.append(quaternion_angle(a[3:],b[3:]))
    return dict(object_position_error_m=max(positions),object_orientation_error_rad=max(angles))




def errors(pixels, proprio, goal_pixels, goal_proprio):
    p, g = np.asarray(proprio), np.asarray(goal_proprio)
    if p.shape != (9,) or g.shape != (9,):
        raise ValueError('Expected declared EEF xyz, quaternion, two gripper positions')
    image = np.asarray(pixels, dtype=float)
    target = np.asarray(goal_pixels, dtype=float)
    if image.shape != target.shape or not np.isfinite(image).all():
        raise ValueError('Aligned finite images required')
    return dict(front_pixel_mae=float(np.abs(image-target).mean()),
                eef_position_error_m=float(np.linalg.norm(p[:3]-g[:3])),
                gripper_position_error_m=float(np.linalg.norm(p[7:]-g[7:])))


def summarize(records):
    return {mode: {key: float(np.mean([r['path'][-1][key] for r in rows]))
                   for key in rows[0]['path'][-1]}
            for mode in dict.fromkeys(r['mode'] for r in records)
            if (rows := [r for r in records if r['mode'] == mode])}


def object_layout(report, joint_name):
    found=[dict(name=n,start=1+a[0],stop=1+a[1]) for n,a in zip(report['joint_names'],report['joint_qpos_addresses'])
        if n==joint_name and isinstance(a,(tuple,list)) and a[1]-a[0]==7]
    if len(found)!=1:raise ValueError('Expected one declared free object joint: '+joint_name)
    return found


def position_success(path, tolerance=.04):
    if tolerance<=0 or not np.isfinite(tolerance):raise ValueError('Positive finite position tolerance required')
    return dict(initially_satisfied=path[0]['object_position_error_m']<=tolerance,
        at25=path[-1]['object_position_error_m']<=tolerance,
        by25=any(x['object_position_error_m']<=tolerance for x in path[1:]))
