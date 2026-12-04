"""Expose only named, recorded robot measurements; never task or object state."""
SCENE_FIELDS=('proprio_effector_pos','proprio_effector_yaw','proprio_gripper_opening')

def merge_measured_columns(dataset,merges):
    if not merges:return dataset
    if dict(merges)!={'proprio':list(SCENE_FIELDS)}:
        raise ValueError('Only the declared Scene measured robot-pose merge is supported')
    dataset.merge_col(list(SCENE_FIELDS),'proprio')
    if dataset.get_dim('proprio')!=5:raise ValueError('Scene robot pose must have five channels')
    return dataset

def load_dino_dataset(cfg,name):
    from .loading import load_dataset
    keys=list(cfg.wm.encoding);merges=dict(cfg.get('observation_merges',{}))
    columns=['pixels',*keys]
    if merges:
        if {k:list(v) for k,v in merges.items()}!={'proprio':list(SCENE_FIELDS)}:
            raise ValueError('Unrecognized measured-observation contract')
        columns=['pixels','action',*SCENE_FIELDS]
    dataset=load_dataset(name,num_steps=cfg.n_steps,frameskip=cfg.frameskip,
                         keys_to_load=columns,keys_to_cache=[k for k in columns if k!='pixels'])
    merge_measured_columns(dataset,{k:list(v) for k,v in merges.items()})
    if merges:
        raw=getattr(dataset,'raw',dataset)
        raw._keys=['pixels',*keys]
    return dataset
