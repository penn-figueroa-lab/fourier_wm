"""Portable, immutable Square/Can recipes. Scheduler ownership belongs to the site."""
import argparse
import copy
import json
from pathlib import Path
import os

from .runtime import atomic_json, fingerprint
from .motion_tasks import PROTOCOL, prepare_motion_tasks

MODELS = ('lewm', 'dinowm_image', 'dinowm_proprio', 'linear', 'bilinear', 'fourier', 'fourier_bilinear')
def manifest_path(root, split):
    root=Path(root)
    for path in (root/'manifests'/(split+'.json'),root/(split+'.json')):
        if path.exists():return path
    raise FileNotFoundError('Prepared '+split+' manifest missing in '+str(root))


def continuous_view(source, output):
    """A new manifest over unchanged canonical-command data, never relabel weights."""
    import numpy as np
    import h5py
    from .data import read_manifest
    from .gripper_control import CONTINUOUS_GRIPPER
    source,output=Path(source).resolve(),Path(output).resolve()
    output.mkdir(parents=True,exist_ok=False)
    (output/'manifests').mkdir()
    for split in ('train','validation','test'):
        original=manifest_path(source,split)
        value=read_manifest(original)
        with h5py.File(value['path'],'r') as data:
            commands=data['action'][:,6]
            if not np.isin(commands[np.isfinite(commands)],[-1.,0.,1.]).all():
                raise ValueError('Continuous interface requires verified canonical source gripper commands')
        (output/(split+'.h5')).symlink_to(value['path'])
        raw=Path(value['origin']['path'])
        if not raw.is_absolute():raw=(original.parent/raw).resolve()
        raw_link=output/(split+'-source')
        raw_link.symlink_to(raw,target_is_directory=raw.is_dir())
        # The new locator is relative and portable; all source digests are retained.
        value['path']='../'+split+'.h5'
        value['environment']['gripper_interface']=CONTINUOUS_GRIPPER
        value['environment']['id'] += '-continuous-v1'
        value['origin']['path']='../'+raw_link.name
        value['origin']['gripper_interface']=CONTINUOUS_GRIPPER
        value['origin']['canonical_source_commands_only']=True
        value['origin']['parent_manifest_identity']=value.pop('identity')
        value['identity']=fingerprint({k:v for k,v in value.items() if k!='path'})
        atomic_json(output/'manifests'/(split+'.json'),value)
        read_manifest(output/'manifests'/(split+'.json'))
    return output


def experiment(dataset, environment, variant, seed, runs_root, tasks):
    from omegaconf import OmegaConf
    from .configuration import compose
    from .data import read_manifest
    root=Path(dataset).resolve()
    manifest=read_manifest(manifest_path(root,'train'),verify=False)
    cfg=compose(overrides=['environment='+manifest['environment']['name'],'training_profile=project'])
    cfg.environment=copy.deepcopy(manifest['environment'])
    cfg.model_family='dinowm' if variant.startswith('dinowm') else 'lewm' if variant=='lewm' else 'fourier'
    cfg.dynamics_type=variant if cfg.model_family=='fourier' else 'fourier'
    cfg.seed=seed
    cfg.run_name=f'{environment}_ogb224_continuous_{variant}_s{seed}'
    cfg.machine.runs_root=str(Path(runs_root).resolve())
    cfg.machine.num_workers=2
    cfg.dataset.manifest=str(manifest_path(root,'train'))
    cfg.dataset.validation_manifest=str(manifest_path(root,'validation'))
    cfg.dataset.frameskip=5
    cfg.dataset.regime='whole_demo_holdout'
    cfg.tasks=str(tasks)
    if cfg.model_family=='dinowm':
        cfg.environment.observation_keys=['pixels'] if variant=='dinowm_image' else ['pixels','proprio']
        if variant=='dinowm_proprio':
            OmegaConf.update(cfg,'observation_profile','robot_front_proprio_dino_v1',force_add=True)
    else:
        cfg.environment.observation_keys=['pixels','wrist_pixels','proprio']
        OmegaConf.update(cfg,'observation_profile','robot_front_wrist_proprio_v1',force_add=True)
    # Keep recorded/native rendering resolution. Only model preprocessing is224.
    cfg.training_overrides=['trainer.max_epochs=10','trainer.devices=1','++trainer.strategy=auto',
        '+trainer.enable_progress_bar=false','+trainer.enable_model_summary=false',
        ('image_size=224' if cfg.model_family=='dinowm' else 'img_size=224')]
    if cfg.model_family=='dinowm':
        cfg.training_overrides.append('++execution.dino_frame_block_attention=true')
    cfg.protocol=dict(name=PROTOCOL,num_eval=50,goal_offset=25,budget=25,horizon_steps=25,
        replan_steps=5,feedback=False,bound_candidates=True,goal_source='offset',horizon_schedule='deadline',
        position_tolerance_m=.04,evaluation_split='validation',seed_by_task=True)
    cfg.planner=dict(name='cem',num_samples=300,n_steps=30,topk=30,var_scale=1.)
    cfg.evaluation_batch_size=1
    return cfg


def build(datasets, output, runs_root, seeds=(42,43,44), models=MODELS, count=50):
    from omegaconf import OmegaConf
    from .data import read_manifest
    from .configuration import training_config
    from .gripper_control import CONTINUOUS_GRIPPER
    output=Path(output).resolve()
    output.mkdir(parents=True,exist_ok=False)
    (output/'configs').mkdir();(output/'tasks').mkdir()
    rows=[]
    for name,root in datasets.items():
        root=Path(root).resolve()
        if read_manifest(manifest_path(root,'train'),verify=False)['environment'].get('gripper_interface')!=CONTINUOUS_GRIPPER:
            root=continuous_view(root,output/'datasets'/name)
        manifest=read_manifest(manifest_path(root,'validation'))
        tasks=output/'tasks'/(name+'.json')
        prepare_motion_tasks(manifest_path(root,'validation'),tasks,count=count,
            source_group='MH' if name=='can' else None)
        prepare_motion_tasks(manifest_path(root,'test'),output/'tasks'/(name+'-test.json'),count=count,
            source_group='MH' if name=='can' else None)
        for seed in seeds:
            for variant in models:
                if variant not in MODELS:raise ValueError('Unknown model variant')
                cfg=experiment(root,name,variant,seed,runs_root,tasks)
                cfg.protocol.num_eval=count
                resolved=training_config(cfg)
                path=output/'configs'/(cfg.run_name+'.yaml')
                OmegaConf.save(cfg,path)
                evaluation=OmegaConf.create(OmegaConf.to_container(cfg,resolve=False))
                evaluation.checkpoint=str(Path(runs_root).resolve()/cfg.run_name/'weights.pt')
                evaluation.seed=42
                evaluation.dataset.manifest=str(manifest_path(root,'validation'))
                evaluation.run_name=cfg.run_name+'_goal25'
                OmegaConf.save(evaluation,output/'configs'/(cfg.run_name+'_eval.yaml'))
                rows.append(dict(name=cfg.run_name,environment=name,variant=variant,model=cfg.model_family,seed=seed,
                    epochs=10,image_size=224,native_image_size=cfg.environment.image_size,
                    batch_size=resolved.batch_size if cfg.model_family=='dinowm' else resolved.loader.batch_size,
                    training_config=str(path.relative_to(output)),evaluation_config='configs/'+cfg.run_name+'_eval.yaml',
                    dataset_identity=resolved.dataset_identity,validation_identity=manifest['identity']))
                atomic_json(output/'preparation-progress.json',dict(status='preparing',configurations=len(rows),
                    expected_configurations=len(datasets)*len(seeds)*len(models),latest=cfg.run_name))
    atomic_json(output/'plan.json',dict(schema_version=1,recipe='robotics_object_motion_goal25_v1',runs=rows,
        protocol='project goal25/budget25/replan5, CEM300/30/30; not the goal25/budget50 OGBench reproduction',
        observations='Front/wrist+robot pose for LeWM and structured; DINO front-only and front+robot pose are separate',
        transfer_policy='Completed weights and evaluation results; resume checkpoints stay with owners',
        automatic_failure_retries=False))
    return rows


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--square-data',type=Path)
    parser.add_argument('--can-data',type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--runs-root',required=True,type=Path)
    parser.add_argument('--seeds',type=int,nargs='+',default=[42,43,44])
    parser.add_argument('--models',choices=MODELS,nargs='+',default=list(MODELS))
    parser.add_argument('--tasks',type=int,default=50)
    args=parser.parse_args(argv)
    datasets={name:value for name,value in [('square',args.square_data),('can',args.can_data)] if value}
    if not datasets:parser.error('Supply at least one prepared dataset')
    rows=build(datasets,args.output,args.runs_root,args.seeds,args.models,args.tasks)
    print(json.dumps(dict(plan=str(args.output/'plan.json'),training_runs=len(rows))))


if __name__=='__main__':main()
