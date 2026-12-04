"""Portable matched controller recipes and immutable, identity-aware result groups."""
import copy
import json
from pathlib import Path
from omegaconf import OmegaConf, open_dict
from .runtime import atomic_json


def variants(family):
    rows=[dict(name='cem_mpc5',planner='cem',replan=5,feedback=False,once=False)]
    if family=='fourier':
        rows.extend([dict(name='ilqr_plan25',planner='ilqr',replan=25,feedback=False,once=True),
                     dict(name='ilqr_plan25_tvlqr',planner='ilqr',replan=25,feedback=True,once=True),
                     dict(name='gn_plan25',planner='gauss_newton',replan=25,feedback=False,once=True),
                     dict(name='gn_mpc5',planner='gauss_newton',replan=5,feedback=False,once=False),
                     dict(name='gn_plan25_tvlqr',planner='gauss_newton',replan=25,feedback=True,once=True),
                     dict(name='gn_mpc5_tvlqr',planner='gauss_newton',replan=5,feedback=True,once=False)])
    elif family=='lewm':
        rows.extend([dict(name='gn_plan25',planner='gauss_newton',replan=25,feedback=False,once=True),
                     dict(name='gn_mpc5',planner='gauss_newton',replan=5,feedback=False,once=False),
                     dict(name='ilqr_plan25',planner='ilqr',replan=25,feedback=False,once=True)])
    return rows


def configuration(base,case,*,checkpoint,tasks,output,name,count,compile_mode=None):
    cfg=OmegaConf.create(copy.deepcopy(OmegaConf.to_container(base,resolve=False)))
    with open_dict(cfg):
        cfg.checkpoint=str(checkpoint);cfg.tasks=str(tasks);cfg.machine.runs_root=str(output)
        cfg.machine.device='cuda';cfg.run_name=name;cfg.seed=42;cfg.evaluation_batch_size=1
        cfg.training_profile='project';cfg.dataset.validation_manifest=None
        cfg.protocol=dict(name='robotics_object_motion_goal25_v1' if cfg.environment.family=='robotics' else 'closed_loop',
            allowed_environments=None,num_eval=count,goal_offset=25,budget=25,horizon_steps=25,
            replan_steps=case['replan'],feedback=case['feedback'],feedback_q=1.,feedback_r=1.,
            bound_candidates=True,seed_by_task=True,plan_once=case['once'],
            horizon_schedule='fixed' if case['once'] else 'deadline',
            position_tolerance_m=.04,evaluation_split='validation')
        cfg.planner=(dict(name='cem',num_samples=300,n_steps=30,topk=30,var_scale=1.) if case['planner']=='cem'
                     else dict(name=case['planner'],backend='jax' if cfg.model_family=='fourier' else 'torch',iterations=10,starts=8,damping=.01,max_step=1.,
                               compile_mode=None,derivative_chunk_size=8,objective_smoothness=.1,objective_magnitude=0.,
                               damping_convention='legacy_sum',step_norm='none',input_mode='box_qp'))
        if case['planner']=='ilqr' and cfg.model_family=='lewm':cfg.planner.allow_autodiff=True
        if case['planner']=='gauss_newton' and cfg.model_family=='fourier':
            # The dense analytic sensitivity is algebraically identical to the
            # contracted recurrence and faster on the accepted GPU workloads.
            cfg.planner.sensitivity_backend='dense'
        cfg.comparison_version='controller-v2-8starts-10iterations'
        cfg.output.save_video=False
    return cfg


def comparison_index(groups):
    """Keep reproduction and new control protocols separate within each group."""
    result={}
    for group in groups:
        rows=[]
        for item in group.get('results',[]):
            path=Path(item['path'])
            if not path.exists():continue
            value=json.loads(path.read_text())
            if item.get('checkpoint_sha256') and value.get('checkpoint_sha256')!=item['checkpoint_sha256']:
                raise ValueError('Result checkpoint differs from its registered group')
            rows.append(dict(controller=item['controller'],path=str(path),
                protocol=value.get('protocol'),checkpoint_sha256=value.get('checkpoint_sha256'),
                task_list_sha256=value.get('task_list_sha256'),dataset_identity=value.get('dataset_identity'),
                timing_schema=value.get('timing_schema','legacy_unspecified'),
                timing_note=('Legacy feedback plan_seconds may include gain construction; inspect original timing scope before comparing speed.'
                             if 'tvlqr' in item['controller'] and 'timing_schema' not in value else None),
                result=value))
        result[group['name']]=dict(environment=group['environment'],variant=group['variant'],
            training_seed=group['seed'],results=rows,reproduction_references=group.get('reproduction_references',[]))
    return dict(groups=result,comparison_rule='Compare only matched checkpoint, task, dataset, budget and observation identities; reference protocols stay distinct')
