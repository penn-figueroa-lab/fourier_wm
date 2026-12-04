"""Frozen-model25-command goal reaching, with causal reset prefixes and baselines."""
import copy
import json
from pathlib import Path
import time


def evaluate(cfg):
    from .motion_tasks import PROTOCOL as motion_protocol
    from .window_tasks import PROTOCOL as window_protocol, validate_window_tasks
    if cfg.protocol.name not in (motion_protocol, window_protocol):
        raise ValueError('Retired robotics protocol; use robotics_object_motion_goal25_v1 with a new verified task list')
    import gymnasium as gym
    import numpy as np
    import torch
    import stable_worldmodel as swm
    from types import SimpleNamespace
    from omegaconf import OmegaConf
    from . import environments
    from .checkpoints import load_pretrained
    from .data import read_manifest
    from .evaluation import checkpoint_metadata, endpoint_row, make_policy
    from .runtime import atomic_json, code_identity, file_hash
    from .robotics_metrics import (append_executed_prefix, errors, object_layout,
        object_errors, quaternion_angle, position_success, summarize)
    p=cfg.protocol
    from .motion_tasks import validate_motion_tasks, validate_motion_source
    from .robotics_platform import NativeCommandAudit, replay_is_finite
    if p.get('goal_source','offset')!='offset':
        raise ValueError('Current object-motion tasks require unchanged recorded source goals')
    if (p.goal_offset,p.budget,p.horizon_steps)!=(25,25,25) or p.replan_steps not in (5,25):
        raise ValueError('Current robotics protocol requires goal25/budget25/horizon25;50-command runs are a separate future protocol')
    if cfg.environment.family!='robotics' or not cfg.tasks:
        raise ValueError('Explicit shared robotics task list required')
    manifest=read_manifest(cfg.dataset.manifest)
    if manifest['split'] not in ('validation','test'):
        raise ValueError('Use a whole-episode held-out manifest')
    tasks=json.loads(Path(cfg.tasks).read_text())
    (validate_motion_tasks if p.name == motion_protocol else validate_window_tasks)(tasks,manifest)
    if p.position_tolerance_m!=.04:raise ValueError('Object-motion position tolerance is frozen at4cm')
    if tasks['dataset_identity']!=manifest['identity'] or tasks['goal_offset']!=25:
        raise ValueError('Shared tasks do not match the dataset and goal offset')
    selected=tasks['tasks']
    if len(selected)!=p.num_eval:raise ValueError('Task count must match the shared list')
    for task in selected:
        if task['start']<0 or task['goal_index']!=task['start']+25 or task['goal_index']>=manifest['lengths'][task['episode']]:
            raise ValueError('Invalid25-command window')
    def target_row(task, index):
        return endpoint_row(dataset,task['episode'],index)
    checkpoint=Path(cfg.checkpoint)
    device=cfg.machine.device
    sync=torch.cuda.synchronize if device=='cuda' else lambda:None
    policy_spec=OmegaConf.to_container(cfg.environment,resolve=True)
    dataset=swm.data.load_dataset(manifest['path'],num_steps=1,frameskip=1)
    # Simulator-only scoring measurements are never added to model observations.
    simulation_spec=copy.deepcopy(policy_spec)
    simulation_spec['observation_keys']=['pixels','wrist_pixels','proprio']
    budget=max(t['goal_index'] for t in selected)+1
    env=environments.make_env(simulation_spec,budget)
    output=Path(cfg.machine.runs_root)/cfg.run_name
    output.mkdir(parents=True,exist_ok=False)
    atomic_json(output/'request.json',dict(config=OmegaConf.to_container(cfg,resolve=True),
        source_sha256=code_identity(),checkpoint_sha256=file_hash(checkpoint),task_list_sha256=file_hash(cfg.tasks)))
    records=[]
    modes=cfg.protocol.get('modes',['expert','zero','cem'])
    if set(modes)-{'expert','zero','cem'}:raise ValueError('Unknown evaluation mode')
    if sorted(modes)!=['cem','expert','zero']:
        raise ValueError('Object-motion policy evaluation requires shared expert and zero baselines')
    platform=NativeCommandAudit(policy_spec['action']['dt'])
    def native_step(command):
        before=env.unwrapped.report
        value=env.step(command)
        platform.step(before,env.unwrapped.report)
        return value
    try:
        # Check all fixed expert windows before loading weights or constructing
        # a planner. A one-task smoke test cannot certify the full task list.
        from .replay_fidelity import audit_expert_replay
        replay_layout = None
        def replay_restore(task):
            nonlocal replay_layout
            initial=endpoint_row(dataset,task['episode'],0)
            goal=endpoint_row(dataset,task['episode'],task['goal_index'])
            environments.restore(env,simulation_spec,initial,goal,task['reset_seed'])
            platform.reset(env.unwrapped.report,initial['state'])
            platform.reset_image(env.render(),initial['pixels'])
            if 'wrist_pixels' in policy_spec['observation_keys']:
                platform.reset_image(env.unwrapped.policy_observations()['wrist_pixels'],initial['wrist_pixels'])
            joint='Can_joint0' if policy_spec['kwargs']['task']=='PickPlaceCan' else 'SquareNut_joint0'
            replay_layout=object_layout(env.unwrapped.report,joint)
            start=replay_layout[0]['start']
            if p.name == motion_protocol:
                validate_motion_source(task,[endpoint_row(dataset,task['episode'],i)['state'][start:start+3]
                    for i in range(task['start'],task['goal_index']+1)])
        def replay_measure(task,index):
            target=target_row(task,index)
            observed=env.unwrapped.policy_observations()
            value=object_errors(env.unwrapped.report['state'],target['state'],replay_layout)
            value['eef_position_error_m']=float(np.linalg.norm(
                np.asarray(observed['proprio'])[:3]-np.asarray(target['proprio'])[:3]))
            return value
        replay=audit_expert_replay(selected,restore=replay_restore,
            command=lambda task,index:endpoint_row(dataset,task['episode'],index)['action'],
            step=native_step,measure=replay_measure)
        replay_evidence=dict(replay,
            source_sha256=code_identity(),dataset_identity=manifest['identity'],
            task_list_sha256=file_hash(cfg.tasks),updated_unix=time.time())
        replay_evidence['platform']=platform.evidence()
        replay_evidence['source_matching_role']='Diagnostic cross-machine dynamics drift; not a5mm benchmark admission gate'
        replay_evidence['finite']=replay_is_finite(replay)
        atomic_json(output/'native-replay.json',replay_evidence)
        if not replay_evidence['finite']:raise RuntimeError('Nonfinite source replay; model and planner were not loaded')
        model=load_pretrained(checkpoint).to(device).eval().requires_grad_(False)
        metadata=checkpoint_metadata(model,checkpoint,policy_spec)
        policy=make_policy(model,metadata,dataset,cfg)
        policy.set_env(SimpleNamespace(num_envs=1,single_action_space=env.action_space,
            action_space=gym.vector.utils.batch_space(env.action_space,1)))
        with torch.inference_mode():
            for index,task in enumerate(selected):
                initial=endpoint_row(dataset,task['episode'],0)
                start=target_row(task,task['start'])
                goal=target_row(task,task['goal_index'])
                prefix=[endpoint_row(dataset,task['episode'],s)['action'] for s in range(task['start'])]
                continuation=[endpoint_row(dataset,task['episode'],task['start']+s)['action'] for s in range(25)]
                for mode in modes:
                    environments.restore(env,simulation_spec,initial,goal,task['reset_seed'])
                    platform.reset(env.unwrapped.report,initial['state'])
                    joint='Can_joint0' if policy_spec['kwargs']['task']=='PickPlaceCan' else 'SquareNut_joint0'
                    layout=object_layout(env.unwrapped.report,joint)
                    policy.reset();policy.seed_episode(cfg.seed+task['episode']*1000+task['start'])
                    previous=np.zeros(7,np.float32)
                    def information(step):
                        observation=env.unwrapped.policy_observations()
                        value=dict(pixels=env.render()[None,None],goal=goal['pixels'][None,None],
                            action=previous[None,None],terminated=np.array([False]),
                            id=np.array([[index]]),step_idx=np.array([[step]]))
                        for key in policy_spec['observation_keys']:
                            if key=='pixels':continue
                            value[key]=np.asarray(observation[key])[None,None]
                            value['goal_'+key]=np.asarray(goal[key])[None,None]
                        return value
                    def measure(target=goal):
                        observation=env.unwrapped.policy_observations()
                        value=errors(env.render(),observation['proprio'],target['pixels'],target['proprio'])
                        value['eef_orientation_error_rad']=quaternion_angle(observation['proprio'][3:7],target['proprio'][3:7])
                        value.update(object_errors(env.unwrapped.report['state'],target['state'],layout))
                        return value
                    for step,command in enumerate(prefix):
                        append_executed_prefix(policy,information(step),command)
                        native_step(command);previous=command
                    drift=measure(start)
                    native_start_state=np.asarray(env.unwrapped.report['state']).tolist()
                    path=[measure()];executed=[];selection=[];native=[]
                    for step in range(25):
                        sync();begin=time.perf_counter()
                        command=continuation[step] if mode=='expert' else np.zeros(7,np.float32) if mode=='zero' else policy.get_action(information(task['start']+step))[0]
                        sync();selection.append(time.perf_counter()-begin)
                        begin=time.perf_counter();native_step(command);native.append(time.perf_counter()-begin)
                        previous=np.asarray(command);executed.append(previous.tolist());path.append(measure())
                        atomic_json(output/'progress.json',dict(status='running',task=index+1,total_tasks=len(selected),
                            mode=mode,commands=step+1,budget=25,updated_unix=time.time()))
                    record=dict(task=task,mode=mode,path=path,prefix_replay_error=drift,
                        prefix_commands=[np.asarray(x).tolist() for x in prefix],
                        prefix_policy_history_uses_actual_commands=True,executed_native_commands=executed,
                        command_selection_seconds=selection,native_step_seconds=native,
                        position_success=position_success(path,p.position_tolerance_m))
                    record.update(native_start_state=native_start_state,
                        native_goal_state=np.asarray(goal['state']).tolist(),
                        native_endpoint_state=np.asarray(env.unwrapped.report['state']).tolist())
                    records.append(record)
                    atomic_json(output/'episodes.json',records)
        controlled=[r for r in records if r['mode']=='cem']
        result=dict(status='completed',protocol=p.name,tasks=len(selected),goal_offset_commands=25,
            budget_commands=25,replan_commands=p.replan_steps,conditional_prefix=True,validation_only=manifest['split']=='validation',
            family=metadata['model_family'],checkpoint_sha256=file_hash(checkpoint),source_sha256=code_identity(),
            dataset_identity=manifest['identity'],task_list_sha256=file_hash(cfg.tasks),
            task_sampling=tasks.get('sampling'),minimum_start_commands=tasks.get('minimum_start_commands',0),
            primary_metric='25-command physical endpoint errors and project position-goal success',
            task_success_used=False,position_tolerance_m=p.position_tolerance_m,summary=summarize(records),
            position_success_at25=float(np.mean([r['position_success']['at25'] for r in controlled])) if controlled else None,
            initially_satisfied=sum(r['position_success']['initially_satisfied'] for r in controlled),
            newly_reached_at25=sum(r['position_success']['at25'] and not r['position_success']['initially_satisfied'] for r in controlled),
            frozen_during_evaluation=True,privileged_state_used_by_policy=False,
            gripper_interface=policy_spec.get('gripper_interface'),timing=policy.timings,
            timing_schema=policy.timing_schema,
            feedback_cadence_commands=getattr(policy,'feedback_cadence_commands',1 if p.get('feedback',False) else None),
            feedback_semantics=getattr(policy,'feedback_semantics',None),
            measured_feedback_updates=len(policy.timings.get('feedback_seconds',[])),
            plan_calls=policy.plan_calls,initial_plan_sha256=policy.initial_plan_hashes,
            plan_once=policy.plan_once,horizon_schedule=getattr(policy,'horizon_schedule','fixed'),
            replan_horizons=getattr(policy,'replan_horizons',[]),control_budget_origin='first_policy_command',
            optimizer_diagnostics=getattr(policy.solver,'diagnostics',[]),updated_unix=time.time())
        result.update(platform=platform.evidence(),benchmark_claim=tasks['scope'],
            controller=cfg.planner.name,selected_unique_episodes=tasks['selected_unique_episodes'],
            uncertainty_unit=tasks['uncertainty_unit'],
            source_replay_matching_role='Diagnostic only; fixed source goals and all tasks retained')
        atomic_json(output/'results.json',result)
        return result
    except BaseException as error:
        atomic_json(output/'failure.json',dict(error=repr(error),updated_unix=time.time()))
        raise
    finally:env.close()
