"""Published VP2 starts/goals, with a separately labeled25-command project budget."""

import json, time
from pathlib import Path
import numpy as np

PROTOCOL = "vp2_published_goals_project25_v1"
JOINTS = ["cube_joint0", "cube2_joint0", "cylinder_joint0", "ball_joint0"]


def checkpoint_input_contract(model, info, checkpoint, wanted):
    """Validate inputs, including legacy image DINO sidecars without key names.

    The model has already been loaded strictly from config.json and weights.
    Infer a missing declaration only for the known upstream PreJEPA layout;
    do not infer it from the requested evaluation observation profile.
    """
    keys = info.get("observation_keys")
    if keys is None:
        config = json.loads((Path(checkpoint).parent / "config.json").read_text())
        modules = config.get("extra_encoders", {}).get("modules", {})
        if (info.get("model_family") != "dinowm"
                or config.get("_target_") != "stable_worldmodel.wm.PreJEPA"
                or "action" not in modules
                or set(getattr(model, "extra_encoders", {})) != set(modules)):
            raise ValueError("Checkpoint has no independently verifiable observation declaration")
        if (modules["action"].get("in_chans") != 20
                or config.get("history_size") != config.get("predictor", {}).get("num_frames")
                or getattr(model.predictor, "num_frames", None) != config.get("history_size")):
            raise ValueError("Checkpoint action/history layout differs")
        keys = ["pixels", *sorted(k for k in modules if k != "action")]
        info = dict(info, observation_keys=keys,
                    observation_keys_source="strictly_loaded_PreJEPA_config")
    actual = getattr(model, "observation_keys", None)
    if (keys != wanted or info.get("action_block") != 5
            or (actual is not None and list(actual) != keys)):
        raise ValueError("Checkpoint input/history contract differs")
    return info


def validate(cfg, tasks):
    p = cfg.protocol
    if p.name != PROTOCOL or (p.budget, p.horizon_steps) != (25, 25):
        raise ValueError(
            "VP2 current control requires25 commands and five-command shrinking replanning"
        )
    if (
        p.num_eval != len(tasks["tasks"])
        or tasks["protocol"] != PROTOCOL
        or tasks["budget_commands"] != 25
    ):
        raise ValueError("Published task count/protocol mismatch")
    proprio=(cfg.get('model_family')=='dinowm'
             and cfg.get('observation_profile')=='vp2_front_pose_dino_v1'
             and cfg.environment.observation_keys==['pixels','proprio'])
    if (
        cfg.environment.kwargs.task != "PushCenterMulti"
        or (cfg.environment.observation_keys != ["pixels"] and not proprio)
    ):
        raise ValueError(
            "VP2 PushCenterMulti uses the declared image-only observations"
        )
    if cfg.planner.name == 'cem':
        if p.replan_steps != 5 or p.feedback:
            raise ValueError('Published-task CEM uses five-command replanning')
    elif cfg.planner.name in {'gauss_newton', 'ilqr'}:
        lewm = (p.get('controller_extension') == 'lewm_goal25_v1'
                and cfg.get('model_family') == 'lewm' and cfg.planner.get('backend') == 'torch'
                and (not p.feedback or (p.get('feedback_cadence_commands')==5
                     and p.get('feedback_semantics')=='measured_history_at_trained_block_boundaries'))
                and (cfg.planner.name != 'ilqr' or cfg.planner.get('allow_autodiff')))
        structured = (p.get('controller_extension') == 'structured_goal25_v1'
                and cfg.get('model_family') == 'fourier' and cfg.planner.get('backend') == 'jax'
                and p.get('bound_candidates') is True
                and p.get('horizon_schedule') == ('fixed' if p.replan_steps == 25 else 'deadline')
                and (cfg.planner.name != 'ilqr' or p.replan_steps == 25)
                and (not p.feedback or min(p.get('feedback_q', 1.), p.get('feedback_r', 1.)) > 0))
        if not ((lewm or structured)
                and p.replan_steps in (5, 25)
                and p.get('plan_once') == (p.replan_steps == 25)
                and cfg.planner.get('starts') == 8 and cfg.planner.get('iterations') == 10
                and cfg.planner.get('objective_smoothness') == .1
                and cfg.planner.get('objective_magnitude') == 0):
            raise ValueError('Controller extension requires explicit validated settings')
    else:
        raise ValueError('Unsupported published-task controller')
    if (
        tasks["action_dimension"] != 4
        or tasks["control_dt_seconds"] != 1.0
        or tasks["gripper_actuation"]
    ):
        raise ValueError("Use publisher4-input1Hz evaluation semantics")
    if len({t["episode_id"] for t in tasks["tasks"]}) != len(tasks["tasks"]):
        raise ValueError("Duplicate task")


def native_rollout(
    native,
    task,
    metadata,
    xml,
    state,
    goal_state,
    goal_image,
    start_image,
    policy,
    index,
    mode,
    audit,
    progress=None,
    goal_proprio=None,
    start_proprio=None,
):
    """Exactly25 native commands; all finite states, including falls, are retained."""
    report = native.call("restore", metadata=metadata, xml=xml, state=state)
    audit.reset(report, state)
    audit.reset_image(native.call("image"), start_image)
    if report["object_joint_order"] != JOINTS or task["object_joint_order"] != JOINTS:
        raise ValueError("Object correspondence differs")
    addresses = report["object_qpos_addresses"]
    previous = np.zeros(4, np.float32)
    policy.reset()
    policy.seed_episode(42 + index)
    if start_proprio is not None:
        measured=np.asarray(native.call('proprio'))
        if measured.shape!=(7,) or not np.allclose(measured,start_proprio,rtol=0,atol=1e-4):
            raise ValueError('Native end-effector pose differs from recorded reset observation')

    def measure():
        values = [
            float(
                np.linalg.norm(
                    np.asarray(report["state"])[1 + a : 4 + a]
                    - np.asarray(goal_state)[1 + a : 4 + a]
                )
            )
            for a in addresses
        ]
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite object measurement")
        return dict(
            object_position_error_m=max(values), per_object_position_errors_m=values
        )

    path = [measure()]
    commands = []
    native_seconds = []
    selection = []
    import torch

    for step in range(25):
        begin = time.perf_counter()
        if mode == "zero":
            command = np.zeros(4, np.float32)
        elif mode == "cem":
            torch.cuda.synchronize()
            information = dict(
                pixels=native.call("image")[None, None],
                goal=goal_image[None, None],
                action=previous[None, None],
                terminated=np.array([False]),
                id=np.array([[index]]),
                step_idx=np.array([[step]]),
            )
            if goal_proprio is not None:
                information['proprio']=np.asarray(native.call('proprio'))[None,None]
                information['goal_proprio']=np.asarray(goal_proprio)[None,None]
            command = np.asarray(policy.get_action(information)[0], dtype=np.float32)
            torch.cuda.synchronize()
        else:
            raise ValueError(
                "Published goal collection7-input actions are not an expert evaluation policy"
            )
        selection.append(time.perf_counter() - begin)
        if (
            command.shape != (4,)
            or not np.isfinite(command).all()
            or (abs(command) > 1 + 1e-6).any()
            or abs(command[3]) > 1e-7
        ):
            raise ValueError("Invalid publisher command or nonzero gripper")
        begin = time.perf_counter()
        after = native.call("step", action=command)
        audit.step(report, after)
        report = after
        native_seconds.append(time.perf_counter() - begin)
        previous = command
        commands.append(command.tolist())
        path.append(measure())
        if progress:
            progress(step + 1)
    return dict(
        task=task,
        mode=mode,
        path=path,
        executed_native_commands=commands,
        native_endpoint_state=np.asarray(report["state"]).tolist(),
        command_selection_seconds=selection,
        native_step_seconds=native_seconds,
    )


def evaluate(cfg, native_factory=None):
    import torch, h5py, gymnasium as gym
    from types import SimpleNamespace
    from omegaconf import OmegaConf
    from .checkpoints import load_pretrained
    from .evaluation import checkpoint_metadata, make_policy
    from .runtime import atomic_json, file_hash, code_identity
    from .robotics_platform import NativeCommandAudit
    from .vp2_native import Native

    tasks = json.loads(Path(cfg.tasks).read_text())
    validate(cfg, tasks)
    if file_hash(tasks["source_file"]) != tasks["source_sha256"]:
        raise ValueError("Published goal release hash mismatch")
    calibration = json.loads(Path(cfg.protocol.calibration_receipt).read_text())
    if (
        calibration.get("status") != "completed"
        or calibration.get("learned_policy_evaluated")
        or calibration.get("tasks") != 50
    ):
        raise ValueError(
            "All50published-task RGB calibration checks must finish before policy evaluation"
        )
    if calibration["task_file_sha256"] != file_hash(cfg.protocol.calibration_tasks):
        raise ValueError("RGB calibration refers to other tasks")
    canonical = json.loads(Path(cfg.protocol.calibration_tasks).read_text())
    if any(t not in canonical["tasks"] for t in tasks["tasks"]):
        raise ValueError("Uncalibrated task")
    with h5py.File(cfg.protocol.metadata_file) as f:
        metadata = json.loads(f["data"].attrs["env_args"])
    if (
        metadata["env_name"] != "PushCenterMulti"
        or metadata["env_kwargs"]["control_freq"] != 1.0
        or metadata["env_kwargs"]["controller_configs"]["type"] != "OSC_POSITION"
    ):
        raise ValueError("Wrong published evaluation metadata")
    output = Path(cfg.machine.runs_root) / cfg.run_name
    output.mkdir(parents=True, exist_ok=False)
    checkpoint = Path(cfg.checkpoint)
    model = load_pretrained(checkpoint).to("cuda").eval().requires_grad_(False)
    info = checkpoint_metadata(
        model, checkpoint, OmegaConf.to_container(cfg.environment)
    )
    proprio=cfg.get('observation_profile')=='vp2_front_pose_dino_v1'
    wanted=['pixels','proprio'] if proprio else ['pixels']
    info = checkpoint_input_contract(model, info, checkpoint, wanted)
    dataset=None
    if proprio:
        import stable_worldmodel as swm
        from .data import read_manifest
        manifest=read_manifest(cfg.dataset.manifest)
        dataset=swm.data.load_dataset(manifest['path'],num_steps=1,frameskip=1,keys_to_load=['pixels','proprio','action'],keys_to_cache=['proprio','action'])
    policy = make_policy(model, info, dataset, cfg)
    box = gym.spaces.Box(
        np.array([-1, -1, -1, 0.0], np.float32), np.array([1, 1, 1, 0.0], np.float32)
    )
    policy.set_env(
        SimpleNamespace(
            num_envs=1,
            single_action_space=box,
            action_space=gym.vector.utils.batch_space(box, 1),
        )
    )
    atomic_json(
        output / "request.json",
        dict(
            config=OmegaConf.to_container(cfg, resolve=True),
            checkpoint_sha256=file_hash(checkpoint),
            source_sha256=code_identity(),
            task_list_sha256=file_hash(cfg.tasks),
        ),
    )
    native = (native_factory or Native)()
    audit = NativeCommandAudit(1.0)
    records = []
    try:
        with h5py.File(tasks["source_file"]) as f, torch.inference_mode():
            for index, task in enumerate(tasks["tasks"]):
                g = f["data"][task["episode_id"]]
                xml = g.attrs["model_file"]
                xml = xml.decode() if isinstance(xml, bytes) else xml
                for mode in ["zero", "cem"]:

                    def progress(commands):
                        atomic_json(
                            output / "progress.json",
                            dict(
                                status="running",
                                task=index + 1,
                                total_tasks=len(tasks["tasks"]),
                                mode=mode,
                                commands=commands,
                                budget=25,
                                updated_unix=time.time(),
                            ),
                        )

                    record = native_rollout(
                        native,
                        task,
                        metadata,
                        xml,
                        g["states"][task["start_index"]],
                        g["states"][task["goal_index"]],
                        g["obs/agentview_shift_2_image"][task["goal_index"]],
                        g["obs/agentview_shift_2_image"][task["start_index"]],
                        policy,
                        index,
                        mode,
                        audit,
                        progress,
                        goal_proprio=np.concatenate([g['obs/robot0_eef_pos'][task['goal_index']],g['obs/robot0_eef_quat'][task['goal_index']]]) if proprio else None,
                        start_proprio=np.concatenate([g['obs/robot0_eef_pos'][task['start_index']],g['obs/robot0_eef_quat'][task['start_index']]]) if proprio else None,
                    )
                    records.append(record)
                    atomic_json(output / "episodes.json", records)
        by_mode = {
            m: [
                r["path"][-1]["object_position_error_m"]
                for r in records
                if r["mode"] == m
            ]
            for m in ["zero", "cem"]
        }
        result = dict(
            status="completed",
            protocol=PROTOCOL,
            tasks=len(tasks["tasks"]),
            budget_commands=25,
            replan_commands=cfg.protocol.replan_steps,
            controller=cfg.planner.name,
            controller_extension=cfg.protocol.get('controller_extension'),
            feedback=cfg.protocol.feedback,
            plan_once=cfg.protocol.get('plan_once', False),
            horizon_schedule=cfg.protocol.get('horizon_schedule', 'fixed'),
            replan_horizons=policy.replan_horizons,
            primary_metric="Maximum corresponding-object Euclidean endpoint position error in metres",
            mean_max_object_error_m={m: float(np.mean(v)) for m, v in by_mode.items()},
            secondary_position_goal_success={
                m: float(np.mean(np.asarray(v) <= 0.04)) for m, v in by_mode.items()
            },
            secondary_position_tolerance_m=0.04,
            benchmark_claim="Published VP2 goals with project25-command budget; not published VP2 performance reproduction",
            checkpoint_sha256=file_hash(checkpoint),
            task_list_sha256=file_hash(cfg.tasks),
            source_sha256=code_identity(),
            platform=audit.evidence(),
            simulator_state_used_by_policy=False,
            falls_retained=True,
            initial_history="Repeat earliest actual reset frame and zero past commands; then actual observations/commands only",
            timing=policy.timings,
            observation_keys=wanted,
            feedback_cadence_commands=getattr(policy,'feedback_cadence_commands',1 if cfg.protocol.feedback else None),
            feedback_semantics=getattr(policy,'feedback_semantics',None),
            measured_feedback_updates=len(policy.timings['feedback_seconds']),
            updated_unix=time.time(),
        )
        atomic_json(output / "results.json", result)
        return result
    except BaseException as e:
        atomic_json(
            output / "failure.json", dict(error=repr(e), updated_unix=time.time())
        )
        raise
    finally:
        native.close()
