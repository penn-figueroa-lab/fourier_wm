"""Manipulator episode imports; native demonstrations remain read-only.

LIBERO-Max is an evaluation suite, never a training-data source. Its Base/Dynamic
pairs require the official runner and a separately validated goal-conditioning
interface. Importing LIBERO demonstrations does not establish Max compatibility.
"""

import json
import os
from pathlib import Path
import time

import h5py
import numpy as np

from .runtime import atomic_json, file_hash

SQUARE_REVISION = "40e427a695a9f085d3fc0f70ffb0d687a10802c8"
LIBERO_REVISION = "f13aa24a3da8c43c7225569f28c562979fa0e35a"
MAX_REVISION = "01625e290b1aa07511bdc820781e635e851353cc"


def fixed_native_channels(environment):
    kind = environment["kwargs"]["source_kind"]
    if kind == "vp2":
        return [[3, 0.0]]
    if kind == "robocasa":
        return [[i, -1.0 if i == 11 else 0.0] for i in range(7, 12)]
    return []


def structured_action_spec(environment, origin):
    """Native Panda commands -> arm rates and nominal gripper closing rate.

    PandaGripper integrates sign(a) by 0.01 every 0.002s simulation tick.
    Each finger target moves 0.02 * 0.01m per tick, so total closing rate
    is 0.2m/s before target saturation. This is commanded target velocity,
    never achieved finger velocity. Its admissible values are {-0.2,0,0.2}.
    Baseline commands and source manifests remain unchanged.
    """
    import copy
    from .data import dataset_catalog

    validate_controller(origin["native_env_args"], environment)
    expected = dataset_catalog()[environment["dataset"]]["sha256"]
    if environment["kwargs"]["source_kind"] == "libero":
        registry = json.loads(Path(__file__).with_name("assets").joinpath("libero-datasets.json").read_text())
        task = environment["kwargs"]
        expected = registry["files"][task["suite"] + "/" + task["task"] + "_demo.hdf5"]["sha256"]
    releases=origin.get('source_releases')
    if releases:
        pinned={'Square_D0':'41fc24bce0f88343099c0b1b5bf6eee08cbc35851e71276d4509a01c9b75481c',
                'Square_D1':'bdb88ebb36f791645ed4b42512b5cf92e337c1673a71ddf4a7a6295c446fabdf',
                'Square_D2':'2fa7bd08c158d13f4fab1b507ce2117905df0fc5a126f3d4e971bc8668074434'}
        if environment['kwargs']['source_kind']!='mimicgen' or releases!=pinned:
            raise ValueError('Multi-distribution rate calibration requires all pinned Square releases')
    elif origin.get("sha256") != expected:
        raise ValueError("Native gripper rate calibration requires the pinned released source")
    spec = copy.deepcopy(environment["action"])
    kind = environment["kwargs"]["source_kind"]
    if kind == "vp2":
        spec["fixed_values"] = fixed_native_channels(environment)
        return spec
    if kind == "robocasa":
        spec["kinds"] = ["delta"] * 6 + ["signed_rate"] + ["command"] * 5
        spec["scale"] = [0.05] * 3 + [0.5] * 3 + [0.2] + [1.0] * 5
        spec["units"] = ["m/s"] * 3 + ["rad/s"] * 3 + ["closing_m/s"] + ["fixed_native_command"] * 5
        spec["fixed_values"] = fixed_native_channels(environment)
        return spec
    if kind not in {"robomimic", "robomimic_mg", "robomimic_v15", "mimicgen", "libero"}:
        raise ValueError("No validated structured rate conversion for this robotics source")
    spec["kinds"][6] = "signed_rate"
    # v1.5 updates normalized gripper targets once per20Hz policy command:
    # two fingers * .02m/normalized-unit * .2units / .05s = .16m/s.
    # v1.4.1's .01 update at each2ms physics tick is a different controller.
    spec["scale"][6] = 0.16 if kind=='robomimic_v15' else 0.2
    spec["units"][6] = "closing_m/s"
    if environment.get('gripper_interface') is not None:
        from .gripper_control import CONTINUOUS_GRIPPER
        if environment['gripper_interface']!=CONTINUOUS_GRIPPER:
            raise ValueError('Unknown gripper interface; no implicit sign/rate conversion')
        if origin.get('gripper_interface')!=CONTINUOUS_GRIPPER:
            raise ValueError('Continuous target rates require a matching, validated dataset interface')
        spec['kinds'][6]='velocity'
    return spec


def download_release(environment, output, *, resume=False, limit=None):
    from .data import dataset_catalog
    from .download import fetch

    entry = dataset_catalog()[environment["dataset"]]
    if environment["kwargs"]["source_kind"] == "libero":
        registry = json.loads(
            Path(__file__).with_name("assets").joinpath("libero-datasets.json").read_text()
        )
        kwargs = environment["kwargs"]
        name = kwargs["suite"] + "/" + kwargs["task"] + "_demo.hdf5"
        if name not in registry["files"]:
            raise ValueError("Unknown task: choose a pinned file in assets/libero-datasets.json")
        entry = {
            "source": f"https://huggingface.co/datasets/{registry['repo_id']}/resolve/{registry['revision']}/{name}",
            "sha256": registry["files"][name]["sha256"],
            "revision": registry["revision"],
        }
    output = Path(output).resolve()
    raw = output / "source.hdf5"
    fetch(entry["source"], raw, entry["sha256"], progress=output / "download.json")
    return prepare_release(
        raw,
        output,
        environment,
        source_url=entry["source"],
        revision=entry["revision"],
        expected_sha256=entry["sha256"],
        resume=resume,
        limit=limit,
    )


def validate_controller(metadata, environment):
    """Reject absolute OSC, units and incompatible simulator data."""
    kwargs = metadata["env_kwargs"]
    controller = kwargs["controller_configs"]
    action = environment["action"]
    if environment['kwargs']['source_kind']=='robomimic_v15':
        if (controller.get('type')!='BASIC' or set(controller.get('body_parts',{}))!={'right'}
                or metadata.get('env_version') not in {'1.5.0','1.5.1'}
                or metadata['env_name']!=environment['kwargs']['task']):
            raise ValueError('Can MH v1.5 requires its own BASIC/right OSC_POSE release')
        controller=controller['body_parts']['right']
        if controller.get('input_ref_frame')!='world':raise ValueError('Expected world-frame commanded increments')
    if environment["kwargs"]["source_kind"] == "vp2":
        if (
            metadata["env_name"] != "PushCenterMulti"
            or kwargs.get("robots") != "Panda"
            or controller.get("type") != "OSC_POSITION"
            or controller.get("control_delta") is not True
            or controller.get("impedance_mode") != "fixed"
            or not np.allclose(controller["output_max"], [0.05] * 3)
            or not np.allclose(controller["output_min"], [-0.05] * 3)
            or kwargs.get("control_freq") not in {1, 5}
            or action["kinds"] != ["delta"] * 3 + ["command"]
            or action["dt"] != 1
        ):
            raise ValueError(
                "VP2 requires four-command OSC_POSITION and a verified 1s recorded interval"
            )
        return
    if environment["kwargs"]["source_kind"] == "robocasa":
        if (
            metadata["env_name"] != environment["kwargs"]["task"]
            or metadata.get("env_version") != "1.4.1"
            or kwargs.get("robots") != "PandaMobile"
            or controller.get("type") != "OSC_POSE"
            or controller.get("control_delta") is not True
            or controller.get("impedance_mode") != "fixed"
            or not np.allclose(controller["output_max"], [0.05] * 3 + [0.5] * 3)
            or not np.allclose(controller["output_min"], [-0.05] * 3 + [-0.5] * 3)
            or action["kinds"] != ["command"] * 12
            or action["dt"] != 0.05
        ):
            raise ValueError("Requires the pinned PandaMobile H-50 native-action release")
        return  # Baselines retain all 12 commands; no velocity conversion is claimed.
    # Official PH stores a one-element list; official MG stores the same arm as a string.
    if kwargs.get("robots") not in (["Panda"], "Panda"):
        raise ValueError("These robotics presets require the released Panda arm")
    if (
        controller.get("type") != "OSC_POSE"
        or controller.get("control_delta") is not True
        or controller.get("impedance_mode") != "fixed"
        or not np.allclose(controller["input_min"], -1)
        or not np.allclose(controller["input_max"], 1)
        or not np.allclose(controller["output_max"], action["scale"][:6])
        or not np.allclose(controller["output_min"], -np.asarray(action["scale"][:6]))
    ):
        raise ValueError("Requires fixed-gain relative OSC_POSE with the declared six pose scales")
    if (
        not np.isclose(1 / kwargs["control_freq"], action["dt"])
        or action["kinds"] != ["delta"] * 6 + ["command"]
        or action["scale"][6] != 1
        or not np.allclose(action["low"], -1)
        or not np.allclose(action["high"], 1)
    ):
        raise ValueError("OSC timing/units/bounds mismatch; gripper must remain a native command")
    if environment["kwargs"]["source_kind"] in {"robomimic", "robomimic_mg", "mimicgen"} and (
        metadata["env_name"] not in environment['kwargs'].get('tasks',[environment['kwargs']['task']])
        or metadata.get("env_version") != "1.4.1"
    ):
        raise ValueError("RoboMimic requires the configured task and robosuite 1.4.1 release")
    if environment['kwargs'].get('tasks') and (environment['kwargs']['source_kind']!='mimicgen' or
            set(environment['kwargs']['tasks'])!={'Square_D0','Square_D1','Square_D2'}):
        raise ValueError('Only explicitly pinned Square distributions can share this controller')
    if (
        environment["kwargs"]["source_kind"] == "libero"
        and metadata["env_name"] != "Libero_Tabletop_Manipulation"
    ):
        raise ValueError("LIBERO source must use its native tabletop manipulation environment")


def episode_splits(source, kind):
    """Whole-episode project holdout, explicit and deterministic, never random clips."""
    names = sorted(source["data"], key=lambda x: int(x.rsplit("_", 1)[1]))
    if kind in {"robomimic", "robomimic_v15"}:
        if not {"train", "valid"}.issubset(source.get("mask", {})):
            raise ValueError("RoboMimic source must retain official train/valid episode masks")

        def decode(key):
            return [x.decode() if isinstance(x, bytes) else str(x) for x in source["mask"][key][:]]

        train, held = decode("train"), sorted(decode("valid"))
        if set(train) & set(held) or set(train + held) != set(names):
            raise ValueError("Invalid or overlapping official episode masks")
        # Keep every official training episode; divide the original validation
        # mask equally for tuning and a new project test. This is not a paper score.
        result = {"train": train, "validation": held[::2], "test": held[1::2]}
    elif kind in {"robomimic_mg", "mimicgen"}:
        # These releases have no official episode masks. Preserve task/domain
        # identity and hold out complete demonstrations, never random clips.
        if len(names) < 20:
            raise ValueError("MG/MimicGen needs at least20 complete episodes")
        order = np.random.default_rng(42).permutation(len(names))
        hold = max(1, len(names) // 20)
        result = {"train": [names[i] for i in order[2*hold:]],
                  "validation": [names[i] for i in order[:hold]],
                  "test": [names[i] for i in order[hold:2*hold]]}
    elif kind == "robocasa":
        train = [x.decode() if isinstance(x, bytes) else str(x) for x in source["mask/50_demos"][:]]
        if len(train) != 50 or len(set(train)) != 50 or not set(train).issubset(names):
            raise ValueError("H-50 requires 50 distinct existing episodes in mask/50_demos")
        held = sorted(set(names) - set(train))
        if len(held) < 4:
            raise ValueError("H-50 needs at least four disjoint held-out image episodes")
        result = {"train": train, "validation": held[::2], "test": held[1::2]}
    elif kind == "libero":
        if len(names) < 10:
            raise ValueError("LIBERO import needs at least ten complete demonstrations")
        order = np.random.default_rng(3072).permutation(len(names))
        hold = max(1, len(names) // 10)
        result = {
            "train": [names[i] for i in order[2 * hold :]],
            "validation": [names[i] for i in order[:hold]],
            "test": [names[i] for i in order[hold : 2 * hold]],
        }
    else:
        raise ValueError("Unknown robotics source")
    if any(not v for v in result.values()):
        raise ValueError("Every split requires complete, nonempty episodes")
    return result


def align_libero(actions, states):
    """Official create_dataset.py saves RGB AFTER step(actions[j]).

    RGB[j] therefore predicts RGB[j+1] using actions[j+1]. Stored states[j]
    precede that RGB, so the nearest recorded reset is states[j+1]. The final
    image has no recorded next command/reset state; retain it with NaN sentinels.
    Recorded states can differ slightly from replay-generated images; native
    reset/image agreement must be measured separately before scored evaluation.
    """
    controls = np.full_like(actions, np.nan)
    resets = np.full(states.shape, np.nan, dtype=np.float64)
    controls[:-1], resets[:-1] = actions[1:], states[1:]
    return controls, resets


def prepare_release(
    source, output, environment, *, source_url, revision, expected_sha256, resume=False, limit=None
):
    """Convert a single task to SWM HDF5 and three provenance manifests.

    Render missing RoboMimic RGB from recorded states in an isolated process.
    LIBERO RGB bytes are preserved. Actions are never inferred from observed
    motion. There is no fabricated terminal state; the last action has no paired
    next image and cannot be a supervised transition.
    """
    if environment["kwargs"]["source_kind"] == "vp2":
        from .vp2 import prepare_release as prepare

        return prepare(
            source,
            output,
            environment,
            source_url=source_url,
            revision=revision,
            expected_sha256=expected_sha256,
            resume=resume,
            limit=limit,
        )
    from stable_worldmodel.data.formats.hdf5 import HDF5Writer
    from .data import prepare_manifest, read_manifest
    from .download import file_lock

    source, output = Path(source).resolve(), Path(output).resolve()
    kind = environment["kwargs"]["source_kind"]
    if not source_url or not revision or not expected_sha256:
        raise ValueError("Robotics import requires a source URL, pinned revision and SHA-256")
    if file_hash(source) != expected_sha256:
        raise ValueError("Robotics source checksum mismatch")
    if limit is not None and (not isinstance(limit, int) or limit < 1):
        raise ValueError("Smoke episode limit must be positive")
    output.mkdir(parents=True, exist_ok=True)
    contract = {
        "source_sha256": expected_sha256,
        "environment": environment,
        "source_url": source_url,
        "revision": revision,
        "smoke_limit": limit,
        "importer": {"libero": "robotics-v2", "robocasa": "robocasa-h50-v2",
                     "mimicgen": "robotics-mg-compact-v1", "robomimic_mg": "robotics-mg-compact-v1"}.get(
            kind, "robotics-v1"
        ),
    }
    contract_path = output / "conversion.json"
    with file_lock(output / ".prepare.lock"), h5py.File(source, "r") as raw:
        if contract_path.exists():
            if not resume or json.loads(contract_path.read_text()) != contract:
                raise ValueError(
                    "Existing conversion requires --resume-data with the identical contract"
                )
        else:
            if any(output.glob("*.h5")) or any(output.glob("*.partial")):
                raise ValueError("Refusing untracked conversion output")
            atomic_json(contract_path, contract)
        metadata = json.loads(raw["data"].attrs["env_args"])
        validate_controller(metadata, environment)
        if kind == "libero":
            bddl = raw["data"].attrs.get("bddl_file_name", "")
            if (
                Path(bddl).stem != environment["kwargs"]["task"]
                or Path(bddl).parent.name != environment["kwargs"]["suite"]
            ):
                raise ValueError("LIBERO dataset task differs from the environment config")
        splits = episode_splits(raw, kind)
        writer_type = HDF5Writer
        if kind in {"mimicgen", "robomimic_mg"}:
            # Vlen XML heaps are not compressed by HDF5. Fixed-width UTF-8
            # metadata compresses repeated XML without changing reader behavior.
            sizes = {"model_xml": max(len(raw['data'][n].attrs['model_file'].encode('utf-8'))
                                      for n in raw['data']),
                     "env_args": len(json.dumps(metadata, sort_keys=True).encode('utf-8'))}
            writer_type = compact_writer(sizes)
        renderer = None
        manifests = {}
        try:
            for split, episodes in splits.items():
                if limit:
                    episodes = episodes[:limit]
                final, partial = output / f"{split}.h5", output / f"{split}.partial"
                if final.exists():
                    with h5py.File(final, "r") as f:
                        if len(f["ep_len"]) != len(episodes):
                            raise ValueError("Published dataset has incomplete episode index")
                else:
                    done = 0
                    if partial.exists():
                        with h5py.File(partial, "r+") as f:
                            if "ep_len" in f:
                                done = len(f["ep_len"])
                                # A killed write can leave uncommitted column tails.
                                rows = int(f["ep_len"][:].sum())
                                for key in set(f) - {"ep_len", "ep_offset"}:
                                    f[key].resize(rows, axis=0)
                                f["ep_offset"].resize(done, axis=0)
                            else:
                                raise ValueError(
                                    "Incomplete HDF5 schema; remove only this .partial and resume"
                                )
                    with writer_type(partial, mode="append") as writer:
                        for index, name in enumerate(episodes[done:], done):
                            if kind in {"mimicgen", "robomimic_mg"}:
                                import shutil
                                if shutil.disk_usage(output).free < 25 * 2**30:
                                    raise RuntimeError("Keep25GiB free; complete episode journal is resumable")
                            demo = raw["data"][name]
                            actions = demo["actions"][:].astype(np.float32)
                            states = demo["states"][:]
                            n = len(actions)
                            if (
                                actions.shape != (n, len(environment["action"]["kinds"]))
                                or n < 2
                                or len(states) != n
                                or not np.isfinite(actions).all()
                                or np.max(np.abs(actions)) > 1 + 1e-5
                            ):
                                raise ValueError(
                                    f"Invalid, non-primitive or too short demonstration {name}"
                                )
                            camera = (
                                environment["rendering"]["camera"] + "_image"
                                if kind != "libero"
                                else "agentview_rgb"
                            )
                            if "obs" in demo and camera in demo["obs"]:
                                pixels = demo["obs"][camera][:]
                            else:
                                if kind not in {"robomimic", "robomimic_mg", "robomimic_v15"}:
                                    raise ValueError(
                                        "LIBERO source is missing its released RGB frames"
                                    )
                                if renderer is None:
                                    from .robotics_env import RoboticsProcess

                                    renderer = RoboticsProcess(environment)
                                renderer.call(
                                    "restore",
                                    metadata=metadata,
                                    model_xml=demo.attrs["model_file"],
                                    state=states[0],
                                )
                                pixels = np.stack(
                                    [renderer.call("render", state=s) for s in states]
                                )
                            size = environment["image_size"]
                            if pixels.dtype != np.uint8 or pixels.shape != (n, size, size, 3):
                                raise ValueError(
                                    "RGB shape/dtype differs from the configured source camera"
                                )
                            if kind == "libero":
                                actions, states = align_libero(actions, states)
                            if kind == "robocasa" and not np.allclose(
                                np.diff(states[:, 0]), environment["action"]["dt"], atol=1e-7
                            ):
                                raise ValueError(
                                    "RoboCasa recorded control interval differs from config"
                                )
                            episode = {
                                "pixels": pixels,
                                "action": actions,
                                "demo_id": [name] * n,
                            }
                            if environment.get('observation_keys')==['pixels','wrist_pixels','proprio']:
                                keys=('robot0_eef_pos','robot0_eef_quat','robot0_gripper_qpos')
                                wrist=environment.get('rendering',{}).get('wrist_camera','robot0_eye_in_hand')+'_image'
                                if 'obs' in demo and wrist in demo['obs'] and all(k in demo['obs'] for k in keys):
                                    episode['wrist_pixels']=demo['obs'][wrist][:]
                                    episode['proprio']=np.concatenate([demo['obs'][k][:] for k in keys],axis=-1).astype(np.float32)
                                else:
                                    if renderer is None:
                                        from .robotics_env import RoboticsProcess
                                        renderer=RoboticsProcess(environment)
                                    renderer.call('restore',metadata=metadata,model_xml=demo.attrs['model_file'],state=states[0])
                                    observations=[renderer.call('recorded_observations',state=s) for s in states]
                                    episode['wrist_pixels']=np.stack([o['wrist_pixels'] for o in observations])
                                    episode['proprio']=np.stack([o['proprio'] for o in observations])
                                if episode['proprio'].shape!=(n,9) or episode['wrist_pixels'].shape!=pixels.shape:
                                    raise ValueError('Front/wrist/robot observations must remain causally aligned')
                            if kind == "robocasa":
                                # Scene layouts have different simulator-state
                                # widths. Preserve exact resets in the source;
                                # frame references avoid padding or discarding state.
                                episode["source_step"] = np.arange(n, dtype=np.int64)
                            else:
                                episode.update(
                                    state=states,
                                    model_xml=[demo.attrs["model_file"]] * n,
                                    env_args=[json.dumps(metadata, sort_keys=True)] * n,
                                )
                            # RoboCasa XML can exceed 0.5 MB per episode. Keep
                            # it once in the hash-checked source, not once per frame.
                            writer.write_episode(episode)
                            writer._f.flush()  # Publish progress only after the complete episode.
                            atomic_json(
                                output / "progress.json",
                                {
                                    "phase": "convert",
                                    "split": split,
                                    "episodes_done": index + 1,
                                    "episodes_total": len(episodes),
                                    "updated_unix": time.time(),
                                },
                            )
                    partial.replace(final)
                path = output / f"{split}.json"
                if path.exists():
                    result = read_manifest(path)
                else:
                    result = prepare_manifest(
                        final,
                        path,
                        environment,
                        source_url=source_url,
                        revision=revision,
                        split=split,
                        catalog="custom",
                        origin={
                            "format": "robotics",
                            "path": os.path.relpath(source, output),
                            "sha256": expected_sha256,
                            "episode_ids": episodes,
                            "source_kind": kind,
                            "smoke_only": limit is not None,
                            "split_policy": "official mask/50_demos; disjoint complement split alternately; legacy train/valid masks are not used"
                            if kind == "robocasa"
                            else "official RoboMimic training mask; original valid mask split alternately for validation/test"
                            if kind in {"robomimic", "robomimic_v15"}
                            else "whole-demo90/5/5 holdout, seed42; task/distribution preserved"
                            if kind in {"mimicgen", "robomimic_mg"}
                            else "LIBERO whole-demo 80/10/10 holdout, seed 3072",
                            "camera": environment["rendering"]["camera"],
                            "pixel_orientation": "released source bytes; no flip"
                            if kind in {"libero", "robocasa", "mimicgen"}
                            else "upright; vertical flip of raw MuJoCo render",
                            "native_env_args": metadata,
                            "temporal_alignment": "post_step_rgb_shift_actions_and_resets_v2"
                            if kind == "libero"
                            else "pre_step_recorded_states",
                            "terminal_alignment": "Final next-command/reset unavailable: NaN; source action[0] precedes first image"
                            if kind == "libero"
                            else "T images with T recorded commands; final command is unpaired",
                        },
                    )
                    # Relative locations make the directory portable. The
                    # storage path is already excluded from manifest identity.
                    result["path"] = final.name
                    atomic_json(path, result)
                manifests[split] = {
                    "manifest": str(path),
                    "identity": result["identity"],
                    "episodes": result["episodes"],
                }
        finally:
            if renderer is not None:
                renderer.close()
        atomic_json(
            output / "progress.json",
            {"phase": "complete", "splits": manifests, "updated_unix": time.time()},
        )
        return manifests


def compact_writer(string_sizes):
    """Project-owned, lossless storage optimization for newly imported releases."""
    from stable_worldmodel.data.formats.hdf5 import HDF5Writer

    class CompactWriter(HDF5Writer):
        def _init_schema(self, episode):
            super()._init_schema(episode)
            for key in string_sizes.keys() & episode.keys():
                del self._f[key]
                self._f.create_dataset(key, shape=(0,), maxshape=(None,), chunks=(32,),
                                       dtype=h5py.string_dtype('utf-8', string_sizes[key]),
                                       compression='gzip', compression_opts=1)
            if 'pixels' in episode:
                shape = np.asarray(episode['pixels'][0]).shape
                del self._f['pixels']
                self._f.create_dataset('pixels', shape=(0, *shape), maxshape=(None, *shape),
                                       dtype=np.uint8, chunks=(1, *shape), compression='lzf')

        def write_episode(self, episode):
            for key, size in string_sizes.items():
                for value in episode.get(key, ()):
                    text = value.decode('utf-8') if isinstance(value, bytes) else str(value)
                    if len(text.encode('utf-8')) > size:
                        raise ValueError('Refuse truncation of reset metadata: ' + key)
            super().write_episode(episode)

    return CompactWriter


def audit_max(root):
    """Inspect official case manifests without importing a simulator or a policy."""
    import subprocess

    root = Path(root).resolve()
    revision = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != MAX_REVISION:
        raise ValueError("LIBERO-Max source revision differs from the audited release")
    result = {"revision": revision, "training_dataset": False, "variants": {}}
    for name, path, count in [
        ("lite", "benchmark/lite/libero_max_lite.json", 800),
        ("max", "benchmark/max8000/libero_max_8000.json", 8000),
    ]:
        value = json.loads((root / path).read_text())
        cases = value["cases"]
        if len(cases) != count or len({x["case_id"] for x in cases}) != count:
            raise ValueError("Unexpected LIBERO-Max case count or duplicate case IDs")
        if set(value["protocol"]["arms"]) != {"control", "intervention"}:
            raise ValueError("LIBERO-Max requires both paired arms")
        result["variants"][name] = {
            "pairs": count,
            "scored_rollouts": 2 * count,
            "sha256": file_hash(root / path),
        }
    result["ready_for_published_evaluation"] = False
    result["blockers"] = [
        "isolated pinned Plus and PRO runtimes/assets",
        "validated policy interface for goal-image models and language tasks",
        "causally identical executed action prefixes in paired arms",
    ]
    return result


def validate_evaluation_split(manifest, protocol):
    """Validation pilots are explicit; final robotics evaluation stays on test."""
    role = protocol.get('role')
    if role not in (None, 'validation_pilot'):
        raise ValueError('Unknown robotics evaluation role')
    expected = 'validation' if role == 'validation_pilot' else 'test'
    if (manifest['split'] != expected or manifest.get('origin', {}).get('smoke_only')
            or protocol.get('goal_source') != 'episode_final'):
        raise ValueError('Robotics evaluation requires its declared held-out split and episode_final goals')
