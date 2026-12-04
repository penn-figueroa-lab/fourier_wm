"""Lossless SWM views of VP2's original train/validation masks.

RGB remains in the publisher's HDF5. Relative virtual datasets avoid copying
34 GB of uncompressed images. Native goal tasks belong to a separate release;
the validation videos are not a substitute for published control evaluation.
"""

import json
import os
from pathlib import Path

import h5py
import numpy as np

from .data import prepare_manifest, read_manifest
from .download import file_lock
from .runtime import atomic_json, file_hash


def prepare_release(
    source, output, environment, *, source_url, revision, expected_sha256, resume=False, limit=None
):
    from .robotics import validate_controller

    if environment["kwargs"]["source_kind"] != "vp2":
        raise ValueError("This importer requires the dedicated VP2 preset")
    source, output = Path(source).resolve(), Path(output).resolve()
    if file_hash(source) != expected_sha256:
        raise ValueError("VP2 source differs from its publisher SHA256")
    if limit is not None and (not isinstance(limit, int) or limit < 1):
        raise ValueError("Smoke episode limit must be positive")
    output.mkdir(parents=True, exist_ok=True)
    contract = dict(
        source_sha256=expected_sha256,
        environment=environment,
        source_url=source_url,
        revision=revision,
        smoke_limit=limit,
        importer="vp2-virtual-v1",
    )
    result = {}
    with file_lock(output / ".prepare.lock"), h5py.File(source, "r") as raw:
        path = output / "conversion.json"
        if path.exists():
            if not resume or json.loads(path.read_text()) != contract:
                raise ValueError("VP2 resume requires the identical conversion contract")
        else:
            if list(output.glob("*.h5")):
                raise ValueError("Refusing untracked VP2 view files")
            atomic_json(path, contract)
        metadata = json.loads(raw["data"].attrs["env_args"])
        validate_controller(metadata, environment)
        splits = {
            split: [x.decode() for x in raw["mask"][key][:]]
            for split, key in (("train", "train"), ("validation", "valid"))
        }
        all_ids = splits["train"] + splits["validation"]
        if len(set(all_ids)) != len(all_ids) or set(all_ids) != set(raw["data"]):
            raise ValueError("VP2 masks overlap, omit, duplicate or reference absent episodes")
        for split, names in splits.items():
            if limit:
                names = names[:limit]
            lengths = np.array([len(raw["data"][n]["actions"]) for n in names], np.int32)
            offsets = np.r_[0, np.cumsum(lengths[:-1])].astype(np.int64)
            rows = int(lengths.sum())
            size = environment["image_size"]
            layout = h5py.VirtualLayout((rows, size, size, 3), np.uint8)
            actions = []
            camera = environment["rendering"]["camera"] + "_image"
            relative = os.path.relpath(source, output)
            for name, offset, length in zip(names, offsets, lengths):
                demo = raw["data"][name]
                pixels = demo["obs"][camera]
                native = demo["actions"][:]
                if not np.allclose(
                    np.diff(demo["states"][:, 0]), environment["action"]["dt"], atol=1e-6
                ):
                    raise ValueError(
                        "VP2 recorded timestamps disagree with the configured interval; "
                        "the 5 Hz source header is stale"
                    )
                if (
                    pixels.shape != (length, size, size, 3)
                    or pixels.dtype != np.uint8
                    or native.shape != (length, len(environment["action"]["kinds"]))
                    or not np.isfinite(native).all()
                    or np.max(np.abs(native)) > 1 + 1e-5
                ):
                    raise ValueError("VP2 image/action schema differs from the pinned preset")
                layout[int(offset) : int(offset + length)] = h5py.VirtualSource(
                    relative, pixels.name, shape=pixels.shape
                )
                actions.append(native.astype(np.float32))
            final, temporary = output / f"{split}.h5", output / f"{split}.partial"
            if not final.exists():
                with h5py.File(temporary, "w", libver="latest") as target:
                    target.create_virtual_dataset("pixels", layout)
                    target["action"] = np.concatenate(actions)
                    target["ep_len"], target["ep_offset"] = lengths, offsets
                    target["demo_id"] = np.repeat(
                        np.array(names, dtype=h5py.string_dtype()), lengths
                    )
                    target["source_step"] = np.concatenate([np.arange(n) for n in lengths])
                    target.flush()
                temporary.replace(final)
            manifest_path = output / f"{split}.json"
            if manifest_path.exists():
                manifest = read_manifest(manifest_path)
            else:
                manifest = prepare_manifest(
                    final,
                    manifest_path,
                    environment,
                    source_url=source_url,
                    revision=revision,
                    split=split,
                    origin=dict(
                        format="robotics",
                        source_kind="vp2",
                        path=relative,
                        sha256=expected_sha256,
                        episode_ids=names,
                        smoke_only=limit is not None,
                        native_env_args=metadata,
                        temporal_alignment="pre_step_released_rgb",
                        recorded_control_interval_seconds=environment["action"]["dt"],
                        source_header_control_hz=metadata["env_kwargs"]["control_freq"],
                        source_metadata_warning="The source header says 5 Hz; recorded timestamps and the native VP2 evaluation metadata establish 1 Hz",
                        split_policy="unchanged publisher train/valid masks",
                        camera=environment["rendering"]["camera"],
                        storage="relative HDF5 virtual datasets; keep the original source beside swm/",
                        native_evaluation="separate pinned VP2 runtime and published goal-task release required",
                    ),
                )
                manifest["path"] = final.name
                atomic_json(manifest_path, manifest)
            result[split] = dict(
                manifest=str(manifest_path), identity=manifest["identity"], episodes=len(names)
            )
    atomic_json(output / "progress.json", dict(phase="complete", splits=result))
    return result
