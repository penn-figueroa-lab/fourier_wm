# Fourier World Models

Learn visual world models, plan actions, and compare explicit latent dynamics with LeWM and DINO-WM. Project code wraps the pinned, unmodified Stable World Model checkout; its original models and objectives are credited in [UPSTREAM.json](UPSTREAM.json).

## Layout

| Directory | Contents |
|---|---|
| `src/fourier/` | Models, command conversion, data readers, training and controllers |
| `src/fourier/configs/` | Environment provenance, shared settings and upstream training adapters |
| `tests/` | Portable numerical, data, configuration and recovery checks |
| `scripts/` | Installation and runnable demos |
| `docs/` | Dataset contracts, protocols and source compatibility |
| `stable-worldmodel/` | Pinned upstream source; preserve its tree and license |

This is the editable project. Keep datasets, generated campaigns, weights, reports, credentials and scheduler integration outside this repository. Existing experiments keep immutable source snapshots; moving this checkout does not change their source or checkpoint identity.

See [workspace ownership and migration](docs/WORKSPACE.md) and
[contributing](docs/CONTRIBUTING.md) for the portable layout. The lightweight
[artifact tools](src/fourier/workspace/ARTIFACTS.md) index results without changing
their metrics and verify replicas before permitting cache eviction. They can run
on a master without importing PyTorch or allocating a GPU.

## Install and test

```bash
bash scripts/install.sh
source .venv/bin/activate
fourier-wm doctor
uv run --frozen --extra planning --extra test python -m pytest tests/test_campaign.py tests/test_robotics.py tests/test_numerics.py
export FOURIER_DATA=/absolute/path/to/data
export FOURIER_RUNS=/absolute/path/to/runs
```

The locked environment uses Python3.11 and CUDA12.8. AMD deployments use a separately pinned ROCm environment while retaining the same project source. Substantial installation and GPU work on clusters belongs in allocations.

## Core environments

```bash
fourier-wm prepare-data --environment tworoom --download --output "$FOURIER_DATA/tworoom"
fourier-wm train --environment tworoom --model fourier seed=42 run_name=tworoom_fourier_s42 \
  dataset.manifest="$FOURIER_DATA/tworoom/train.json"
fourier-wm eval --environment tworoom run_name=tworoom_fourier_s42_cem \
  checkpoint="$FOURIER_RUNS/tworoom_fourier_s42/weights.pt" \
  dataset.manifest="$FOURIER_DATA/tworoom/train.json"
```

`--model` selects `lewm`, `dinowm`, `linear`, `bilinear`, `fourier`, or `fourier_bilinear`. DINO image-only and proprioceptive campaigns are generated as distinct configurations. Supported adapters also cover Push-T, Cube, Scene and selected manipulator releases; see [datasets](docs/datasets.md). Rope/Granular native-push import and dense primitive replay are also preserved; see [their distinct protocols and limitations](docs/deformable.md).

## Square and Can campaigns

Use verified prepared releases containing front RGB, wrist RGB, measured robot pose and the original primitive commands. The campaign generator checks whole-episode splits, freezes shared held-out windows, and writes separate training/evaluation configs for every model and seed:

```bash
fourier-wm campaign --square-data "$FOURIER_DATA/square" --can-data "$FOURIER_DATA/can" \
  --runs-root "$FOURIER_RUNS" --output /absolute/path/to/campaign
fourier-wm train --config /absolute/path/to/campaign/configs/square_ogb224_continuous_fourier_s42.yaml
fourier-wm eval --config /absolute/path/to/campaign/configs/square_ogb224_continuous_fourier_s42_eval.yaml
```

Defaults are seven variants × three seeds × two datasets. Use `--models`, `--seeds`, or `--tasks` to prepare a smaller comparison. Generation creates no training process and never submits jobs. Site adapters own resource limits, exclusive run ownership, GPU acceptance, scheduling and result collection.

The new recipe uses 224-pixel model preprocessing, ten epochs, five-command blocks and the original per-family optimizer/loss/batch size. Native rendering resolution and control intervals remain those of each release. Structured models use continuous commanded arm and gripper-target rates. LeWM/DINO retain native command encoding. See [evaluation](docs/evaluation.md) for observation differences, goal success and benchmark limits.

## VP2 RoboSuite control

RoboSuite here means **VP2 PushCenterMulti** (Panda, two cubes, cylinder and
ball). It uses the pinned publisher simulator/IGibson forks. Training uses the
original 5,000-video RGB release; evaluation uses its separate published goal-task
release and four-input 1 Hz evaluation metadata. Seven-input goal-collection
actions are a different interface.

`fourier.vp2_evaluation` implements the separately labeled
`vp2_published_goals_project25_v1` protocol. Use a frozen config with a50-task
published start/goal list, `budget=25`, `horizon_steps=25`, `replan_steps=5`,
`horizon_schedule=deadline` and `planner.name=cem`. The config also supplies
`protocol.metadata_file`, `protocol.calibration_receipt` and
`protocol.calibration_tasks`. All 50 published start/goal RGB checks must pass
before learned policy evaluation. Set `FOURIER_VP2_PYTHON`,
`FOURIER_VP2_ROBOSUITE_ROOT` and `FOURIER_VP2_IGIBSON_ROOT` to the isolated
publisher runtime, then run `fourier-wm eval --config /path/to/frozen-vp2.yaml`.

The model sees RGB and actual past commands. Source simulator states are used
only for exact resets and scoring. Keep finite falls and contact divergence in
the results. Report maximum corresponding-object endpoint error; a secondary
4 cm goal threshold is a project criterion, not published VP2 task success.
This 25-command adaptation does not claim to reproduce the published VP2 budget.

## Recovery and reproducibility

Each run records its source, resolved config, data identity, training-only normalization, final weights and exact-resume state. Send `SIGUSR1` for a cooperative checkpoint and exit. Resume the same source/config with `resume_from=/runs/name/resume/last.ckpt`; never substitute a newer checkout into an active experiment.

Share `weights.pt`, `config.json`, and `training_metadata.json` together. Backups and remote monitoring must not gate training. Full native task success, project goal-reaching success, prediction error and smoke checks are different evidence; label them explicitly.

For implementation entry points and compatibility rules, see [architecture](docs/architecture.md).
