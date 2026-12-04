# Code map and compatibility

| Component | Entry points |
|---|---|
| Public commands and portable campaign recipes | `cli.py`, `campaign.py`, `configuration.py` |
| Data, provenance and bounded readers | `data.py`, `loading.py`, `hdf5_cache.py`, `robotics.py` |
| Explicit dynamics and derivatives | `predictor.py`, `world_model.py` |
| Baselines and declared robot observations | `baselines.py`, `robot_observations.py`, `dino_execution.py` |
| Training and checkpoint recovery | `training.py`, `checkpoints.py` |
| Current compiled GPU planning and feedback | `jax_control.py`, `jax_control_kernels.py`, `control.py`, `controller_suite.py` |
| Torch reference solvers and mathematical checks | `ilqr.py`, `gauss_newton.py`, `regularized_gn.py`, `box_qp.py`, `gradient.py` |
| Historical JAX projected GN reproduction | `legacy_projected_gn.py` |
| Native scoring and short-horizon manipulation | `evaluation.py`, `robotics_evaluation.py`, `robotics_metrics.py` |
| Native command conversion and isolated simulators | `actions.py`, `gripper_control.py`, `environments.py`, `robotics_env.py` |

Module names used in existing serialized checkpoints remain stable. Avoid cosmetic package moves that invalidate checkpoint class paths. The upstream tree is verified from its pinned manifest; integration changes belong in project adapters.

The model reference uses 192-dimensional image latents and 768 frequencies per Fourier bank. Structured training supervises teacher-forced 0→5,5→10,10→15 endpoint pairs, each containing five recursive primitive transitions, with endpoint MSE + 0.09 SIGReg. Existing Two-Room checkpoints use a single pair and retain that identity. Linear, bilinear and Fourier-plus-bilinear remain separately named variants.

Keep portable tests in this repository. Keep account configuration, SSH/Globus credentials, allocation limits, active run ownership, deployment acceptance receipts and machine watchdogs in a private operations workspace. Moving the editable project does not authorize moving/deleting active frozen releases, datasets or checkpoints.

## Source compatibility

Existing experiment worktrees remain immutable references. Import paths such as `fourier.predictor` are stable because saved models may reference them. Site credentials, queue ownership, cluster scripts, downloaded datasets and checkpoints stay outside this repository. New campaigns freeze the current package into a checksummed source archive before admission.

DINO's single-GPU adapter specifies its cosine schedule budget explicitly. Asking Lightning for an estimated step count during optimizer construction can create a training iterator before checkpoint cursor restoration. The explicit budget preserves the uninterrupted schedule and allows the checkpointed loader to resume its next batch. Regression tests compare batch sequences, parameters and optimizer state with zero and two loader workers. Current campaigns use one GPU per run.
