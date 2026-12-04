# Contributing

Keep reusable scientific behavior in `src/fourier`, its numerical and protocol
checks in `tests`, and runnable examples in `scripts` or documented configs.
Machine addresses, allocation policy, user-specific directories and credential
references belong in a private adapter. Use the CLI's external scheduler hooks
instead of putting one institution's scheduler into a model or evaluator.

## Local checks

```bash
uv lock --check
uv sync --frozen --extra planning --extra test
CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu \
  uv run --frozen --extra planning --extra test fourier-wm doctor
CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline \
  uv run --frozen --extra planning --extra test python -m pytest -q
```

Run the installed command through `uv run --frozen` or activate `.venv` first.
The full CPU suite checks portable contracts; it does not qualify a GPU,
reproduce a benchmark, or validate every native simulator. Changes to a
controller, loss, dataset transform or recovery path need their relevant
numerical, simulator and exact-resume tests as well.

If `uv lock --check` fails, resolve and review the lock in a development
environment before publishing. Do not silently update the installed runtime of
an active experiment. Optional CUDA JAX dependencies and separate ROCm runtimes
must each be qualified on the target worker. The vendored upstream source is
checked by its recorded file/tree identities, not just its directory name.

## CI template

[`ci/portable-checks.yml`](ci/portable-checks.yml) contains the reviewed GitHub
Actions workflow. It is a template, not an active workflow. A maintainer with
workflow permission can install it at `.github/workflows/portable-checks.yml`.
The complete CPU suite was run locally before publication.

## Scientific changes

- Define command coordinates, physical units, timestep/cadence, observation
  content and success predicates in the protocol.
- Compare analytical derivatives against an independent reference, and compare
  optimized solvers with their numerical contract rather than timing alone.
- Preserve paired tasks, seeds, costs, constraint definitions and full declared
  execution budgets when claiming a fair comparison.
- A new model objective is a new named experiment. A bug repair gets a new
  source identity and an explicit account of which results it supersedes.
- Reuse datasets and checkpoints through manifests and content hashes. Treat
  absolute paths as local bindings, never scientific identity.

For a module promoted from a historical study, record its source, preserve
valid-input results, add an independent test of the mathematical operation, and
keep the historical snapshot unchanged. Avoid creating another dated copy as
the default implementation. Preserve serialized checkpoint import paths such
as `fourier.predictor`.

## Review and release

Describe the concrete behavior change, why it is needed, and the relevant
validation. Keep generated outputs, environment directories and large binaries
out of commits. Inspect untracked files as well as `git diff`; a clean tracked
diff does not mean all new implementation files are included.

Retain upstream notices and the upstream license. A project-level license and
release/publication decisions belong to the maintainers. Do not infer a license
for original project code from the vendored dependency's license.

See [WORKSPACE.md](WORKSPACE.md) for master/worker ownership, artifact replicas,
cache lifecycle and retirement criteria.
