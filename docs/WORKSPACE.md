# Workspace layout and artifact ownership

`fourier_wm` is the reusable source repository. A fresh checkout should contain
everything needed to understand the methods, install the supported runtime,
construct an experiment, and verify its numerical contracts. It should not
depend on a particular person's home directory or private repository.

| Location | Owns | Does not belong here |
|---|---|---|
| Public `fourier_wm` checkout | Models, losses, planners, environment adapters, metrics, portable tests, example protocols, installation documentation | Credentials, personal host names, datasets, trained weights, generated results |
| Private control workspace | Worker inventory, transport settings, allocation limits, active job ownership, orchestration state, credential references | The only copy of reusable scientific implementation |
| Artifact repositories | Immutable datasets, model releases, run records, trajectories, figures, frozen source bundles and their manifests | Editable code presented as the current implementation |
| Worker cache | Verified input artifacts required by assigned training/evaluation jobs | Untracked permanent research archives |
| Master results workspace | Validated incoming results, uniform indexes and exports, publication receipts | Silent replacement of a failed or superseded run |

The site policy uses private Google Drive and PARCC as two artifact replicas.
Their actual folder IDs, account names, remote paths and authentication belong
in the private workspace. A path or successful upload alone is not proof of a
backup: the artifact manifest must record byte size and digest, and both
replicas must have verified receipts before a local sole copy can be removed.

## Working on another computer

Clone the public source, install Python 3.11 and `uv`, and follow the root
[README](../README.md). Set `FOURIER_DATA` and `FOURIER_RUNS` to explicit local
storage locations. These variables select storage paths; they do not identify
an artifact or certify its contents.

The supported installation currently uses the repository's pinned editable
`stable-worldmodel` tree. Installing a generic package with the same name does
not provide its training scripts or establish source compatibility. Keep the
vendored tree and its license unchanged. The current default lock targets the
CUDA 12.8 PyTorch runtime; an AMD worker needs a separately qualified ROCm
runtime. The orchestration/master process should use a lightweight environment
and should not require loading models or allocating a GPU to show progress.

For VS Code, copy [fourier.code-workspace](fourier.code-workspace) into the
workspace root beside `fourier_wm/`, `fourier_wm_private/` and `results/`, then
open that file. Its paths are relative to that destination. It exposes the
public source, private control and results as separate folders, and avoids
watching large caches and recovery snapshots. On Windows, open it through the
WSL extension so processes and paths stay inside the Linux filesystem.

A worker obtains an input artifact by its immutable ID and checksum, first
checking its cache and then either verified replica. Downloads go to a temporary
path and become usable only after complete verification. An active job holds a
cache lease. Eviction requires no remaining active lease and confirmed remote
availability. Cache cleanup is independent of deleting results or checkpoints.

## Results and provenance

Every experiment needs a stable run ID plus the identities of its protocol,
source, checkpoint, dataset and paired task set. Each attempt has its own ID,
worker assignment, terminal status and error evidence. Successful retries do
not erase previous attempts. A completed process is not automatically a
verified experiment: expected task coverage, metric reconstruction and durable
replicas are separate completion requirements.

Workers publish immutable output bundles to the master intake. The master
validates them, rejects duplicate ownership or contradictory records, and
updates the canonical index atomically. Raw trajectories, cell summaries,
timings, representation probes and technical qualification records retain
distinct row scopes and units even when presented through one catalog. Do not
average across protocols, encoders, different success predicates, or incomplete
and complete task cohorts.

The public module `fourier.trajectory_metrics` provides the reusable H25
execution diagnostics used by cost-to-go analysis. Its additive realized cost
uses a fixed full-trajectory denominator; its suffix objective uses a changing
denominator. Neither is an iLQR backward-pass value estimate. The distinction
must remain visible in exports and paper text.

## Moving a master or retiring a computer

Migrate control state and artifacts before changing active ownership. Verify
worker reachability from the replacement master and test read-only collection,
an isolated synthetic job, duplicate submission rejection, restart recovery and
result reconstruction. Transfer the single-writer role explicitly; two masters
must not schedule the same run. An interface closing must never terminate jobs.

Running scientific jobs retain their frozen source/configuration and exact
resume checkpoints. Historical dated folders are provenance snapshots: promote
reusable logic into the public package for future runs, but preserve the exact
snapshot that produced existing results. Do not bulk rename live source paths
or rewrite archived hashes for cosmetic consistency.

Account deletion is a separate final action. It is ready only when the new
master operates independently of the old account, required credentials have
been provisioned through their proper authentication flows, both artifact
replicas are verified, and no active job, collector, symlink, mount, credential
reference or unique research file still requires that account.
