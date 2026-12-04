# Artifact and result lifecycle

These standard-library modules keep scientific code independent of machine paths and storage credentials. The master owns the catalog and result acceptance. Workers fetch content by SHA256 into their own managed caches and return results to the master's intake; they do not independently publish competing canonical result tables.

## Catalog layout

```
catalog/
  catalog.json
  artifacts/<content-sha256>.json      # immutable content identity and byte count
  references/<reference-sha256>.json   # kind, metadata, original location
  results.sqlite3                     # transactional, lossless result index
  receipts/<content-sha256>/*.json     # full readback from store adapters
  external-receipts/<content-sha256>/* # externally supplied transfer evidence
  evictions/*.intent.json
  evictions/*.completed.json
```

Keep this directory private and back it up. It may contain computer paths, Drive object IDs, and private experiment metadata. The reusable implementation belongs in `fourier_wm`; catalog state belongs in the master's state directory.

An artifact can be a dataset, result bundle, checkpoint, code archive, or figure. The artifact manifest is immutable. Registrations add provenance without changing the content identity or moving any original file. Store portable paths and source/checkpoint/task/scenario/protocol hashes in metadata. Unknown provenance remains unknown.

`import-results-csv` keeps every original column and value as a JSON object, plus normalized dimensions for browsing. Import identity includes both source SHA256 and cohort. New snapshots coexist with earlier snapshots; downstream reports must select the desired imports explicitly. Exporting never averages protocols, tasks, early-terminated/continued episodes, timing scopes, or metrics. Aggregate and episode rows remain distinguishable by `row_scope`. `original_json` preserves columns not present in the compact schema.

## Commands

Run from an installed package, or set `PYTHONPATH=/path/to/fourier_wm/src` without importing the training stack:

```bash
python -m fourier.workspace.catalog --catalog /master/state/catalog index \
  --path /master/intake/results.tar.gz --kind result --metadata metadata.json

python -m fourier.workspace.catalog --catalog /master/state/catalog import-results-csv \
  --csv /master/intake/current_results.csv --cohort nominal-v1

python -m fourier.workspace.catalog --catalog /master/state/catalog export-results \
  --output /master/results/all_records.csv

python -m fourier.workspace.artifacts --catalog /master/state/catalog mirror \
  --sha256 HASH --source /master/intake/results.tar.gz \
  --store archive-a=/mounted/archive-a --store archive-b=/mounted/archive-b

python -m fourier.workspace.artifacts --catalog /worker/state/catalog fetch \
  --sha256 HASH --cache /worker/cache --store archive=/mounted/archive-a

python -m fourier.workspace.artifacts --catalog /worker/state/catalog run \
  --sha256 HASH --cache /worker/cache -- python worker.py
```

The `run` command holds a shared lease and provides the dataset's full path in `FOURIER_ARTIFACT_PATH`. Applications using several artifacts should hold a `ManagedCache.lease(sha256)` context for every artifact throughout job execution. Create the cache with mode `0700`; do not use a shared research directory as a cache.

`fetch` selects exactly one source. Transfer failure is reported without retrying, restarting an experiment, or trying a different artifact. An explicit subsequent command can select the other mirror. `mirror` and `fetch` stream in bounded chunks; no dataset is loaded into RAM.

## Google Drive and PARCC integration

Three transports are implemented:

- `LocalStore`: mounted storage. Its independent failure domain is the actual filesystem device; two folders on one device cannot satisfy the two-copy rule.
- `SSHStore`: a private SSH-config alias and dedicated absolute root, suitable for PARCC. The fixed Python receiver streams uploads, verifies SHA256 by reading remote bytes, and atomically publishes using a no-overwrite hard link. Remote Python 3.8+ is required. SSH is noninteractive and requires an already trusted host key.
- `RcloneStore`: a preauthenticated Google Drive rclone remote. It verifies the configured remote's actual type, uploads to a unique staging object, streams its bytes back for SHA256, then publishes by rename. It rejects corrupt existing objects and ambiguous duplicate names. Failed staged uploads remain available for diagnosis. High-level and low-level retries are both set to one attempt.

Credentials remain in private SSH/rclone configuration. Keep storage authority labels consistent across aliases for the same cluster or Drive account. The authority identity is explicit administrator configuration; this code cannot independently determine which human account an OAuth token represents.

Example private store configuration (never commit credentials or this populated machine configuration):

```json
{
  "stores": {
    "parcc": {"authority": "parcc-upenn"},
    "drive": {
      "account_id": "stable-research-account-or-shared-drive-id",
      "rclone_config": "/private/path/rclone.conf"
    }
  }
}
```

```bash
python -m fourier.workspace.artifacts \
  --catalog /master/state/catalog --store-config /master/private/stores.json mirror \
  --sha256 HASH --source /master/intake/results.tar.gz \
  --store parcc=ssh://parcc-login/absolute/project/artifact-store \
  --store drive=drive://research-drive/fourier-artifact-store

python -m fourier.workspace.artifacts \
  --catalog /worker/state/catalog --store-config /worker/private/stores.json fetch \
  --sha256 HASH --cache /worker/cache \
  --store parcc=ssh://parcc-login/absolute/project/artifact-store
```

A worker may use the Drive URI instead for an explicit alternate-source fetch. Only configured SSH/rclone aliases are accepted: credentials, URL query strings, traversal components, and remote roots such as `/` are rejected. Shell metacharacters in a legitimate SSH root are passed as quoted data to the fixed receiver. No raw user-supplied remote command is executed.

The master is the sole publisher. Atomic local/SSH publication and staged Drive publication preserve content identities, but Google Drive does not provide a generic compare-and-swap filename primitive through rclone. Concurrent writers can create duplicate names; verification rejects that ambiguity rather than choosing one or deleting anything. Catalog entries are not considered mirrored until full readback succeeds.

All transports implement this interface from `artifacts.py`:

```python
class ArtifactStore:
    store_id: str        # stable unique store identity
    failure_domain: str  # actual independent storage authority/service/device
    locator: str         # human-readable location
    def put(self, source: Path, sha256: str, size: int) -> None: ...
    def verify(self, sha256: str, size: int) -> dict: ...
    def fetch(self, sha256: str, size: int, destination: Path) -> None: ...
```

`verify` must newly stream/read all stored bytes and return `sha256_readback` and `size_bytes_readback`. Provider-supplied checksums, cached receipts, a copy command's exit code, different folder names, or two rclone aliases for one service are insufficient. `put` must publish atomically or upload under an unambiguous object ID; `fetch` writes only to its supplied staging destination. An adapter must not interpolate shell paths without quoting, disclose credentials, or retry implicitly.

A coordinator using connected Drive tools or separately verified SSH transfers can record evidence using:

```python
catalog.record_external_receipt(
    sha, authority="google-drive", locator="drive-file-id:...",
    readback_sha256=sha, readback_size=size,
    evidence={"verification_log": "relative/path/to/transfer-receipt.json"},
)
```

External evidence is explicitly labeled `external_report`. Recording it does not independently verify the remote content and never authorizes cache eviction by itself. `mirror(catalog, sha, source, stores)` invokes live adapter readbacks and writes immutable verification receipts.

## Explicit cache eviction

```bash
python -m fourier.workspace.artifacts --catalog /worker/state/catalog evict \
  --sha256 HASH --cache /worker/cache \
  --store archive-a=/mounted/archive-a --store archive-b=/mounted/archive-b
```

Eviction only accepts files previously fetched into this managed cache, at their recorded inode/device and content identity. Original datasets, checkpoints, result directories, and arbitrary registered paths are never candidates. Both independent mirrors undergo a fresh full readback before any deletion. Cache symlinks, extra hard links, changed files, active leases, and open/mapped files prevent eviction.

Linux `/proc` checks fail closed if a same-user process cannot be inspected. Workers must cooperate with leases: a `/proc` snapshot alone cannot eliminate a race with an unrelated process opening a file afterward. The private cache prevents other unprivileged users from accessing it; administrative processes must not access the cache concurrently. For an uninspectable process, stop the relevant application or use a separately reviewed privileged inspection workflow; there is no force-delete switch.

Eviction writes a durable intent before unlinking and a completed receipt afterward. No background pruning, full-experiment restarts, or automatic retries are present.
