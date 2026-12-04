"""Immutable artifact manifests and lossless, master-side result indexing.

This module deliberately does not import training libraries. Registering a path never
moves it. Result tables retain source row identities and every original field; no
metrics, protocols, seeds, or differently scoped cohorts are pooled implicitly.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import stat
import tempfile
import time
from typing import Any

SCHEMA_VERSION = 1
SHA256 = re.compile(r"^[0-9a-f]{64}$")
KINDS = {"dataset", "result", "checkpoint", "source", "figure", "other"}


def canonical_json(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                       allow_nan=False) + "\n").encode("utf-8")


def check_sha256(value: str) -> str:
    if not SHA256.fullmatch(value):
        raise ValueError("Expected a lowercase SHA256 content identifier")
    return value


def file_identity(st: os.stat_result) -> tuple[int, ...]:
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def hash_file(path: Path | str) -> tuple[str, int]:
    """Read a stable regular file, rejecting symlinks and concurrent modifications."""
    path = Path(path)
    before = path.lstat()
    if not stat.S_ISREG(before.st_mode):
        raise ValueError(f"Not a regular, non-symlink file: {path}")
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    digest = hashlib.sha256()
    with os.fdopen(descriptor, "rb") as stream:
        if file_identity(os.fstat(stream.fileno())) != file_identity(before):
            raise RuntimeError(f"File changed while opening: {path}")
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
        if file_identity(os.fstat(stream.fileno())) != file_identity(before):
            raise RuntimeError(f"File changed while hashing: {path}")
    if file_identity(path.lstat()) != file_identity(before):
        raise RuntimeError(f"File changed while hashing: {path}")
    return digest.hexdigest(), before.st_size


def fsync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def ensure_managed_path(path: Path) -> None:
    """Metadata writers must never escape through a symlinked parent or target."""
    path = path.absolute()
    for part in [*reversed(path.parents), path]:
        if part.is_symlink():
            raise ValueError(f"Symlink in managed catalog path: {part}")


def atomic_json(path: Path, value: Any, *, immutable: bool = False) -> None:
    """Publish completely written JSON; immutable mode never overwrites a value."""
    ensure_managed_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = canonical_json(value)
    fd, temporary = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        if immutable:
            try:
                os.link(temporary, path)
            except FileExistsError:
                if path.is_symlink() or path.read_bytes() != data:
                    raise ValueError(f"Immutable manifest conflict: {path}")
        else:
            os.replace(temporary, path)
        fsync_directory(path.parent)
    finally:
        Path(temporary).unlink(missing_ok=True)


class Catalog:
    """An index rooted on the master; contents can be backed up independently."""

    def __init__(self, root: Path | str):
        self.root = Path(root).absolute()
        ensure_managed_path(self.root)
        self.root.mkdir(parents=True, exist_ok=True)
        atomic_json(self.root / "catalog.json", {
            "schema_version": SCHEMA_VERSION,
            "type": "fourier-artifact-catalog",
        }, immutable=True)

    def manifest(self, sha256: str) -> dict[str, Any]:
        sha256 = check_sha256(sha256)
        value = json.loads((self.root / "artifacts" / f"{sha256}.json").read_text())
        if value.get("schema_version") != SCHEMA_VERSION or value.get("sha256") != sha256:
            raise ValueError("Invalid artifact manifest")
        if not isinstance(value.get("size_bytes"), int) or value["size_bytes"] < 0:
            raise ValueError("Invalid artifact size")
        return value

    def register(self, path: Path | str, *, kind: str,
                 metadata: dict[str, Any] | None = None) -> dict[str, Any]:
        if kind not in KINDS:
            raise ValueError(f"Unknown artifact kind: {kind}")
        if metadata is not None and not isinstance(metadata, dict):
            raise ValueError("Metadata must be a JSON object")
        path = Path(path).absolute()
        digest, size = hash_file(path)
        artifact = {"schema_version": SCHEMA_VERSION, "sha256": digest, "size_bytes": size}
        atomic_json(self.root / "artifacts" / f"{digest}.json", artifact, immutable=True)
        reference = {
            "schema_version": SCHEMA_VERSION, "artifact_sha256": digest,
            "kind": kind, "original_path": str(path), "metadata": metadata or {},
        }
        reference_id = hashlib.sha256(canonical_json(reference)).hexdigest()
        atomic_json(self.root / "references" / f"{reference_id}.json", reference, immutable=True)
        return {**artifact, "reference_id": reference_id}

    def record_external_receipt(self, sha256: str, *, authority: str, locator: str,
                                readback_sha256: str, readback_size: int,
                                evidence: dict[str, Any]) -> dict[str, Any]:
        """Record a transport operator's receipt without claiming local verification.

        This supports connected Drive tools or separately audited SSH transfers.
        It is an immutable provenance record, not sufficient authorization to evict:
        cache eviction still requires two fresh ArtifactStore.verify() calls.
        """
        artifact = self.manifest(sha256)
        if (readback_sha256, readback_size) != (sha256, artifact["size_bytes"]):
            raise ValueError("External readback does not match artifact content")
        if not authority.strip() or not locator.strip() or not evidence:
            raise ValueError("External receipt requires authority, location and evidence")
        receipt = {"schema_version": SCHEMA_VERSION, "artifact_sha256": sha256,
                   "size_bytes": artifact["size_bytes"], "authority": authority,
                   "locator": locator, "sha256_readback": readback_sha256,
                   "size_bytes_readback": readback_size, "evidence": evidence,
                   "verification": "external_report", "eligible_for_cache_eviction": False}
        receipt_id = hashlib.sha256(canonical_json(receipt)).hexdigest()
        atomic_json(self.root / "external-receipts" / sha256 / f"{receipt_id}.json",
                    receipt, immutable=True)
        return {**receipt, "receipt_id": receipt_id}

    def _database(self) -> sqlite3.Connection:
        for suffix in ("", "-journal", "-wal", "-shm"):
            ensure_managed_path(self.root / f"results.sqlite3{suffix}")
        db = sqlite3.connect(self.root / "results.sqlite3", timeout=30)
        db.execute("PRAGMA foreign_keys=ON")
        db.executescript("""
            CREATE TABLE IF NOT EXISTS imports (
              import_id TEXT PRIMARY KEY, source_sha256 TEXT NOT NULL,
              source_path TEXT NOT NULL, cohort TEXT NOT NULL, imported_unix REAL NOT NULL,
              row_count INTEGER NOT NULL, headers_json TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS records (
              import_id TEXT NOT NULL REFERENCES imports(import_id), row_number INTEGER NOT NULL,
              dimensions_json TEXT NOT NULL, original_json TEXT NOT NULL,
              PRIMARY KEY(import_id,row_number));
        """)
        return db

    def import_results_csv(self, path: Path | str, *, cohort: str) -> dict[str, Any]:
        """Index an immutable table snapshot in one transaction, preserving all columns.

        The same content and cohort are idempotent even if the file was copied. A
        changed table becomes a new import. No old observations are silently replaced.
        """
        if not cohort.strip():
            raise ValueError("A nonempty cohort is required")
        path = Path(path).absolute()
        before = file_identity(path.lstat())
        artifact = self.register(path, kind="result", metadata={"cohort": cohort})
        if before != file_identity(path.lstat()):
            raise RuntimeError("Result file changed before import")
        identity = {"source_sha256": artifact["sha256"], "cohort": cohort}
        import_id = hashlib.sha256(canonical_json(identity)).hexdigest()
        db = self._database()
        try:
            with db:
                old = db.execute("SELECT row_count FROM imports WHERE import_id=?", (import_id,)).fetchone()
                if old:
                    return {**identity, "import_id": import_id, "rows": old[0], "already_indexed": True}
                with path.open(newline="", encoding="utf-8-sig") as stream:
                    reader = csv.DictReader(stream)
                    headers = reader.fieldnames
                    if not headers or len(headers) != len(set(headers)):
                        raise ValueError("CSV requires unique, nonempty headers")
                    db.execute("INSERT INTO imports VALUES(?,?,?,?,?,?,?)", (
                        import_id, artifact["sha256"], str(path), cohort, time.time(), 0,
                        canonical_json(headers).decode()))
                    rows = 0
                    for rows, row in enumerate(reader, 1):
                        if None in row or any(value is None for value in row.values()):
                            raise ValueError(f"Malformed CSV row {rows}: field count mismatch")
                        dimensions = result_dimensions(row, cohort=cohort)
                        db.execute("INSERT INTO records VALUES(?,?,?,?)", (
                            import_id, rows, canonical_json(dimensions).decode(), canonical_json(row).decode()))
                # A second SHA check prevents indexing content different from its identity.
                if file_identity(path.lstat()) != before or hash_file(path)[0] != artifact["sha256"]:
                    raise RuntimeError("Result file changed during import")
                db.execute("UPDATE imports SET row_count=? WHERE import_id=?", (rows, import_id))
            return {**identity, "import_id": import_id, "rows": rows, "already_indexed": False}
        finally:
            db.close()

    def export_results(self, path: Path | str) -> int:
        """Export uniform identities plus lossless JSON payloads, without aggregation."""
        path = Path(path)
        ensure_managed_path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=".export-", dir=path.parent)
        db = self._database()
        count = 0
        try:
            with os.fdopen(fd, "w", newline="", encoding="utf-8") as stream:
                fields = ["import_id", "source_sha256", "source_path", "source_row_number",
                          "cohort", "protocol", "environment", "model", "seed", "planner",
                          "scenario", "task", "source_revision", "checkpoint_sha256",
                          "task_list_sha256", "row_scope", "interpretation_status", "original_json"]
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                for imported, sha, source, row_number, dimensions, payload in db.execute("""
                    SELECT i.import_id,i.source_sha256,i.source_path,r.row_number,
                           r.dimensions_json,r.original_json
                    FROM records r JOIN imports i USING(import_id)
                    ORDER BY i.cohort,i.source_sha256,r.row_number
                """):
                    writer.writerow({**json.loads(dimensions), "import_id": imported,
                                     "source_sha256": sha, "source_path": source,
                                     "source_row_number": row_number, "original_json": payload.strip()})
                    count += 1
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
            fsync_directory(path.parent)
            return count
        finally:
            Path(temporary).unlink(missing_ok=True)
            db.close()


def result_dimensions(row: dict[str, str], *, cohort: str) -> dict[str, str]:
    """Normalize known aliases without guessing missing scientific provenance."""
    aliases = {
        "cohort": ("cohort", "source_cohort"),
        "protocol": ("protocol", "endpoint_protocol", "protocol_sha256"),
        "environment": ("environment", "env"),
        "model": ("model_family", "variant", "family", "model"),
        "seed": ("seed", "model_seed"),
        "planner": ("controller_name", "controller", "planner", "method"),
        "scenario": ("scenario",), "task": ("task", "task_id", "episode"),
        "source_revision": ("source_revision", "source_sha256", "git_commit", "source_hash"),
        "checkpoint_sha256": ("checkpoint_sha256", "paired_checkpoint_sha256"),
        "task_list_sha256": ("task_list_sha256", "task_bank_sha256"),
        "row_scope": ("row_scope", "scope"),
        "interpretation_status": ("interpretation_status",),
    }
    result = {key: next((row[name] for name in names if row.get(name)), "")
              for key, names in aliases.items()}
    result["cohort"] = result["cohort"] or cohort
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", required=True, type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    index = commands.add_parser("index", help="Hash and register a file without moving it")
    index.add_argument("--path", required=True, type=Path)
    index.add_argument("--kind", choices=sorted(KINDS), required=True)
    index.add_argument("--metadata", type=Path)
    table = commands.add_parser("import-results-csv", help="Index all rows without pooling protocols")
    table.add_argument("--csv", required=True, type=Path)
    table.add_argument("--cohort", required=True)
    export = commands.add_parser("export-results")
    export.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    catalog = Catalog(args.catalog)
    if args.command == "index":
        value = catalog.register(args.path, kind=args.kind,
                                 metadata=json.loads(args.metadata.read_text()) if args.metadata else None)
    elif args.command == "import-results-csv":
        value = catalog.import_results_csv(args.csv, cohort=args.cohort)
    else:
        value = {"rows": catalog.export_results(args.output), "output": str(args.output)}
    print(json.dumps(value, indent=2))


if __name__ == "__main__":
    main()
