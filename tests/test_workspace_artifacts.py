"""Storage lifecycle checks use temporary data only, never real research files."""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path

import pytest

from fourier.workspace.catalog import Catalog, atomic_json, hash_file
from fourier.workspace.artifacts import LocalStore, ManagedCache, mirror, content_path
from fourier.workspace import artifacts


@pytest.fixture
def example(tmp_path):
    source = tmp_path / "original.h5"
    source.write_bytes(b"dataset-content\x00" * 600)
    catalog = Catalog(tmp_path / "catalog")
    registered = catalog.register(source, kind="dataset", metadata={"protocol": "frozen-v1"})
    return source, catalog, registered["sha256"]


def test_registration_is_content_addressed_and_preserves_original(example):
    source, catalog, sha = example
    old = source.read_bytes()
    registered = catalog.register(source, kind="result", metadata={"seed": 42, "scenario": "keepout"})
    assert registered["sha256"] == sha
    assert len(list((catalog.root / "artifacts").glob("*.json"))) == 1
    assert len(list((catalog.root / "references").glob("*.json"))) == 2
    assert source.read_bytes() == old


def test_immutable_manifest_rejects_redefinition(tmp_path):
    path = tmp_path / "manifest.json"
    atomic_json(path, {"a": 1}, immutable=True)
    atomic_json(path, {"a": 1}, immutable=True)
    with pytest.raises(ValueError, match="Immutable"):
        atomic_json(path, {"a": 2}, immutable=True)
    assert json.loads(path.read_text()) == {"a": 1}


def test_source_symlink_and_traversal_are_refused(example, tmp_path):
    source, catalog, sha = example
    symlink = tmp_path / "alias.h5"
    symlink.symlink_to(source)
    with pytest.raises(ValueError, match="non-symlink"):
        catalog.register(symlink, kind="dataset")
    for malicious in ("../victim", "/tmp/victim", sha.upper(), "x" * 64):
        with pytest.raises(ValueError):
            catalog.manifest(malicious)


def test_csv_import_preserves_protocols_fields_and_missing_values(tmp_path):
    source = tmp_path / "results.csv"
    source.write_text('environment,variant,seed,controller,endpoint_protocol,task,by25_percent,note\n'
                      'pusht,fourier,42,cem_r5,closed_loop,0,8,"a,b"\n'
                      'pusht,fourier,42,cem_r5,continued25,0,,unavailable\n')
    catalog = Catalog(tmp_path / "catalog")
    first = catalog.import_results_csv(source, cohort="nominal")
    second = catalog.import_results_csv(source, cohort="nominal")
    assert first["rows"] == 2 and not first["already_indexed"]
    assert second["already_indexed"]
    output = tmp_path / "all_results.csv"
    assert catalog.export_results(output) == 2
    rows = list(csv.DictReader(output.open()))
    assert [row["protocol"] for row in rows] == ["closed_loop", "continued25"]
    assert rows[0]["model"] == "fourier" and rows[0]["source_row_number"] == "1"
    assert json.loads(rows[0]["original_json"])["note"] == "a,b"
    assert json.loads(rows[1]["original_json"])["by25_percent"] == ""
    assert rows[1]["source_revision"] == ""


def test_changed_csv_creates_new_snapshot_without_overwriting(tmp_path):
    source = tmp_path / "results.csv"
    source.write_text("seed,score\n42,1\n")
    catalog = Catalog(tmp_path / "catalog")
    first = catalog.import_results_csv(source, cohort="x")
    source.write_text("seed,score\n42,0\n")
    second = catalog.import_results_csv(source, cohort="x")
    assert first["import_id"] != second["import_id"]
    assert catalog.export_results(tmp_path / "export.csv") == 2


@pytest.mark.parametrize("content", ["a,a\n1,2\n", "a,b\n1\n", "a\n1,2\n"])
def test_malformed_csv_rolls_back(tmp_path, content):
    source = tmp_path / "bad.csv"
    source.write_text(content)
    catalog = Catalog(tmp_path / "catalog")
    with pytest.raises(ValueError):
        catalog.import_results_csv(source, cohort="bad")
    assert catalog.export_results(tmp_path / "export.csv") == 0


def test_mirror_and_cache_fetch_verify_full_content(example, tmp_path):
    source, catalog, sha = example
    store = LocalStore(tmp_path / "mirror", name="archive")
    receipts = mirror(catalog, sha, source, [store])
    assert receipts[0]["sha256_readback"] == sha
    cache = ManagedCache(tmp_path / "cache")
    fetched = cache.fetch(catalog, sha, store)
    assert fetched.read_bytes() == source.read_bytes()
    assert hash_file(fetched)[0] == sha
    assert fetched != source


def test_two_folders_on_same_device_are_not_independent(example, tmp_path):
    source, catalog, sha = example
    stores = [LocalStore(tmp_path / name, name=name) for name in ("drive", "parcc")]
    mirror(catalog, sha, source, stores)
    cache = ManagedCache(tmp_path / "cache")
    path = cache.fetch(catalog, sha, stores[0])
    with pytest.raises(ValueError, match="two independent"):
        cache.evict(catalog, sha, stores)
    assert path.exists() and source.exists()


class MemoryStore:
    """Two simulated remote services, independent of filesystem failure domains."""
    def __init__(self, name):
        self.store_id = name
        self.failure_domain = "test-service:" + name
        self.locator = "memory://" + name
        self.data = {}
        self.verifications = 0

    def put(self, source, sha256, size):
        self.data[sha256] = source.read_bytes()

    def verify(self, sha256, size):
        self.verifications += 1
        data = self.data[sha256]
        return {"sha256_readback": hashlib.sha256(data).hexdigest(), "size_bytes_readback": len(data)}

    def fetch(self, sha256, size, destination):
        destination.write_bytes(self.data[sha256])


def mirrored_cache(example, tmp_path):
    source, catalog, sha = example
    stores = [MemoryStore("drive"), MemoryStore("parcc")]
    mirror(catalog, sha, source, stores)
    cache = ManagedCache(tmp_path / "cache")
    path = cache.fetch(catalog, sha, stores[0])
    return source, catalog, sha, stores, cache, path


def test_eviction_rechecks_both_stores_and_preserves_original(example, tmp_path, monkeypatch):
    monkeypatch.setattr(artifacts, "_processes", lambda: iter([Path(f"/proc/{os.getpid()}")]))
    source, catalog, sha, stores, cache, path = mirrored_cache(example, tmp_path)
    result = cache.evict(catalog, sha, stores)
    assert not path.exists() and source.exists()
    assert len(result["receipts"]) == 2
    assert [store.verifications for store in stores] == [2, 2]
    assert len(list((catalog.root / "evictions").glob("*.completed.json"))) == 1


def test_stale_receipts_do_not_authorize_eviction(example, tmp_path, monkeypatch):
    monkeypatch.setattr(artifacts, "_processes", lambda: iter([Path(f"/proc/{os.getpid()}")]))
    source, catalog, sha, stores, cache, path = mirrored_cache(example, tmp_path)
    stores[1].data[sha] = b"corrupted after successful mirror"
    with pytest.raises(ValueError, match="invalid readback"):
        cache.evict(catalog, sha, stores)
    assert path.exists() and source.exists()


def test_active_lease_prevents_eviction(example, tmp_path):
    _, catalog, sha, stores, cache, path = mirrored_cache(example, tmp_path)
    with cache.lease(sha) as leased:
        assert leased == path
        with pytest.raises(RuntimeError, match="active lease"):
            cache.evict(catalog, sha, stores)
    assert path.exists()


def test_open_file_prevents_eviction(example, tmp_path, monkeypatch):
    monkeypatch.setattr(artifacts, "_processes", lambda: iter([Path(f"/proc/{os.getpid()}")]))
    _, catalog, sha, stores, cache, path = mirrored_cache(example, tmp_path)
    with path.open("rb"):
        with pytest.raises(RuntimeError, match="in use"):
            cache.evict(catalog, sha, stores)
    assert path.exists()


def test_hardlink_prevents_eviction(example, tmp_path):
    _, catalog, sha, stores, cache, path = mirrored_cache(example, tmp_path)
    os.link(path, tmp_path / "another-name")
    with pytest.raises(ValueError, match="hard links"):
        cache.evict(catalog, sha, stores)
    assert path.exists()


def test_symlink_cache_root_refused(tmp_path):
    real = tmp_path / "real"
    real.mkdir(mode=0o700)
    alias = tmp_path / "alias"
    alias.symlink_to(real, target_is_directory=True)
    with pytest.raises(ValueError, match="Symlink"):
        ManagedCache(alias)


def test_cache_corruption_not_overwritten(example, tmp_path):
    _, catalog, sha, stores, cache, path = mirrored_cache(example, tmp_path)
    path.write_bytes(b"changed content")
    with pytest.raises(ValueError, match="corrupt"):
        cache.fetch(catalog, sha, stores[0])
    with pytest.raises(ValueError, match="content changed"):
        cache.evict(catalog, sha, stores)
    assert path.read_bytes() == b"changed content"


def test_failed_fetch_leaves_no_admitted_partial(example, tmp_path):
    source, catalog, sha = example
    store = MemoryStore("bad")
    store.data[sha] = b"truncated"
    cache = ManagedCache(tmp_path / "cache")
    with pytest.raises(ValueError, match="readback"):
        cache.fetch(catalog, sha, store)
    assert not content_path(cache.root, sha).exists()
    assert not list(cache.root.rglob(".fetch-*"))


def test_external_receipts_are_provenance_not_eviction_authority(example):
    source, catalog, sha = example
    receipt = catalog.record_external_receipt(
        sha, authority="google-drive", locator="drive-file-id:opaque", readback_sha256=sha,
        readback_size=source.stat().st_size, evidence={"download_readback": "verified-by-transfer-step"})
    assert receipt["eligible_for_cache_eviction"] is False
    assert receipt["verification"] == "external_report"
    with pytest.raises(ValueError, match="does not match"):
        catalog.record_external_receipt(sha, authority="parcc", locator="ssh:path", readback_sha256=sha,
                                        readback_size=0, evidence={"x": 1})


def test_inaccessible_process_check_fails_closed(example, tmp_path, monkeypatch):
    class DeniedProcess:
        name = "1234"
        def stat(self):
            return type("Stat", (), {"st_uid": os.getuid()})()
        def __truediv__(self, name):
            raise PermissionError("cannot inspect this process")
    _, catalog, sha, stores, cache, path = mirrored_cache(example, tmp_path)
    monkeypatch.setattr(artifacts, "_processes", lambda: iter([DeniedProcess()]))
    with pytest.raises(RuntimeError, match="Cannot verify open files"):
        cache.evict(catalog, sha, stores)
    assert path.exists()


def test_catalog_symlink_parent_cannot_redirect_writes(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (tmp_path / "alias").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="Symlink"):
        Catalog(tmp_path / "alias" / "catalog")
    assert not (outside / "catalog").exists()


def test_mapped_file_prevents_eviction(example, tmp_path, monkeypatch):
    import mmap
    monkeypatch.setattr(artifacts, "_processes", lambda: iter([Path(f"/proc/{os.getpid()}")]))
    _, catalog, sha, stores, cache, path = mirrored_cache(example, tmp_path)
    with path.open("rb") as stream:
        mapping = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)
    try:
        with pytest.raises(RuntimeError, match="in use"):
            cache.evict(catalog, sha, stores)
    finally:
        mapping.close()
    assert path.exists()


def test_store_uri_requires_private_authorities_and_rejects_injection(tmp_path):
    from fourier.workspace.artifacts import store_from_spec, SSHStore, RcloneStore
    settings = {"stores": {"p": {"authority": "parcc"},
                           "g": {"account_id": "research-account"}}}
    assert isinstance(store_from_spec("p=ssh://parcc-login/project/archive", settings), SSHStore)
    assert isinstance(store_from_spec("g=drive://research-drive/archive", settings), RcloneStore)
    for bad in ("p=ssh://-evil/root", "p=ssh://user@host/root", "p=ssh://host/root/../outside",
                "g=drive://research-drive/../outside", "p=ssh://host/root?x=y", "g=drive://remote/"):
        with pytest.raises(ValueError):
            store_from_spec(bad, settings)
    with pytest.raises(ValueError, match="authority"):
        store_from_spec("p=ssh://host/dedicated-root")


def test_ssh_command_quotes_paths_and_uses_noninteractive_host_verification(tmp_path):
    import shlex
    from fourier.workspace.artifacts import SSHStore, _SSH_RECEIVER
    root = "/project/a 'quoted';$(not-executed) directory"
    store = SSHStore("parcc", root, name="p", authority="parcc")
    command = store._command("verify", "a" * 64, 13)
    assert "-oStrictHostKeyChecking=yes" in command
    assert "-oBatchMode=yes" in command
    parsed = shlex.split(command[-1])
    assert parsed == ["python3", "-c", _SSH_RECEIVER, root, "a" * 64, "13", "verify"]


def local_ssh_store(tmp_path):
    """Execute the exact remote receiver locally; no SSH connection or remote writes."""
    import sys
    from fourier.workspace.artifacts import SSHStore, _SSH_RECEIVER
    class LocalReceiver(SSHStore):
        def _command(self, operation, sha256, size):
            return [sys.executable, "-c", _SSH_RECEIVER, self.root, sha256, str(size), operation]
    return LocalReceiver("test", str(tmp_path / "ssh-store"), name="test", authority="test-only")


def test_ssh_receiver_real_local_contract_and_corruption(example, tmp_path):
    source, catalog, sha = example
    store = local_ssh_store(tmp_path)
    receipts = mirror(catalog, sha, source, [store])
    assert receipts[0]["sha256_readback"] == sha
    target = tmp_path / "download"
    store.fetch(sha, source.stat().st_size, target)
    assert target.read_bytes() == source.read_bytes()
    # Repeating a valid immutable publication is harmless.
    store.put(source, sha, source.stat().st_size)
    (Path(store.root) / "sha256" / sha[:2] / sha).write_bytes(b"corruption")
    with pytest.raises(RuntimeError, match="transport failed"):
        store.verify(sha, source.stat().st_size)
    with pytest.raises(RuntimeError, match="transport failed"):
        store.put(source, sha, source.stat().st_size)
    assert (Path(store.root) / "sha256" / sha[:2] / sha).read_bytes() == b"corruption"


def test_ssh_receiver_refuses_symlink_store_and_truncated_upload(example, tmp_path):
    import subprocess
    source, _, sha = example
    store = local_ssh_store(tmp_path)
    result = subprocess.run(store._command("put", sha, source.stat().st_size),
                            input=b"truncated", capture_output=True)
    assert result.returncode != 0
    assert not (Path(store.root) / "sha256" / sha[:2] / sha).exists()
    (Path(store.root) / "sha256" / sha[:2]).rmdir()
    (Path(store.root) / "sha256").rmdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (Path(store.root) / "sha256").symlink_to(outside)
    with pytest.raises(RuntimeError, match="Symlink"):
        store.put(source, sha, source.stat().st_size)
    assert list(outside.iterdir()) == []


def test_stream_failure_preserves_existing_destination(tmp_path):
    import sys
    target = tmp_path / "existing"
    target.write_bytes(b"must survive")
    with pytest.raises(FileExistsError):
        artifacts._stream_transport([sys.executable, "-c", "print('irrelevant')"], destination=target)
    assert target.read_bytes() == b"must survive"
    missing = tmp_path / "failed"
    with pytest.raises(RuntimeError, match="stream failed"):
        artifacts._stream_transport([sys.executable, "-c", "import sys; print('partial'); sys.exit(1)"],
                                    destination=missing)
    assert not missing.exists()


def test_rclone_flags_no_retries_and_duplicate_names_refused(tmp_path, monkeypatch):
    import subprocess
    from fourier.workspace.artifacts import RcloneStore
    store = RcloneStore("research", "artifacts", name="g", account_id="account")
    commands = []
    def fake_run(command, **kwargs):
        commands.append(command)
        return subprocess.CompletedProcess(command, 0, json.dumps([
            {"Name": "a" * 64}, {"Name": "a" * 64}]).encode(), b"")
    monkeypatch.setattr(artifacts.subprocess, "run", fake_run)
    with pytest.raises(ValueError, match="duplicate"):
        store._exists("a" * 64)
    assert "--retries=1" in commands[0] and "--low-level-retries=1" in commands[0]
    assert commands[0][:2] == ["rclone", "lsjson"]


def test_rclone_remote_type_must_actually_be_drive(tmp_path, monkeypatch):
    import subprocess
    from fourier.workspace.artifacts import RcloneStore
    monkeypatch.setattr(artifacts, "_run_transport", lambda argv, **kwargs:
                        subprocess.CompletedProcess(argv, 0, b"research: local\n", b""))
    store = RcloneStore("research", "artifacts", name="g", account_id="account")
    with pytest.raises(ValueError, match="type 'drive'"):
        store._validate_remote()


def test_rclone_real_local_transfer_contract(example, tmp_path, monkeypatch):
    """Exercise installed rclone's actual transfer flags with a local test backend."""
    import shutil
    from fourier.workspace.artifacts import RcloneStore
    if not shutil.which("rclone"):
        pytest.skip("rclone optional executable not installed")
    source, catalog, sha = example
    monkeypatch.chdir(tmp_path)
    configuration = tmp_path / "rclone.conf"
    configuration.write_text("[test-local]\ntype = local\n")
    class LocalContractStore(RcloneStore):
        # Production validates Google Drive; only this test substitutes the backend.
        def _validate_remote(self):
            self._validated = True
    store = LocalContractStore("test-local", "remote-artifacts", name="local-test",
                               account_id="test-only", config=configuration)
    mirror(catalog, sha, source, [store])
    target = tmp_path / "downloaded"
    store.fetch(sha, source.stat().st_size, target)
    assert target.read_bytes() == source.read_bytes()
    assert store.verify(sha, source.stat().st_size)["sha256_readback"] == sha
    store.put(source, sha, source.stat().st_size)
    remote = tmp_path / "remote-artifacts" / "sha256" / sha[:2] / sha
    remote.write_bytes(b"same-key corrupt bytes")
    with pytest.raises(ValueError, match="readback mismatch"):
        store.put(source, sha, source.stat().st_size)
    assert remote.read_bytes() == b"same-key corrupt bytes"
