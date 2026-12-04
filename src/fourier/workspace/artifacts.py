"""Content-addressed mirrors and a bounded, explicitly evicted worker cache.

Mirroring is one attempt per command. Eviction requires two independent stores,
full current readback from each, and a private managed cache with no active lease
or observable open/mapped file. Originals registered in the catalog are never
eligible for eviction. Remote transports implement ArtifactStore; transport names
alone do not establish storage independence.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import stat
import re
import shlex
from urllib.parse import urlsplit
import subprocess
import tempfile
import time
from typing import Any, Iterator, Protocol
import uuid

from .catalog import (Catalog, SCHEMA_VERSION, atomic_json, canonical_json, check_sha256,
                      file_identity, fsync_directory, hash_file)


def no_symlink_ancestors(path: Path) -> None:
    path = path.absolute()
    for part in [*reversed(path.parents), path]:
        if part.is_symlink():
            raise ValueError(f"Symlink in managed storage path: {part}")


def private_directory(path: Path) -> None:
    no_symlink_ancestors(path)
    path.mkdir(parents=True, mode=0o700, exist_ok=True)
    st = path.stat()
    if st.st_uid != os.getuid() or st.st_mode & 0o077:
        raise PermissionError(f"Managed cache must be owned by this user with mode 0700: {path}")


def content_path(root: Path, sha256: str) -> Path:
    check_sha256(sha256)
    path = root / "sha256" / sha256[:2] / sha256
    no_symlink_ancestors(path)
    return path


def verified_copy(source: Path, destination: Path, sha256: str, size: int) -> None:
    """Copy to a temporary file and atomically publish only verified content."""
    if hash_file(source) != (sha256, size):
        raise ValueError("Source does not match the immutable manifest")
    no_symlink_ancestors(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if hash_file(destination) != (sha256, size):
            raise ValueError(f"Existing content-addressed object is corrupt: {destination}")
        return
    before = file_identity(source.lstat())
    fd, temporary = tempfile.mkstemp(prefix=".copy-", dir=destination.parent)
    temporary_path = Path(temporary)
    try:
        digest = hashlib.sha256()
        with source.open("rb") as src, os.fdopen(fd, "wb") as dst:
            if file_identity(os.fstat(src.fileno())) != before:
                raise RuntimeError("Source changed before copying")
            while chunk := src.read(8 * 1024 * 1024):
                dst.write(chunk)
                digest.update(chunk)
            dst.flush()
            os.fsync(dst.fileno())
            if file_identity(os.fstat(src.fileno())) != before:
                raise RuntimeError("Source changed during copying")
        if file_identity(source.lstat()) != before:
            raise RuntimeError("Source changed during copying")
        if digest.hexdigest() != sha256 or hash_file(temporary_path) != (sha256, size):
            raise ValueError("Copied bytes failed full readback verification")
        try:
            os.link(temporary_path, destination)
        except FileExistsError:
            if hash_file(destination) != (sha256, size):
                raise ValueError("Concurrent writer published invalid content")
        fsync_directory(destination.parent)
    finally:
        temporary_path.unlink(missing_ok=True)


class ArtifactStore(Protocol):
    """Adapter contract for Drive/PARCC and other transports.

    store_id is stable and unique. failure_domain identifies the independent
    storage service/device (not a folder or alias). verify MUST freshly stream
    all stored bytes and return their computed SHA256 and size, never accept a
    transport success code or provider metadata as a readback. fetch MUST write
    only to its supplied temporary destination. No method retries implicitly.
    """
    store_id: str
    failure_domain: str
    locator: str

    def put(self, source: Path, sha256: str, size: int) -> None: ...
    def verify(self, sha256: str, size: int) -> dict[str, Any]: ...
    def fetch(self, sha256: str, size: int, destination: Path) -> None: ...


class LocalStore:
    """A mounted store; two directories on one device are NOT independent."""

    def __init__(self, root: Path | str, *, name: str):
        self.root = Path(root).absolute()
        no_symlink_ancestors(self.root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.name = name
        self.locator = str(self.root)
        # st_dev intentionally treats folder aliases on a disk as one failure domain.
        self.failure_domain = f"local-device:{self.root.stat().st_dev}"
        self.store_id = hashlib.sha256(canonical_json({
            "type": "local", "root": str(self.root), "device": self.root.stat().st_dev,
        })).hexdigest()

    def put(self, source: Path, sha256: str, size: int) -> None:
        verified_copy(source, content_path(self.root, sha256), sha256, size)

    def verify(self, sha256: str, size: int) -> dict[str, Any]:
        actual = hash_file(content_path(self.root, sha256))
        if actual != (sha256, size):
            raise ValueError(f"Mirror content failed verification: {self.name}")
        return {"sha256_readback": actual[0], "size_bytes_readback": actual[1]}

    def fetch(self, sha256: str, size: int, destination: Path) -> None:
        verified_copy(content_path(self.root, sha256), destination, sha256, size)


# A fixed receiver is sent to SSH's remote command, with every argument quoted.
# All paths beneath the configured root are generated from a validated SHA256.
_SSH_RECEIVER = r'''
import hashlib, json, os, pathlib, stat, sys, tempfile
root, digest, size, operation = sys.argv[1:]
size = int(size)
assert len(digest) == 64 and all(c in "0123456789abcdef" for c in digest)
root = pathlib.Path(root)
assert root.is_absolute() and ".." not in root.parts
path = root / "sha256" / digest[:2] / digest
for parent in [*reversed(path.parents), path]:
    if parent.is_symlink(): raise RuntimeError("Symlink in artifact store")
def ident(st):
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns
def verify(p):
    before = p.lstat()
    if not stat.S_ISREG(before.st_mode): raise RuntimeError("Not a regular artifact")
    h = hashlib.sha256(); count = 0
    fd = os.open(p, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    with os.fdopen(fd, "rb") as f:
        if ident(os.fstat(f.fileno())) != ident(before): raise RuntimeError("Artifact changed")
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b: break
            count += len(b); h.update(b)
        if ident(os.fstat(f.fileno())) != ident(before): raise RuntimeError("Artifact changed")
    if ident(p.lstat()) != ident(before): raise RuntimeError("Artifact changed")
    if (h.hexdigest(), count) != (digest, size): raise RuntimeError("Artifact content mismatch")
    return {"sha256_readback": h.hexdigest(), "size_bytes_readback": count}
def syncdir(p):
    fd = os.open(p, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try: os.fsync(fd)
    finally: os.close(fd)
if operation == "put":
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".upload-", dir=path.parent)
    tmp = pathlib.Path(temporary)
    try:
        h = hashlib.sha256(); count = 0
        with os.fdopen(fd, "wb") as f:
            while True:
                b = sys.stdin.buffer.read(8 * 1024 * 1024)
                if not b: break
                count += len(b)
                if count > size: raise RuntimeError("Upload exceeds declared size")
                h.update(b); f.write(b)
            f.flush(); os.fsync(f.fileno())
        if (h.hexdigest(), count) != (digest, size): raise RuntimeError("Upload mismatch")
        verify(tmp)
        try: os.link(tmp, path)
        except FileExistsError: verify(path)
        syncdir(path.parent)
    finally: tmp.unlink(missing_ok=True)
    print(json.dumps(verify(path)))
elif operation == "verify":
    print(json.dumps(verify(path)))
elif operation == "fetch":
    before = path.lstat()
    if not stat.S_ISREG(before.st_mode): raise RuntimeError("Not a regular artifact")
    h = hashlib.sha256(); count = 0
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    with os.fdopen(fd, "rb") as f:
        if ident(os.fstat(f.fileno())) != ident(before): raise RuntimeError("Artifact changed")
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b: break
            count += len(b); h.update(b); sys.stdout.buffer.write(b)
        if ident(os.fstat(f.fileno())) != ident(before): raise RuntimeError("Artifact changed")
    if ident(path.lstat()) != ident(before): raise RuntimeError("Artifact changed")
    if (h.hexdigest(), count) != (digest, size): raise RuntimeError("Fetch content mismatch")
    sys.stdout.buffer.flush()
else:
    raise RuntimeError("Invalid artifact operation")
'''

_REMOTE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


def _remote_name(value: str) -> str:
    if not _REMOTE_NAME.fullmatch(value):
        raise ValueError("Remote aliases must contain only letters, digits, dot, dash and underscore")
    return value


def _remote_root(value: str, *, absolute: bool) -> str:
    if not value or any(ord(c) < 32 for c in value) or "\\" in value:
        raise ValueError("Invalid remote store path")
    if ".." in value.split("/") or (absolute and not value.startswith("/")):
        raise ValueError("Remote store path must not traverse its configured root")
    if not absolute and value.startswith("/"):
        raise ValueError("Drive store path must be relative to its configured remote")
    normalized = str(PurePosixPath(value))
    if normalized in ("/", "."):
        raise ValueError("Choose a dedicated non-root artifact store directory")
    return normalized


def _authority(value: str) -> str:
    if not value.strip() or len(value) > 256 or any(ord(c) < 32 for c in value):
        raise ValueError("An explicit, stable storage authority identity is required")
    return value


def _run_transport(argv: list[str], *, stdin: Any = None) -> subprocess.CompletedProcess:
    result = subprocess.run(argv, stdin=stdin, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, check=False)
    if result.returncode:
        # Never print configuration or tokens. Bound the diagnostic output.
        error = result.stderr.decode("utf-8", errors="replace")[-2000:]
        raise RuntimeError(f"Artifact transport failed ({result.returncode}): {error}")
    return result


def _stream_transport(argv: list[str], *, destination: Path | None = None) -> tuple[str, int]:
    """Stream child stdout to a digest and optional staging file; bounded RAM."""
    digest = hashlib.sha256()
    size = 0
    # A temporary stderr file avoids deadlocks and unbounded in-memory diagnostics.
    with tempfile.TemporaryFile() as errors:
        process = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=errors)
        output = None
        created = False
        try:
            if destination is not None:
                no_symlink_ancestors(destination)
                output = destination.open("xb")
                created = True
            assert process.stdout is not None
            while chunk := process.stdout.read(8 * 1024 * 1024):
                digest.update(chunk)
                size += len(chunk)
                if output is not None:
                    output.write(chunk)
            status = process.wait()
            if status:
                errors.seek(0, os.SEEK_END)
                errors.seek(max(0, errors.tell() - 2000))
                raise RuntimeError(f"Artifact stream failed ({status}): "
                                   + errors.read().decode("utf-8", errors="replace"))
            if output is not None:
                output.flush()
                os.fsync(output.fileno())
            return digest.hexdigest(), size
        except BaseException:
            process.kill()
            process.wait()
            if output is not None:
                output.close()
                output = None
            if destination is not None and created:
                destination.unlink(missing_ok=True)
            raise
        finally:
            if process.stdout is not None:
                process.stdout.close()
            if output is not None:
                output.close()


class SSHStore:
    """Private SSH-config alias and root; requires remote Python 3.8 or newer."""

    def __init__(self, alias: str, root: str, *, name: str, authority: str):
        self.alias = _remote_name(alias)
        self.root = _remote_root(root, absolute=True)
        self.name = name
        self.authority = _authority(authority)
        self.failure_domain = "ssh-authority:" + self.authority
        self.locator = f"ssh://{self.alias}{self.root}"
        self.store_id = hashlib.sha256(canonical_json({
            "type": "ssh", "authority": self.authority, "root": self.root,
        })).hexdigest()

    def _command(self, operation: str, sha256: str, size: int) -> list[str]:
        check_sha256(sha256)
        if size < 0 or operation not in ("put", "verify", "fetch"):
            raise ValueError("Invalid artifact operation")
        command = shlex.join(["python3", "-c", _SSH_RECEIVER, self.root,
                              sha256, str(size), operation])
        return ["ssh", "-T", "-oBatchMode=yes", "-oStrictHostKeyChecking=yes", "-oConnectTimeout=15", self.alias, command]

    def put(self, source: Path, sha256: str, size: int) -> None:
        if hash_file(source) != (sha256, size):
            raise ValueError("Source differs from artifact manifest")
        before = file_identity(source.lstat())
        with source.open("rb") as stream:
            if file_identity(os.fstat(stream.fileno())) != before:
                raise RuntimeError("Source changed before upload")
            result = _run_transport(self._command("put", sha256, size), stdin=stream)
        if file_identity(source.lstat()) != before:
            raise RuntimeError("Source changed during upload")
        receipt = json.loads(result.stdout)
        if (receipt.get("sha256_readback"), receipt.get("size_bytes_readback")) != (sha256, size):
            raise ValueError("SSH upload readback mismatch")

    def verify(self, sha256: str, size: int) -> dict[str, Any]:
        result = _run_transport(self._command("verify", sha256, size))
        receipt = json.loads(result.stdout)
        if (receipt.get("sha256_readback"), receipt.get("size_bytes_readback")) != (sha256, size):
            raise ValueError("SSH readback mismatch")
        return receipt

    def fetch(self, sha256: str, size: int, destination: Path) -> None:
        actual = _stream_transport(self._command("fetch", sha256, size), destination=destination)
        if actual != (sha256, size):
            destination.unlink(missing_ok=True)
            raise ValueError("SSH fetch readback mismatch")


class RcloneStore:
    """Google Drive through a preauthenticated private rclone remote.

    account_id is a stable private account/shared-drive authority label. Aliases
    for the same account must use the same label. No rclone credentials are read
    or written here. Publication retains failed staging uploads for diagnosis.
    """
    FLAGS = ["--retries=1", "--low-level-retries=1", "--contimeout=30s", "--timeout=5m"]

    def __init__(self, remote: str, root: str, *, name: str, account_id: str,
                 config: Path | str | None = None):
        self.remote = _remote_name(remote)
        self.root = _remote_root(root, absolute=False)
        self.name = name
        self.account_id = _authority(account_id)
        self.config = Path(config).absolute() if config else None
        self.failure_domain = "google-drive:" + self.account_id
        self.locator = f"drive://{self.remote}/{self.root}"
        self.store_id = hashlib.sha256(canonical_json({
            "type": "google-drive", "authority": self.account_id, "root": self.root,
        })).hexdigest()
        self._validated = False

    def _command(self, operation: str, *args: str) -> list[str]:
        command = ["rclone", operation, *args, *self.FLAGS]
        if self.config is not None:
            command += ["--config", str(self.config)]
        return command

    def _validate_remote(self) -> None:
        if self._validated:
            return
        result = _run_transport(self._command("listremotes", "--long"))
        types = {}
        for line in result.stdout.decode().splitlines():
            pieces = line.split()
            if len(pieces) == 2:
                types[pieces[0].rstrip(":")] = pieces[1]
        if types.get(self.remote) != "drive":
            raise ValueError("Drive store requires an existing rclone remote of type 'drive'")
        self._validated = True

    def _object(self, sha256: str) -> str:
        check_sha256(sha256)
        return f"{self.remote}:{self.root}/sha256/{sha256[:2]}/{sha256}"

    def _exists(self, sha256: str) -> bool:
        target = self._object(sha256)
        result = subprocess.run(self._command("lsjson", target.rsplit("/", 1)[0], "--files-only"),
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        if result.returncode in (3, 4):  # rclone directory/file not found
            return False
        if result.returncode:
            raise RuntimeError(f"Drive object listing failed ({result.returncode})")
        items = json.loads(result.stdout)
        matches = [item for item in items if item.get("Name") == sha256]
        if len(matches) > 1:
            raise ValueError("Ambiguous duplicate Drive object names; manual reconciliation required")
        return bool(matches)

    def _readback(self, location: str) -> tuple[str, int]:
        return _stream_transport(self._command("cat", location))

    def put(self, source: Path, sha256: str, size: int) -> None:
        self._validate_remote()
        if hash_file(source) != (sha256, size):
            raise ValueError("Source differs from artifact manifest")
        if self._exists(sha256):
            self.verify(sha256, size)
            return
        before = file_identity(source.lstat())
        staging = f"{self.remote}:{self.root}/.staging/{sha256}-{uuid.uuid4().hex}"
        target = self._object(sha256)
        _run_transport(self._command("copyto", str(source.absolute()), staging, "--immutable"))
        if file_identity(source.lstat()) != before or self._readback(staging) != (sha256, size):
            raise ValueError("Drive staging upload failed source/readback verification")
        if self._exists(sha256):
            # Another master may have published while this upload was in flight.
            self.verify(sha256, size)
            return
        # Drive publishes an already complete object by rename. A concurrent writer
        # must never overwrite an existing object; duplicate names are rejected below.
        _run_transport(self._command("moveto", staging, target, "--immutable", "--ignore-existing"))
        self.verify(sha256, size)

    def verify(self, sha256: str, size: int) -> dict[str, Any]:
        self._validate_remote()
        if not self._exists(sha256):
            raise FileNotFoundError(self._object(sha256))
        actual = self._readback(self._object(sha256))
        if actual != (sha256, size):
            raise ValueError("Drive full readback mismatch")
        return {"sha256_readback": actual[0], "size_bytes_readback": actual[1]}

    def fetch(self, sha256: str, size: int, destination: Path) -> None:
        self._validate_remote()
        if not self._exists(sha256):
            raise FileNotFoundError(self._object(sha256))
        actual = _stream_transport(self._command("cat", self._object(sha256)), destination=destination)
        if actual != (sha256, size):
            destination.unlink(missing_ok=True)
            raise ValueError("Drive fetch readback mismatch")


def store_from_spec(specification: str, config: dict[str, Any] | None = None) -> ArtifactStore:
    """Parse NAME=PATH/URI; private config supplies storage authority identities."""
    if "=" not in specification:
        raise ValueError("Store specification requires NAME=PATH_OR_URI")
    name, location = specification.split("=", 1)
    _remote_name(name)
    settings = (config or {}).get("stores", {}).get(name, {})
    if not isinstance(settings, dict):
        raise ValueError("Store configuration must be an object")
    if location.startswith(("ssh://", "drive://")):
        parsed = urlsplit(location)
        if parsed.query or parsed.fragment or parsed.username or parsed.password or parsed.port:
            raise ValueError("Store URI accepts an alias and path only")
        alias = _remote_name(parsed.netloc)
        if parsed.scheme == "ssh":
            return SSHStore(alias, parsed.path, name=name, authority=settings.get("authority", ""))
        return RcloneStore(alias, parsed.path.lstrip("/"), name=name,
                           account_id=settings.get("account_id", ""), config=settings.get("rclone_config"))
    if "://" in location or not location:
        raise ValueError("Unsupported or empty store location")
    return LocalStore(location, name=name)


def verify_store(catalog: Catalog, sha256: str, store: ArtifactStore) -> dict[str, Any]:
    artifact = catalog.manifest(sha256)
    if not store.store_id or not store.failure_domain:
        raise ValueError("Store identity and independent failure domain are required")
    readback = store.verify(sha256, artifact["size_bytes"])
    if (readback.get("sha256_readback"), readback.get("size_bytes_readback")) != (
        sha256, artifact["size_bytes"]
    ):
        raise ValueError("Store adapter returned an invalid readback receipt")
    receipt = {
        "schema_version": SCHEMA_VERSION, "artifact_sha256": sha256,
        "size_bytes": artifact["size_bytes"], "store_id": store.store_id,
        "failure_domain": store.failure_domain, "locator": store.locator,
        "verified_unix": time.time(), "verification": "full_readback", **readback,
    }
    receipt_id = hashlib.sha256(canonical_json(receipt)).hexdigest()
    atomic_json(catalog.root / "receipts" / sha256 / f"{receipt_id}.json", receipt, immutable=True)
    return {**receipt, "receipt_id": receipt_id}


def mirror(catalog: Catalog, sha256: str, source: Path | str,
           stores: list[ArtifactStore]) -> list[dict[str, Any]]:
    artifact = catalog.manifest(sha256)
    source = Path(source)
    if hash_file(source) != (sha256, artifact["size_bytes"]):
        raise ValueError("Source no longer matches its catalog identity")
    receipts = []
    for store in stores:
        store.put(source, sha256, artifact["size_bytes"])
        receipts.append(verify_store(catalog, sha256, store))
    return receipts


def _processes() -> Iterator[Path]:
    return Path("/proc").iterdir()


def open_users(path: Path) -> list[str]:
    """Linux open/mapped-file check for the cache owner; fail closed on denied reads.

    The cache is private (0700). Administrative processes can bypass all user
    filesystem controls and must not be directed at this cache concurrently.
    Worker integrations must hold cache.lease() through all dataset use; process
    scanning is an additional safeguard, not a replacement for that lease.
    """
    if not Path("/proc/self/fd").is_dir():
        raise RuntimeError("Safe eviction requires Linux /proc inspection")
    target = path.stat()
    users = []
    for process in _processes():
        if not process.name.isdigit():
            continue
        try:
            if process.stat().st_uid != os.getuid():
                continue
            for fd in (process / "fd").iterdir():
                try:
                    st = fd.stat()
                except FileNotFoundError:
                    continue
                if (st.st_dev, st.st_ino) == (target.st_dev, target.st_ino):
                    users.append(f"pid={process.name},fd={fd.name}")
            for line in (process / "maps").read_text().splitlines():
                fields = line.split(None, 5)
                if len(fields) >= 5:
                    major, minor = fields[3].split(":")
                    if (int(fields[4]), int(major, 16), int(minor, 16)) == (
                        target.st_ino, os.major(target.st_dev), os.minor(target.st_dev)
                    ):
                        users.append(f"pid={process.name},mapped")
        except (FileNotFoundError, ProcessLookupError):
            continue
        except PermissionError as error:
            raise RuntimeError(f"Cannot verify open files for own process {process.name}") from error
    return users


class ManagedCache:
    def __init__(self, root: Path | str):
        self.root = Path(root).absolute()
        private_directory(self.root)
        atomic_json(self.root / "cache.json", {
            "schema_version": SCHEMA_VERSION, "type": "fourier-managed-cache",
            "owner_uid": os.getuid(),
        }, immutable=True)

    @contextmanager
    def _lock(self, sha256: str, *, exclusive: bool) -> Iterator[None]:
        check_sha256(sha256)
        locks = self.root / "locks"
        no_symlink_ancestors(locks)
        locks.mkdir(exist_ok=True)
        lock_path = locks / f"{sha256}.lock"
        no_symlink_ancestors(lock_path)
        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0), 0o600)
        try:
            try:
                fcntl.flock(fd, (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH) | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError("Artifact has an active lease or mutation") from error
            yield
        finally:
            os.close(fd)

    @contextmanager
    def lease(self, sha256: str) -> Iterator[Path]:
        """All worker jobs hold a shared lease for their complete use of this file."""
        with self._lock(sha256, exclusive=False):
            path = content_path(self.root, sha256)
            if not path.is_file():
                raise FileNotFoundError(path)
            yield path

    def fetch(self, catalog: Catalog, sha256: str, store: ArtifactStore) -> Path:
        artifact = catalog.manifest(sha256)
        path = content_path(self.root, sha256)
        with self._lock(sha256, exclusive=True):
            if path.exists():
                if hash_file(path) != (sha256, artifact["size_bytes"]):
                    raise ValueError("Managed cache object is corrupt")
                return path
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.parent / f".fetch-{uuid.uuid4().hex}"
            try:
                store.fetch(sha256, artifact["size_bytes"], temporary)
                if hash_file(temporary) != (sha256, artifact["size_bytes"]):
                    raise ValueError("Fetched content failed full readback verification")
                os.link(temporary, path)
                fsync_directory(path.parent)
            finally:
                temporary.unlink(missing_ok=True)
            st = path.lstat()
            atomic_json(self.root / "entries" / f"{sha256}.json", {
                "sha256": sha256, "size_bytes": st.st_size,
                "device": st.st_dev, "inode": st.st_ino,
                "acquired_from": store.store_id,
            })
        return path

    def evict(self, catalog: Catalog, sha256: str,
              stores: list[ArtifactStore]) -> dict[str, Any]:
        """Explicitly remove one verified, unleased cache object; never an original."""
        if len({store.store_id for store in stores}) < 2 or len({store.failure_domain for store in stores}) < 2:
            raise ValueError("Eviction requires two independent stores, not two folders on one disk")
        path = content_path(self.root, sha256)
        artifact = catalog.manifest(sha256)
        with self._lock(sha256, exclusive=True):
            no_symlink_ancestors(path)
            entry = json.loads((self.root / "entries" / f"{sha256}.json").read_text())
            st = path.lstat()
            if (entry.get("device"), entry.get("inode"), entry.get("sha256")) != (
                st.st_dev, st.st_ino, sha256
            ) or st.st_nlink != 1:
                raise ValueError("Cache ownership identity changed or file has extra hard links")
            if hash_file(path) != (sha256, artifact["size_bytes"]):
                raise ValueError("Cache content changed; refusing eviction")
            holders = open_users(path)
            if holders:
                raise RuntimeError(f"Cache object is in use: {holders}")
            # Fresh full readback from BOTH stores is compulsory for each eviction.
            receipts = [verify_store(catalog, sha256, store) for store in stores]
            if file_identity(path.lstat()) != file_identity(st) or open_users(path):
                raise RuntimeError("Cache object changed or became active during mirror verification")
            result = {"schema_version": SCHEMA_VERSION, "sha256": sha256,
                      "size_bytes": st.st_size, "cache_path": str(path),
                      "receipts": [receipt["receipt_id"] for receipt in receipts],
                      "verified_unix": time.time()}
            # Intent survives an interruption between unlink and completed receipt.
            intent_id = hashlib.sha256(canonical_json(result)).hexdigest()
            atomic_json(catalog.root / "evictions" / f"{intent_id}.intent.json", result, immutable=True)
            path.unlink()
            fsync_directory(path.parent)
            atomic_json(catalog.root / "evictions" / f"{intent_id}.completed.json", result, immutable=True)
            return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", required=True, type=Path)
    parser.add_argument("--store-config", type=Path, help="Private JSON storage authority/config paths")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("mirror", "verify", "fetch", "evict", "run"):
        command = commands.add_parser(name)
        command.add_argument("--sha256", required=True)
        if name != "run":
            command.add_argument("--store", required=True, action="append", metavar="NAME=PATH_OR_URI")
        if name == "mirror":
            command.add_argument("--source", required=True, type=Path)
        if name in ("fetch", "evict", "run"):
            command.add_argument("--cache", required=True, type=Path)
        if name == "run":
            command.add_argument("program", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    catalog = Catalog(args.catalog)
    configuration = json.loads(args.store_config.read_text()) if args.store_config else {}
    try:
        stores = [store_from_spec(specification, configuration)
                  for specification in getattr(args, "store", [])]
    except ValueError as error:
        parser.error(str(error))
    if args.command == "mirror":
        output = mirror(catalog, args.sha256, args.source, stores)
    elif args.command == "verify":
        output = [verify_store(catalog, args.sha256, store) for store in stores]
    elif args.command == "fetch":
        if len(stores) != 1:
            parser.error("Fetch selects exactly one source store; retries are explicit")
        output = {"path": str(ManagedCache(args.cache).fetch(catalog, args.sha256, stores[0]))}
    elif args.command == "evict":
        output = ManagedCache(args.cache).evict(catalog, args.sha256, stores)
    else:
        program = args.program[1:] if args.program[:1] == ["--"] else args.program
        if not program:
            parser.error("Run requires a command after --")
        with ManagedCache(args.cache).lease(args.sha256) as path:
            env = os.environ.copy()
            env["FOURIER_ARTIFACT_PATH"] = str(path)
            raise SystemExit(subprocess.run(program, env=env, check=False).returncode)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
