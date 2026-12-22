"""Install explicitly named public model files into a pinned Hugging Face snapshot."""

import hashlib
import os
import re
import tempfile
from pathlib import Path


class _Refused(ValueError):
    pass


def _fail(code):
    raise _Refused(code)


def _manifest(files, repo_id, revision):
    segment = r"[A-Za-z0-9_-][A-Za-z0-9._-]*"
    if not re.fullmatch(segment + "/" + segment, repo_id) or not re.fullmatch(r"[0-9a-f]{40}", revision):
        _fail("MODEL_IMPORT_MANIFEST_INVALID")
    if not files:
        _fail("MODEL_IMPORT_MANIFEST_INVALID")
    for name, (size, digest) in files.items():
        if not all(re.fullmatch(r"[A-Za-z0-9._-]+", p) and p not in (".", "..") for p in name.split("/")):
            _fail("MODEL_IMPORT_MANIFEST_INVALID")
        if type(size) is not int or size < 0 or not re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", digest):
            _fail("MODEL_IMPORT_MANIFEST_INVALID")


def _digest_file(path, size, digest, output=None):
    if not path.is_file() or path.stat().st_size != size:
        return False
    checksum = hashlib.sha256() if len(digest) == 64 else hashlib.sha1(f"blob {size}\0".encode())
    with path.open("rb") as handle:
        while chunk := handle.read(4 * 1024 * 1024):
            checksum.update(chunk)
            if output is not None:
                output.write(chunk)
    return checksum.hexdigest() == digest


def _directory(path):
    if path.is_symlink() or (path.exists() and not path.is_dir()):
        _fail("EXISTING_PUBLIC_CACHE_CONFLICT")
    path.mkdir(exist_ok=True)
    return path


def _source_file(source, name, folder, digest):
    path = source / name
    if path.parent.resolve() != path.parent:
        _fail("MODEL_DIR_UNSAFE_LINK")
    if path.is_symlink():
        expected = source.parent.parent / "blobs" / digest
        if (source.parent.name != "snapshots" or source.parent.parent.name != folder
                or expected.resolve() != expected or (path.parent / os.readlink(path)).resolve() != expected):
            _fail("MODEL_DIR_UNSAFE_LINK")
        path = expected
    if not path.is_file():
        _fail("MODEL_DIR_MISSING_FILES")
    return path


def _checked_blob(blob, size, digest):
    if blob.is_symlink() or not _digest_file(blob, size, digest):
        _fail("EXISTING_PUBLIC_CACHE_CONFLICT")


def _install_blob(path, blob, size, digest):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=blob.parent, delete=False) as out:
            temporary = Path(out.name)
            if not _digest_file(path, size, digest, out):
                _fail("MODEL_DIR_FILE_MISMATCH")
            out.flush()
            os.fsync(out.fileno())
        try:
            os.link(temporary, blob)
        except FileExistsError:
            _checked_blob(blob, size, digest)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _snapshot_entry(entry, blob, size, digest):
    if entry.is_symlink():
        target = Path(os.path.abspath(entry.parent / os.readlink(entry)))
        if target != blob:
            _fail("EXISTING_PUBLIC_CACHE_CONFLICT")
        return "blob_link"
    if entry.exists():
        if not _digest_file(entry, size, digest):
            _fail("EXISTING_PUBLIC_CACHE_CONFLICT")
        return "file"
    return "missing"


def import_verified(source: Path, cache: Path, files: dict[str, tuple[int, str]], repo_id: str, revision: str) -> None:
    """Materialize official size/hash-verified files, leaving any conflicting entry intact."""
    try:
        _manifest(files, repo_id, revision)
        source = Path(source).resolve()
        if not source.is_dir():
            _fail("MODEL_DIR_NOT_FOUND")
        cache = Path(cache).resolve()
        cache.mkdir(parents=True, exist_ok=True)
        folder = "models--" + repo_id.replace("/", "--")
        repo = _directory(cache / folder)
        blobs = _directory(repo / "blobs")
        snapshot = _directory(_directory(repo / "snapshots") / revision)
        pending = []
        checked_blobs = set()
        for name, (size, digest) in files.items():
            parent = snapshot
            for part in name.split("/")[:-1]:
                parent = _directory(parent / part)
            entry, blob = snapshot / name, blobs / digest
            state = _snapshot_entry(entry, blob, size, digest)
            if state == "file":
                continue
            if digest not in checked_blobs:
                if blob.is_symlink() or blob.exists():
                    _checked_blob(blob, size, digest)
                else:
                    _install_blob(_source_file(source, name, folder, digest), blob, size, digest)
                checked_blobs.add(digest)
            if state == "missing":
                pending.append((entry, blob, size, digest))
        for entry, blob, size, digest in pending:
            try:
                try:
                    entry.symlink_to(os.path.relpath(blob, entry.parent))
                except FileExistsError:
                    raise
                except OSError:
                    os.link(blob, entry)
            except FileExistsError:
                if _snapshot_entry(entry, blob, size, digest) == "missing":
                    _fail("EXISTING_PUBLIC_CACHE_CONFLICT")
    except _Refused:
        raise
    except (TypeError, ValueError, AttributeError):
        raise ValueError("MODEL_IMPORT_MANIFEST_INVALID") from None
    except (OSError, RuntimeError):
        raise ValueError("CACHE_IMPORT_IO_FAILED") from None
