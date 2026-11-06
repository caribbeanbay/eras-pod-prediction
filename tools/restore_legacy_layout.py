"""Restore allowlisted source bytes at historical paths without loading research data.

The repository stores implementation files in role-based directories. Historical
entry points and source-signature checks require their original filesystem layout.
This helper restores only the Python/TOML files listed in the source-layout map.
It never overwrites a conflicting file or changes a checkpoint or signature rule.
Importing this module defines standard-library code only.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import tempfile


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "tools/legacy_source_layout.json"
_REPARSE_POINT = 0x400
_RESERVED = {"CON", "PRN", "AUX", "NUL"} | {
    prefix + str(number) for prefix in ("COM", "LPT") for number in range(1, 10)
}


class LayoutError(ValueError):
    """A fixed source-layout error code with no file contents or private paths."""


class _ArgumentParser(argparse.ArgumentParser):
    def error(self, message):
        raise LayoutError("ARGUMENT_INVALID")


@dataclass(frozen=True)
class _Entry:
    source: Path
    target: Path
    payload: bytes
    exists: bool


def _require(condition, code):
    if not condition:
        raise LayoutError(code)


def _is_link(info):
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & _REPARSE_POINT
    )


def _member(root, relative):
    _require(type(relative) is str and bool(relative), "PATH_INVALID")
    _require("\\" not in relative and ":" not in relative, "PATH_INVALID")
    parts = relative.split("/")
    _require(len(parts) >= 2 and parts[0] == "src", "PATH_OUTSIDE_SOURCE_SCOPE")
    _require(all(part and part not in {".", ".."} and
                 re.fullmatch(r"[A-Za-z0-9_.-]+", part) and
                 not part.endswith((".", " ")) and
                 part.split(".")[0].upper() not in _RESERVED
                 for part in parts), "PATH_INVALID")
    parsed = PurePosixPath(relative)
    _require(not parsed.is_absolute() and parsed.suffix in {".py", ".toml"},
             "PATH_OUTSIDE_SOURCE_SCOPE")
    target = root.joinpath(*parts)
    _require(os.path.commonpath((str(root), str(target))) == str(root),
             "PATH_OUTSIDE_ROOT")
    return target


def _check_components(root, path, *, allow_missing=False):
    """Reject symlinks/junctions and non-directory intermediate components."""
    try:
        relative = path.relative_to(root)
    except ValueError:
        raise LayoutError("PATH_OUTSIDE_ROOT") from None
    current = root
    for index, component in enumerate(relative.parts):
        current = current / component
        try:
            info = current.lstat()
        except FileNotFoundError:
            _require(allow_missing, "SOURCE_FILE_MISSING")
            return
        _require(not _is_link(info), "SYMLINK_OR_REPARSE_POINT")
        if index < len(relative.parts) - 1:
            _require(stat.S_ISDIR(info.st_mode), "PARENT_NOT_DIRECTORY")


def _read_regular(root, path, *, limit=None):
    _check_components(root, path)
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(path, flags)
    with os.fdopen(descriptor, "rb") as handle:
        info = os.fstat(handle.fileno())
        _require(stat.S_ISREG(info.st_mode), "SOURCE_NOT_REGULAR_FILE")
        payload = handle.read() if limit is None else handle.read(limit)
    _check_components(root, path)
    return payload


def _target_exists(root, target, payload):
    _check_components(root, target, allow_missing=True)
    try:
        info = target.lstat()
    except FileNotFoundError:
        return False
    _require(not _is_link(info), "SYMLINK_OR_REPARSE_POINT")
    _require(stat.S_ISREG(info.st_mode), "TARGET_CONFLICT")
    _require(_read_regular(root, target, limit=len(payload) + 1) == payload,
             "TARGET_CONFLICT")
    return True


def _load_plan(root):
    manifest_path = root / MANIFEST
    try:
        manifest = json.loads(_read_regular(root, manifest_path).decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError):
        raise LayoutError("MANIFEST_INVALID") from None
    _require(type(manifest) is dict and set(manifest) == {"version", "files"}
             and type(manifest["version"]) is int and manifest["version"] == 1,
             "MANIFEST_INVALID")
    rows = manifest["files"]
    _require(type(rows) is list and bool(rows), "MANIFEST_INVALID")
    sources, targets, parsed = set(), set(), []
    for row in rows:
        _require(type(row) is dict and set(row) == {"legacy_path", "source_path", "sha256"},
                 "MANIFEST_INVALID")
        source = _member(root, row["source_path"])
        target = _member(root, row["legacy_path"])
        digest = row["sha256"]
        _require(type(digest) is str and re.fullmatch(r"[0-9a-f]{64}", digest),
                 "MANIFEST_INVALID")
        source_key, target_key = row["source_path"].casefold(), row["legacy_path"].casefold()
        _require(source_key not in sources and target_key not in targets,
                 "DUPLICATE_LAYOUT_PATH")
        sources.add(source_key)
        targets.add(target_key)
        parsed.append((source, target, digest))
    _require(not sources.intersection(targets), "SOURCE_TARGET_OVERLAP")
    # Validate every source and every destination before creating any directory/file.
    plan = []
    for source, target, digest in parsed:
        payload = _read_regular(root, source)
        _require(hashlib.sha256(payload).hexdigest() == digest, "SOURCE_HASH_MISMATCH")
        exists = _target_exists(root, target, payload)
        plan.append(_Entry(source, target, payload, exists))
    return plan


def _ensure_parent(root, parent):
    current = root
    for component in parent.relative_to(root).parts:
        current = current / component
        try:
            current.mkdir()
        except FileExistsError:
            pass
        info = current.lstat()
        _require(not _is_link(info), "SYMLINK_OR_REPARSE_POINT")
        _require(stat.S_ISDIR(info.st_mode), "PARENT_NOT_DIRECTORY")


def _publish(root, entry):
    """Publish a complete source file exclusively; never replace an existing target."""
    _ensure_parent(root, entry.target.parent)
    if _target_exists(root, entry.target, entry.payload):
        return False
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=".legacy-source-", suffix=".tmp", dir=entry.target.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(entry.payload)
            handle.flush()
            os.fsync(handle.fileno())
        _check_components(root, entry.target, allow_missing=True)
        _check_components(root, temporary)
        try:
            # Windows rename refuses an existing destination; POSIX rename does
            # not, so POSIX uses exclusive hard-link publication instead.
            # https://docs.python.org/3/library/os.html#os.rename
            if os.name == "nt":
                os.rename(temporary, entry.target)
            else:
                os.link(temporary, entry.target)
        except FileExistsError:
            _target_exists(root, entry.target, entry.payload)
            return False
        return True
    finally:
        # Successful Windows rename consumes the temporary path.
        if temporary.exists():
            _check_components(root, temporary)
            temporary.unlink()


def restore_layout(root, check_only=False):
    """Validate source-only mappings and restore missing historical code paths.

    Matching existing files are retained. Any conflicting source destination
    aborts the preflight before writes. A concurrent filesystem change can still
    stop a partially completed restore; already published source files are kept
    and a subsequent run validates them again. No destination is deleted.
    """
    _require(type(check_only) is bool, "ARGUMENT_INVALID")
    root = Path(root).absolute()
    info = root.lstat()
    _require(stat.S_ISDIR(info.st_mode) and not _is_link(info), "ROOT_INVALID")
    plan = _load_plan(root)
    existing = sum(entry.exists for entry in plan)
    missing = len(plan) - existing
    restored = 0
    if not check_only:
        for entry in plan:
            if not entry.exists:
                restored += int(_publish(root, entry))
        # Recheck the exact source bytes at all historical destinations.
        for entry in plan:
            _require(_target_exists(root, entry.target, entry.payload), "RESTORE_INCOMPLETE")
        existing = len(plan) - restored
        missing = 0
    return {
        "status": "SOURCE_LAYOUT_CHECK_PASS" if check_only else "LEGACY_LAYOUT_READY",
        "source_files": len(plan),
        "restored_files": restored,
        "existing_files": existing,
        "missing_files": missing,
        "patient_data": "NOT_ACCESSED",
    }


def main(argv=None):
    parser = _ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT,
                        help="Root of this source-only repository checkout.")
    parser.add_argument("--check-only", action="store_true",
                        help="Check source hashes and historical paths without writing files.")
    try:
        args = parser.parse_args(argv)
        summary = restore_layout(args.root, check_only=args.check_only)
    except LayoutError as error:
        print("[source.layout] " + json.dumps({"status": "INCOMPLETE", "code": str(error)}))
        return 2
    except OSError:
        print("[source.layout] " + json.dumps({"status": "INCOMPLETE", "code": "SOURCE_LAYOUT_IO_ERROR"}))
        return 2
    print("[source.layout] " + json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
