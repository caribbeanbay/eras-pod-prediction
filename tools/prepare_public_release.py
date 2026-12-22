"""Check allowlisted source and documentation and optionally create a ZIP archive.

Does not traverse data folders or Git history, or import project modules.
Without --archive, checks the package without creating files.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import sys
import tomllib
import zipfile

ROOT = Path(__file__).resolve().parents[1]
ROOT_FILES = {
    ".gitignore", ".gitattributes", "README.md", "RELEASE_NOTES.md",
    "SOURCE_MANIFEST.txt", "requirements.in", "requirements-synthetic.txt",
    "THIRD_PARTY_NOTICES.md", "LICENSE", "CITATION.cff",
}
CODE_DIRS = {"src", "configs", "tools", "examples", "tests", "docs"}
LAUNCHERS = {"src/multirecord_compare/run.sh", "src/stage3_note_scope/launch.sh"}
SUFFIXES = {".py", ".toml", ".md", ".txt", ".in", ".cff"}
DENIED_PARTS = {
    "data", "outputs", "results", "models", "checkpoints", "logs",
    "notebooks", ".git", ".venv", "__pycache__", "cache", "artifacts",
}
PATTERNS = {
    "PERSONAL_ABSOLUTE_PATH": re.compile(r"(?:[A-Za-z]:[\\/]Users[\\/]|/home/[A-Za-z0-9_.-]+/)"),
    "PRIVATE_KEY": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    "TOKEN": re.compile(r"(?:sk-[A-Za-z0-9]{24,}|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AKIA[A-Z0-9]{16})"),
}


class ReleaseError(ValueError):
    pass


def validate_name(name: str) -> None:
    path = PurePosixPath(name)
    if (not name or "\\" in name or ":" in name or path.is_absolute()
            or str(path) != name or any(p in {".", ".."} for p in path.parts)):
        raise ReleaseError("INVALID_MANIFEST_PATH")
    if any(p.lower() in DENIED_PARTS for p in path.parts):
        raise ReleaseError("FORBIDDEN_MANIFEST_PATH")
    if len(path.parts) == 1:
        if name not in ROOT_FILES:
            raise ReleaseError("UNAPPROVED_ROOT_FILE")
    elif path.parts[0] not in CODE_DIRS or (path.suffix not in SUFFIXES
            and name not in LAUNCHERS and name != "tools/legacy_source_layout.json"):
        raise ReleaseError("UNAPPROVED_FILE_TYPE")


def require_plain_path(path: Path):
    metadata = path.lstat()
    # Also reject Windows junctions and other reparse points on Python 3.11.
    if (stat.S_ISLNK(metadata.st_mode)
            or getattr(metadata, "st_file_attributes", 0) & 0x400):
        raise ReleaseError("LINKED_SOURCE_NOT_ALLOWED")
    return metadata


def _read_source(root: Path, name: str) -> bytes:
    validate_name(name)  # Validate the path allowlist before inspecting the file.
    path = root
    require_plain_path(path)
    for part in PurePosixPath(name).parts:
        path = path / part
        metadata = require_plain_path(path)
    if not stat.S_ISREG(metadata.st_mode):
        raise ReleaseError("MANIFEST_SOURCE_MISSING")
    if metadata.st_size > 4_000_000:
        raise ReleaseError("UNEXPECTED_SOURCE_SIZE")
    return path.read_bytes()


def collect_sources(root: Path) -> dict[str, bytes]:
    manifest = _read_source(root, "SOURCE_MANIFEST.txt").decode("utf-8-sig")
    names = [line.strip() for line in manifest.splitlines()
             if line.strip() and not line.lstrip().startswith("#")]
    if not names or "SOURCE_MANIFEST.txt" not in names:
        raise ReleaseError("INCOMPLETE_MANIFEST")
    if len({n.casefold() for n in names}) != len(names):
        raise ReleaseError("DUPLICATE_MANIFEST_ENTRY")
    # Validate all paths first; do not even check whether rejected paths exist.
    for name in names:
        validate_name(name)
    payload = {}
    for name in sorted(names):
        content = _read_source(root, name)
        text = content.decode("utf-8-sig")
        for category, pattern in PATTERNS.items():
            match = pattern.search(text)
            if match:
                line = text.count("\n", 0, match.start()) + 1
                raise ReleaseError(f"{category}: {name}:{line}")
        if name.endswith(".py"):
            tree = ast.parse(text, filename=name, feature_version=(3, 11))
            compile(tree, name, "exec")  # Do not execute.
        elif name.endswith(".toml"):
            tomllib.loads(text)
        elif name == "tools/legacy_source_layout.json":
            json.loads(text)
        payload[name] = content
    return payload


def write_archive(payload: dict[str, bytes], target: Path, root: Path) -> str:
    for name in payload:
        validate_name(name)
    if target.suffix.lower() != ".zip":
        raise ReleaseError("ZIP_SUFFIX_REQUIRED")
    target = Path(os.path.abspath(target))
    root = Path(os.path.abspath(root))
    # Normalize .. and reject symlink/junction traversal in output parent paths.
    for parent in reversed(target.parents):
        require_plain_path(parent)
    if target.is_relative_to(root):
        raise ReleaseError("ARCHIVE_MUST_BE_OUTSIDE_SOURCE_PACKAGE")
    # Exclusive creation preserves existing files; do not traverse data folders.
    with target.open("xb") as raw:
        with zipfile.ZipFile(raw, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for name, content in payload.items():
                info = zipfile.ZipInfo("eras-public-code/" + name, (2026, 11, 4, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o100644 << 16
                archive.writestr(info, content)
    # Hash only the newly created source-only ZIP; do not read research artifacts.
    return hashlib.sha256(target.read_bytes()).hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Path for a new source ZIP; omit to check only")
    args = parser.parse_args(argv)
    try:
        payload = collect_sources(ROOT)
        print(f"[release] status=SOURCE_CHECK_PASS files={len(payload)} patient_data=NOT_ACCESSED")
        print("[release] scope=ALLOWLIST_ONLY privacy_certification=NOT_CLAIMED git_publish=NOT_RUN")
        if args.archive is not None:
            digest = write_archive(payload, args.archive, ROOT)
            print(f"[release] archive=CREATED sha256={digest}")
    except (ReleaseError, OSError, UnicodeError, SyntaxError, ValueError) as error:
        # Show only fixed local errors; suppress operating-system exception details.
        code = str(error) if isinstance(error, ReleaseError) else type(error).__name__
        print(f"[release] status=INCOMPLETE code={code}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
