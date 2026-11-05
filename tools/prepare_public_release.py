"""허용 목록의 코드·문서만 검사하고 선택적으로 ZIP으로 묶는다.

자료 폴더나 Git 이력을 탐색하지 않는다. 프로젝트 모듈을 import하지 않는다.
--archive를 지정하지 않으면 파일 생성 없이 검사만 한다.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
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
    "THIRD_PARTY_NOTICES.md", "LICENSE", "CITATION.cff", "run.py",
}
CODE_DIRS = {"src", "configs", "tools", "examples", "tests", "docs"}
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
    elif path.parts[0] not in CODE_DIRS or path.suffix not in SUFFIXES:
        raise ReleaseError("UNAPPROVED_FILE_TYPE")


def require_plain_path(path: Path):
    metadata = path.lstat()
    # Python 3.11에도 적용: Windows junction과 기타 reparse point도 제외한다.
    if (stat.S_ISLNK(metadata.st_mode)
            or getattr(metadata, "st_file_attributes", 0) & 0x400):
        raise ReleaseError("LINKED_SOURCE_NOT_ALLOWED")
    return metadata


def _read_source(root: Path, name: str) -> bytes:
    validate_name(name)  # 경로 허용 여부를 파일 검사보다 먼저 판정한다.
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
    # 전체 목록을 먼저 검사한다. 거절된 경로의 존재 여부도 확인하지 않는다.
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
            compile(tree, name, "exec")  # 실행하지 않는다.
        elif name.endswith(".toml"):
            tomllib.loads(text)
        payload[name] = content
    return payload


def write_archive(payload: dict[str, bytes], target: Path, root: Path) -> str:
    for name in payload:
        validate_name(name)
    if target.suffix.lower() != ".zip":
        raise ReleaseError("ZIP_SUFFIX_REQUIRED")
    target = Path(os.path.abspath(target))
    root = Path(os.path.abspath(root))
    # ..를 정규화하고 출력 부모의 symlink/junction 우회도 거절한다.
    for parent in reversed(target.parents):
        require_plain_path(parent)
    if target.is_relative_to(root):
        raise ReleaseError("ARCHIVE_MUST_BE_OUTSIDE_SOURCE_PACKAGE")
    # x 모드: 기존 파일을 덮어쓰지 않는다. 자료 폴더를 순회하지 않는다.
    with target.open("xb") as raw:
        with zipfile.ZipFile(raw, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for name, content in payload.items():
                info = zipfile.ZipInfo("eras-public-code/" + name, (2026, 11, 4, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o100644 << 16
                archive.writestr(info, content)
    # 방금 만든 코드 전용 ZIP만 해시한다. 연구 산출물은 읽지 않는다.
    return hashlib.sha256(target.read_bytes()).hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="새 코드 ZIP 경로; 생략하면 검사만")
    args = parser.parse_args(argv)
    try:
        payload = collect_sources(ROOT)
        print(f"[release] status=SOURCE_CHECK_PASS files={len(payload)} patient_data=NOT_ACCESSED")
        print("[release] scope=ALLOWLIST_ONLY privacy_certification=NOT_CLAIMED git_publish=NOT_RUN")
        if args.archive is not None:
            digest = write_archive(payload, args.archive, ROOT)
            print(f"[release] archive=CREATED sha256={digest}")
    except (ReleaseError, OSError, UnicodeError, SyntaxError, ValueError) as error:
        # 소스에 기록한 고정 오류만 표시한다. OS 예외 내용은 숨긴다.
        code = str(error) if isinstance(error, ReleaseError) else type(error).__name__
        print(f"[release] status=INCOMPLETE code={code}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
