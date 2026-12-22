"""공개 EXAONE의 고정 리비전에 필요한 파일을 준비하고 벤치와 같은 방식으로 확인한다."""
import argparse
import errno
import json
import os
from pathlib import Path
import ssl
import stat
import sys

MODEL_ID = "LGAI-EXAONE/EXAONE-4.0-32B-AWQ"
REVISION = "1ce84bc0d0ea5a18e49b163584214cf5b74f34d2"
ENDPOINT = "https://huggingface.co"
# 공식 리비전의 공개 메타데이터. 일반 파일은 Git blob SHA-1, 가중치는 LFS SHA-256.
FILES = {
    "chat_template.jinja": (5487, "89d7714530293ef337135a35d6a6ab9bf6015b0f"),
    "config.json": (2621, "4b3843465840d478b97f025f4c01507c0ccb3ff6"),
    "generation_config.json": (191, "03defc92e3005d13764772af24c69ca6eb080d8f"),
    "merges.txt": (1219196, "ed11ef1d7af53e8b9f299b56525e90c7c9ec7c87"),
    "model-00001-of-00004.safetensors": (4996461560, "c6567703ebb3c6d311132a0c44fb33e67057ac89fd938e4b689fbcb6df2aa29d"),
    "model-00002-of-00004.safetensors": (4953098840, "2f07f93946f29ba9bb75ce5b6f2a3278a183e5672c80b5af056c6547ec2bfa58"),
    "model-00003-of-00004.safetensors": (4953098832, "139722d2c4e4976151c2287ad82dcad5356569c993b27472fb8c28de5909ab24"),
    "model-00004-of-00004.safetensors": (3277581040, "582d75f9a5dcec5cfe0bd55c1993e0e41c53877b5b4d138d41f216d21e54ea1f"),
    "model.safetensors.index.json": (132301, "7cada42076fa7be8b96131f50149e6fcf19a01f7"),
    "special_tokens_map.json": (6704, "4e92e0e205018f000b7cf8ae2ab92ec62de811df"),
    "tokenizer.json": (7909232, "3b4d84cb2fdfab1de56081eb84d776e18a15254d"),
    "tokenizer_config.json": (70315, "42090602ce61d7fbad5ca4d8dde0393b7d6a7a07"),
    "vocab.json": (1934190, "4e7b927b9fd328a662c36b9128d0716fe685288d"),
}


class CacheIssue(ValueError):
    def __init__(self, code):
        self.code = code
        super().__init__(code)


def cache_root():
    from huggingface_hub.constants import HF_HUB_CACHE
    return Path(HF_HUB_CACHE).expanduser().absolute()


def cached_snapshot(cache=None, files=None):
    root = cache_root() if cache is None else Path(cache)
    snapshot = root / ("models--" + MODEL_ID.replace("/", "--")) / "snapshots" / REVISION
    try:
        if not stat.S_ISDIR(snapshot.stat().st_mode):
            raise CacheIssue("PINNED_SNAPSHOT_MISSING")
    except FileNotFoundError as error:
        raise CacheIssue("PINNED_SNAPSHOT_MISSING") from error
    for name, (size, _) in (FILES if files is None else files).items():
        try:
            info = (snapshot / name).stat()
        except FileNotFoundError as error:
            raise CacheIssue("PINNED_FILES_INCOMPLETE") from error
        if not stat.S_ISREG(info.st_mode) or info.st_size != size:
            raise CacheIssue("PINNED_FILE_SIZE_MISMATCH")
    return snapshot


def error_code(error):
    chain = []
    while error is not None and id(error) not in {id(e) for e in chain}:
        chain.append(error)
        error = error.__cause__ or error.__context__
    for exc in chain:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        if status in (401, 403):
            return "HUB_ACCESS_DENIED"
        if status == 404:
            return "PINNED_PUBLIC_RESOURCE_NOT_FOUND"
        if status == 429:
            return "HUB_RATE_LIMITED"
        if isinstance(status, int) and status >= 500:
            return "HUB_SERVICE_ERROR"
        if isinstance(exc, OSError):
            if exc.errno in (errno.ENOSPC, getattr(errno, "EDQUOT", -1)):
                return "CACHE_DISK_FULL"
            if exc.errno in (errno.EACCES, errno.EPERM, errno.EROFS):
                return "CACHE_PERMISSION_DENIED"
        if isinstance(exc, ssl.SSLError) or "ssl" in type(exc).__name__.lower():
            return "HUB_TLS_ERROR"
        if isinstance(exc, ImportError):
            return "CACHE_DEPENDENCY_UNAVAILABLE"
    for exc in chain:
        label = type(exc).__name__.lower()
        if "timeout" in label:
            return "HUB_TIMEOUT"
        if "proxy" in label:
            return "HUB_PROXY_ERROR"
        if isinstance(exc, ConnectionError) or any(k in label for k in ("connect", "offline", "localentrynotfound")):
            return "HUB_CONNECTION_UNAVAILABLE"
    return "CACHE_OPERATION_FAILED"


def prepare(cache, source=None):
    try:
        cached_snapshot(cache)
        return "EXISTING_PINNED_CACHE"
    except CacheIssue as exc:
        if exc.code == "PINNED_FILE_SIZE_MISMATCH":
            raise
    if source is not None:
        from reuse_public_snapshot import import_verified
        try:
            import_verified(source, cache, FILES, MODEL_ID, REVISION)
        except ValueError as exc:
            # 도우미가 반환한 고정 상태명만 공유한다.
            code = str(exc)
            raise CacheIssue(code if code.isascii() and code.replace("_", "").isalpha()
                             and code.isupper() else "LOCAL_MODEL_IMPORT_FAILED") from exc
        method = "VERIFIED_LOCAL_MODEL"
    else:
        from huggingface_hub import hf_hub_download
        snapshot = cache / ("models--" + MODEL_ID.replace("/", "--")) / "snapshots" / REVISION
        emit("PREPARING_PINNED_PUBLIC_MODEL")
        for name, (size, _) in FILES.items():
            candidate = snapshot / name
            if candidate.is_file() and candidate.stat().st_size == size:
                continue
            if candidate.exists():
                raise CacheIssue("PINNED_FILE_SIZE_MISMATCH")
            hf_hub_download(repo_id=MODEL_ID, revision=REVISION, filename=name, endpoint=ENDPOINT,
                            cache_dir=str(cache), token=False)
        method = "PUBLIC_HUB"
    cached_snapshot(cache)
    return method


def emit(status, **details):
    print("[exaone.cache] " + json.dumps({"status": status, **details}), flush=True)


def main():
    parser = argparse.ArgumentParser()
    op = parser.add_mutually_exclusive_group(required=True)
    op.add_argument("--repair", action="store_true")
    op.add_argument("--check", action="store_true")
    parser.add_argument("--from-model-dir", type=Path)
    args = parser.parse_args()
    if args.from_model_dir and not args.repair:
        parser.error("--from-model-dir requires --repair")
    online = args.repair and args.from_model_dir is None
    os.environ["HF_HUB_OFFLINE"] = "0" if online else "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    try:
        cache = cache_root()
        if args.check:
            cached_snapshot(cache)
            method = "OFFLINE_CHECK"
        else:
            method = prepare(cache, args.from_model_dir)
        emit("CACHE_READY_FOR_BENCH", source=method)
    except Exception as exc:
        emit("FAILED", code=exc.code if isinstance(exc, CacheIssue) else error_code(exc))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
