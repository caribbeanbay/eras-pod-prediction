"""Private run files and integrity checks for the frozen-configuration refit."""
import hashlib
import json
import os
from pathlib import Path

TAG = "eras-stage1-stage2-v3.1-reproduced-20260831"
COMMIT = "5ccbc356212763c8bc946a6e44eade7bda5db628"
ATOL = 1e-10


class ContractError(ValueError):
    """Codes are fixed source strings, never input values."""


def check(condition, code):
    if not condition:
        raise ContractError(code)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(path, payload):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)
