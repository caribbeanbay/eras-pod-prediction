"""Researcher-run tool that reports installed versions of specified packages only.

Does not import project modules, torch, or transformers. Does not inspect patient inputs,
checkpoints, configurations, logs, or caches, and does not create files.
Does not print pip freeze, package URLs, installation paths, environment variables, usernames, or hostnames.
Reports the current environment only; it does not verify the historical training environment.
"""
from __future__ import annotations

import argparse
from importlib.metadata import PackageNotFoundError, version
import json
import platform
import re
import sys
from typing import Callable, Mapping


PACKAGES = (
    "numpy", "pandas", "scipy", "scikit-learn", "torch", "transformers",
    "tokenizers", "huggingface-hub", "safetensors", "matplotlib", "seaborn",
    "lightgbm", "tzdata", "joblib", "threadpoolctl", "packaging",
)
SAFE_VERSION = re.compile(r"[0-9][A-Za-z0-9.!+_-]*\Z")


def installed_versions(reader: Callable[[str], str] = version) -> dict[str, str]:
    """Query versions only for packages in the fixed allowlist."""
    result = {}
    for package in PACKAGES:
        try:
            value = reader(package)
        except PackageNotFoundError:
            result[package] = "NOT_INSTALLED"
        except Exception:
            # Exception messages may include installation paths, so do not print them.
            result[package] = "METADATA_UNAVAILABLE"
        else:
            result[package] = value if isinstance(value, str) and SAFE_VERSION.fullmatch(value) else "VERSION_NOT_PRINTED"
    return result


def build_report(
    reader: Callable[[str], str] = version,
    runtime: Mapping[str, str] | None = None,
) -> dict:
    if runtime is None:
        runtime = {
            "python": ".".join(str(x) for x in sys.version_info[:3]),
            "implementation": platform.python_implementation(),
            "os": platform.system(),
            "architecture": platform.machine(),
        }
    return {
        "status": "CURRENT_ENVIRONMENT_METADATA_ONLY",
        "runtime": dict(runtime),
        "packages": installed_versions(reader),
        "historical_training_environment": "NOT_VERIFIED",
        "full_dependency_lock": "NOT_CREATED",
        "cuda_runtime_and_driver": "NOT_QUERIED",
        "project_modules": "NOT_IMPORTED",
        "patient_data": "NOT_OPENED",
        "checkpoints": "NOT_OPENED",
        "files_written": 0,
    }


def requirements_lines(packages: Mapping[str, str]) -> list[str]:
    lines = [
        "# Snapshot of specified package versions in the current environment; not a full dependency lock.",
        "# The researcher must confirm whether this output comes from the original research environment.",
        "# Verify CUDA builds/drivers and package distribution indexes separately.",
    ]
    for package in PACKAGES:
        value = packages[package]
        if SAFE_VERSION.fullmatch(value):
            lines.append(f"{package}=={value}")
        else:
            lines.append(f"# {package}: {value}")
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--format", choices=("json", "requirements"), default="json")
    args = parser.parse_args()
    report = build_report()
    if args.format == "requirements":
        print("\n".join(requirements_lines(report["packages"])))
    else:
        print("[environment] " + json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
