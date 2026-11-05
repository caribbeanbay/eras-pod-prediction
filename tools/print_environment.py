"""지정 패키지의 설치 버전만 출력하는 연구자용 환경 기록 도구.

프로젝트 모듈, torch 또는 transformers를 import하지 않는다. 환자 입력,
체크포인트, 설정, 로그, 캐시를 조회하지 않고 파일을 생성하지 않는다.
pip freeze, 패키지 출처 URL, 설치 경로, 환경변수, 사용자명, 호스트명은 출력하지 않는다.
실행한 현재 환경의 메타데이터이며 과거 학습 환경을 증명하는 도구가 아니다.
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
    """고정 허용 목록에 해당하는 패키지 버전만 조회한다."""
    result = {}
    for package in PACKAGES:
        try:
            value = reader(package)
        except PackageNotFoundError:
            result[package] = "NOT_INSTALLED"
        except Exception:
            # 예외 메시지에는 설치 경로가 포함될 수 있으므로 출력하지 않는다.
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
        "# 현재 환경의 지정 패키지 버전 스냅샷; 전체 의존성 lock이 아닙니다.",
        "# 원 연구 실행 환경에서 얻은 출력인지 연구자가 확인해야 합니다.",
        "# CUDA 빌드/드라이버 및 패키지 배포 인덱스는 별도로 확인합니다.",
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
