"""연구자 실행 전용: 완료된 Stage3 Test의 추가 임상 집계 진입점."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import sys
import time


DEFAULT_ROOT = str(Path(__file__).resolve().parents[2])


class ClinicalCommandError(ValueError):
    """명령 오류에 환자 정보나 원자료 경로 내용을 담지 않는다."""


def _require(condition, code):
    if not condition:
        raise ClinicalCommandError(code)


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(
        description="완료된 Stage3 Test 저장 확률 재사용 — 새 학습·추론 없음")
    parser.add_argument("--root", default=DEFAULT_ROOT)
    parser.add_argument("--test-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--thresholds", type=float, nargs="+", default=None,
                        help="연구자가 명시한 실패 위험 임계값. 생략 시 임계값 분석 없음")
    parser.add_argument("--threshold-role", choices=("previously_fixed", "exploratory"),
                        default=None, help="임계값을 주면 지정해야 함. Test 최적화는 수행하지 않음")
    return parser.parse_args(argv)


def validate_threshold_arguments(thresholds, role):
    """기본 0.5를 만들거나 Test 결과로 임계값을 선택하지 않는다."""
    if thresholds is None:
        _require(role is None, "THRESHOLD_ROLE_WITHOUT_THRESHOLDS")
        return None, None
    _require(isinstance(thresholds, (list, tuple)) and len(thresholds) > 0,
             "THRESHOLDS_INVALID")
    _require(role in {"previously_fixed", "exploratory"}, "THRESHOLD_ROLE_REQUIRED")
    _require(all(type(value) in {int, float} and math.isfinite(value)
                 and 0 < value < 1 for value in thresholds), "THRESHOLDS_INVALID")
    values = [float(value) for value in thresholds]
    _require(len(set(values)) == len(values), "DUPLICATE_THRESHOLDS")
    return values, role


def _project_path(value, root, default):
    path = Path(default) if value is None else Path(value)
    return (path if path.is_absolute() else root / path).resolve()


def _set_code_paths(root):
    here = Path(__file__).resolve().parent
    paths = (here, root / "src/stage3_test_20261017",
             root / "src/stage3_validation_20261017",
             root / "src/stage3_resumable_20261016", root / "src")
    for path in paths:
        value = str(path)
        while value in sys.path:
            sys.path.remove(value)
    sys.path[:0] = [str(path) for path in paths]


def _protect_output(output, *, root, test_dir):
    protected = (test_dir, root / "data", root / "outputs/stage3_validation_20261017",
                 root / "outputs/stage3_fusion_resumable_v1")
    for directory in protected:
        directory = directory.resolve()
        _require(output != directory and directory not in output.parents
                 and output not in directory.parents, "OUTPUT_OVERLAPS_EXISTING_ARTIFACTS")
    _require(not output.exists(), "OUTPUT_DIRECTORY_ALREADY_EXISTS")


def _progress_reporter():
    started = time.monotonic()
    allowed = {"stage", "folds", "episodes", "training", "inference", "tokenizer",
               "completed", "total", "replicates", "comparison", "group", "pod"}
    def report(value):
        # callback은 집계 진행 전용. 임의 객체·환자 배열·원문은 출력하지 않는다.
        clean = {key: item for key, item in value.items()
                 if key in allowed and (item is None or type(item) in {str, int, float, bool})}
        clean["elapsed_seconds"] = round(time.monotonic() - started, 1)
        print("[stage3.clinical.progress] " + json.dumps(clean, ensure_ascii=False), flush=True)
    return report


def _check_plot_dependency():
    """자료를 읽기 전에 그림 의존성이 준비됐는지 확인한다."""
    try:
        import matplotlib
        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot  # noqa: F401
    except ImportError:
        raise ClinicalCommandError("MATPLOTLIB_REQUIRED") from None


def main(argv=None):
    args = parse_arguments(argv)
    try:
        thresholds, role = validate_threshold_arguments(args.thresholds, args.threshold_role)
        root = Path(args.root).resolve()
        test_dir = _project_path(args.test_dir, root, "outputs/stage3_test_20261017")
        output_dir = _project_path(args.output_dir, root, "outputs/stage3_clinical_metrics_20261022")
        _protect_output(output_dir, root=root, test_dir=test_dir)
        _set_code_paths(root)
        _check_plot_dependency()
        from clinical_source import load_completed_test
        import clinical_metrics
        progress = _progress_reporter()
        loaded = load_completed_test(root, test_dir, progress=progress)
        report = clinical_metrics.build_report(
            loaded.episodes, loaded.labels_failure, loaded.predictions,
            existing_report=loaded.existing_report, thresholds=thresholds,
            threshold_role=role, replicates=2000, seed=20260830, progress=progress,
        )
        # 원래 결과를 덮어쓰지 않는다. writer도 exclusive 생성 규칙을 지켜야 한다.
        _protect_output(output_dir, root=root, test_dir=test_dir)
        clinical_metrics.write_outputs(report, output_dir)
        print("[stage3.clinical] status=CLINICAL_METRICS_COMPLETE training=NOT_RUN "
              "inference=NOT_RUN output=" + str(output_dir), flush=True)
        return 0
    except KeyboardInterrupt:
        print("[stage3.clinical] status=INTERRUPTED training=NOT_RUN inference=NOT_RUN", flush=True)
        return 130
    except Exception as exc:
        known = {"ClinicalCommandError", "ClinicalSourceError", "ClinicalMetricsError",
                 "TestEnsembleError", "TestSourceError", "ValidationError",
                 "ValidationSourceError", "ExistingTrainSourceError", "PreparationBlocked",
                 "RunCheckpointError", "CheckpointContractError", "TrainingContractError",
                 "ValidationMetricsError", "Stage2TemporalBlocked", "AdmissionWindowError",
                 "ContractError"}
        value = str(exc)
        code = (value if type(exc).__name__ in known
                and re.fullmatch(r"[A-Z][A-Z0-9_]{1,100}", value) else "UNEXPECTED_ERROR")
        print("[stage3.clinical] status=INCOMPLETE code=" + code
              + " error_type=" + type(exc).__name__, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
