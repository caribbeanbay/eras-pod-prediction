"""연구자 실행 전용: 완료된 Stage3 Test의 저장 확률과 동일 입력을 연결한다.

import 시 파일/DB/모델 접근은 없다. 연구자가 명시적으로 실행할 때만 기존
Test 결과와 inference_state를 읽고, 기존 입력 로더·결속 함수를 재사용한다.
새 모델, tokenizer, 학습, 추론, 전처리 fit은 실행하지 않는다.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Callable, Mapping


FINALIZATION = "five_fold_equal_probability_mean"
POPULATION = "2026_0101_0731_temporal_test"
COMPARISONS = ("structured_gru", "nursing_transformer", "late_logistic")


class ClinicalSourceError(ValueError):
    """환자 값 대신 고정된 코드만 전달한다."""


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise ClinicalSourceError(code)


@dataclass(repr=False)
class CompletedTest:
    episodes: Any
    labels_failure: Any
    predictions: Mapping[str, Any]
    existing_report: Mapping[str, Any]


def _normalized_selections(value: Any) -> list[dict]:
    _require(isinstance(value, list) and len(value) == 5
             and all(isinstance(item, dict) for item in value),
             "TEST_SELECTED_EPOCHS_INVALID")
    folds = [item.get("fold") for item in value]
    _require(all(type(fold) is int for fold in folds)
             and set(folds) == set(range(5)), "TEST_SELECTED_EPOCHS_INVALID")
    return sorted(value, key=lambda item: item["fold"])


def validate_completed_contract(report: Any, state: Any) -> dict:
    """메모리의 메타데이터만 비교하는 순수 함수. 합성 입력으로 검사 가능하다."""
    _require(isinstance(report, dict), "TEST_REPORT_INVALID")
    _require(report.get("status") == "STAGE3_TEMPORAL_TEST_COMPLETE",
             "TEST_NOT_COMPLETE")
    _require(report.get("positive_class") == "ERAS_failure",
             "TEST_POSITIVE_CLASS_CHANGED")
    _require(report.get("population") == POPULATION
             and report.get("finalization") == FINALIZATION
             and report.get("primary_comparison") == "late_logistic",
             "TEST_MODEL_CONTRACT_CHANGED")
    _require(type(report.get("ensemble_members")) is int
             and report["ensemble_members"] == 5
             and report.get("fold_weights") == [0.2] * 5,
             "TEST_ENSEMBLE_CONTRACT_CHANGED")
    _require(report.get("training") == "NOT_RUN"
             and report.get("retuning") is False
             and report.get("calibration_refit") is False,
             "TEST_FIXED_MODEL_CONTRACT_CHANGED")
    _require(isinstance(report.get("comparisons"), dict)
             and set(report["comparisons"]) == set(COMPARISONS),
             "TEST_COMPARISON_SET_CHANGED")
    _require(isinstance(state, dict) and isinstance(state.get("binding"), dict),
             "TEST_STATE_INVALID")
    binding = state["binding"]
    _require(type(binding.get("version")) is int and binding["version"] == 1
             and binding.get("population") == POPULATION
             and binding.get("finalization") == FINALIZATION
             and binding.get("primary") == "late_logistic",
             "TEST_STATE_CONTRACT_CHANGED")
    training_binding = binding.get("training_binding")
    _require(isinstance(training_binding, dict)
             and training_binding.get("schema") == "stage3_run_v1"
             and training_binding.get("folds") == list(range(5))
             and isinstance(training_binding.get("config"), dict),
             "TEST_TRAINING_BINDING_INVALID")
    metadata = binding.get("test_metadata")
    _require(isinstance(metadata, dict) and report.get("test_metadata") == metadata,
             "TEST_REPORT_STATE_METADATA_MISMATCH")
    _require(isinstance(binding.get("run_name"), str)
             and bool(binding["run_name"])
             and metadata.get("run_name") == binding["run_name"]
             and binding.get("data_as_of") == "2026-09-15"
             and metadata.get("data_as_of") == binding["data_as_of"]
             and metadata.get("surgery_period") == ["2026-01-01", "2026-07-31"],
             "TEST_TIME_OR_RUN_BINDING_INVALID")
    digest = binding.get("test_digest")
    _require(isinstance(digest, str) and len(digest) == 64
             and all(character in "0123456789abcdef" for character in digest),
             "TEST_INPUT_BINDING_INVALID")
    _require(type(metadata.get("evaluable_episodes")) is int
             and metadata["evaluable_episodes"] > 0,
             "TEST_EPISODE_COUNT_INVALID")
    _require(isinstance(state.get("fold_predictions"), dict)
             and all(type(key) is int for key in state["fold_predictions"])
             and set(state["fold_predictions"]) == set(range(5)),
             "TEST_FIVE_COMPLETED_FOLDS_REQUIRED")
    _require(_normalized_selections(report.get("selected_epochs"))
             == _normalized_selections(state.get("selected_epochs")),
             "TEST_REPORT_STATE_SELECTION_MISMATCH")
    return binding


def _read_report(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise ClinicalSourceError("TEST_REPORT_LOAD_FAILED") from None


def load_completed_test(
    root: Path | str,
    test_dir: Path | str,
    *,
    progress: Callable[[dict], None] | None = None,
    report_loader: Callable | None = None,
    state_loader: Callable | None = None,
    input_loader: Callable | None = None,
    signature: Callable | None = None,
    resume_validator: Callable | None = None,
    probability_mean: Callable | None = None,
) -> CompletedTest:
    """연구자가 실행할 때만 기존 자료를 읽는다. 합성 검사에서는 I/O를 주입한다.

저장 예측에 episode 키/label이 없으므로 기존 load_test_inputs를 호출하여
episode·Registry·간호기록·POD cutoff를 다시 결속한다. 기록은 모델에 넣지
않으며 input_signature 비교 직후 해제한다. 원본 파일은 수정하지 않는다.
"""
    import numpy as np

    root = Path(root)
    test_dir = Path(test_dir)
    _require(root.is_absolute() and test_dir.is_absolute(), "SOURCE_PATH_MUST_BE_ABSOLUTE")
    report = (report_loader or _read_report)(test_dir / "test.json")
    if state_loader is None:
        from p3_stage3_training_checkpoint import load_checkpoint_payload
        state_loader = load_checkpoint_payload
    state = state_loader(test_dir / "inference_state.pt")
    binding = validate_completed_contract(report, state)
    if progress:
        progress({"stage": "COMPLETED_TEST_CONTRACT_CONFIRMED", "folds": 5})
    if input_loader is None:
        from p3_stage3_test_source import load_test_inputs
        input_loader = load_test_inputs
    if signature is None:
        from p3_stage3_run_checkpoint import input_signature
        signature = input_signature
    if resume_validator is None:
        from p3_stage3_test_ensemble import validate_resume_state
        resume_validator = validate_resume_state
    if probability_mean is None:
        from p3_stage3_validate_ensemble import equal_probability_mean
        probability_mean = equal_probability_mean
    if progress:
        progress({"stage": "VERIFY_ORIGINAL_TEST_INPUT_BINDING", "inference": "NOT_RUN"})
    inputs = input_loader(
        binding["training_binding"]["config"], root=root,
        run_name=binding["run_name"], data_as_of=binding["data_as_of"],
    )
    _require(inputs.test_metadata == binding["test_metadata"],
             "TEST_CURRENT_METADATA_CHANGED")
    _require(signature(inputs, inputs.registry) == binding["test_digest"],
             "TEST_CURRENT_INPUT_BINDING_CHANGED")
    episodes = tuple(inputs.episodes)
    _require(len(episodes) == binding["test_metadata"]["evaluable_episodes"],
             "TEST_CURRENT_EPISODE_COUNT_CHANGED")
    complete, selections = resume_validator(state, binding, len(episodes))
    _require(set(complete) == set(range(5)) and len(selections) == 5,
             "TEST_FIVE_COMPLETED_FOLDS_REQUIRED")
    predictions = probability_mean(complete)
    labels = np.asarray([episode.canonical_label for episode in episodes])
    _require(labels.shape == (len(episodes),) and np.isin(labels, [0, 1]).all(),
             "TEST_CANONICAL_LABEL_INVALID")
    labels_failure = 1 - labels.astype(np.int64)
    # 원문과 Registry를 반환하지 않는다. 기존 실행 순서를 바꾸지 않고 해제한다.
    del inputs, complete, state
    if progress:
        progress({"stage": "STORED_FIVE_FOLD_PROBABILITIES_READY",
                  "episodes": len(episodes), "training": "NOT_RUN",
                  "inference": "NOT_RUN", "tokenizer": "NOT_LOADED"})
    return CompletedTest(episodes, labels_failure, predictions, report)
