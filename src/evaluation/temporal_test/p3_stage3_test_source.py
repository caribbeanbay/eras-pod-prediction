"""연구자 실행 전용: 기존 2026 Test 입력을 고정 Stage3 앙상블에 연결한다.

import 시 파일/DB/모델 접근이 없다. 기존 Stage1/2 canonical_test 및
select_evaluable를 재사용하며, 대상 제외·전처리 fit·모델 학습·파일 저장은 없다.
로컬 검사는 모든 실제 자료 로더를 합성 구현으로 주입해서만 수행한다.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
import importlib
import json
from pathlib import Path
import re
import tomllib
from typing import Any, Mapping, Sequence


class TestSourceError(ValueError):
    """환자 값 대신 사전 정의 코드만 포함하는 입력 연결 오류."""


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise TestSourceError(code)


@dataclass(frozen=True, repr=False)
class TestEpisode:
    patient: str
    surgery_date: date
    surgery_group: str
    canonical_label: int
    admission_date: date
    discharge_date: date
    outcome_version: str
    role: str = "temporal_test"
    inner_fold: int = -1
    eligible: bool = True

    @property
    def key(self) -> str:
        return self.patient + "|" + self.surgery_date.isoformat()


@dataclass(repr=False)
class TestInput:
    episodes: Sequence[TestEpisode]
    registry: Any
    notes: Sequence[Any]
    event_cutoffs: Mapping[str, Mapping[int, datetime]]
    admission_window_summary: Mapping[str, Any] | None = None
    nursing_source_summary: Mapping[str, Any] | None = None
    test_metadata: Mapping[str, Any] | None = None


def project_test(selected: Any, stage12: Any, *, strict: Any,
                 label_column: str, outcome_version: str) -> dict[str, Any]:
    """기존 선정 결과의 순서·성공 라벨과 원본 Registry 컬럼/값을 보존한다."""
    import pandas as pd

    required = {"patient_id", "index_surgery_date", "episode_key", "surgery_group",
                "_v3_modeling_eligible", label_column}
    _require(selected.columns.is_unique and required.issubset(selected.columns),
             "TEST_SELECTION_COLUMNS_INVALID")
    _require(stage12.columns.is_unique, "TEST_STAGE12_COLUMNS_INVALID")
    _require(not selected.empty and selected["episode_key"].notna().all()
             and selected["episode_key"].is_unique, "TEST_EPISODE_MEMBERSHIP_INVALID")
    original = strict.protected.add_episode_identity(
        stage12.copy(), patient_col=strict.PATIENT_COLUMN,
        surgery_date_col=strict.SURGERY_DATE_COLUMN,
        context="p3.stage3.test_stage12_identity")
    _require(original["episode_key"].is_unique, "TEST_EPISODE_MEMBERSHIP_INVALID")
    keys = selected["episode_key"].tolist()
    _require(set(keys).issubset(set(original["episode_key"])), "TEST_STAGE12_JOIN_INCOMPLETE")
    registry = original.set_index("episode_key", drop=False).loc[keys].reset_index(drop=True).copy()
    _require(registry["patient_id"].tolist() == selected["patient_id"].tolist(),
             "TEST_PATIENT_IDENTITY_MISMATCH")
    selected_dates = pd.to_datetime(selected["index_surgery_date"], errors="coerce")
    _require(selected_dates.notna().all(), "TEST_SURGERY_DATE_INVALID")
    try:
        if selected_dates.dt.tz is not None:
            selected_dates = selected_dates.dt.tz_localize(None)
        selected_dates = selected_dates.dt.normalize()
    except (AttributeError, TypeError, ValueError):
        raise TestSourceError("TEST_SURGERY_DATE_INVALID") from None
    _require(registry["index_surgery_date"].tolist() == selected_dates.tolist(),
             "TEST_SURGERY_DATE_MISMATCH")
    expected = registry["patient_id"] + "|" + registry["index_surgery_date"].dt.strftime("%Y-%m-%d")
    _require(expected.tolist() == keys, "TEST_COMPOSITE_KEY_MISMATCH")
    _require(selected_dates.between("2026-01-01", "2026-07-31").all(),
             "TEST_DATE_CONTRACT_MISMATCH")
    _require(selected["_v3_modeling_eligible"].eq(True).all(), "TEST_ELIGIBILITY_MISMATCH")
    _require(selected["surgery_group"].isin(["DG_PPG", "TG_PG"]).all(),
             "EXISTING_SURGERY_GROUP_INVALID")
    labels = selected[label_column]
    _require(labels.notna().all() and labels.isin([0, 1]).all(), "CANONICAL_LABEL_INVALID")
    _require(isinstance(outcome_version, str) and bool(outcome_version),
             "TEST_OUTCOME_VERSION_MISMATCH")
    rows = [{"patient": registry.iloc[i]["patient_id"],
             "surgery_date": selected_dates.iloc[i].date(),
             "surgery_group": selected.iloc[i]["surgery_group"],
             "canonical_label": int(labels.iloc[i]),
             "outcome_version": outcome_version, "role": "temporal_test",
             "inner_fold": -1, "eligible": True} for i in range(len(selected))]
    return {"registry": registry, "episode_rows": rows}


def _load_test_artifacts(root: Path, run_name: str, *, evaluator: Any) -> dict[str, Any]:
    """연구자가 실행할 때만 고정된 두 Test 입력과 기존 outcome 설정을 읽는다."""
    import pandas as pd

    source = root / "data/processed" / run_name
    preparation_path = source / "preparation.json"
    input_path = source / "stage12_test_2026.csv"
    outcome_path = root / "configs/p2_v3_1_derived_readmission.toml"
    _require(preparation_path.is_file() and input_path.is_file(), "TEST_PREPARATION_INPUT_MISSING")
    config = tomllib.loads(outcome_path.read_text(encoding="utf-8"))
    preparation = json.loads(preparation_path.read_text(encoding="utf-8"))
    input_sha = evaluator.sha(input_path)
    # 기존 Test와 동일하게 읽기 전에 준비 파일과 추출 CSV의 결속을 확인한다.
    _verify_preparation(preparation, config, input_sha)
    frame = pd.read_csv(input_path, dtype={"환자번호": str, "patient_id": str},
                        encoding="utf-8-sig")
    _require(evaluator.sha(input_path) == input_sha, "TEST_INPUT_CHANGED_DURING_LOAD")
    return {"outcome_config": config, "preparation": preparation,
            "frame": frame, "input_sha256": input_sha,
            "outcome_config_sha256": evaluator.sha(outcome_path)}


def _verify_preparation(preparation: Any, config: Any, input_sha: str) -> None:
    _require(isinstance(preparation, Mapping) and isinstance(config, Mapping),
             "TEST_PREPARATION_INVALID")
    expected = config.get("version3", {}).get("readmission", {}).get("producer_source_only_sha256")
    _require(isinstance(expected, str) and bool(expected)
             and preparation.get("status") == "PREPARED_WITH_LOCKED_PRODUCER"
             and preparation.get("producer_source_sha256") == expected,
             "PREPARATION_PRODUCER_NOT_LOCKED")
    _require(isinstance(input_sha, str) and bool(input_sha)
             and preparation.get("stage12_sha256") == input_sha, "TEST_INPUT_CHANGED")


def _load_history(config: Mapping[str, Any], *, root: Path, strict: Any,
                  temporal: Any, evaluator: Any) -> Any:
    """기존 verified bundle의 Train/Val 식별만 사용한다. fit 또는 대상 선택은 없다."""
    path = Path(config["source"]["strict_stage1_config_path"])
    if not path.is_absolute():
        path = root / path
    settings = strict.validate_config(strict._read_toml(path))
    nested_config = strict._read_toml(settings.nested_fold_config_path)
    nested_settings = strict.validate_nested_config_exact(nested_config)
    nested_sha = strict.nested._config_sha256(nested_config)
    canonical, manifest, canonical_sha, manifest_sha = strict.nested.load_verified_canonical_bundle(
        settings.canonical_artifact_path, settings.canonical_manifest_path,
        expected_counts=strict.canonical.PRODUCTION_COUNTS,
        expected_outcome_version=strict.EXPECTED_OUTCOME_VERSION)
    strict._precheck_fold_config_binding(settings, nested_sha)
    folds, _manifest, _sha = strict.protected._load_verified_fold_bundle(
        settings, nested_settings=nested_settings, canonical_frame=canonical,
        canonical_manifest=manifest, canonical_artifact_sha=canonical_sha,
        canonical_sidecar_sha=manifest_sha)
    temporal._validate_observed_cohort_accounting(canonical, folds, strict=strict)
    return evaluator.historical_episode_identity(
        canonical, folds, patient_key=strict.canonical.PROTECTED_PATIENT_KEY,
        episode_key=strict.canonical.PROTECTED_EPISODE_KEY)


def load_test_inputs(config: Mapping[str, Any], *, root: Any, run_name: str,
                     data_as_of: Any, strict: Any = None, stage2: Any = None,
                     temporal: Any = None, features: Any = None,
                     note_loader: Any = None, artifact_loader: Any = None,
                     history_loader: Any = None, evaluator: Any = None,
                     outcome: Any = None, preflight: Any = None,
                     existing_source: Any = None, development: Any = None) -> TestInput:
    """연구자용 실행 함수. 모든 I/O 의존성은 로컬 합성 검사에서 주입 가능하다."""
    import pandas as pd

    _require(isinstance(config, Mapping), "TEST_CONFIG_REQUIRED")
    source = config.get("source")
    _require(isinstance(source, Mapping), "SOURCE_CONFIG_REQUIRED")
    for field in ("strict_stage1_config_path", "database", "admission_date_column", "discharge_date_column"):
        _require(isinstance(source.get(field), str) and bool(source[field].strip()), "TEST_SOURCE_CONFIG_INVALID")
    _require(source["admission_date_column"] != source["discharge_date_column"],
             "ADMISSION_DISCHARGE_COLUMNS_INVALID")
    _require(isinstance(run_name, str) and bool(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_name))
             and run_name not in {".", ".."}, "TEST_RUN_NAME_INVALID")
    root = Path(root)
    _require(root.is_absolute(), "TEST_ROOT_MUST_BE_ABSOLUTE")
    try:
        as_of = date.fromisoformat(data_as_of) if isinstance(data_as_of, str) else data_as_of
    except ValueError:
        raise TestSourceError("TEST_DATA_AS_OF_INVALID") from None
    _require(type(as_of) is date and as_of == date(2026, 9, 15), "TEST_DATA_AS_OF_CHANGED")

    if strict is None:
        strict = importlib.import_module("p3_stage1_logistic_strict")
    if temporal is None:
        temporal = importlib.import_module("p3_stage2_structured_dynamic_temporal_validation_v3_1")
    if features is None:
        features = importlib.import_module("p3_stage2_feature_contract_v3_1")
    if evaluator is None:
        evaluator = importlib.import_module("p3_evaluate_locked_test_2026")
    if outcome is None:
        outcome = importlib.import_module("p2_v3_reconciliation")
    if preflight is None:
        preflight = importlib.import_module("p1_preflight")
    if existing_source is None:
        existing_source = importlib.import_module("p3_stage3_existing_train_source")
    if development is None:
        development = importlib.import_module("p3_stage3_gru_klue_development")
    if note_loader is None:
        note_loader = importlib.import_module("p3_stage3_nursing_note_source").load_nursing_notes
    _require(temporal.OUTCOME_VERSION == strict.EXPECTED_OUTCOME_VERSION,
             "TEST_OUTCOME_VERSION_MISMATCH")

    loaded = (artifact_loader or _load_test_artifacts)(root, run_name, evaluator=evaluator)
    frame = loaded["frame"]
    outcome_config = loaded["outcome_config"]
    _verify_preparation(loaded["preparation"], outcome_config, loaded["input_sha256"])
    _require(frame.columns.is_unique and strict.PATIENT_COLUMN in frame.columns,
             "TEST_STAGE12_COLUMNS_INVALID")
    # 사용자가 확정한 원본 Registry 294명 계약만 유지한다. 평가 수는 기존 producer가 정한다.
    _require(frame[strict.PATIENT_COLUMN].nunique() == 294, "TEST_PATIENT_LIST_CHANGED")
    components, _flow = evaluator.canonical_test(
        frame, outcome_config, as_of, outcome=outcome, preflight=preflight, pd=pd)
    selected = evaluator.select_evaluable(components, outcome=outcome)
    result = project_test(selected, frame, strict=strict, label_column=outcome.OUTPUT_LABEL,
                          outcome_version=strict.EXPECTED_OUTCOME_VERSION)
    labels = selected[outcome.OUTPUT_LABEL].astype(int)
    _require(set(labels) == {0, 1}, "TEST_CLASS_SUPPORT_INVALID")

    history = (history_loader or _load_history)(config, root=root, strict=strict,
                                               temporal=temporal, evaluator=evaluator)
    review, overlap = evaluator.build_history_overlap_review(selected, history)
    _require(review.empty, "TEST_HISTORY_PATIENT_OVERLAP")
    overlap = dict(overlap)
    overlap["comparison_scope"] = "evaluable_test_patients_against_locked_train_and_validation"

    columns = (strict.PATIENT_COLUMN, strict.SURGERY_DATE_COLUMN,
               source["admission_date_column"], source["discharge_date_column"])
    _require(len(set(columns)) == 4 and set(columns).issubset(frame.columns),
             "ADMISSION_DISCHARGE_SOURCE_COLUMNS_REQUIRED")
    result = existing_source._attach_admission_windows(
        result, frame.loc[:, list(columns)].copy(), strict=strict,
        admission_column=source["admission_date_column"],
        discharge_column=source["discharge_date_column"])
    episodes = tuple(TestEpisode(**row) for row in result["episode_rows"])
    registry = result["registry"]
    _require(registry["episode_key"].tolist() == [e.key for e in episodes],
             "TEST_EPISODE_ORDER_CHANGED")
    cutoffs = development.daily_event_cutoffs(episodes, registry, features=features)
    _require(set(cutoffs) == {e.key for e in episodes}, "TEST_CUTOFF_MEMBERSHIP_MISMATCH")
    database = Path(source["database"])
    if not database.is_absolute():
        database = root / database
    nursing_summary: dict[str, Any] = {}
    notes = note_loader(database, episodes, diagnostics=nursing_summary,
                        source_schema=source.get("nursing_note_schema", "korean_export_v1"))
    nursing_summary["query_scope"] = "requested_test_patients_only"
    metadata = {"run_name": run_name, "data_as_of": as_of.isoformat(),
                "surgery_period": ["2026-01-01", "2026-07-31"],
                "registry_patients": int(frame[strict.PATIENT_COLUMN].nunique()),
                "registry_episodes": int(len(frame)), "evaluable_episodes": len(episodes),
                "evaluable_patients": len({e.patient for e in episodes}),
                "failure_episodes": int(labels.eq(0).sum()),
                "success_episodes": int(labels.eq(1).sum()),
                "stage12_sha256": loaded["input_sha256"],
                "outcome_config_sha256": loaded["outcome_config_sha256"],
                "producer_source_sha256": loaded["preparation"]["producer_source_sha256"],
                "outcome_version": strict.EXPECTED_OUTCOME_VERSION,
                "selection": "existing_canonical_test_select_evaluable",
                "history_overlap_check": overlap,
                "additional_exclusions": 0, "training_run": False}
    return TestInput(episodes=episodes, registry=registry, notes=notes,
                     event_cutoffs=cutoffs,
                     admission_window_summary=result.get("admission_window_summary"),
                     nursing_source_summary=nursing_summary, test_metadata=metadata)
