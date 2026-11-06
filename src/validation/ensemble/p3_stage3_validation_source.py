"""기존 2024--2025 시간적 검증군을 Stage3에 연결하는 연구자 실행용 어댑터.

모듈 import는 표준 라이브러리 선언만 수행하며 실제 자료를 읽지 않는다.
load_validation_inputs()를 연구자가 호출할 때만 기존 verified loader와
Stage2 분할 함수를 실행한다. 새 대상 선정, outcome 재계산, fold 생성,
전처리 fit, 학습, 파일 저장은 이 모듈의 역할이 아니다.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
import importlib
from pathlib import Path
from typing import Any, Mapping, Sequence


class ValidationSourceError(ValueError):
    """실제 행 값이나 식별자를 포함하지 않는 입력 연결 오류."""


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise ValidationSourceError(code)


@dataclass(frozen=True, repr=False)
class ValidationEpisode:
    """기존 canonical 검증 episode의 투영. 라벨은 성공=1을 유지한다."""

    patient: str
    surgery_date: date
    surgery_group: str
    canonical_label: int
    admission_date: date
    discharge_date: date
    outcome_version: str
    role: str = "temporal_validation"
    inner_fold: int = -1
    eligible: bool = True

    @property
    def key(self) -> str:
        # 기존 add_episode_identity/episode_key의 정규화 규칙과 같은 표현이다.
        return self.patient + "|" + self.surgery_date.isoformat()


@dataclass(repr=False)
class ValidationInput:
    """검증 입력만 보유한다. Train 전용 validator 또는 fitting에 전달하지 않는다."""

    episodes: Sequence[ValidationEpisode]
    registry: Any
    notes: Sequence[Any]
    event_cutoffs: Mapping[str, Mapping[int, datetime]]
    admission_window_summary: Mapping[str, Any] | None = None
    nursing_source_summary: Mapping[str, Any] | None = None


def project_validation(
    selected: Any,
    stage12: Any,
    failure_labels: Any,
    *,
    strict: Any,
    outcome_version: str,
) -> dict[str, Any]:
    """메모리 입력만으로 기존 Val 순서·키·라벨을 투영한다. 행을 제외하지 않는다.

    selected는 기존 Stage2 _prepare_partitions()가 반환한 검증군이어야 한다.
    합성 DataFrame과 주입한 strict로 독립 검사할 수 있으며 파일 접근은 없다.
    """
    import pandas as pd

    episode_column = strict.canonical.PROTECTED_EPISODE_KEY
    patient_column = strict.canonical.PROTECTED_PATIENT_KEY
    label_column = strict.canonical.CANONICAL_LABEL
    eligible_column = strict.canonical.MODELING_ELIGIBLE
    required = {
        episode_column, patient_column, label_column, eligible_column,
        "index_surgery_date", "surgery_group", "outcome_version",
    }
    _require(selected.columns.is_unique and required.issubset(selected.columns),
             "VALIDATION_SELECTION_COLUMNS_INVALID")
    _require(stage12.columns.is_unique and "episode_key" in stage12.columns,
             "STAGE12_COLUMNS_INVALID")
    _require(not selected.empty and selected[episode_column].notna().all()
             and selected[episode_column].is_unique and stage12["episode_key"].is_unique,
             "VALIDATION_EPISODE_MEMBERSHIP_INVALID")
    keys = selected[episode_column].tolist()
    _require(set(keys).issubset(set(stage12["episode_key"])),
             "VALIDATION_STAGE12_JOIN_INCOMPLETE")

    registry = stage12.set_index("episode_key", drop=False).loc[keys].reset_index(drop=True).copy()
    registry = strict.protected.add_episode_identity(
        registry,
        patient_col=strict.PATIENT_COLUMN,
        surgery_date_col=strict.SURGERY_DATE_COLUMN,
        context="p3.stage3.existing_validation_identity",
    )
    _require(registry["episode_key"].tolist() == keys,
             "VALIDATION_EPISODE_ORDER_CHANGED")
    _require(registry["patient_id"].tolist() == selected[patient_column].tolist(),
             "VALIDATION_PATIENT_IDENTITY_MISMATCH")

    selected_dates = pd.to_datetime(selected["index_surgery_date"], errors="coerce")
    _require(selected_dates.notna().all(), "VALIDATION_SURGERY_DATE_INVALID")
    try:
        if selected_dates.dt.tz is not None:
            selected_dates = selected_dates.dt.tz_localize(None)
        selected_dates = selected_dates.dt.normalize()
    except (AttributeError, TypeError, ValueError):
        raise ValidationSourceError("VALIDATION_SURGERY_DATE_INVALID") from None
    _require(registry["index_surgery_date"].tolist() == selected_dates.tolist(),
             "VALIDATION_SURGERY_DATE_MISMATCH")
    expected_keys = registry["patient_id"] + "|" + registry["index_surgery_date"].dt.strftime("%Y-%m-%d")
    _require(expected_keys.tolist() == keys, "VALIDATION_COMPOSITE_KEY_MISMATCH")
    _require(selected_dates.between("2024-01-01", "2025-12-31").all(),
             "VALIDATION_DATE_CONTRACT_MISMATCH")
    _require(selected["surgery_group"].isin(["DG_PPG", "TG_PG"]).all(),
             "EXISTING_SURGERY_GROUP_INVALID")
    _require(selected[eligible_column].eq(True).all(), "VALIDATION_ELIGIBILITY_MISMATCH")
    _require(isinstance(outcome_version, str) and bool(outcome_version)
             and selected["outcome_version"].eq(outcome_version).all(),
             "VALIDATION_OUTCOME_VERSION_MISMATCH")

    canonical_labels = selected[label_column]
    _require(canonical_labels.notna().all() and canonical_labels.isin([0, 1]).all(),
             "CANONICAL_LABEL_INVALID")
    _require((1 - canonical_labels.astype(int)).tolist() == list(failure_labels),
             "CANONICAL_LABEL_DIRECTION_MISMATCH")
    episode_rows = [
        {
            "patient": registry.iloc[index]["patient_id"],
            "surgery_date": selected_dates.iloc[index].date(),
            "surgery_group": selected.iloc[index]["surgery_group"],
            "canonical_label": int(canonical_labels.iloc[index]),
            "outcome_version": outcome_version,
            "role": "temporal_validation",
            "inner_fold": -1,
            "eligible": True,
        }
        for index in range(len(selected))
    ]
    return {"registry": registry, "episode_rows": episode_rows}


def load_validation_inputs(
    config: Mapping[str, Any],
    *,
    strict: Any = None,
    stage2: Any = None,
    temporal: Any = None,
    features: Any = None,
    note_loader: Any = None,
) -> ValidationInput:
    """연구자 실행 전용. 기존 2024--2025 Val과 동일 DB의 일지를 연결한다.

    함수가 반환한 정형 값은 아직 Train의 fitted state로 변환되지 않았다.
    호출자는 고정한 학습 방식의 Train fitted state만 사용해 transform해야 한다.
    테스트에서는 로더 모듈과 함수 전체를 메모리 합성 구현으로 주입할 수 있다.
    """
    _require(isinstance(config, Mapping), "VALIDATION_CONFIG_REQUIRED")
    source = config.get("source")
    _require(isinstance(source, Mapping), "SOURCE_CONFIG_REQUIRED")
    config_name = source.get("strict_stage1_config_path")
    admission_column = source.get("admission_date_column")
    discharge_column = source.get("discharge_date_column")
    database_name = source.get("database")
    _require(isinstance(config_name, str) and bool(config_name.strip()),
             "STRICT_STAGE1_CONFIG_REQUIRED")
    _require(isinstance(admission_column, str) and bool(admission_column.strip())
             and isinstance(discharge_column, str) and bool(discharge_column.strip())
             and admission_column != discharge_column,
             "ADMISSION_DISCHARGE_COLUMNS_REQUIRED")
    _require(isinstance(database_name, str) and bool(database_name.strip()),
             "NURSING_DATABASE_PATH_REQUIRED")

    # 모든 프로젝트 import와 자료 loader 호출은 연구자용 함수 내부에만 둔다.
    if strict is None:
        strict = importlib.import_module("p3_stage1_logistic_strict")
    if stage2 is None:
        stage2 = importlib.import_module("p3_stage2_structured_dynamic_development_v3_1")
    if temporal is None:
        temporal = importlib.import_module("p3_stage2_structured_dynamic_temporal_validation_v3_1")
    if features is None:
        features = importlib.import_module("p3_stage2_feature_contract_v3_1")
    existing_source = importlib.import_module("p3_stage3_existing_train_source")
    development = importlib.import_module("p3_stage3_gru_klue_development")
    if note_loader is None:
        note_loader = importlib.import_module("p3_stage3_nursing_note_source").load_nursing_notes

    config_path = Path(config_name)
    if not config_path.is_absolute():
        config_path = Path(strict.PROJECT_ROOT) / config_path
    settings = strict.validate_config(strict._read_toml(config_path))
    nested_config = strict._read_toml(settings.nested_fold_config_path)
    nested_settings = strict.validate_nested_config_exact(nested_config)
    nested_sha = strict.nested._config_sha256(nested_config)
    canonical, canonical_manifest, canonical_sha, canonical_manifest_sha = (
        strict.nested.load_verified_canonical_bundle(
            settings.canonical_artifact_path,
            settings.canonical_manifest_path,
            expected_counts=strict.canonical.PRODUCTION_COUNTS,
            expected_outcome_version=strict.EXPECTED_OUTCOME_VERSION,
        )
    )
    strict._precheck_fold_config_binding(settings, nested_sha)
    folds, _fold_manifest, _fold_sha = strict.protected._load_verified_fold_bundle(
        settings,
        nested_settings=nested_settings,
        canonical_frame=canonical,
        canonical_manifest=canonical_manifest,
        canonical_artifact_sha=canonical_sha,
        canonical_sidecar_sha=canonical_manifest_sha,
    )
    temporal._validate_observed_cohort_accounting(canonical, folds, strict=strict)
    stage12, stage12_sha, _semantic_sha = stage2._load_stage12(settings, strict)
    _train, _x_train, _y_train, selected, _x_validation, failure_labels = temporal._prepare_partitions(
        canonical, folds, stage12, strict_settings=settings, strict=strict,
    )
    _require(temporal.OUTCOME_VERSION == strict.EXPECTED_OUTCOME_VERSION,
             "VALIDATION_OUTCOME_VERSION_MISMATCH")
    result = project_validation(
        selected, stage12, failure_labels, strict=strict,
        outcome_version=strict.EXPECTED_OUTCOME_VERSION,
    )

    columns = (strict.PATIENT_COLUMN, strict.SURGERY_DATE_COLUMN,
               admission_column, discharge_column)
    _require(len(set(columns)) == 4, "ADMISSION_DISCHARGE_COLUMNS_INVALID")
    dates = strict.p1_audit.load_table(
        settings.stage12_path,
        patient_columns=(strict.PATIENT_COLUMN,),
        expected_sha256=stage12_sha,
        columns=columns,
    )
    result = existing_source._attach_admission_windows(
        result, dates, admission_column=admission_column,
        discharge_column=discharge_column, strict=strict,
    )
    episodes = tuple(ValidationEpisode(**row) for row in result["episode_rows"])
    registry = result["registry"]
    _require(registry["episode_key"].tolist() == [episode.key for episode in episodes],
             "VALIDATION_EPISODE_ORDER_CHANGED")
    cutoffs = development.daily_event_cutoffs(episodes, registry, features=features)
    _require(set(cutoffs) == {episode.key for episode in episodes},
             "VALIDATION_CUTOFF_MEMBERSHIP_MISMATCH")

    database = Path(database_name)
    if not database.is_absolute():
        database = Path(strict.PROJECT_ROOT) / database
    source_summary: dict[str, Any] = {}
    notes = note_loader(
        database, episodes, diagnostics=source_summary,
        source_schema=source.get("nursing_note_schema", "korean_export_v1"),
    )
    # 기존 source의 통계 계산은 그대로 두고 대상 범위 설명만 정확히 표시한다.
    source_summary["query_scope"] = "requested_validation_patients_only"
    return ValidationInput(
        episodes=episodes,
        registry=registry,
        notes=notes,
        event_cutoffs=cutoffs,
        admission_window_summary=result.get("admission_window_summary"),
        nursing_source_summary=source_summary,
    )
