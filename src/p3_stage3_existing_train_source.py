"""확정된 Stage1/2 Train·라벨·fold를 Stage3에 연결하는 연구자 실행용 로더.

모듈 import는 실제 자료를 읽지 않는다. load_existing_train 호출 시에만 기존
검증 로더를 그대로 호출하며 새 대상 선정, 라벨 계산, fold 생성은 하지 않는다.
Codex 검사는 주입된 가짜 모듈과 메모리의 합성 DataFrame만 사용한다.
"""
from __future__ import annotations

import importlib
import re
from collections import Counter
from datetime import date, datetime
from numbers import Number
from pathlib import Path
from typing import Any, Mapping


class ExistingTrainSourceError(ValueError):
    """행 값이나 식별자를 포함하지 않는 연결 오류."""


ADMISSION_REVIEW_COLUMNS = (
    "patient", "surgery_date", "admission_date_raw", "discharge_date_raw",
    "admission_date_parsed", "discharge_date_parsed", "reason",
)


class AdmissionWindowError(ExistingTrainSourceError):
    """집계와 연구자 검토용 행을 분리한다. str/repr에는 안전한 코드만 노출한다."""
    def __init__(self, code: str, *, safe_summary: dict[str, Any],
                 review_rows: list[dict[str, str]]) -> None:
        super().__init__(code)
        self.safe_summary = safe_summary
        self.review_rows = review_rows

    def __repr__(self) -> str:
        return f"AdmissionWindowError({str(self)!r})"


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise ExistingTrainSourceError(code)


def _project_train(selected: Any, stage12: Any, folds: Any, failure_labels: Any,
                   inner_folds: Any, *, strict: Any) -> dict[str, Any]:
    """기존 선택 결과의 순서·라벨·fold를 보존하고 episode 연결만 검사한다."""
    import pandas as pd

    episode_column = strict.canonical.PROTECTED_EPISODE_KEY
    patient_column = strict.canonical.PROTECTED_PATIENT_KEY
    label_column = strict.canonical.CANONICAL_LABEL
    required = {episode_column, patient_column, label_column, "index_surgery_date",
                "surgery_group", "inner_fold"}
    _require(selected.columns.is_unique and required.issubset(selected.columns),
             "TRAIN_SELECTION_COLUMNS_INVALID")
    _require(stage12.columns.is_unique and "episode_key" in stage12.columns,
             "STAGE12_COLUMNS_INVALID")
    _require(not selected.empty and selected[episode_column].is_unique
             and stage12["episode_key"].is_unique, "EPISODE_MEMBERSHIP_INVALID")
    keys = selected[episode_column].tolist()
    _require(set(keys).issubset(set(stage12["episode_key"])),
             "TRAIN_STAGE12_JOIN_INCOMPLETE")
    # 기존 로더가 읽은 모든 입력 컬럼을 유지한다. 전체 CSV를 다시 읽거나 수정하지 않는다.
    registry = stage12.set_index("episode_key", drop=False).loc[keys].reset_index(drop=True).copy()
    registry = strict.protected.add_episode_identity(
        registry, patient_col=strict.PATIENT_COLUMN,
        surgery_date_col=strict.SURGERY_DATE_COLUMN,
        context="p3.stage3.existing_train_identity")
    _require(registry["episode_key"].tolist() == keys, "TRAIN_EPISODE_ORDER_CHANGED")
    _require(registry["patient_id"].tolist() == selected[patient_column].tolist(),
             "TRAIN_PATIENT_IDENTITY_MISMATCH")
    selected_dates = pd.to_datetime(selected["index_surgery_date"], errors="coerce")
    _require(selected_dates.notna().all(), "TRAIN_SURGERY_DATE_INVALID")
    try:
        if selected_dates.dt.tz is not None:
            selected_dates = selected_dates.dt.tz_localize(None)
        selected_dates = selected_dates.dt.normalize()
    except (AttributeError, TypeError, ValueError):
        raise ExistingTrainSourceError("TRAIN_SURGERY_DATE_INVALID") from None
    _require(registry["index_surgery_date"].tolist() == selected_dates.tolist(),
             "TRAIN_SURGERY_DATE_MISMATCH")
    expected_keys = (registry["patient_id"] + "|"
                     + registry["index_surgery_date"].dt.strftime("%Y-%m-%d"))
    _require(expected_keys.tolist() == keys, "TRAIN_COMPOSITE_KEY_MISMATCH")

    canonical_labels = selected[label_column]
    _require(canonical_labels.notna().all() and canonical_labels.isin([0, 1]).all(),
             "CANONICAL_LABEL_INVALID")
    # 기존 함수가 반환한 실패양성 y와만 대조한다. 반환 label은 성공=1 원본 그대로다.
    _require((1 - canonical_labels.astype(int)).tolist() == list(failure_labels),
             "CANONICAL_LABEL_DIRECTION_MISMATCH")
    _require(selected["inner_fold"].tolist() == list(inner_folds),
             "EXISTING_INNER_FOLD_MISMATCH")
    _require(selected["surgery_group"].isin(["DG_PPG", "TG_PG"]).all(),
             "EXISTING_SURGERY_GROUP_INVALID")
    _require(selected_dates.between("2016-01-01", "2023-12-31").all(),
             "OUTER_TRAIN_DATE_CONTRACT_MISMATCH")

    held_out_patients = tuple(dict.fromkeys(folds.loc[
        folds["outer_role"].eq("temporal_validation"), patient_column].tolist()))
    _require(not set(selected[patient_column]).intersection(held_out_patients),
             "EXISTING_TRAIN_HELD_OUT_PATIENT_OVERLAP")
    episode_rows = [
        {"patient": registry.iloc[index]["patient_id"],
         "surgery_date": selected_dates.iloc[index].date(),
         "surgery_group": selected.iloc[index]["surgery_group"],
         "canonical_label": int(canonical_labels.iloc[index]),
         "inner_fold": int(selected.iloc[index]["inner_fold"])}
        for index in range(len(selected))
    ]
    return {"registry": registry, "episode_rows": episode_rows,
            "held_out_patients": held_out_patients}


def _calendar_date(value: Any, *, code: str) -> date:
    """입·퇴원일의 일자만 해석한다. 숫자를 나노초 날짜로 오인하지 않는다."""
    import pandas as pd

    if isinstance(value, Number) or value is None or pd.isna(value):
        raise ExistingTrainSourceError(code)
    try:
        if isinstance(value, str):
            text = value.strip()
            if re.fullmatch(r"[0-9]{8}", text):
                parsed = pd.to_datetime(text, format="%Y%m%d", errors="raise")
            elif re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}(?:[T ].*)?", text):
                parsed = pd.to_datetime(text, errors="raise")
            else:
                raise ValueError("date format")
        elif isinstance(value, (date, datetime, pd.Timestamp)):
            parsed = pd.Timestamp(value)
        else:
            raise ValueError("date type")
        if pd.isna(parsed):
            raise ValueError("missing date")
        # 기존 p1 _parse_datetime와 동일하게 병원 현지 날짜를 사용한다.
        if parsed.tzinfo is not None:
            parsed = parsed.tz_convert("Asia/Seoul")
        return parsed.date()
    except (TypeError, ValueError, OverflowError):
        raise ExistingTrainSourceError(code) from None


def _attach_admission_windows(result: dict[str, Any], dates: Any, *,
                              admission_column: str, discharge_column: str,
                              strict: Any) -> dict[str, Any]:
    """동일 원본의 입·퇴원일을 Train episode 순서에 맞춰 추가한다. 탈락 행은 없다."""
    _require(dates.columns.is_unique and {
        strict.PATIENT_COLUMN, strict.SURGERY_DATE_COLUMN,
        admission_column, discharge_column}.issubset(dates.columns),
        "ADMISSION_DISCHARGE_SOURCE_COLUMNS_REQUIRED")
    dates = strict.protected.add_episode_identity(
        dates, patient_col=strict.PATIENT_COLUMN,
        surgery_date_col=strict.SURGERY_DATE_COLUMN,
        context="p3.stage3.admission_window_identity")
    _require(dates["episode_key"].is_unique, "ADMISSION_EPISODE_DUPLICATE")
    registry = result["registry"].copy()
    keys = registry["episode_key"].tolist()
    _require(set(keys).issubset(set(dates["episode_key"])),
             "ADMISSION_EPISODE_JOIN_INCOMPLETE")
    dates = dates.set_index("episode_key", drop=False).loc[keys].reset_index(drop=True)
    _require(dates["patient_id"].tolist() == registry["patient_id"].tolist()
             and dates["index_surgery_date"].tolist()
             == registry["index_surgery_date"].tolist(),
             "ADMISSION_EPISODE_IDENTITY_MISMATCH")
    rows = []
    review_rows: list[dict[str, str]] = []
    reason_counts: Counter[str] = Counter()
    first_error_code: str | None = None
    admission_after_surgery_count = 0
    for index, episode in enumerate(result["episode_rows"]):
        admission_raw = dates.iloc[index][admission_column]
        discharge_raw = dates.iloc[index][discharge_column]
        admission = discharge = None
        reasons = []
        try:
            admission = _calendar_date(admission_raw, code="ADMISSION_DATES_REQUIRED")
        except ExistingTrainSourceError as exc:
            reasons.append("ADMISSION_DATE_INVALID")
            first_error_code = first_error_code or str(exc)
        try:
            discharge = _calendar_date(discharge_raw, code="DISCHARGE_DATES_REQUIRED")
        except ExistingTrainSourceError as exc:
            reasons.append("DISCHARGE_DATE_INVALID")
            first_error_code = first_error_code or str(exc)
        if admission is not None and admission > episode["surgery_date"]:
            reasons.append("ADMISSION_AFTER_SURGERY")
            admission_after_surgery_count += 1
        if discharge is not None and discharge < episode["surgery_date"]:
            reasons.append("DISCHARGE_BEFORE_SURGERY")
        if admission is not None and discharge is not None and discharge < admission:
            reasons.append("DISCHARGE_BEFORE_ADMISSION")
        # 사용자 확정: 수술 후 입원일만으로 대상이나 기록 기간을 변경하지 않는다.
        # 다른 날짜 오류가 함께 있을 때만 해당 행을 차단 검토 목록에 포함한다.
        blocking_reasons = [reason for reason in reasons if reason != "ADMISSION_AFTER_SURGERY"]
        if blocking_reasons:
            import pandas as pd

            first_error_code = first_error_code or "ADMISSION_SURGERY_DISCHARGE_ORDER_INVALID"
            reason_counts.update(reasons)
            # 파일 저장은 호출자가 수행한다. 값은 stdout/오류 메시지에 포함하지 않는다.
            review_rows.append({
                "patient": str(episode["patient"]),
                "surgery_date": episode["surgery_date"].isoformat(),
                "admission_date_raw": "" if pd.isna(admission_raw) else str(admission_raw),
                "discharge_date_raw": "" if pd.isna(discharge_raw) else str(discharge_raw),
                "admission_date_parsed": admission.isoformat() if admission is not None else "",
                "discharge_date_parsed": discharge.isoformat() if discharge is not None else "",
                "reason": "|".join(reasons),
            })
            continue
        rows.append({**episode, "admission_date": admission, "discharge_date": discharge})
    if review_rows:
        # 여러 사유를 가진 한 수술건은 각 사유에 중복 집계될 수 있다.
        total = len(result["episode_rows"])
        raise AdmissionWindowError(
            first_error_code or "ADMISSION_SURGERY_DISCHARGE_ORDER_INVALID",
            safe_summary={"total_episodes": total, "invalid_episodes": len(review_rows),
                          "valid_episodes": total - len(review_rows),
                          "reason_counts": dict(reason_counts)},
            review_rows=review_rows)
    for column in (admission_column, discharge_column):
        if column in registry:
            _require(registry[column].equals(dates[column]),
                     "ADMISSION_SOURCE_COLUMN_VALUE_MISMATCH")
        else:
            # CSV에 기록된 원문을 유지한다. 일자 해석 결과는 episode_rows에만 둔다.
            registry[column] = dates[column].copy()
    return {**result, "registry": registry, "episode_rows": rows,
            "admission_window_summary": {
                "total_episodes": len(rows),
                "admission_after_surgery_episodes": admission_after_surgery_count,
                "policy": "keep_episode_use_recorded_admission_window",
            }}


def load_existing_train(config: Mapping[str, Any], *, strict: Any = None,
                        stage2: Any = None) -> dict[str, Any]:
    """기존 canonical/fold 검증 및 Stage2 선택 함수를 호출한다.

    실제 자료를 읽는 함수이므로 연구자가 서버에서만 실행한다. 반환에는 Train
    입력과 기존 Validation의 환자 분리 점검용 키만 있으며 Validation 특성·라벨은 없다.
    기존 검증 로더의 무결성 검사는 재사용하되 새 fingerprint나 보고서는 만들지 않는다.
    """
    source = config.get("source")
    _require(isinstance(source, Mapping), "SOURCE_CONFIG_REQUIRED")
    config_name = source.get("strict_stage1_config_path")
    _require(isinstance(config_name, str) and bool(config_name.strip()),
             "STRICT_STAGE1_CONFIG_REQUIRED")
    admission_column = source.get("admission_date_column")
    discharge_column = source.get("discharge_date_column")
    _require(isinstance(admission_column, str) and bool(admission_column.strip())
             and isinstance(discharge_column, str) and bool(discharge_column.strip())
             and admission_column != discharge_column,
             "ADMISSION_DISCHARGE_COLUMNS_REQUIRED")
    if strict is None:
        strict = importlib.import_module("p3_stage1_logistic_strict")
    if stage2 is None:
        stage2 = importlib.import_module("p3_stage2_structured_dynamic_development_v3_1")
    config_path = Path(config_name)
    if not config_path.is_absolute():
        config_path = Path(strict.PROJECT_ROOT) / config_path
    settings = strict.validate_config(strict._read_toml(config_path))
    nested_config = strict._read_toml(settings.nested_fold_config_path)
    nested_settings = strict.validate_nested_config_exact(nested_config)
    nested_sha = strict.nested._config_sha256(nested_config)
    canonical, canonical_manifest, canonical_sha, canonical_manifest_sha = (
        strict.nested.load_verified_canonical_bundle(
            settings.canonical_artifact_path, settings.canonical_manifest_path,
            expected_counts=strict.canonical.PRODUCTION_COUNTS,
            expected_outcome_version=strict.EXPECTED_OUTCOME_VERSION))
    strict._precheck_fold_config_binding(settings, nested_sha)
    folds, _fold_manifest, _fold_sha = strict.protected._load_verified_fold_bundle(
        settings, nested_settings=nested_settings, canonical_frame=canonical,
        canonical_manifest=canonical_manifest, canonical_artifact_sha=canonical_sha,
        canonical_sidecar_sha=canonical_manifest_sha)
    stage12, _stage12_sha, _semantic_sha = stage2._load_stage12(settings, strict)
    selected, _x_preop, failure_labels, inner_folds = stage2._prepare_outer_training(
        canonical, folds, stage12, strict_settings=settings, strict=strict)
    result = _project_train(selected, stage12, folds, failure_labels, inner_folds,
                            strict=strict)
    columns = (strict.PATIENT_COLUMN, strict.SURGERY_DATE_COLUMN,
               admission_column, discharge_column)
    _require(len(set(columns)) == 4, "ADMISSION_DISCHARGE_COLUMNS_INVALID")
    # 동일 원본·동일 해시를 기존 loader로 검증한다. Stage2 모델 입력 로딩은 바꾸지 않는다.
    dates = strict.p1_audit.load_table(
        settings.stage12_path, patient_columns=(strict.PATIENT_COLUMN,),
        expected_sha256=_stage12_sha, columns=columns)
    return _attach_admission_windows(result, dates, admission_column=admission_column,
                                     discharge_column=discharge_column, strict=strict)
