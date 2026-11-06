"""신규 DB 연결 준비 계약. 기본 명령은 코드 설정만 읽으며 DB를 열지 않는다.

실자료 loader는 이 모듈에 포함하지 않는다. 승인된 loader가 전달할 메모리
투영의 키·cohort·label·fold를 검사한다. Test 적합, 예측, 성능 계산은 없다.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import date
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

OUTCOME_VERSION = "eras_canonical_outcome_v3_1_derived_readmission"
MIN_PATIENTS = 10
PROJECT = Path(__file__).absolute().parents[1]
DEFAULT_CONFIG = PROJECT / "configs/p3_newdb_test_preparation_v3_1.toml"


class PreparationBlocked(ValueError):
    """입력 값·식별자를 포함하지 않는 고정 오류 코드만 사용한다."""


def require(ok: bool, code: str) -> None:
    if not ok:
        raise PreparationBlocked(code)


def patient_id(value: object) -> str:
    require(isinstance(value, str) and bool(value) and value == value.strip()
            and "|" not in value and not any(ord(c) < 32 for c in value),
            "PATIENT_ID_STRING_REQUIRED")
    return value


def episode_key(patient: str, surgery_date: date) -> str:
    patient_id(patient)
    require(type(surgery_date) is date, "SURGERY_DATE_REQUIRED")
    return patient + "|" + surgery_date.isoformat()


@dataclass(frozen=True, repr=False)
class Episode:
    """민감한 키와 label은 repr 및 일반 로그에 나타나지 않는다."""

    patient: str
    surgery_date: date
    surgery_group: str
    role: str
    eligible: bool
    canonical_label: int | None
    followup_complete: bool
    inner_fold: int | None = None
    outcome_version: str = OUTCOME_VERSION

    def __post_init__(self) -> None:
        episode_key(self.patient, self.surgery_date)
        require(self.surgery_group in {"DG_PPG", "TG_PG", "excluded"}, "SURGERY_GROUP_INVALID")
        require(self.role in {"development", "validation", "test", "excluded"}, "COHORT_ROLE_INVALID")
        require(type(self.eligible) is bool and type(self.followup_complete) is bool, "BOOLEAN_STATE_REQUIRED")
        require(self.canonical_label is None or (type(self.canonical_label) is int
                and self.canonical_label in {0, 1}), "CANONICAL_LABEL_INVALID")
        require(self.inner_fold is None or (type(self.inner_fold) is int
                and 0 <= self.inner_fold < 5), "INNER_FOLD_INVALID")
        require(self.outcome_version == OUTCOME_VERSION, "OUTCOME_VERSION_MISMATCH")
        # V3.1의 확정 failure는 관찰 미완결 중에도 가능하지만 success는 불가하다.
        require(self.canonical_label != 1 or self.followup_complete,
                "SUCCESS_WITH_INCOMPLETE_OBSERVATION")
        require(not self.eligible or self.surgery_group != "excluded", "ELIGIBILITY_GROUP_CONFLICT")

    @property
    def key(self) -> str:
        return episode_key(self.patient, self.surgery_date)


def _index(rows: Sequence[Episode]) -> dict[str, Episode]:
    require(all(isinstance(row, Episode) for row in rows), "EPISODE_PROJECTION_REQUIRED")
    result = {row.key: row for row in rows}
    require(len(result) == len(rows), "DUPLICATE_EPISODE_KEY")
    return result


def _suppressed_counts(groups: Mapping[str, Sequence[Episode]]) -> dict[str, dict[str, int | str]]:
    """episode 수가 커도 환자 지지가 10 미만이면 관련 표 전체를 억제한다."""
    counts = {name: {"patients": len({r.patient for r in rows}), "episodes": len(rows)}
              for name, rows in groups.items()}
    if any(0 < cell["patients"] < MIN_PATIENTS for cell in counts.values()):
        return {name: {"patients": "SUPPRESSED", "episodes": "SUPPRESSED"} for name in counts}
    return counts


def audit_test_projection(
    candidate_patients: Sequence[str], candidates: Sequence[Episode],
    locked_history: Sequence[Episode], new_history: Sequence[Episode], *,
    expected_candidate_patients: int = 294,
) -> dict[str, Any]:
    """승인된 투영만 비교한다. 294명 목록을 294 적격 episode로 간주하지 않는다.

    반환값은 전체 관련 표 억제를 적용한 집계뿐이며 label별 성능/분포는 없다.
    unknown outcome은 변환하지 않고 별도 준비 상태로 유지한다.
    """
    require(type(expected_candidate_patients) is int and expected_candidate_patients > 0,
            "EXPECTED_CANDIDATE_COUNT_INVALID")
    ids = [patient_id(p) for p in candidate_patients]
    require(len(ids) == len(set(ids)), "DUPLICATE_CANDIDATE_PATIENT")
    _index(candidates)
    locked, projected = _index(locked_history), _index(new_history)
    require(bool(locked), "LOCKED_HISTORY_REQUIRED")
    listed = set(ids)
    require(all(r.patient in listed for r in candidates), "UNLISTED_CANDIDATE_PATIENT")
    require(all(r.surgery_date.year < 2026 for r in locked_history), "HISTORY_CONTAINS_TEST")
    common = set(locked) & set(projected)
    missing = [locked[k] for k in sorted(set(locked) - set(projected))]
    extra = [projected[k] for k in sorted(set(projected) - set(locked))]
    changed_label = [locked[k] for k in common if locked[k].canonical_label != projected[k].canonical_label]
    changed_fold = [locked[k] for k in common if locked[k].inner_fold != projected[k].inner_fold]
    changed_cohort = [locked[k] for k in common if (
        locked[k].role, locked[k].eligible, locked[k].surgery_group, locked[k].followup_complete
    ) != (projected[k].role, projected[k].eligible, projected[k].surgery_group, projected[k].followup_complete)]
    development = {r.patient for r in locked_history if r.role == "development"}
    validation = {r.patient for r in locked_history if r.role == "validation"}
    require(not development.intersection(validation), "LOCKED_HISTORY_PATIENT_OVERLAP")
    require(all((r.role != "development" or (2016 <= r.surgery_date.year <= 2023
                and type(r.inner_fold) is int))
                and (r.role != "validation" or 2024 <= r.surgery_date.year <= 2025)
                and r.role != "test" for r in locked_history), "LOCKED_HISTORY_ROLE_INVALID")
    patient_folds: dict[str, int] = {}
    for row in locked_history:
        if row.role == "development":
            require(patient_folds.setdefault(row.patient, row.inner_fold) == row.inner_fold,
                    "LOCKED_HISTORY_FOLD_CONFLICT")
    eligible = [r for r in candidates if r.eligible and r.role == "test" and r.surgery_date.year == 2026]
    dev_overlap = [r for r in candidates if r.patient in development]
    val_overlap = [r for r in candidates if r.patient in validation]
    independent = [r for r in eligible if r.patient not in development | validation]
    wrong_window = [r for r in candidates if r.surgery_date.year != 2026 or r.role != "test"]
    unresolved = [r for r in independent if r.canonical_label is None]
    incomplete = [r for r in independent if not r.followup_complete]
    counts = _suppressed_counts({
        "candidate_episodes": list(candidates), "eligible_2026": eligible,
        "independent_2026": independent, "development_overlap": dev_overlap,
        "validation_overlap": val_overlap, "wrong_window_or_role": wrong_window,
        "outcome_unresolved": unresolved, "observation_incomplete": incomplete,
        "historical_missing": missing, "historical_extra": extra,
        "historical_label_changed": changed_label, "historical_fold_changed": changed_fold,
        "historical_cohort_changed": changed_cohort,
    })
    observed_patients = {r.patient for r in candidates}
    list_counts: dict[str, int | str] = {
        "listed_unique_patients": len(ids), "patients_with_episodes": len(observed_patients),
        "patients_without_episodes": len(set(ids) - observed_patients),
    }
    if (any(0 < int(v) < MIN_PATIENTS for v in list_counts.values())
            or any(v["patients"] == "SUPPRESSED" for v in counts.values())):
        list_counts = {k: "SUPPRESSED" for k in list_counts}
        counts = {k: {"patients": "SUPPRESSED", "episodes": "SUPPRESSED"} for k in counts}
    blockers = []
    for condition, code in (
        (len(ids) != expected_candidate_patients, "CANDIDATE_LIST_COUNT_MISMATCH"),
        (bool(set(ids) - observed_patients), "CANDIDATE_EPISODES_MISSING"),
        (not independent, "NO_INDEPENDENT_ELIGIBLE_EPISODES"),
        (bool(missing or extra or changed_label or changed_fold or changed_cohort), "HISTORICAL_CONTRACT_CHANGED"),
        (bool(dev_overlap or val_overlap), "PATIENT_OVERLAP_REQUIRES_REVIEW"),
        (bool(wrong_window), "CANDIDATE_WINDOW_REQUIRES_REVIEW"),
        (bool(unresolved), "OUTCOME_UNRESOLVED"),
        (bool(incomplete), "OBSERVATION_INCOMPLETE"),
    ):
        if condition:
            blockers.append(code)
    return {"status": "REVIEW_REQUIRED" if blockers else "PROJECTION_CHECKS_PASSED",
            "blockers": blockers, "candidate_list": list_counts, "counts": counts,
            "test_performance_computed": False, "test_preprocessing_fitted": False,
            "raw_database_verified": False}


def transform_test_only(transformer: Any, values: Any, *, fit_partition: str,
                        expected_contract_sha256: str, actual_contract_sha256: str) -> Any:
    """승인된 개발군 학습 객체에 transform만 요청한다. fit 경로는 제공하지 않는다."""
    require(fit_partition == "2016_2023_development", "TEST_FIT_SCOPE_FORBIDDEN")
    require(len(expected_contract_sha256) == 64
            and all(c in "0123456789abcdef" for c in expected_contract_sha256)
            and expected_contract_sha256 == actual_contract_sha256, "TRANSFORM_CONTRACT_MISMATCH")
    require(callable(getattr(transformer, "transform", None)), "FITTED_TRANSFORMER_REQUIRED")
    try:
        return transformer.transform(values)
    except Exception:
        raise PreparationBlocked("LOCKED_TRANSFORM_FAILED") from None


def inspect_code_plan(config: Mapping[str, Any], root: Path) -> dict[str, Any]:
    """정해진 TOML 세 개만 읽는다. 지정 DB/CSV/모델 경로의 stat도 하지 않는다."""
    require(config.get("protocol", {}).get("outcome_version") == OUTCOME_VERSION,
            "OUTCOME_VERSION_MISMATCH")
    protocol = config["protocol"]
    require(protocol.get("test_year") == 2026
            and all(protocol.get(name) is False for name in (
                "test_fit_allowed", "test_model_selection_allowed", "test_performance_allowed"))
            and protocol.get("unknown_outcome_policy") == "retain_unresolved_never_fill_success",
            "TEST_PROTECTION_CONTRACT_CHANGED")
    sources = config.get("sources", {})
    gates = config.get("confirmation", {})
    require(sources.get("candidate_patient_csv") is not None, "CANDIDATE_PATH_SLOT_REQUIRED")
    require(not (root / "configs").is_symlink(), "CODE_CONFIG_SYMLINK_REFUSED")
    names = ("p3_stage1_temporal_validation_v3_1_v2.toml",
             "p3_stage2_structured_dynamic_temporal_validation_v3_1.toml",
             "p2_nested_development_validation_v3_1_derived_readmission.toml")
    documents, hashes = [], {}
    for name in names:
        path = root / "configs" / name
        require(not path.is_symlink(), "CODE_CONFIG_SYMLINK_REFUSED")
        raw = path.read_bytes()
        documents.append(tomllib.loads(raw.decode("utf-8")))
        hashes[name] = hashlib.sha256(raw).hexdigest()
    require(config.get("locked_code_config_sha256") == hashes, "LOCKED_CODE_CONFIG_HASH_MISMATCH")
    stage1, stage2, folds = documents
    require(stage1["primary_model"]["num_boost_round"] == 62
            and stage1["calibration"]["method"] == "platt"
            and stage2["training"]["fixed_epochs"] == 21
            and folds["split"]["training_end"] == "2023-12-31"
            and folds["split"]["n_splits"] == 5, "LOCKED_CODE_CONTRACT_CHANGED")
    missing = []
    for ok, code in (
        (bool(sources.get("database_path")), "DATABASE_PATH_MISSING"),
        (bool(sources.get("candidate_patient_csv")), "CANDIDATE_CSV_PATH_MISSING"),
        (bool(sources.get("candidate_patient_column")), "CANDIDATE_PATIENT_COLUMN_MISSING"),
        (gates.get("schema_mapping_verified") is True, "DATABASE_SCHEMA_MAPPING_PENDING"),
        (gates.get("new_data_as_of_confirmed") is True, "NEW_OBSERVATION_CUTOFF_PENDING"),
        (gates.get("nursing_timestamp_semantics_verified") is True, "NURSING_TIMESTAMP_MAPPING_PENDING"),
        (gates.get("artifact_inventory_completed") is True, "MODEL_ARTIFACT_INVENTORY_PENDING"),
    ):
        if not ok:
            missing.append(code)
    # 승인된 실자료 loader 연결 전에는 설정을 채웠더라도 실행 준비 완료로 표시하지 않는다.
    missing.append("APPROVED_DATA_LOADER_NOT_CONNECTED")
    return {"status": "CODE_ONLY_PREPARATION", "blockers": missing,
            "source_config_sha256": hashes,
            "stage1": {"raw_features": stage1["features"]["feature_count"],
                       "transformed_features": stage1["features"]["transformed_feature_count"],
                       "model": stage1["primary_model"]["family"], "rounds": 62,
                       "calibration": "platt", "fit_scope": "2016_2023_development_only",
                       "saved_models_configured": stage1["privacy"]["models_saved"],
                       "artifact_existence_checked": False},
            "stage2": {"model": stage2["model"]["family"], "fixed_epochs": 21,
                       "dynamic_features": stage2["feature_contract"]["dynamic_feature_count"],
                       "fit_scope": "2016_2023_development_only",
                       "saved_models_configured": stage2["privacy"]["models_saved"],
                       "artifact_existence_checked": False},
            "clinical_files_opened": 0, "test_performance_computed": False,
            "new_folds_created": False}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="DB를 열지 않는 V3.1 코드 준비 검사")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args(argv)
    try:
        path = args.config.absolute()
        require(path.parent == PROJECT / "configs" and not path.is_symlink()
                and not path.parent.is_symlink(), "CODE_CONFIG_PATH_REQUIRED")
        config = tomllib.loads(path.read_text(encoding="utf-8"))
        report = inspect_code_plan(config, PROJECT)
        from p3_stage3_text_contract_v3_1 import validate_comparison_plan
        stage3_path = PROJECT / "configs/p3_stage3_text_development_v3_1.toml"
        require(not stage3_path.is_symlink(), "CODE_CONFIG_SYMLINK_REFUSED")
        stage3_raw = stage3_path.read_bytes()
        stage3_plan = tomllib.loads(stage3_raw.decode("utf-8"))
        validate_comparison_plan(stage3_plan)
        report["stage3"] = {
            "status": "INPUT_CONTRACT_ONLY_TRAINING_NOT_IMPLEMENTED",
            "comparison_plan_sha256": hashlib.sha256(stage3_raw).hexdigest(),
            "comparisons": stage3_plan["comparison"]["comparisons"],
            "new_folds_created": False,
            "actual_nursing_records_checked": False,
        }
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    except Exception:
        print('{"status":"BLOCKED","code":"CODE_PLAN_INVALID","clinical_files_opened":0}')
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
