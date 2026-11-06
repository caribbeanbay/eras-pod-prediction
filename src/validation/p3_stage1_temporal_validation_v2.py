"""Adjudicated one-time Stage 1 temporal validation for the locked V3.1 design.

The command verifies every development lock before scoring the 2024--2025
outer temporal cohort.  It refits the selected LightGBM and its locked Platt
calibrator from outer-training information only, evaluates the already-locked
operating points, and includes the already-selected strict logistic regression
as an uncalibrated comparator.  No model, prediction, identifier, date, or row
level value is persisted.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import io
import json
import math
import os
import platform
import secrets
import sys
import tomllib
import warnings
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence, TextIO

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from p1_preflight import PreflightBlocked
import p3_stage1_calibration_lock as calibration
import p3_stage1_lightgbm_strict as lgbm_strict
import p3_stage1_logistic_strict as strict


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "p3_stage1_temporal_validation_v3_1_v2.toml"
EXPECTED_OUTPUT = (
    strict.protected.P2_OUTPUT_ROOT / "p3_stage1_temporal_validation_v3_1_v2_2512.json"
).absolute()
EXPECTED_CALIBRATION_REPORT = calibration.EXPECTED_OUTPUT
EXPECTED_CALIBRATION_CONFIG = calibration.DEFAULT_CONFIG.absolute()
EXPECTED_CALIBRATION_REPORT_SHA256 = "f236d6e38921c61b7d1d095911711aaf8b52fa54dbb84711fc73c92425e0a4bf"
EXPECTED_CALIBRATOR_PARAMETER_SHA256 = "2a9c14a5c231f4bba737a5cb8b597ca4b5254e2640bedbd2589e215bd352148b"
EXPECTED_STRICT_CODE_SHA256 = "a019354b22c46330bc67cebba12d6543bd93434bfbb13439395beccb4b6fb954"
EXPECTED_LGBM_CODE_SHA256 = "d584b3d22bfd78a902b9880abea3b37ef1a7b62724e9130d8aa4fc6688a897a6"

REPORT_VERSION = "p3_stage1_temporal_validation_v2"
EXPERIMENT_VERSION = "stage1_preop_temporal_validation_v3_1_v2_adjudicated"
MODE = "one_time_sealed_temporal_validation"
PRIMARY_MODEL = "locked_calibrated_lightgbm"
COMPARATOR_MODEL = "uncalibrated_locked_logistic_regression"
LOCKED_ROUNDS = 62
LOCKED_CALIBRATOR = "platt"
LR_C = 0.01
N_BOOTSTRAP = 2000
BOOTSTRAP_SEED = 20260830
MIN_VALID_BOOTSTRAP = 1900
MIN_CELL_COUNT = 10
EXPECTED_TRAIN_EPISODES = 5424
EXPECTED_TRAIN_PATIENTS = 5386
EXPECTED_TEMPORAL_EPISODES = 941
EXPECTED_CANONICAL_ELIGIBLE = 6857
EXPECTED_UNRESOLVED_OR_TEMPORAL_CARRYOVER_EXCLUDED = (
    EXPECTED_CANONICAL_ELIGIBLE
    - EXPECTED_TRAIN_EPISODES
    - EXPECTED_TEMPORAL_EPISODES
)
SCREENING_THRESHOLD = 0.3496577277528476
HIGH_SPECIFICITY_THRESHOLD = 0.42708062966643406
THRESHOLD_RULE = calibration.THRESHOLD_RULE
DCA_THRESHOLDS = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50)
GROUPS = ("DG_PPG", "TG_PG")
ATTEMPT_MARKER_NAME = ".p3_stage1_temporal_validation_v3_1_v2_2512.attempt.lock"
_EVALUATION_STARTED = False
_ACTIVE_PARENT_FD = -1
_CURRENT_STAGE = "NOT_STARTED"


def _progress(stage: str, *, completed: int | None = None, total: int | None = None) -> None:
    """Render only allowlisted aggregate progress; never render row values."""
    global _CURRENT_STAGE
    _CURRENT_STAGE = stage
    suffix = ""
    if completed is not None and total is not None:
        suffix = f", completed={int(completed)}, total={int(total)}"
    print(f"[p3.stage1.temporal.progress] stage={stage}{suffix}", flush=True)


def _close_active_parent() -> None:
    global _ACTIVE_PARENT_FD
    if _ACTIVE_PARENT_FD >= 0:
        try:
            os.close(_ACTIVE_PARENT_FD)
        except OSError:
            pass
        _ACTIVE_PARENT_FD = -1

ROOT_KEYS = {
    "report_version", "status", "experiment", "cohort", "feature_contract",
    "model_lock", "calibration_lock", "metric_definitions", "overall_performance",
    "logistic_comparator", "paired_comparison", "operating_points",
    "subgroup_performance", "decision_curve", "calibration_bins",
    "bootstrap", "runtime", "integrity", "execution", "privacy",
}
CI_KEYS = {"point_estimate", "ci_status", "valid_replicates", "lower_95", "upper_95"}
METRIC_NAMES = ("failure_auroc", "failure_average_precision", "brier_score", "calibration_intercept_in_large", "calibration_slope")
THRESHOLD_METRICS = ("sensitivity", "specificity", "ppv", "npv")


@dataclass(frozen=True)
class TemporalSettings:
    stage12_path: Path
    semantic_manifest_path: Path
    canonical_artifact_path: Path
    canonical_manifest_path: Path
    fold_artifact_path: Path
    fold_manifest_path: Path
    nested_fold_config_path: Path
    lightgbm_selection_report_path: Path
    logistic_selection_report_path: Path
    calibration_lock_report_path: Path
    calibration_lock_config_path: Path
    report_path: Path
    min_cell_count: int
    bootstrap_replicates: int
    bootstrap_seed: int
    minimum_valid_replicates: int
    screening_threshold: float
    high_specificity_threshold: float
    temporal_runner_sha256: str


class TemporalValidationBlocked(PreflightBlocked):
    def __init__(self, stage: str, blocker_code: str, exception_type: str = "PreflightBlocked") -> None:
        super().__init__(blocker_code)
        self.stage = stage
        self.blocker_code = blocker_code
        self.exception_type = exception_type


def _mapping(value: object, message: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise PreflightBlocked(message)
    return value


def _strict_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _resolve(raw: object) -> Path:
    if not isinstance(raw, str) or not raw or "\x00" in raw:
        raise PreflightBlocked("temporal path invalid")
    path = Path(raw)
    if path.is_absolute() or ".." in path.parts:
        raise PreflightBlocked("temporal path invalid")
    return (PROJECT_ROOT / path).absolute()


def _snapshot(path: Path) -> tuple[bytes, str]:
    payload = path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if not strict._valid_nonzero_hash(digest):
        raise PreflightBlocked("snapshot SHA invalid")
    return payload, digest


def _read_toml_snapshot(path: Path) -> tuple[dict[str, Any], str]:
    payload, digest = _snapshot(path)
    parsed = tomllib.loads(payload.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise PreflightBlocked("temporal config invalid")
    return parsed, digest


def _read_json_locked(path: Path, expected_sha: str, validator: Callable[[Mapping[str, Any]], None]) -> tuple[dict[str, Any], str]:
    payload, digest = _snapshot(path)
    if not hmac.compare_digest(digest.lower(), expected_sha.lower()):
        raise PreflightBlocked("locked report SHA mismatch")
    parsed = json.loads(payload.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise PreflightBlocked("locked report JSON invalid")
    validator(parsed)
    return parsed, digest


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _assert_snapshots_unchanged(
    snapshots: Sequence[tuple[Path, str]], *, message: str
) -> None:
    for path, expected in snapshots:
        if not hmac.compare_digest(_sha(path), expected):
            raise PreflightBlocked(message)


def _runtime_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "lightgbm": str(lgbm_strict._lightgbm().__version__),
    }


EXPECTED_RUNTIME = {
    "python": "3.12.3",
    "numpy": "1.26.4",
    "pandas": "2.2.3",
    "scikit_learn": "1.6.1",
    "lightgbm": "4.5.0",
}


def validate_config(config: Mapping[str, Any]) -> TemporalSettings:
    expected_sections = {
        "experiment", "source", "features", "primary_model", "comparator_model",
        "calibration", "operating_points", "bootstrap", "subgroups",
        "decision_curve", "calibration_bins", "expected_counts", "metrics",
        "privacy", "runtime", "output",
    }
    if set(config) != expected_sections:
        raise PreflightBlocked("temporal configuration schema invalid")
    experiment = _mapping(config["experiment"], "experiment invalid")
    source = _mapping(config["source"], "source invalid")
    features = _mapping(config["features"], "features invalid")
    primary = _mapping(config["primary_model"], "primary model invalid")
    comparator = _mapping(config["comparator_model"], "comparator invalid")
    calibrator = _mapping(config["calibration"], "calibration invalid")
    operating = _mapping(config["operating_points"], "operating invalid")
    metrics = _mapping(config["metrics"], "metrics invalid")
    bootstrap = _mapping(config["bootstrap"], "bootstrap invalid")
    subgroups = _mapping(config["subgroups"], "subgroup invalid")
    dca = _mapping(config["decision_curve"], "DCA invalid")
    bins = _mapping(config["calibration_bins"], "calibration bins invalid")
    counts = _mapping(config["expected_counts"], "expected counts invalid")
    privacy = _mapping(config["privacy"], "privacy invalid")
    runtime = _mapping(config["runtime"], "runtime invalid")
    output = _mapping(config["output"], "output invalid")
    if experiment != {
        "version": EXPERIMENT_VERSION, "mode": MODE,
        "outcome_version": strict.EXPECTED_OUTCOME_VERSION,
        "positive_class": "failure", "prediction_time": strict.PREDICTION_TIME,
        "prediction_time_anchor": strict.PREDICTION_TIME_ANCHOR,
        "temporal_window": "2024-01-01_through_2025-12-31",
        "development_reopened": False, "deployment_use": False,
        "estimand": "episode_weighted", "uncertainty_unit": "patient_cluster",
    }:
        raise PreflightBlocked("temporal experiment contract invalid")
    path_names = (
        "stage12_path", "semantic_manifest_path", "canonical_artifact_path",
        "canonical_manifest_path", "fold_artifact_path", "fold_manifest_path",
        "nested_fold_config_path", "lightgbm_selection_report_path",
        "logistic_selection_report_path", "calibration_lock_report_path",
        "calibration_lock_config_path",
    )
    required_source = {*path_names, "lightgbm_selection_report_sha256", "logistic_selection_report_sha256", "calibration_lock_report_sha256", "logistic_strict_code_sha256", "lightgbm_strict_code_sha256", "temporal_runner_sha256", "patient_column", "surgery_date_column"}
    paths = {name: _resolve(source.get(name)) for name in path_names}
    expected_paths = {
        "stage12_path": strict.EXPECTED_STAGE12_PATH,
        "semantic_manifest_path": strict.EXPECTED_SCHEMA_MANIFEST,
        "canonical_artifact_path": strict.EXPECTED_CANONICAL_ARTIFACT,
        "canonical_manifest_path": strict.EXPECTED_CANONICAL_MANIFEST,
        "fold_artifact_path": strict.EXPECTED_FOLD_ARTIFACT,
        "fold_manifest_path": strict.EXPECTED_FOLD_MANIFEST,
        "nested_fold_config_path": strict.EXPECTED_NESTED_CONFIG,
        "lightgbm_selection_report_path": calibration.EXPECTED_LGBM_SELECTION_REPORT,
        "logistic_selection_report_path": calibration.EXPECTED_LR_SELECTION_REPORT,
        "calibration_lock_report_path": EXPECTED_CALIBRATION_REPORT,
        "calibration_lock_config_path": EXPECTED_CALIBRATION_CONFIG,
    }
    if set(source) != required_source or paths != expected_paths or any((
        source.get("lightgbm_selection_report_sha256") != calibration.EXPECTED_LGBM_SELECTION_SHA256,
        source.get("logistic_selection_report_sha256") != calibration.EXPECTED_LR_SELECTION_SHA256,
        source.get("calibration_lock_report_sha256") != EXPECTED_CALIBRATION_REPORT_SHA256,
        source.get("logistic_strict_code_sha256") != EXPECTED_STRICT_CODE_SHA256,
        source.get("lightgbm_strict_code_sha256") != EXPECTED_LGBM_CODE_SHA256,
        not strict._valid_nonzero_hash(source.get("temporal_runner_sha256")),
        source.get("patient_column") != strict.PATIENT_COLUMN,
        source.get("surgery_date_column") != strict.SURGERY_DATE_COLUMN,
    )):
        raise PreflightBlocked("temporal source contract invalid")
    if features != {
        "policy_version": strict.FEATURE_POLICY_VERSION,
        "manifest_sha256": strict.FEATURE_MANIFEST_SHA256,
        "feature_count": strict.FEATURE_COUNT,
        "transformed_feature_count": strict.TRANSFORMED_FEATURE_COUNT,
        "preprocessing_fit_scope": "full_outer_training_only",
        "temporal_preprocessing_fit": False,
    }:
        raise PreflightBlocked("temporal feature contract invalid")
    if set(primary) != {"family", "candidate_id", "candidate_parameters", "num_boost_round", "early_stopping", "seed", "num_threads", "temporal_retuning"} or any((
        primary.get("family") != "lightgbm", primary.get("candidate_id") != "lgbm_01",
        primary.get("candidate_parameters") != dict(calibration.SELECTED_CANDIDATE),
        primary.get("num_boost_round") != LOCKED_ROUNDS,
        primary.get("early_stopping") is not False, primary.get("seed") != 42,
        primary.get("num_threads") != 1, primary.get("temporal_retuning") is not False,
    )):
        raise PreflightBlocked("temporal primary model contract invalid")
    if comparator != {"family": "logistic_regression", "role": "uncalibrated_locked_comparator", "c": LR_C, "class_weight": "none", "temporal_calibration": False, "temporal_threshold_derivation": False, "temporal_retuning": False}:
        raise PreflightBlocked("temporal comparator contract invalid")
    if calibrator != {"method": LOCKED_CALIBRATOR, "input_scale": "clipped_logit_raw_probability", "clip_epsilon": calibration.CLIP_EPSILON, "parameter_contract_version": calibration.CALIBRATOR_PARAMETER_CONTRACT_VERSION, "parameter_sha256": EXPECTED_CALIBRATOR_PARAMETER_SHA256, "refit_source": "identical_outer_training_oof_only", "temporal_refit": False}:
        raise PreflightBlocked("temporal calibrator contract invalid")
    if operating != {"source": "locked_calibration_report", "classification_rule": THRESHOLD_RULE, "preserve_full_binary64_precision": True, "temporal_threshold_selection": False, "screening_threshold": SCREENING_THRESHOLD, "high_specificity_threshold": HIGH_SPECIFICITY_THRESHOLD, "y_one_meaning": "failure", "score_meaning": "p_failure", "canonical_label_one_meaning": "success", "canonical_label_zero_meaning": "failure", "model_target_formula": "y_failure_equals_one_minus_canonical_v3_label"}:
        raise PreflightBlocked("temporal operating point contract invalid")
    if metrics != {"auprc_definition": "sklearn_average_precision_score", "brier_definition": "mean_squared_error_of_p_failure_and_binary_failure_outcome", "calibration_intercept_definition": "unpenalized_logistic_offset_logit_p_slope_fixed_one", "calibration_slope_definition": "unpenalized_logistic_free_intercept_and_slope_on_logit_p", "calibration_clip_epsilon": calibration.CLIP_EPSILON, "same_evaluable_cohort_for_primary_and_comparator": True}:
        raise PreflightBlocked("temporal metric definition contract invalid")
    if bootstrap != {"unit": "patient_cluster", "replicates": N_BOOTSTRAP, "seed": BOOTSTRAP_SEED, "confidence_level": 0.95, "interval": "percentile", "minimum_valid_replicates": MIN_VALID_BOOTSTRAP, "rng": "PCG64", "quantile_method": "linear", "exact_replicates_no_redraw": True, "metric_specific_validity": True, "episode_sampling": False, "deduplication": False, "stratification": False, "model_refit_within_bootstrap": False}:
        raise PreflightBlocked("temporal bootstrap contract invalid")
    if subgroups != {"variable": "surgery_group", "levels": list(GROUPS), "role": "descriptive_only", "used_for_selection": False} or dca != {"probability_thresholds": list(DCA_THRESHOLDS), "model": "calibrated_locked_lightgbm_only", "used_for_selection": False} or bins != {"maximum_count": 10, "method": "up_to_ten_equal_frequency_no_tie_split", "split_ties": False, "small_bin_action": "adjacent_merge_then_whole_table_suppression", "whole_table_suppression_if_any_bin_below_privacy_threshold": True}:
        raise PreflightBlocked("temporal secondary analysis contract invalid")
    if counts != {"outer_training_episodes": EXPECTED_TRAIN_EPISODES, "outer_training_patients": EXPECTED_TRAIN_PATIENTS, "temporal_validation_episodes": EXPECTED_TEMPORAL_EPISODES, "modeling_excluded_or_temporal_carryover": EXPECTED_UNRESOLVED_OR_TEMPORAL_CARRYOVER_EXCLUDED, "patient_overlap": 0, "forbidden_2026_episodes": 0, "canonical_eligible_episodes": EXPECTED_CANONICAL_ELIGIBLE}:
        raise PreflightBlocked("temporal expected counts invalid")
    threshold = privacy.get("min_cell_count")
    if runtime != EXPECTED_RUNTIME:
        raise PreflightBlocked("temporal runtime config invalid")
    if privacy != {"min_cell_count": threshold, "aggregate_only": True, "row_level_output": False, "identifiers_rendered": False, "predictions_saved": False, "models_saved": False, "complementary_suppression": True, "privacy_count_basis": "distinct_patients"} or not _strict_int(threshold) or int(threshold) != MIN_CELL_COUNT or output != {"report_path": output.get("report_path"), "no_overwrite": True, "completed_report_immutable": True} or _resolve(output.get("report_path")) != EXPECTED_OUTPUT:
        raise PreflightBlocked("temporal privacy/output contract invalid")
    strict.protected.assert_no_identifier_features(strict.FEATURE_COLUMNS, context="p3.stage1.temporal.features")
    return TemporalSettings(**paths, report_path=EXPECTED_OUTPUT, min_cell_count=int(threshold), bootstrap_replicates=N_BOOTSTRAP, bootstrap_seed=BOOTSTRAP_SEED, minimum_valid_replicates=MIN_VALID_BOOTSTRAP, screening_threshold=SCREENING_THRESHOLD, high_specificity_threshold=HIGH_SPECIFICITY_THRESHOLD, temporal_runner_sha256=str(source["temporal_runner_sha256"]))


def _validate_calibration_lock(report: Mapping[str, Any]) -> None:
    calibration.validate_report(report)
    selected = _mapping(_mapping(report["calibration_selection"], "calibration selection missing")["selected_method_full_oof_fit"], "calibrator fit missing")
    methods = _mapping(report["calibration_selection"], "calibration selection missing")["selected_method"]
    model = _mapping(report["model_lock"], "model lock missing")
    if methods.get("method") != LOCKED_CALIBRATOR or selected.get("method") != LOCKED_CALIBRATOR or selected.get("parameter_sha256") != EXPECTED_CALIBRATOR_PARAMETER_SHA256 or model.get("locked_full_training_num_boost_round") != LOCKED_ROUNDS:
        raise PreflightBlocked("calibration lock content mismatch")


def _locked_thresholds(report: Mapping[str, Any]) -> dict[str, float]:
    operating = _mapping(report["operating_points"], "operating points missing")
    result: dict[str, float] = {}
    for name in ("screening", "high_specificity"):
        point = _mapping(operating.get(name), "locked operating point missing")
        value = point.get("threshold")
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(float(value)) or not 0.0 <= float(value) <= 1.0:
            raise PreflightBlocked("locked threshold invalid")
        result[name] = float(value)
    if (
        result != {
            "screening": SCREENING_THRESHOLD,
            "high_specificity": HIGH_SPECIFICITY_THRESHOLD,
        }
        or float(result["screening"]).hex() != float(SCREENING_THRESHOLD).hex()
        or float(result["high_specificity"]).hex()
        != float(HIGH_SPECIFICITY_THRESHOLD).hex()
    ):
        raise PreflightBlocked("locked threshold precision mismatch")
    return result


def _as_calibration_settings(settings: TemporalSettings) -> calibration.CalibrationSettings:
    return calibration.CalibrationSettings(
        stage12_path=settings.stage12_path,
        semantic_manifest_path=settings.semantic_manifest_path,
        canonical_artifact_path=settings.canonical_artifact_path,
        canonical_manifest_path=settings.canonical_manifest_path,
        fold_artifact_path=settings.fold_artifact_path,
        fold_manifest_path=settings.fold_manifest_path,
        nested_fold_config_path=settings.nested_fold_config_path,
        lightgbm_selection_report_path=settings.lightgbm_selection_report_path,
        logistic_selection_report_path=settings.logistic_selection_report_path,
        report_path=calibration.EXPECTED_OUTPUT,
        min_cell_count=settings.min_cell_count, n_splits=5, seed=42,
        num_threads=1, num_boost_round=1000, early_stopping_rounds=50,
    )


def _assert_patient_disjoint(
    training_patients: Sequence[object], temporal_patients: Sequence[object]
) -> None:
    training = set(training_patients)
    temporal = set(temporal_patients)
    if not training or not temporal or training.intersection(temporal):
        raise PreflightBlocked("temporal patient overlap")


def prepare_outer_data(canonical_frame: pd.DataFrame, fold_frame: pd.DataFrame, stage12_frame: pd.DataFrame, *, settings: TemporalSettings) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.DataFrame, pd.DataFrame, pd.Series]:
    canonical_label = canonical_frame[strict.canonical.CANONICAL_LABEL]
    composite = canonical_frame["composite_outcome_status"]
    if (
        not canonical_label.loc[composite.eq("success")].eq(1).all()
        or not canonical_label.loc[composite.eq("failure")].eq(0).all()
        or not canonical_label.loc[composite.eq("outcome_unresolved")].isna().all()
    ):
        raise PreflightBlocked("canonical-to-failure direction mapping invalid")
    cal_settings = _as_calibration_settings(settings)
    train_selected, x_train, y_train, _ = lgbm_strict.prepare_inner_training_data(canonical_frame, fold_frame, stage12_frame, settings=calibration._as_lgbm_settings(cal_settings))
    temporal_keys = fold_frame.loc[fold_frame["outer_role"].eq("temporal_validation"), [strict.canonical.PROTECTED_EPISODE_KEY, strict.canonical.PROTECTED_PATIENT_KEY]].copy()
    selected = temporal_keys.merge(canonical_frame[[strict.canonical.PROTECTED_EPISODE_KEY, strict.canonical.PROTECTED_PATIENT_KEY, "index_surgery_date", "surgery_group", "composite_outcome_status", strict.canonical.CANONICAL_LABEL, strict.canonical.MODELING_ELIGIBLE, "outcome_version"]], on=[strict.canonical.PROTECTED_EPISODE_KEY, strict.canonical.PROTECTED_PATIENT_KEY], how="left", validate="one_to_one")
    source = stage12_frame[["episode_key", *strict.FEATURE_COLUMNS]].copy()
    selected = selected.merge(source, left_on=strict.canonical.PROTECTED_EPISODE_KEY, right_on="episode_key", how="left", validate="one_to_one", indicator=True)
    if len(train_selected) != EXPECTED_TRAIN_EPISODES or train_selected[strict.canonical.PROTECTED_PATIENT_KEY].nunique() != EXPECTED_TRAIN_PATIENTS or len(selected) != EXPECTED_TEMPORAL_EPISODES or not selected["_merge"].eq("both").all() or selected[strict.canonical.CANONICAL_LABEL].isna().any() or not selected[strict.canonical.CANONICAL_LABEL].isin([0, 1]).all() or not selected[strict.canonical.MODELING_ELIGIBLE].eq(True).all() or not selected["outcome_version"].eq(strict.EXPECTED_OUTCOME_VERSION).all() or not selected["surgery_group"].isin(GROUPS).all():
        raise PreflightBlocked("temporal cohort contract invalid")
    selected = selected.drop(columns=["_merge", "episode_key"])
    dates = pd.to_datetime(selected["index_surgery_date"], errors="coerce")
    if dates.isna().any() or dates.lt(pd.Timestamp("2024-01-01")).any() or dates.ge(pd.Timestamp("2026-01-01")).any():
        raise PreflightBlocked("temporal date window invalid")
    _assert_patient_disjoint(
        train_selected[strict.canonical.PROTECTED_PATIENT_KEY].to_numpy(),
        selected[strict.canonical.PROTECTED_PATIENT_KEY].to_numpy(),
    )
    x_temporal = strict.strict_numeric_features(selected)
    y_temporal = (1 - selected[strict.canonical.CANONICAL_LABEL].astype(int)).astype(int)
    if not y_temporal.eq(
        selected["composite_outcome_status"].eq("failure").astype(int)
    ).all():
        raise PreflightBlocked("failure target inversion invalid")
    if set(y_temporal.unique()) != {0, 1}:
        raise PreflightBlocked("temporal class support invalid")
    return train_selected, x_train, y_train, selected, x_temporal, y_temporal


def _validate_canonical_cohort_state(
    canonical_frame: pd.DataFrame,
    *,
    temporal_carryover_excluded: int,
    min_cell_count: int,
) -> dict[str, Any]:
    """Recompute the protected cohort flow without publishing small cells."""
    required = {
        "index_surgery_date",
        "composite_outcome_status",
        strict.canonical.CANONICAL_LABEL,
        strict.canonical.MODELING_ELIGIBLE,
    }
    if not required.issubset(canonical_frame.columns):
        raise PreflightBlocked("canonical cohort schema invalid")
    dates = pd.to_datetime(canonical_frame["index_surgery_date"], errors="coerce")
    label = canonical_frame[strict.canonical.CANONICAL_LABEL]
    eligible = canonical_frame[strict.canonical.MODELING_ELIGIBLE]
    status = canonical_frame["composite_outcome_status"]
    success_status = status.eq("success")
    failure_status = status.eq("failure")
    unresolved_status = status.eq("outcome_unresolved")
    status_valid = status.isin(["success", "failure", "outcome_unresolved"])
    label_valid = (
        (success_status & label.eq(1))
        | (failure_status & label.eq(0))
        | (unresolved_status & label.isna())
    )
    eligibility_valid = (
        eligible.isin([True, False])
        & ~(unresolved_status & eligible.eq(True))
        & ~(eligible.eq(True) & ~(success_status | failure_status))
    )
    resolved_modeling = (
        (success_status | failure_status) & eligible.eq(True) & label.isin([0, 1])
    )
    modeling_excluded = ~resolved_modeling
    if (
        len(canonical_frame) != EXPECTED_CANONICAL_ELIGIBLE
        or dates.isna().any()
        or int(dates.ge(pd.Timestamp("2026-01-01")).sum()) != 0
        or not status_valid.all()
        or not label_valid.all()
        or eligible.isna().any()
        or not eligibility_valid.all()
        or not _strict_int(temporal_carryover_excluded)
        or not 0 < temporal_carryover_excluded < min_cell_count
        or int(resolved_modeling.sum())
        != EXPECTED_TRAIN_EPISODES
        + EXPECTED_TEMPORAL_EPISODES
        + temporal_carryover_excluded
        or int(modeling_excluded.sum()) + temporal_carryover_excluded
        != EXPECTED_UNRESOLVED_OR_TEMPORAL_CARRYOVER_EXCLUDED
    ):
        raise PreflightBlocked("canonical cohort state invalid")
    return {
        "canonical_total": int(len(canonical_frame)),
        "overall_modeling_excluded": int(modeling_excluded.sum()),
        "forbidden_2026": 0,
        "dates": dates,
    }


def _fit_primary(x_train: pd.DataFrame, y_train: pd.Series, x_temporal: pd.DataFrame, *, settings: TemporalSettings) -> np.ndarray:
    lgb_settings = calibration._as_lgbm_settings(_as_calibration_settings(settings))
    preprocessor = clone(lgbm_strict._make_preprocessor(lgb_settings))
    train = np.asarray(preprocessor.fit_transform(x_train), dtype=float)
    temporal = np.asarray(preprocessor.transform(x_temporal), dtype=float)
    if train.shape != (len(x_train), strict.TRANSFORMED_FEATURE_COUNT) or temporal.shape != (len(x_temporal), strict.TRANSFORMED_FEATURE_COUNT) or not np.isfinite(train).all() or not np.isfinite(temporal).all():
        raise PreflightBlocked("temporal transformed feature contract invalid")
    lgb = lgbm_strict._lightgbm()
    dataset = lgb.Dataset(train, label=np.asarray(y_train, dtype=int), free_raw_data=True)
    out, err = io.StringIO(), io.StringIO()
    with warnings.catch_warnings(record=True) as captured, redirect_stdout(out), redirect_stderr(err):
        warnings.simplefilter("always")
        booster = lgb.train(lgbm_strict._base_lgb_params(lgb_settings, calibration.SELECTED_CANDIDATE), dataset, num_boost_round=LOCKED_ROUNDS, callbacks=[lgb.log_evaluation(period=0)])
        probability = np.asarray(booster.predict(temporal, num_iteration=LOCKED_ROUNDS), dtype=float)
    if captured or out.getvalue() or err.getvalue() or probability.shape != (len(x_temporal),) or not np.isfinite(probability).all() or ((probability < 0) | (probability > 1)).any():
        raise PreflightBlocked("locked LightGBM fit invalid")
    return probability


def _fit_comparator(x_train: pd.DataFrame, y_train: pd.Series, x_temporal: pd.DataFrame, *, settings: TemporalSettings) -> np.ndarray:
    strict_settings = lgbm_strict._as_strict_settings(calibration._as_lgbm_settings(_as_calibration_settings(settings)))
    pipeline = strict._make_pipeline(strict_settings, c_value=LR_C, class_weight_name="none")
    out, err = io.StringIO(), io.StringIO()
    with warnings.catch_warnings(record=True) as captured, redirect_stdout(out), redirect_stderr(err):
        warnings.simplefilter("always")
        pipeline.fit(x_train, y_train)
        probability = np.asarray(pipeline.predict_proba(x_temporal)[:, 1], dtype=float)
    if captured or out.getvalue() or err.getvalue() or probability.shape != (len(x_temporal),) or not np.isfinite(probability).all() or ((probability < 0) | (probability > 1)).any():
        raise PreflightBlocked("locked logistic comparator fit invalid")
    return probability


def _calibration_intercept_in_large(
    probability: Sequence[float], outcome: Sequence[int]
) -> float:
    """Unpenalized logistic intercept with logit(p) included as offset."""
    p = np.asarray(probability, dtype=float)
    y = calibration._validated_binary_outcome(outcome)
    offset = calibration._logit(p)
    alpha = 0.0
    converged = False
    for _ in range(200):
        fitted = calibration._sigmoid(offset + alpha)
        score = float(np.sum(y - fitted))
        information = float(np.sum(fitted * (1.0 - fitted)))
        if not math.isfinite(score) or not math.isfinite(information) or information <= 1e-12:
            raise PreflightBlocked("calibration intercept nonidentifiable")
        step = score / information
        alpha += step
        if abs(step) < 1e-9 and abs(score) < 1e-7:
            converged = True
            break
    if not converged or not math.isfinite(alpha):
        raise PreflightBlocked("calibration intercept did not converge")
    return float(alpha)


def _binary_domain(outcome: object, *, require_both: bool) -> np.ndarray:
    try:
        numeric = np.asarray(outcome, dtype=float)
    except (TypeError, ValueError) as exc:
        raise PreflightBlocked("temporal binary outcome invalid") from exc
    if (
        numeric.ndim != 1
        or len(numeric) == 0
        or not np.isfinite(numeric).all()
        or not np.equal(numeric, np.floor(numeric)).all()
        or not np.isin(numeric, [0.0, 1.0]).all()
        or (require_both and set(np.unique(numeric)) != {0.0, 1.0})
    ):
        raise PreflightBlocked("temporal binary outcome invalid")
    return numeric.astype(np.int8)


def _metric_values(y: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    outcome = _binary_domain(y, require_both=True)
    probability = np.asarray(probability, dtype=float)
    _, slope = calibration._fit_logistic_coefficients(probability, outcome)
    return {
        "failure_auroc": float(roc_auc_score(outcome, probability)),
        "failure_average_precision": float(
            average_precision_score(outcome, probability)
        ),
        "brier_score": float(brier_score_loss(outcome, probability)),
        "calibration_intercept_in_large": _calibration_intercept_in_large(
            probability, outcome
        ),
        "calibration_slope": float(slope),
    }


def _single_metric(name: str, y: np.ndarray, probability: np.ndarray) -> float:
    outcome = _binary_domain(
        y,
        require_both=name
        in {
            "failure_auroc",
            "calibration_intercept_in_large",
            "calibration_slope",
        },
    )
    p = np.asarray(probability, dtype=float)
    if name == "failure_auroc":
        return float(roc_auc_score(outcome, p))
    if name == "failure_average_precision":
        if int(outcome.sum()) == 0:
            raise PreflightBlocked("average precision has no positive outcome")
        return float(average_precision_score(outcome, p))
    if name == "brier_score":
        return float(brier_score_loss(outcome, p))
    if name == "calibration_intercept_in_large":
        return _calibration_intercept_in_large(p, outcome)
    if name == "calibration_slope":
        return float(calibration._fit_logistic_coefficients(p, outcome)[1])
    raise PreflightBlocked("unknown temporal metric")


def classify_at_locked_threshold(probability: Sequence[float], threshold: float) -> np.ndarray:
    values = np.asarray(probability, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all() or not math.isfinite(float(threshold)):
        raise PreflightBlocked("locked threshold input invalid")
    return values >= float(threshold)


def _threshold_values(y: np.ndarray, probability: np.ndarray, threshold: float) -> tuple[dict[str, float], dict[str, int]]:
    prediction = classify_at_locked_threshold(probability, threshold)
    outcome = _binary_domain(y, require_both=False)
    tp = int(np.sum(prediction & (outcome == 1))); fn = int(np.sum((~prediction) & (outcome == 1)))
    tn = int(np.sum((~prediction) & (outcome == 0))); fp = int(np.sum(prediction & (outcome == 0)))
    metrics = {
        "sensitivity": tp / (tp + fn) if tp + fn else math.nan,
        "specificity": tn / (tn + fp) if tn + fp else math.nan,
        "ppv": tp / (tp + fp) if tp + fp else math.nan,
        "npv": tn / (tn + fn) if tn + fn else math.nan,
    }
    return {name: float(value) for name, value in metrics.items()}, {"true_positive": tp, "false_negative": fn, "true_negative": tn, "false_positive": fp}


def _threshold_patient_counts(
    y: np.ndarray,
    probability: np.ndarray,
    threshold: float,
    patients: Sequence[object],
) -> dict[str, int]:
    prediction = classify_at_locked_threshold(probability, threshold)
    outcome = calibration._validated_binary_outcome(y)
    groups = np.asarray(patients, dtype=object)
    cells = {
        "true_positive_patients": prediction & (outcome == 1),
        "false_negative_patients": (~prediction) & (outcome == 1),
        "true_negative_patients": (~prediction) & (outcome == 0),
        "false_positive_patients": prediction & (outcome == 0),
    }
    return {name: int(len(set(groups[mask]))) for name, mask in cells.items()}


def _operating_point_patient_privacy_safe(
    y: Sequence[int],
    probability: Sequence[float],
    patients: Sequence[object],
    thresholds: Mapping[str, float],
    *,
    min_cell_count: int,
) -> bool:
    """Protect all patient-set atoms recoverable from both locked thresholds."""
    outcome = _binary_domain(y, require_both=True)
    score = np.asarray(probability, dtype=float)
    groups = np.asarray(patients, dtype=object)
    if not (len(outcome) == len(score) == len(groups)) or pd.isna(groups).any():
        raise PreflightBlocked("operating point privacy input invalid")
    low = float(thresholds["screening"])
    high = float(thresholds["high_specificity"])
    if not low < high:
        raise PreflightBlocked("locked threshold ordering invalid")
    for threshold in (low, high):
        patient_counts = _threshold_patient_counts(
            outcome, score, threshold, groups
        )
        if any(
            0 < value < min_cell_count for value in patient_counts.values()
        ):
            return False
    # Each patient/outcome class can contribute episodes below screening,
    # between the two thresholds, and at/above high-specificity.  Counts at
    # both public thresholds reveal unions and intersections of these sets, so
    # every non-empty Venn atom must independently meet the privacy threshold.
    strata = np.select(
        [score < low, score < high],
        [0, 1],
        default=2,
    )
    for outcome_value in (0, 1):
        class_mask = outcome == outcome_value
        patterns: dict[tuple[bool, bool, bool], int] = {}
        for patient in pd.unique(groups[class_mask]):
            patient_strata = set(strata[class_mask & (groups == patient)])
            pattern = tuple(index in patient_strata for index in range(3))
            patterns[pattern] = patterns.get(pattern, 0) + 1
        if any(0 < count < min_cell_count for count in patterns.values()):
            return False
    return True


def _ci(point: float, values: Sequence[float], minimum: int) -> dict[str, Any]:
    valid = np.asarray([value for value in values if math.isfinite(float(value))], dtype=float)
    if len(valid) < minimum:
        return {"point_estimate": float(point), "ci_status": "NONESTIMABLE_INSUFFICIENT_VALID_REPLICATES", "valid_replicates": int(len(valid)), "lower_95": None, "upper_95": None}
    lower, upper = np.percentile(valid, [2.5, 97.5], method="linear")
    return {"point_estimate": float(point), "ci_status": "ESTIMATED", "valid_replicates": int(len(valid)), "lower_95": float(lower), "upper_95": float(upper)}


def patient_cluster_bootstrap(y: Sequence[int], primary_probability: Sequence[float], comparator_probability: Sequence[float], patient_groups: Sequence[object], thresholds: Mapping[str, float], *, replicates: int = N_BOOTSTRAP, seed: int = BOOTSTRAP_SEED, minimum_valid: int = MIN_VALID_BOOTSTRAP, progress: bool = False) -> dict[str, Any]:
    y_array = calibration._validated_binary_outcome(y)
    primary = np.asarray(primary_probability, dtype=float); comparator = np.asarray(comparator_probability, dtype=float); groups = np.asarray(patient_groups, dtype=object)
    if not (len(y_array) == len(primary) == len(comparator) == len(groups)) or pd.isna(groups).any() or len(set(groups)) < 2:
        raise PreflightBlocked("cluster bootstrap input invalid")
    unique = pd.unique(groups)
    locations = {group: np.flatnonzero(groups == group) for group in unique}
    rng = np.random.Generator(np.random.PCG64(seed))
    if rng.bit_generator.__class__.__name__ != "PCG64":
        raise PreflightBlocked("bootstrap RNG contract invalid")
    store: dict[str, dict[str, list[float]]] = {
        "primary": {name: [] for name in METRIC_NAMES},
        "comparator": {name: [] for name in METRIC_NAMES},
        "delta": {
            name: []
            for name in (
                "failure_auroc",
                "failure_average_precision",
                "brier_score_improvement",
            )
        },
    }
    threshold_store = {role: {name: [] for name in THRESHOLD_METRICS} for role in thresholds}
    for replicate_index in range(replicates):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        indices = np.concatenate([locations[group] for group in sampled])
        sample_y = y_array[indices]
        p_metrics: dict[str, float] = {}
        c_metrics: dict[str, float] = {}
        for name in METRIC_NAMES:
            try:
                p_metrics[name] = _single_metric(
                    name, sample_y, primary[indices]
                )
            except (PreflightBlocked, ValueError):
                p_metrics[name] = math.nan
            try:
                c_metrics[name] = _single_metric(
                    name, sample_y, comparator[indices]
                )
            except (PreflightBlocked, ValueError):
                c_metrics[name] = math.nan
        for name in METRIC_NAMES:
            store["primary"][name].append(p_metrics[name]); store["comparator"][name].append(c_metrics[name])
        for name in ("failure_auroc", "failure_average_precision"):
            store["delta"][name].append(
                p_metrics[name] - c_metrics[name]
                if math.isfinite(p_metrics[name]) and math.isfinite(c_metrics[name])
                else math.nan
            )
        store["delta"]["brier_score_improvement"].append(
            c_metrics["brier_score"] - p_metrics["brier_score"]
            if math.isfinite(p_metrics["brier_score"])
            and math.isfinite(c_metrics["brier_score"])
            else math.nan
        )
        for role, threshold in thresholds.items():
            try:
                values, _ = _threshold_values(sample_y, primary[indices], threshold)
            except (PreflightBlocked, ValueError):
                values = {name: math.nan for name in THRESHOLD_METRICS}
            for name in THRESHOLD_METRICS:
                threshold_store[role][name].append(values[name])
        completed = replicate_index + 1
        if progress and (completed % 250 == 0 or completed == replicates):
            _progress("PATIENT_CLUSTER_BOOTSTRAP", completed=completed, total=replicates)
    primary_point = _metric_values(y_array, primary); comparator_point = _metric_values(y_array, comparator)
    return {
        "primary": {name: _ci(primary_point[name], store["primary"][name], minimum_valid) for name in METRIC_NAMES},
        "comparator": {name: _ci(comparator_point[name], store["comparator"][name], minimum_valid) for name in METRIC_NAMES},
        "delta": {
            "failure_auroc": _ci(
                primary_point["failure_auroc"] - comparator_point["failure_auroc"],
                store["delta"]["failure_auroc"], minimum_valid,
            ),
            "failure_average_precision": _ci(
                primary_point["failure_average_precision"]
                - comparator_point["failure_average_precision"],
                store["delta"]["failure_average_precision"], minimum_valid,
            ),
            "brier_score_improvement": _ci(
                comparator_point["brier_score"] - primary_point["brier_score"],
                store["delta"]["brier_score_improvement"], minimum_valid,
            ),
        },
        "thresholds": {role: {name: _ci(_threshold_values(y_array, primary, threshold)[0][name], threshold_store[role][name], minimum_valid) for name in THRESHOLD_METRICS} for role, threshold in thresholds.items()},
    }


def decision_curve(
    y: Sequence[int],
    probability: Sequence[float],
    patients: Sequence[object],
    *,
    min_cell_count: int,
) -> dict[str, Any]:
    outcome = _binary_domain(y, require_both=True); p = np.asarray(probability, dtype=float); groups = np.asarray(patients, dtype=object); n = len(outcome); prevalence = float(np.mean(outcome))
    result = []
    previous_prediction: np.ndarray | None = None
    for threshold in DCA_THRESHOLDS:
        pred = p >= threshold; tp = int(np.sum(pred & (outcome == 1))); fp = int(np.sum(pred & (outcome == 0))); odds = threshold / (1.0 - threshold)
        cell_patient_counts = (
            int(len(set(groups[pred & (outcome == 1)]))),
            int(len(set(groups[(~pred) & (outcome == 1)]))),
            int(len(set(groups[pred & (outcome == 0)]))),
            int(len(set(groups[(~pred) & (outcome == 0)]))),
        )
        if any(0 < value < min_cell_count for value in cell_patient_counts):
            return {
                "model": "calibrated_locked_lightgbm_only",
                "used_for_selection": False,
                "publication_status": "SUPPRESSED_WHOLE_TABLE_PRIVACY",
                "points": [],
            }
        if previous_prediction is not None:
            crossing = previous_prediction & ~pred
            crossing_failure_patients = int(
                len(set(groups[crossing & (outcome == 1)]))
            )
            crossing_success_patients = int(
                len(set(groups[crossing & (outcome == 0)]))
            )
            if any(
                0 < value < min_cell_count
                for value in (
                    crossing_failure_patients,
                    crossing_success_patients,
                )
            ):
                return {
                    "model": "calibrated_locked_lightgbm_only",
                    "used_for_selection": False,
                    "publication_status": "SUPPRESSED_WHOLE_TABLE_PRIVACY",
                    "points": [],
                }
        result.append({"threshold": threshold, "model_net_benefit": float(tp / n - fp / n * odds), "treat_all_net_benefit": float(prevalence - (1.0 - prevalence) * odds), "treat_none_net_benefit": 0.0})
        previous_prediction = pred
    return {
        "model": "calibrated_locked_lightgbm_only",
        "used_for_selection": False,
        "publication_status": "PUBLISHED",
        "points": result,
    }


def equal_frequency_calibration_bins(y: Sequence[int], probability: Sequence[float], patients: Sequence[object], *, min_cell_count: int, force_suppress: bool = False) -> dict[str, Any]:
    outcome = calibration._validated_binary_outcome(y); p = np.asarray(probability, dtype=float); groups = np.asarray(patients, dtype=object)
    if not (len(outcome) == len(p) == len(groups)) or pd.isna(groups).any():
        raise PreflightBlocked("calibration bin input invalid")
    if force_suppress:
        return {"method": "up_to_ten_equal_frequency_no_tie_split", "maximum_bins": 10, "publication_status": "SUPPRESSED_WHOLE_TABLE_PRIVACY", "bins": []}
    # Quantile cut points are applied to probability values, never ranks, so
    # equal predictions cannot be split across bins.
    quantiles = np.quantile(p, np.linspace(0.0, 1.0, 11), method="linear")
    boundaries = np.unique(quantiles[1:-1])
    assignment = np.searchsorted(boundaries, p, side="left")
    bin_masks = [assignment == value for value in np.unique(assignment)]

    def support(mask: np.ndarray) -> tuple[int, int, int]:
        all_patients = len(set(groups[mask]))
        failure_patients = len(set(groups[mask & (outcome == 1)]))
        success_patients = len(set(groups[mask & (outcome == 0)]))
        return all_patients, failure_patients, success_patients

    def support_is_safe(mask: np.ndarray) -> bool:
        all_patients, failure_patients, success_patients = support(mask)
        overlap = failure_patients + success_patients - all_patients
        return (
            min(all_patients, failure_patients, success_patients)
            >= min_cell_count
            and overlap >= 0
            and (overlap == 0 or overlap >= min_cell_count)
        )

    # Merge an unsafe bin with one adjacent bin.  The deterministic choice is
    # the neighbour with fewer episodes (left on an exact tie).
    while len(bin_masks) > 1:
        unsafe = next(
            (index for index, mask in enumerate(bin_masks)
             if not support_is_safe(mask)),
            None,
        )
        if unsafe is None:
            break
        if unsafe == 0:
            neighbour = 1
        elif unsafe == len(bin_masks) - 1:
            neighbour = unsafe - 1
        else:
            left = int(bin_masks[unsafe - 1].sum())
            right = int(bin_masks[unsafe + 1].sum())
            neighbour = unsafe - 1 if left <= right else unsafe + 1
        merged = bin_masks[unsafe] | bin_masks[neighbour]
        low, high = sorted((unsafe, neighbour))
        bin_masks[low] = merged
        del bin_masks[high]
    if any(not support_is_safe(mask) for mask in bin_masks):
        return {"method": "up_to_ten_equal_frequency_no_tie_split", "maximum_bins": 10, "publication_status": "SUPPRESSED_WHOLE_TABLE_PRIVACY", "bins": []}
    def membership_patterns_are_safe(class_mask: np.ndarray) -> bool:
        patterns: dict[tuple[bool, ...], int] = {}
        for patient in pd.unique(groups[class_mask]):
            patient_mask = class_mask & (groups == patient)
            pattern = tuple(bool(np.any(patient_mask & mask)) for mask in bin_masks)
            patterns[pattern] = patterns.get(pattern, 0) + 1
        return not any(
            0 < count < min_cell_count for count in patterns.values()
        )

    if not all(
        membership_patterns_are_safe(class_mask)
        for class_mask in (
            np.ones(len(outcome), dtype=bool),
            outcome == 0,
            outcome == 1,
        )
    ):
        return {"method": "up_to_ten_equal_frequency_no_tie_split", "maximum_bins": 10, "publication_status": "SUPPRESSED_WHOLE_TABLE_PRIVACY", "bins": []}
    rows = []
    for index, mask in enumerate(bin_masks):
        patient_count, failure_patients, success_patients = support(mask)
        episode_count = int(mask.sum()); failure = int(outcome[mask].sum()); success = episode_count - failure
        rows.append({"bin": index + 1, "episodes": episode_count, "patients": patient_count, "failure_episodes": failure, "success_episodes": success, "failure_patients": failure_patients, "success_patients": success_patients, "mean_predicted_probability": float(np.mean(p[mask])), "observed_failure_rate": float(np.mean(outcome[mask]))})
    cross_bin_membership_excess = sum(row["patients"] for row in rows) - len(set(groups))
    if cross_bin_membership_excess < 0 or 0 < cross_bin_membership_excess < min_cell_count:
        return {"method": "up_to_ten_equal_frequency_no_tie_split", "maximum_bins": 10, "publication_status": "SUPPRESSED_WHOLE_TABLE_PRIVACY", "bins": []}
    return {"method": "up_to_ten_equal_frequency_no_tie_split", "maximum_bins": 10, "publication_status": "PUBLISHED", "bins": rows}


def _subgroups(
    selected: pd.DataFrame,
    y: np.ndarray,
    probability: np.ndarray,
    min_cell_count: int,
    *,
    force_suppress: bool = False,
) -> dict[str, Any]:
    summaries: list[dict[str, Any]] = []
    for group in GROUPS:
        mask = selected["surgery_group"].eq(group).to_numpy(); group_y = y[mask]; episodes = int(mask.sum()); keys = selected.loc[mask, strict.canonical.PROTECTED_PATIENT_KEY]; patients = int(keys.nunique()); failure = int(group_y.sum()); success = episodes - failure
        failure_patients = int(keys.loc[group_y == 1].nunique()); success_patients = int(keys.loc[group_y == 0].nunique())
        summaries.append({
            "surgery_group": group,
            "mask": mask,
            "group_y": group_y,
            "episodes": episodes,
            "patients": patients,
            "failure_episodes": failure,
            "success_episodes": success,
            "failure_patients": failure_patients,
            "success_patients": success_patients,
            "outcome_patient_overlap": failure_patients
            + success_patients
            - patients,
            "patient_set": set(keys),
            "failure_patient_set": set(keys.loc[group_y == 1]),
            "success_patient_set": set(keys.loc[group_y == 0]),
        })
    cross_group_patient_overlap = len(
        set(summaries[0]["patient_set"]).intersection(
            set(summaries[1]["patient_set"])
        )
    )
    cross_group_failure_overlap = len(
        set(summaries[0]["failure_patient_set"]).intersection(
            set(summaries[1]["failure_patient_set"])
        )
    )
    cross_group_success_overlap = len(
        set(summaries[0]["success_patient_set"]).intersection(
            set(summaries[1]["success_patient_set"])
        )
    )
    cross_group_small = any(
        0 < value < min_cell_count
        for value in (
            cross_group_patient_overlap,
            cross_group_failure_overlap,
            cross_group_success_overlap,
        )
    )
    if force_suppress or cross_group_small or any(
        min(
            int(item["patients"]),
            int(item["failure_patients"]),
            int(item["success_patients"]),
        )
        < min_cell_count
        or int(item["outcome_patient_overlap"]) < 0
        or 0 < int(item["outcome_patient_overlap"]) < min_cell_count
        for item in summaries
    ):
        suppressed = [
            {
                "surgery_group": group,
                "publication_status": "SUPPRESSED_PRIVACY",
                "episodes": None,
                "patients": None,
                "failure_episodes": None,
                "success_episodes": None,
                "failure_patients": None,
                "success_patients": None,
                "failure_auroc": None,
                "failure_average_precision": None,
                "brier_score": None,
                "uncertainty": "NOT_ESTIMATED_DESCRIPTIVE_SUBGROUP",
            }
            for group in GROUPS
        ]
        return {
            "publication_status": "SUPPRESSED_WHOLE_TABLE_PRIVACY",
            "groups": suppressed,
        }
    published: list[dict[str, Any]] = []
    for item in summaries:
        values = _metric_values(
            np.asarray(item["group_y"], dtype=int),
            probability[np.asarray(item["mask"], dtype=bool)],
        )
        published.append({
            "surgery_group": item["surgery_group"],
            "publication_status": "PUBLISHED_DESCRIPTIVE_ONLY",
            "episodes": item["episodes"],
            "patients": item["patients"],
            "failure_episodes": item["failure_episodes"],
            "success_episodes": item["success_episodes"],
            "failure_patients": item["failure_patients"],
            "success_patients": item["success_patients"],
            "failure_auroc": values["failure_auroc"],
            "failure_average_precision": values["failure_average_precision"],
            "brier_score": values["brier_score"],
            "uncertainty": "NOT_ESTIMATED_DESCRIPTIVE_SUBGROUP",
        })
    return {"publication_status": "PUBLISHED", "groups": published}


def build_report(
    canonical_frame: pd.DataFrame,
    fold_frame: pd.DataFrame,
    stage12_frame: pd.DataFrame,
    *,
    settings: TemporalSettings,
    calibration_report: Mapping[str, Any],
    hashes: Mapping[str, str],
    temporal_carryover_excluded: int,
) -> dict[str, Any]:
    _progress("CANONICAL_COHORT_VALIDATION")
    cohort_state = _validate_canonical_cohort_state(
        canonical_frame,
        temporal_carryover_excluded=temporal_carryover_excluded,
        min_cell_count=settings.min_cell_count,
    )
    _progress("TRAIN_TEMPORAL_PARTITION_VALIDATION")
    train_selected, x_train, y_train, temporal_selected, x_temporal, y_temporal_series = prepare_outer_data(canonical_frame, fold_frame, stage12_frame, settings=settings)
    cal_settings = _as_calibration_settings(settings)
    _progress("DEVELOPMENT_OOF_REPRODUCTION")
    _, _, _, inner_folds = lgbm_strict.prepare_inner_training_data(canonical_frame, fold_frame, stage12_frame, settings=calibration._as_lgbm_settings(cal_settings))
    raw_oof, _, rounds = calibration.generate_base_oof_predictions(train_selected, x_train, y_train, inner_folds, settings=cal_settings)
    if rounds != LOCKED_ROUNDS:
        raise PreflightBlocked("locked training rounds reproduction failed")
    calibrator = calibration._fit_calibrator(LOCKED_CALIBRATOR, raw_oof, y_train.to_numpy())
    parameter_sha = calibration.calibrator_parameter_sha256(calibrator)
    if not hmac.compare_digest(parameter_sha, EXPECTED_CALIBRATOR_PARAMETER_SHA256):
        raise PreflightBlocked("locked calibrator parameter SHA mismatch")
    _progress("LIGHTGBM_FULL_TRAIN_AND_TEMPORAL_SCORE")
    raw_primary = _fit_primary(x_train, y_train, x_temporal, settings=settings)
    primary = calibration._apply_calibrator(calibrator, raw_primary)
    _progress("LOGISTIC_FULL_TRAIN_AND_TEMPORAL_SCORE")
    comparator = _fit_comparator(x_train, y_train, x_temporal, settings=settings)
    y = y_temporal_series.to_numpy(dtype=int); thresholds = _locked_thresholds(calibration_report)
    _progress("PATIENT_CLUSTER_BOOTSTRAP", completed=0, total=settings.bootstrap_replicates)
    bootstrap = patient_cluster_bootstrap(y, primary, comparator, temporal_selected[strict.canonical.PROTECTED_PATIENT_KEY].to_numpy(), thresholds, replicates=settings.bootstrap_replicates, seed=settings.bootstrap_seed, minimum_valid=settings.minimum_valid_replicates, progress=True)
    if any(
        bootstrap["primary"][name]["valid_replicates"]
        < settings.minimum_valid_replicates
        for name in METRIC_NAMES
    ):
        raise PreflightBlocked("primary bootstrap validity incomplete")
    if any(
        bootstrap["thresholds"][role][name]["valid_replicates"]
        < settings.minimum_valid_replicates
        for role in thresholds
        for name in THRESHOLD_METRICS
    ):
        raise PreflightBlocked("threshold bootstrap validity incomplete")
    threshold_reports = {}
    temporal_group_values = temporal_selected[
        strict.canonical.PROTECTED_PATIENT_KEY
    ].to_numpy()
    train_patients = int(train_selected[strict.canonical.PROTECTED_PATIENT_KEY].nunique()); temporal_patients = int(temporal_selected[strict.canonical.PROTECTED_PATIENT_KEY].nunique()); failures = int(y.sum()); successes = int(len(y) - failures)
    failure_patients = int(temporal_selected.loc[y == 1, strict.canonical.PROTECTED_PATIENT_KEY].nunique())
    success_patients = int(temporal_selected.loc[y == 0, strict.canonical.PROTECTED_PATIENT_KEY].nunique())
    if min(temporal_patients, failure_patients, success_patients) < settings.min_cell_count:
        raise PreflightBlocked("temporal overall privacy support invalid")
    outcome_patient_overlap = failure_patients + success_patients - temporal_patients
    if outcome_patient_overlap < 0:
        raise PreflightBlocked("temporal outcome patient partition invalid")
    outcome_patient_privacy_safe = not (
        0 < outcome_patient_overlap < settings.min_cell_count
    )
    if not outcome_patient_privacy_safe:
        outcome_patient_count_status = "COMPLEMENTARY_SUPPRESSION"
        failure_patients_public: int | str = "SUPPRESSED"
        success_patients_public: int | str = "SUPPRESSED"
    else:
        outcome_patient_count_status = "PUBLISHED"
        failure_patients_public = failure_patients
        success_patients_public = success_patients
    operating_privacy_safe = _operating_point_patient_privacy_safe(
        y,
        primary,
        temporal_group_values,
        thresholds,
        min_cell_count=settings.min_cell_count,
    ) and outcome_patient_privacy_safe
    for role, threshold in thresholds.items():
        values, counts = _threshold_values(y, primary, threshold)
        patient_counts = _threshold_patient_counts(
            y, primary, threshold, temporal_group_values
        )
        combined_counts = {**counts, **patient_counts}
        if not operating_privacy_safe:
            threshold_reports[role] = {"publication_status": "SUPPRESSED_PRIVACY", "threshold": threshold, "classification_rule": THRESHOLD_RULE, "confusion": None, "metrics": None}
        else:
            threshold_reports[role] = {"publication_status": "PUBLISHED", "threshold": threshold, "classification_rule": THRESHOLD_RULE, "confusion": combined_counts, "metrics": bootstrap["thresholds"][role]}
    all_dates = cohort_state["dates"]
    canonical_total = int(cohort_state["canonical_total"])
    overall_modeling_excluded = int(cohort_state["overall_modeling_excluded"])
    forbidden_2026 = int(cohort_state["forbidden_2026"])
    window = all_dates.ge(pd.Timestamp("2024-01-01")) & all_dates.lt(pd.Timestamp("2026-01-01"))
    temporal_all = canonical_frame.loc[window]
    resolved = temporal_all[strict.canonical.MODELING_ELIGIBLE].eq(True) & temporal_all[strict.canonical.CANONICAL_LABEL].isin([0, 1])
    unresolved = temporal_all["composite_outcome_status"].eq("outcome_unresolved") & temporal_all[strict.canonical.CANONICAL_LABEL].isna() & temporal_all[strict.canonical.MODELING_ELIGIBLE].eq(False)
    other_excluded = ~(resolved | unresolved)
    temporal_window_total = int(len(temporal_all)); temporal_unresolved = int(unresolved.sum()); temporal_other = int(other_excluded.sum())
    if int(resolved.sum()) != EXPECTED_TEMPORAL_EPISODES or temporal_window_total != int(resolved.sum() + unresolved.sum() + other_excluded.sum()):
        raise PreflightBlocked("temporal cohort flow invalid")
    unresolved_patients = int(
        temporal_all.loc[
            unresolved, strict.canonical.PROTECTED_PATIENT_KEY
        ].nunique()
    )
    other_patients = int(
        temporal_all.loc[
            other_excluded, strict.canonical.PROTECTED_PATIENT_KEY
        ].nunique()
    )
    merged_mask = unresolved | other_excluded
    merged_patients = int(
        temporal_all.loc[
            merged_mask, strict.canonical.PROTECTED_PATIENT_KEY
        ].nunique()
    )
    exclusion_patient_overlap = unresolved_patients + other_patients - merged_patients
    if exclusion_patient_overlap < 0:
        raise PreflightBlocked("temporal exclusion patient partition invalid")
    small_component = any(
        0 < value < settings.min_cell_count
        for value in (unresolved_patients, other_patients)
    ) or 0 < exclusion_patient_overlap < settings.min_cell_count
    if small_component:
        merged_safe = merged_patients == 0 or merged_patients >= settings.min_cell_count
        exclusion_flow = {
            "publication_status": "COMPLEMENTARY_SUPPRESSION"
            if merged_safe
            else "SUPPRESSED_WHOLE_FLOW_PRIVACY",
            "outcome_unresolved_episodes": "SUPPRESSED",
            "outcome_unresolved_patients": "SUPPRESSED",
            "other_excluded_episodes": "SUPPRESSED",
            "other_excluded_patients": "SUPPRESSED",
            "unresolved_or_other_excluded_episodes": int(merged_mask.sum())
            if merged_safe
            else "SUPPRESSED",
            "unresolved_or_other_excluded_patients": merged_patients
            if merged_safe
            else "SUPPRESSED",
        }
        temporal_window_total_public: int | str = (
            temporal_window_total if merged_safe else "SUPPRESSED"
        )
    else:
        exclusion_flow = {
            "publication_status": "PUBLISHED",
            "outcome_unresolved_episodes": temporal_unresolved,
            "outcome_unresolved_patients": unresolved_patients,
            "other_excluded_episodes": temporal_other,
            "other_excluded_patients": other_patients,
            "unresolved_or_other_excluded_episodes": temporal_unresolved
            + temporal_other,
            "unresolved_or_other_excluded_patients": int(
                temporal_all.loc[
                    unresolved | other_excluded,
                    strict.canonical.PROTECTED_PATIENT_KEY,
                ].nunique()
            ),
        }
        temporal_window_total_public = temporal_window_total
    raw_clip_count = int(
        np.sum(
            (raw_primary <= calibration.CLIP_EPSILON)
            | (raw_primary >= 1.0 - calibration.CLIP_EPSILON)
        )
    )
    diagnostic_clip_count = int(
        np.sum(
            (primary <= calibration.CLIP_EPSILON)
            | (primary >= 1.0 - calibration.CLIP_EPSILON)
        )
    )
    def privacy_count(value: int) -> int | str:
        return (
            value
            if value == 0 or value >= settings.min_cell_count
            else "SUPPRESSED"
        )
    raw_clip_count_public = privacy_count(raw_clip_count)
    diagnostic_clip_count_public = privacy_count(diagnostic_clip_count)
    runtime = _runtime_versions()
    if runtime != EXPECTED_RUNTIME:
        raise PreflightBlocked("temporal runtime mismatch")
    _progress("AGGREGATE_REPORT_BUILD")
    report = {
        "report_version": REPORT_VERSION, "status": "PASS",
        "experiment": {"version": EXPERIMENT_VERSION, "mode": MODE, "outcome_version": strict.EXPECTED_OUTCOME_VERSION, "positive_class": "failure", "source_label_mapping": "canonical_1_success_0_failure", "model_target": "y_failure_equals_one_minus_canonical_v3_label", "score": "p_failure", "classification_rule": THRESHOLD_RULE, "estimand": "episode_weighted", "uncertainty_unit": "patient_cluster", "prediction_time": strict.PREDICTION_TIME, "prediction_time_anchor": strict.PREDICTION_TIME_ANCHOR, "temporal_window": "2024-01-01_through_2025-12-31", "one_time_evaluation": True, "development_reopened": False, "deployment_use": False},
        "cohort": {"canonical_eligible_episodes": canonical_total, "overall_modeling_excluded_or_temporal_carryover": overall_modeling_excluded + temporal_carryover_excluded, "outer_training_episodes": len(train_selected), "outer_training_patients": train_patients, "temporal_window_canonical_episodes": temporal_window_total_public, "temporal_exclusion_flow": exclusion_flow, "temporal_validation_episodes": len(temporal_selected), "temporal_validation_patients": temporal_patients, "temporal_failure_episodes": failures, "temporal_success_episodes": successes, "temporal_outcome_patient_count_status": outcome_patient_count_status, "temporal_failure_patients": failure_patients_public, "temporal_success_patients": success_patients_public, "failure_prevalence": float(failures / len(y)), "patient_overlap": 0, "forbidden_2026_episodes": forbidden_2026},
        "feature_contract": {"policy_version": strict.FEATURE_POLICY_VERSION, "manifest_sha256": strict.FEATURE_MANIFEST_SHA256, "raw_feature_count": strict.FEATURE_COUNT, "transformed_feature_count": strict.TRANSFORMED_FEATURE_COUNT, "preprocessing_fit_scope": "full_outer_training_only", "temporal_preprocessing_fit": False},
        "model_lock": {"primary_model": PRIMARY_MODEL, "family": "lightgbm", "candidate_id": "lgbm_01", "candidate_parameters": dict(calibration.SELECTED_CANDIDATE), "num_boost_round": LOCKED_ROUNDS, "early_stopping": False, "temporal_retuning": False},
        "calibration_lock": {"method": LOCKED_CALIBRATOR, "input_scale": "clipped_logit_raw_probability", "clip_epsilon": calibration.CLIP_EPSILON, "platt_input_raw_probability_clip_count": raw_clip_count_public, "diagnostic_probability_clip_count": diagnostic_clip_count_public, "parameter_sha256": parameter_sha, "parameter_hash_verified_before_temporal_scoring": True, "temporal_refit": False},
        "metric_definitions": {"failure_average_precision": "sklearn_average_precision_score", "brier_score": "mean_squared_error_of_p_failure_and_binary_failure_outcome", "calibration_intercept_in_large": "unpenalized_logistic_offset_logit_p_slope_fixed_one", "calibration_slope": "unpenalized_logistic_free_intercept_and_slope_on_logit_p", "clip_epsilon": calibration.CLIP_EPSILON},
        "overall_performance": {name: bootstrap["primary"][name] for name in METRIC_NAMES},
        "logistic_comparator": {"role": COMPARATOR_MODEL, "interpretation": "uncalibrated_frozen_pipeline_comparator_not_temporal_selection", "same_evaluable_cohort_as_primary": True, "c": LR_C, "class_weight": None, "calibrated": False, "threshold_derived": False, "temporal_retuning": False, "performance": {name: bootstrap["comparator"][name] for name in METRIC_NAMES}},
        "paired_comparison": {"discrimination_direction": "calibrated_lightgbm_minus_uncalibrated_logistic", "brier_improvement_direction": "uncalibrated_logistic_minus_calibrated_lightgbm", "interpretation": "frozen_pipeline_descriptive_not_model_family_superiority", "primary_model_never_switched": True, "cluster_resampling_paired": True, "failure_auroc_delta": bootstrap["delta"]["failure_auroc"], "failure_average_precision_delta": bootstrap["delta"]["failure_average_precision"], "brier_score_improvement": bootstrap["delta"]["brier_score_improvement"]},
        "operating_points": {"source": "locked_calibration_report", "classification_rule": THRESHOLD_RULE, "temporal_selection": False, "publication_status": "PUBLISHED" if operating_privacy_safe else "SUPPRESSED_WHOLE_TABLE_PRIVACY", **threshold_reports},
        "subgroup_performance": {"role": "descriptive_only", "used_for_selection": False, **_subgroups(temporal_selected, y, primary, settings.min_cell_count, force_suppress=not outcome_patient_privacy_safe)},
        "decision_curve": decision_curve(
            y, primary, temporal_group_values,
            min_cell_count=settings.min_cell_count,
        ),
        "calibration_bins": equal_frequency_calibration_bins(y, primary, temporal_selected[strict.canonical.PROTECTED_PATIENT_KEY].to_numpy(), min_cell_count=settings.min_cell_count, force_suppress=not outcome_patient_privacy_safe),
        "bootstrap": {"estimand": "episode_weighted", "unit": "patient_cluster", "rng": "PCG64", "replicates_requested": settings.bootstrap_replicates, "replicates_completed": settings.bootstrap_replicates, "seed": settings.bootstrap_seed, "confidence_level": 0.95, "interval": "percentile", "quantile_method": "linear", "exact_replicates_no_redraw": True, "all_episodes_with_cluster_multiplicity": True, "episode_sampling": False, "deduplication": False, "stratification": False, "model_refit": False, "same_draws_for_all_metrics_and_paired_deltas": True, "metric_specific_validity": True, "minimum_valid_replicates": settings.minimum_valid_replicates, "nonestimable_policy": "retain_point_estimate_and_report_null_interval"},
        "runtime": runtime,
        "integrity": {**dict(hashes), "feature_manifest_sha256": strict.FEATURE_MANIFEST_SHA256, "lightgbm_selection_report_sha256": calibration.EXPECTED_LGBM_SELECTION_SHA256, "logistic_selection_report_sha256": calibration.EXPECTED_LR_SELECTION_SHA256, "calibration_lock_report_sha256": EXPECTED_CALIBRATION_REPORT_SHA256, "calibrator_parameter_sha256": EXPECTED_CALIBRATOR_PARAMETER_SHA256, "all_locks_verified_before_temporal_scoring": True},
        "execution": {"outer_temporal_validation_evaluated": True, "temporal_evaluation_count": 1, "hyperparameter_selection_run": False, "calibration_selection_run": False, "threshold_selection_run": False, "models_saved": False, "predictions_saved": False, "row_level_output": False},
        "privacy": {"min_cell_count": settings.min_cell_count, "count_basis": "distinct_patients", "complementary_suppression": True, "aggregate_only": True, "row_level_output": False, "identifiers_rendered": False, "dates_rendered": False, "predictions_saved": False, "models_saved": False},
    }
    _progress("AGGREGATE_REPORT_VALIDATION")
    validate_report(report)
    return report


def _validate_ci(value: object) -> None:
    item = _mapping(value, "CI schema invalid")
    if set(item) != CI_KEYS or isinstance(item.get("point_estimate"), bool) or not isinstance(item.get("point_estimate"), (int, float)) or not math.isfinite(float(item["point_estimate"])) or not _strict_int(item.get("valid_replicates")) or not 0 <= int(item["valid_replicates"]) <= N_BOOTSTRAP or item.get("ci_status") not in {"ESTIMATED", "NONESTIMABLE_INSUFFICIENT_VALID_REPLICATES"}:
        raise PreflightBlocked("CI schema invalid")
    if (
        int(item["valid_replicates"]) >= MIN_VALID_BOOTSTRAP
        and item["ci_status"] != "ESTIMATED"
    ) or (
        int(item["valid_replicates"]) < MIN_VALID_BOOTSTRAP
        and item["ci_status"]
        != "NONESTIMABLE_INSUFFICIENT_VALID_REPLICATES"
    ):
        raise PreflightBlocked("CI status/replicate mismatch")
    if item["ci_status"] == "ESTIMATED":
        if isinstance(item.get("lower_95"), bool) or isinstance(item.get("upper_95"), bool) or not isinstance(item.get("lower_95"), (int, float)) or not isinstance(item.get("upper_95"), (int, float)) or not math.isfinite(float(item["lower_95"])) or not math.isfinite(float(item["upper_95"])) or float(item["lower_95"]) > float(item["upper_95"]):
            raise PreflightBlocked("CI interval invalid")
    elif item.get("lower_95") is not None or item.get("upper_95") is not None:
        raise PreflightBlocked("nonestimable CI invalid")


def validate_report(report: Mapping[str, Any]) -> None:
    if set(report) != ROOT_KEYS or report.get("report_version") != REPORT_VERSION or report.get("status") != "PASS":
        raise PreflightBlocked("temporal report schema invalid")
    experiment = _mapping(report["experiment"], "experiment invalid"); cohort = _mapping(report["cohort"], "cohort invalid"); feature = _mapping(report["feature_contract"], "feature invalid"); model = _mapping(report["model_lock"], "model invalid"); cal = _mapping(report["calibration_lock"], "calibration invalid"); execution = _mapping(report["execution"], "execution invalid"); privacy = _mapping(report["privacy"], "privacy invalid")
    expected_experiment = {"version": EXPERIMENT_VERSION, "mode": MODE, "outcome_version": strict.EXPECTED_OUTCOME_VERSION, "positive_class": "failure", "source_label_mapping": "canonical_1_success_0_failure", "model_target": "y_failure_equals_one_minus_canonical_v3_label", "score": "p_failure", "classification_rule": THRESHOLD_RULE, "estimand": "episode_weighted", "uncertainty_unit": "patient_cluster", "prediction_time": strict.PREDICTION_TIME, "prediction_time_anchor": strict.PREDICTION_TIME_ANCHOR, "temporal_window": "2024-01-01_through_2025-12-31", "one_time_evaluation": True, "development_reopened": False, "deployment_use": False}
    cohort_count_names = {
        "canonical_eligible_episodes", "overall_modeling_excluded_or_temporal_carryover",
        "outer_training_episodes", "outer_training_patients",
        "temporal_validation_episodes", "temporal_validation_patients",
        "temporal_failure_episodes", "temporal_success_episodes",
        "patient_overlap", "forbidden_2026_episodes",
    }
    cohort_extra_keys = {"temporal_window_canonical_episodes", "temporal_exclusion_flow", "temporal_outcome_patient_count_status", "temporal_failure_patients", "temporal_success_patients", "failure_prevalence"}
    if experiment != expected_experiment or set(cohort) != {*cohort_count_names, *cohort_extra_keys} or any(not _strict_int(cohort.get(name)) or int(cohort[name]) < 0 for name in cohort_count_names) or cohort.get("canonical_eligible_episodes") != EXPECTED_CANONICAL_ELIGIBLE or cohort.get("overall_modeling_excluded_or_temporal_carryover") != EXPECTED_UNRESOLVED_OR_TEMPORAL_CARRYOVER_EXCLUDED or int(cohort["canonical_eligible_episodes"]) - int(cohort["outer_training_episodes"]) - int(cohort["temporal_validation_episodes"]) != int(cohort["overall_modeling_excluded_or_temporal_carryover"]) or cohort.get("outer_training_episodes") != EXPECTED_TRAIN_EPISODES or cohort.get("outer_training_patients") != EXPECTED_TRAIN_PATIENTS or cohort.get("temporal_validation_episodes") != EXPECTED_TEMPORAL_EPISODES or cohort.get("patient_overlap") != 0 or cohort.get("forbidden_2026_episodes") != 0 or int(cohort["temporal_failure_episodes"]) + int(cohort["temporal_success_episodes"]) != EXPECTED_TEMPORAL_EPISODES or not int(privacy.get("min_cell_count", -1)) <= int(cohort["temporal_validation_patients"]) <= EXPECTED_TEMPORAL_EPISODES or not isinstance(cohort.get("failure_prevalence"), (int, float)) or isinstance(cohort.get("failure_prevalence"), bool) or not math.isfinite(float(cohort["failure_prevalence"])) or not 0.0 < float(cohort["failure_prevalence"]) < 1.0 or not math.isclose(float(cohort["failure_prevalence"]), int(cohort["temporal_failure_episodes"]) / EXPECTED_TEMPORAL_EPISODES, rel_tol=0.0, abs_tol=1e-15):
        raise PreflightBlocked("temporal report contract invalid")
    outcome_patient_status = cohort["temporal_outcome_patient_count_status"]
    if outcome_patient_status == "PUBLISHED":
        if any(not _strict_int(cohort.get(name)) or int(cohort[name]) < int(privacy.get("min_cell_count", -1)) for name in ("temporal_failure_patients", "temporal_success_patients")) or int(cohort["temporal_failure_patients"]) > int(cohort["temporal_failure_episodes"]) or int(cohort["temporal_success_patients"]) > int(cohort["temporal_success_episodes"]):
            raise PreflightBlocked("temporal outcome patient counts invalid")
        overlap = int(cohort["temporal_failure_patients"]) + int(cohort["temporal_success_patients"]) - int(cohort["temporal_validation_patients"])
        if int(cohort["temporal_validation_patients"]) < max(int(cohort["temporal_failure_patients"]), int(cohort["temporal_success_patients"])) or overlap < 0 or overlap > min(int(cohort["temporal_failure_patients"]), int(cohort["temporal_success_patients"])) or 0 < overlap < int(privacy.get("min_cell_count", -1)):
            raise PreflightBlocked("temporal outcome patient overlap privacy invalid")
    elif outcome_patient_status == "COMPLEMENTARY_SUPPRESSION":
        if cohort["temporal_failure_patients"] != "SUPPRESSED" or cohort["temporal_success_patients"] != "SUPPRESSED":
            raise PreflightBlocked("temporal outcome patient suppression invalid")
    else:
        raise PreflightBlocked("temporal outcome patient status invalid")
    flow = _mapping(cohort["temporal_exclusion_flow"], "temporal flow invalid")
    flow_keys = {"publication_status", "outcome_unresolved_episodes", "outcome_unresolved_patients", "other_excluded_episodes", "other_excluded_patients", "unresolved_or_other_excluded_episodes", "unresolved_or_other_excluded_patients"}
    if set(flow) != flow_keys or flow.get("publication_status") not in {"PUBLISHED", "COMPLEMENTARY_SUPPRESSION", "SUPPRESSED_WHOLE_FLOW_PRIVACY"}:
        raise PreflightBlocked("temporal flow schema invalid")
    if flow["publication_status"] == "COMPLEMENTARY_SUPPRESSION":
        if any(flow[name] != "SUPPRESSED" for name in ("outcome_unresolved_episodes", "outcome_unresolved_patients", "other_excluded_episodes", "other_excluded_patients")):
            raise PreflightBlocked("temporal flow suppression invalid")
        for name in ("unresolved_or_other_excluded_episodes", "unresolved_or_other_excluded_patients"):
            value = flow[name]
            if value != "SUPPRESSED" and (not _strict_int(value) or int(value) < int(privacy.get("min_cell_count", -1))):
                raise PreflightBlocked("temporal flow suppression invalid")
        if not _strict_int(cohort["temporal_window_canonical_episodes"]) or not _strict_int(flow["unresolved_or_other_excluded_episodes"]) or int(cohort["temporal_window_canonical_episodes"]) != EXPECTED_TEMPORAL_EPISODES + int(flow["unresolved_or_other_excluded_episodes"]):
            raise PreflightBlocked("temporal complementary flow partition invalid")
    if flow["publication_status"] == "SUPPRESSED_WHOLE_FLOW_PRIVACY":
        if cohort["temporal_window_canonical_episodes"] != "SUPPRESSED" or any(flow[name] != "SUPPRESSED" for name in flow_keys - {"publication_status"}):
            raise PreflightBlocked("temporal whole flow suppression invalid")
    if flow["publication_status"] == "PUBLISHED":
        for name in flow_keys - {"publication_status"}:
            if not _strict_int(flow[name]) or int(flow[name]) < 0:
                raise PreflightBlocked("temporal flow count invalid")
        if not _strict_int(cohort["temporal_window_canonical_episodes"]):
            raise PreflightBlocked("temporal window count invalid")
        for name in ("outcome_unresolved_patients", "other_excluded_patients"):
            value = int(flow[name])
            if 0 < value < int(privacy["min_cell_count"]):
                raise PreflightBlocked("temporal flow privacy invalid")
        exclusion_overlap = int(flow["outcome_unresolved_patients"]) + int(flow["other_excluded_patients"]) - int(flow["unresolved_or_other_excluded_patients"])
        if exclusion_overlap < 0 or 0 < exclusion_overlap < int(privacy["min_cell_count"]):
            raise PreflightBlocked("temporal flow patient overlap privacy invalid")
        if int(flow["unresolved_or_other_excluded_episodes"]) != int(flow["outcome_unresolved_episodes"]) + int(flow["other_excluded_episodes"]) or int(flow["unresolved_or_other_excluded_patients"]) > int(flow["outcome_unresolved_patients"]) + int(flow["other_excluded_patients"]) or int(cohort["temporal_window_canonical_episodes"]) != EXPECTED_TEMPORAL_EPISODES + int(flow["unresolved_or_other_excluded_episodes"]):
            raise PreflightBlocked("temporal flow partition invalid")
    expected_feature = {"policy_version": strict.FEATURE_POLICY_VERSION, "manifest_sha256": strict.FEATURE_MANIFEST_SHA256, "raw_feature_count": strict.FEATURE_COUNT, "transformed_feature_count": strict.TRANSFORMED_FEATURE_COUNT, "preprocessing_fit_scope": "full_outer_training_only", "temporal_preprocessing_fit": False}
    expected_model = {"primary_model": PRIMARY_MODEL, "family": "lightgbm", "candidate_id": "lgbm_01", "candidate_parameters": dict(calibration.SELECTED_CANDIDATE), "num_boost_round": LOCKED_ROUNDS, "early_stopping": False, "temporal_retuning": False}
    if feature != expected_feature or model != expected_model or set(cal) != {"method", "input_scale", "clip_epsilon", "platt_input_raw_probability_clip_count", "diagnostic_probability_clip_count", "parameter_sha256", "parameter_hash_verified_before_temporal_scoring", "temporal_refit"} or cal.get("method") != LOCKED_CALIBRATOR or cal.get("input_scale") != "clipped_logit_raw_probability" or cal.get("clip_epsilon") != calibration.CLIP_EPSILON or cal.get("parameter_sha256") != EXPECTED_CALIBRATOR_PARAMETER_SHA256 or cal.get("parameter_hash_verified_before_temporal_scoring") is not True or cal.get("temporal_refit") is not False or any(not (cal.get(name) == 0 or cal.get(name) == "SUPPRESSED" or (_strict_int(cal.get(name)) and int(cal[name]) >= int(privacy.get("min_cell_count", -1)))) for name in ("platt_input_raw_probability_clip_count", "diagnostic_probability_clip_count")):
        raise PreflightBlocked("temporal lock report invalid")
    definitions = _mapping(report["metric_definitions"], "metric definitions invalid")
    if definitions != {"failure_average_precision": "sklearn_average_precision_score", "brier_score": "mean_squared_error_of_p_failure_and_binary_failure_outcome", "calibration_intercept_in_large": "unpenalized_logistic_offset_logit_p_slope_fixed_one", "calibration_slope": "unpenalized_logistic_free_intercept_and_slope_on_logit_p", "clip_epsilon": calibration.CLIP_EPSILON}:
        raise PreflightBlocked("metric definitions invalid")
    overall = _mapping(report["overall_performance"], "overall invalid")
    if set(overall) != set(METRIC_NAMES):
        raise PreflightBlocked("overall metric schema invalid")
    for name, value in overall.items():
        _validate_ci(value)
        if name in {"failure_auroc", "failure_average_precision", "brier_score"}:
            for field in ("point_estimate", "lower_95", "upper_95"):
                candidate = value[field]
                if candidate is not None and not 0.0 <= float(candidate) <= 1.0:
                    raise PreflightBlocked("overall metric domain invalid")
    if any(
        int(value["valid_replicates"]) < MIN_VALID_BOOTSTRAP
        for value in overall.values()
    ):
        raise PreflightBlocked("primary bootstrap validity incomplete")
    comparator = _mapping(report["logistic_comparator"], "comparator invalid")
    if set(comparator) != {"role", "interpretation", "same_evaluable_cohort_as_primary", "c", "class_weight", "calibrated", "threshold_derived", "temporal_retuning", "performance"} or comparator.get("role") != COMPARATOR_MODEL or comparator.get("interpretation") != "uncalibrated_frozen_pipeline_comparator_not_temporal_selection" or comparator.get("same_evaluable_cohort_as_primary") is not True or comparator.get("c") != LR_C or comparator.get("class_weight") is not None or comparator.get("calibrated") is not False or comparator.get("threshold_derived") is not False or comparator.get("temporal_retuning") is not False or set(_mapping(comparator["performance"], "comparator metrics invalid")) != set(METRIC_NAMES):
        raise PreflightBlocked("comparator report invalid")
    for name, value in comparator["performance"].items():
        _validate_ci(value)
        if name in {"failure_auroc", "failure_average_precision", "brier_score"}:
            for field in ("point_estimate", "lower_95", "upper_95"):
                candidate = value[field]
                if candidate is not None and not 0.0 <= float(candidate) <= 1.0:
                    raise PreflightBlocked("comparator metric domain invalid")
    paired = _mapping(report["paired_comparison"], "paired invalid")
    if set(paired) != {"discrimination_direction", "brier_improvement_direction", "interpretation", "primary_model_never_switched", "cluster_resampling_paired", "failure_auroc_delta", "failure_average_precision_delta", "brier_score_improvement"} or paired.get("discrimination_direction") != "calibrated_lightgbm_minus_uncalibrated_logistic" or paired.get("brier_improvement_direction") != "uncalibrated_logistic_minus_calibrated_lightgbm" or paired.get("interpretation") != "frozen_pipeline_descriptive_not_model_family_superiority" or paired.get("cluster_resampling_paired") is not True or paired.get("primary_model_never_switched") is not True:
        raise PreflightBlocked("paired comparison invalid")
    for name in ("failure_auroc_delta", "failure_average_precision_delta", "brier_score_improvement"):
        _validate_ci(paired[name])
        for field in ("point_estimate", "lower_95", "upper_95"):
            candidate = paired[name][field]
            if candidate is not None and not -1.0 <= float(candidate) <= 1.0:
                raise PreflightBlocked("paired metric domain invalid")
    expected_delta_points = {
        "failure_auroc_delta": float(overall["failure_auroc"]["point_estimate"])
        - float(comparator["performance"]["failure_auroc"]["point_estimate"]),
        "failure_average_precision_delta": float(overall["failure_average_precision"]["point_estimate"])
        - float(comparator["performance"]["failure_average_precision"]["point_estimate"]),
        "brier_score_improvement": float(comparator["performance"]["brier_score"]["point_estimate"])
        - float(overall["brier_score"]["point_estimate"]),
    }
    if any(
        not math.isclose(
            float(paired[name]["point_estimate"]),
            expected,
            rel_tol=0.0,
            abs_tol=1e-15,
        )
        for name, expected in expected_delta_points.items()
    ):
        raise PreflightBlocked("paired point estimate arithmetic invalid")
    operating = _mapping(report["operating_points"], "operating invalid")
    if set(operating) != {"source", "classification_rule", "temporal_selection", "publication_status", "screening", "high_specificity"} or operating.get("source") != "locked_calibration_report" or operating.get("classification_rule") != THRESHOLD_RULE or operating.get("temporal_selection") is not False or operating.get("publication_status") not in {"PUBLISHED", "SUPPRESSED_WHOLE_TABLE_PRIVACY"}:
        raise PreflightBlocked("operating point schema invalid")
    for role in ("screening", "high_specificity"):
        point = _mapping(operating[role], "operating point invalid")
        expected_threshold = SCREENING_THRESHOLD if role == "screening" else HIGH_SPECIFICITY_THRESHOLD
        if set(point) != {"publication_status", "threshold", "classification_rule", "confusion", "metrics"} or point.get("classification_rule") != THRESHOLD_RULE or isinstance(point.get("threshold"), bool) or not isinstance(point.get("threshold"), (int, float)) or float(point["threshold"]).hex() != float(expected_threshold).hex():
            raise PreflightBlocked("operating point invalid")
        if point["publication_status"] == "PUBLISHED":
            confusion = _mapping(point["confusion"], "confusion invalid"); metrics = _mapping(point["metrics"], "threshold metrics invalid")
            patient_count_keys = {"true_positive_patients", "false_negative_patients", "true_negative_patients", "false_positive_patients"}
            episode_count_keys = {"true_positive", "false_negative", "true_negative", "false_positive"}
            if set(confusion) != {*episode_count_keys, *patient_count_keys} or any(not _strict_int(confusion.get(name)) or int(confusion[name]) < 0 for name in {*episode_count_keys, *patient_count_keys}) or any(0 < int(confusion[name]) < int(privacy.get("min_cell_count", -1)) for name in patient_count_keys) or sum(int(confusion[name]) for name in episode_count_keys) != EXPECTED_TEMPORAL_EPISODES or int(confusion["true_positive_patients"]) > int(confusion["true_positive"]) or int(confusion["false_negative_patients"]) > int(confusion["false_negative"]) or int(confusion["true_negative_patients"]) > int(confusion["true_negative"]) or int(confusion["false_positive_patients"]) > int(confusion["false_positive"]) or set(metrics) != set(THRESHOLD_METRICS):
                raise PreflightBlocked("operating privacy invalid")
            for value in metrics.values():
                _validate_ci(value)
                if int(value["valid_replicates"]) < MIN_VALID_BOOTSTRAP:
                    raise PreflightBlocked("primary threshold bootstrap validity incomplete")
                for field in ("point_estimate", "lower_95", "upper_95"):
                    candidate = value[field]
                    if candidate is not None and not 0.0 <= float(candidate) <= 1.0:
                        raise PreflightBlocked("threshold metric domain invalid")
        elif point["publication_status"] != "SUPPRESSED_PRIVACY" or point["confusion"] is not None or point["metrics"] is not None:
            raise PreflightBlocked("operating suppression invalid")
    point_statuses = {
        _mapping(operating[role], "operating point invalid")["publication_status"]
        for role in ("screening", "high_specificity")
    }
    if (operating["publication_status"] == "PUBLISHED" and point_statuses != {"PUBLISHED"}) or (operating["publication_status"] == "SUPPRESSED_WHOLE_TABLE_PRIVACY" and point_statuses != {"SUPPRESSED_PRIVACY"}):
        raise PreflightBlocked("operating point whole-table privacy invalid")
    bins = _mapping(report["calibration_bins"], "bins invalid")
    if set(bins) != {"method", "maximum_bins", "publication_status", "bins"} or bins.get("maximum_bins") != 10 or bins.get("publication_status") not in {"PUBLISHED", "SUPPRESSED_WHOLE_TABLE_PRIVACY"} or not isinstance(bins.get("bins"), list) or (bins["publication_status"] == "PUBLISHED" and not 1 <= len(bins["bins"]) <= 10) or (bins["publication_status"] != "PUBLISHED" and bins["bins"]):
        raise PreflightBlocked("calibration bin schema invalid")
    if bins["publication_status"] == "PUBLISHED":
        for expected_bin, row in enumerate(bins["bins"], start=1):
            if set(row) != {"bin", "episodes", "patients", "failure_episodes", "success_episodes", "failure_patients", "success_patients", "mean_predicted_probability", "observed_failure_rate"} or any(not _strict_int(row.get(name)) or int(row[name]) < 0 for name in ("bin", "episodes", "patients", "failure_episodes", "success_episodes", "failure_patients", "success_patients")) or row.get("bin") != expected_bin or int(row["episodes"]) != int(row["failure_episodes"]) + int(row["success_episodes"]) or int(row["patients"]) > int(row["episodes"]) or int(row["failure_patients"]) > int(row["failure_episodes"]) or int(row["success_patients"]) > int(row["success_episodes"]) or min(row["patients"], row["failure_patients"], row["success_patients"]) < int(privacy["min_cell_count"]) or any(isinstance(row.get(name), bool) or not isinstance(row.get(name), (int, float)) or not math.isfinite(float(row[name])) or not 0.0 <= float(row[name]) <= 1.0 for name in ("mean_predicted_probability", "observed_failure_rate")):
                raise PreflightBlocked("calibration bin privacy invalid")
            bin_overlap = int(row["failure_patients"]) + int(row["success_patients"]) - int(row["patients"])
            if bin_overlap < 0 or 0 < bin_overlap < int(privacy["min_cell_count"]):
                raise PreflightBlocked("calibration bin patient overlap privacy invalid")
        if sum(int(row["episodes"]) for row in bins["bins"]) != EXPECTED_TEMPORAL_EPISODES:
            raise PreflightBlocked("calibration bin partition invalid")
        cross_bin_membership_excess = (
            sum(int(row["patients"]) for row in bins["bins"])
            - int(cohort["temporal_validation_patients"])
        )
        if cross_bin_membership_excess < 0 or 0 < cross_bin_membership_excess < int(privacy["min_cell_count"]):
            raise PreflightBlocked("calibration bin cross-bin privacy invalid")
    subgroup = _mapping(report["subgroup_performance"], "subgroup invalid")
    if set(subgroup) != {"role", "used_for_selection", "publication_status", "groups"} or subgroup.get("role") != "descriptive_only" or subgroup.get("used_for_selection") is not False or subgroup.get("publication_status") not in {"PUBLISHED", "SUPPRESSED_WHOLE_TABLE_PRIVACY"} or not isinstance(subgroup.get("groups"), list) or len(subgroup["groups"]) != 2 or {item.get("surgery_group") for item in subgroup["groups"]} != set(GROUPS):
        raise PreflightBlocked("subgroup report invalid")
    subgroup_keys = {"surgery_group", "publication_status", "episodes", "patients", "failure_episodes", "success_episodes", "failure_patients", "success_patients", "failure_auroc", "failure_average_precision", "brier_score", "uncertainty"}
    for item in subgroup["groups"]:
        if set(item) != subgroup_keys or item.get("publication_status") not in {"PUBLISHED_DESCRIPTIVE_ONLY", "SUPPRESSED_PRIVACY"}:
            raise PreflightBlocked("subgroup schema invalid")
        if item.get("uncertainty") != "NOT_ESTIMATED_DESCRIPTIVE_SUBGROUP":
            raise PreflightBlocked("subgroup uncertainty invalid")
        if item["publication_status"] == "PUBLISHED_DESCRIPTIVE_ONLY":
            count_names = ("episodes", "patients", "failure_episodes", "success_episodes", "failure_patients", "success_patients")
            if any(not _strict_int(item.get(name)) or int(item[name]) < 0 for name in count_names) or int(item["episodes"]) != int(item["failure_episodes"]) + int(item["success_episodes"]) or int(item["patients"]) > int(item["episodes"]) or int(item["failure_patients"]) > int(item["failure_episodes"]) or int(item["success_patients"]) > int(item["success_episodes"]) or min(int(item[name]) for name in ("patients", "failure_patients", "success_patients")) < int(privacy["min_cell_count"]):
                raise PreflightBlocked("subgroup privacy invalid")
            group_overlap = int(item["failure_patients"]) + int(item["success_patients"]) - int(item["patients"])
            if group_overlap < 0 or 0 < group_overlap < int(privacy["min_cell_count"]):
                raise PreflightBlocked("subgroup patient overlap privacy invalid")
        if item["publication_status"] == "PUBLISHED_DESCRIPTIVE_ONLY" and any(isinstance(item.get(name), bool) or not isinstance(item.get(name), (int, float)) or not math.isfinite(float(item[name])) or not 0.0 <= float(item[name]) <= 1.0 for name in ("failure_auroc", "failure_average_precision", "brier_score")):
            raise PreflightBlocked("subgroup metric invalid")
        if item["publication_status"] == "SUPPRESSED_PRIVACY" and any(item[name] is not None for name in subgroup_keys - {"surgery_group", "publication_status", "uncertainty"}):
            raise PreflightBlocked("subgroup suppression invalid")
    subgroup_statuses = {item["publication_status"] for item in subgroup["groups"]}
    if (subgroup["publication_status"] == "PUBLISHED" and subgroup_statuses != {"PUBLISHED_DESCRIPTIVE_ONLY"}) or (subgroup["publication_status"] == "SUPPRESSED_WHOLE_TABLE_PRIVACY" and subgroup_statuses != {"SUPPRESSED_PRIVACY"}):
        raise PreflightBlocked("subgroup whole-table privacy invalid")
    if subgroup["publication_status"] == "PUBLISHED" and (
        sum(int(item["episodes"]) for item in subgroup["groups"])
        != EXPECTED_TEMPORAL_EPISODES
        or sum(int(item["failure_episodes"]) for item in subgroup["groups"])
        != int(cohort["temporal_failure_episodes"])
        or sum(int(item["success_episodes"]) for item in subgroup["groups"])
        != int(cohort["temporal_success_episodes"])
    ):
        raise PreflightBlocked("subgroup episode partition invalid")
    if subgroup["publication_status"] == "PUBLISHED":
        if cohort["temporal_outcome_patient_count_status"] != "PUBLISHED":
            raise PreflightBlocked("subgroup requires public safe outcome patient totals")
        cross_group_overlaps = (
            sum(int(item["patients"]) for item in subgroup["groups"])
            - int(cohort["temporal_validation_patients"]),
            sum(int(item["failure_patients"]) for item in subgroup["groups"])
            - int(cohort["temporal_failure_patients"]),
            sum(int(item["success_patients"]) for item in subgroup["groups"])
            - int(cohort["temporal_success_patients"]),
        )
        if any(value < 0 or 0 < value < int(privacy["min_cell_count"]) for value in cross_group_overlaps):
            raise PreflightBlocked("subgroup cross-group patient overlap privacy invalid")
    if outcome_patient_status == "COMPLEMENTARY_SUPPRESSION" and (
        operating["publication_status"] != "SUPPRESSED_WHOLE_TABLE_PRIVACY"
        or subgroup["publication_status"] != "SUPPRESSED_WHOLE_TABLE_PRIVACY"
        or bins["publication_status"] != "SUPPRESSED_WHOLE_TABLE_PRIVACY"
    ):
        raise PreflightBlocked("outcome patient complementary suppression cross-link invalid")
    dca = _mapping(report["decision_curve"], "decision curve invalid")
    if set(dca) != {"model", "used_for_selection", "publication_status", "points"} or dca.get("model") != "calibrated_locked_lightgbm_only" or dca.get("used_for_selection") is not False or dca.get("publication_status") not in {"PUBLISHED", "SUPPRESSED_WHOLE_TABLE_PRIVACY"} or not isinstance(dca.get("points"), list) or (dca["publication_status"] == "PUBLISHED" and len(dca["points"]) != len(DCA_THRESHOLDS)) or (dca["publication_status"] != "PUBLISHED" and dca["points"]):
        raise PreflightBlocked("decision curve schema invalid")
    for expected, point in zip(DCA_THRESHOLDS, dca["points"]):
        if set(point) != {"threshold", "model_net_benefit", "treat_all_net_benefit", "treat_none_net_benefit"} or isinstance(point.get("threshold"), bool) or float(point.get("threshold", -1)) != expected or point.get("treat_none_net_benefit") != 0.0 or any(isinstance(point.get(name), bool) or not isinstance(point.get(name), (int, float)) or not math.isfinite(float(point[name])) for name in ("model_net_benefit", "treat_all_net_benefit", "treat_none_net_benefit")):
            raise PreflightBlocked("decision curve point invalid")
    bootstrap = _mapping(report["bootstrap"], "bootstrap invalid")
    expected_bootstrap = {"estimand": "episode_weighted", "unit": "patient_cluster", "rng": "PCG64", "replicates_requested": N_BOOTSTRAP, "replicates_completed": N_BOOTSTRAP, "seed": BOOTSTRAP_SEED, "confidence_level": 0.95, "interval": "percentile", "quantile_method": "linear", "exact_replicates_no_redraw": True, "all_episodes_with_cluster_multiplicity": True, "episode_sampling": False, "deduplication": False, "stratification": False, "model_refit": False, "same_draws_for_all_metrics_and_paired_deltas": True, "metric_specific_validity": True, "minimum_valid_replicates": MIN_VALID_BOOTSTRAP, "nonestimable_policy": "retain_point_estimate_and_report_null_interval"}
    if bootstrap != expected_bootstrap:
        raise PreflightBlocked("bootstrap report invalid")
    runtime = _mapping(report["runtime"], "runtime invalid")
    if runtime != EXPECTED_RUNTIME:
        raise PreflightBlocked("runtime report invalid")
    if execution != {"outer_temporal_validation_evaluated": True, "temporal_evaluation_count": 1, "hyperparameter_selection_run": False, "calibration_selection_run": False, "threshold_selection_run": False, "models_saved": False, "predictions_saved": False, "row_level_output": False} or privacy != {"min_cell_count": MIN_CELL_COUNT, "count_basis": "distinct_patients", "complementary_suppression": True, "aggregate_only": True, "row_level_output": False, "identifiers_rendered": False, "dates_rendered": False, "predictions_saved": False, "models_saved": False}:
        raise PreflightBlocked("temporal execution/privacy invalid")
    integrity = _mapping(report["integrity"], "integrity invalid")
    required_hashes = {"canonical_artifact_sha256", "canonical_manifest_sha256", "fold_artifact_sha256", "fold_manifest_sha256", "stage12_sha256", "semantic_manifest_sha256", "nested_config_sha256", "temporal_code_sha256", "temporal_config_sha256", "calibration_code_sha256", "calibration_config_sha256", "logistic_strict_code_sha256", "lightgbm_strict_code_sha256", "feature_manifest_sha256", "lightgbm_selection_report_sha256", "logistic_selection_report_sha256", "calibration_lock_report_sha256", "calibrator_parameter_sha256"}
    if set(integrity) != {*required_hashes, "all_locks_verified_before_temporal_scoring"} or integrity.get("all_locks_verified_before_temporal_scoring") is not True or any(not strict._valid_nonzero_hash(integrity.get(name)) for name in required_hashes):
        raise PreflightBlocked("temporal integrity invalid")
    fixed_integrity = {
        "logistic_strict_code_sha256": EXPECTED_STRICT_CODE_SHA256,
        "lightgbm_strict_code_sha256": EXPECTED_LGBM_CODE_SHA256,
        "feature_manifest_sha256": strict.FEATURE_MANIFEST_SHA256,
        "lightgbm_selection_report_sha256": calibration.EXPECTED_LGBM_SELECTION_SHA256,
        "logistic_selection_report_sha256": calibration.EXPECTED_LR_SELECTION_SHA256,
        "calibration_lock_report_sha256": EXPECTED_CALIBRATION_REPORT_SHA256,
        "calibrator_parameter_sha256": EXPECTED_CALIBRATOR_PARAMETER_SHA256,
    }
    if any(integrity.get(name) != expected for name, expected in fixed_integrity.items()):
        raise PreflightBlocked("temporal fixed integrity lock mismatch")
    forbidden = {strict.canonical.PROTECTED_EPISODE_KEY, strict.canonical.PROTECTED_PATIENT_KEY, "episode_key", "patient_id", strict.PATIENT_COLUMN, strict.SURGERY_DATE_COLUMN, "predictions", "model_artifact", "index_surgery_date"}
    def visit(value: object) -> None:
        if isinstance(value, Mapping):
            if forbidden.intersection(str(key) for key in value): raise PreflightBlocked("temporal report contains row data")
            for child in value.values(): visit(child)
        elif isinstance(value, (list, tuple)):
            for child in value: visit(child)
        elif isinstance(value, str) and ("patient-" in value or "episode-" in value):
            raise PreflightBlocked("temporal report contains row data")
    visit(report)


def _reserve_attempt(parent_fd: int, target: Path, config_sha256: str) -> None:
    """Atomically consume the single permitted temporal-evaluation attempt."""
    global _EVALUATION_STARTED
    for name in (target.name, ATTEMPT_MARKER_NAME):
        try:
            os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        except FileNotFoundError:
            pass
        else:
            raise PreflightBlocked("temporal evaluation already attempted or completed")
    payload = json.dumps(
        {
            "attempt_version": "p3_stage1_temporal_attempt_v1",
            "status": "EVALUATION_STARTED_IMMUTABLE",
            "config_sha256": config_sha256,
            "retry_policy": "NO_AUTOMATIC_RETRY_REQUIRES_FORMAL_ADJUDICATION",
        },
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_CLOEXEC"): flags |= os.O_CLOEXEC
    if hasattr(os, "O_NOFOLLOW"): flags |= os.O_NOFOLLOW
    descriptor = -1
    try:
        descriptor = os.open(ATTEMPT_MARKER_NAME, flags, 0o600, dir_fd=parent_fd)
        # O_EXCL has now created the immutable attempt marker.  From this exact
        # point onward even a chmod/write/fsync failure has consumed the
        # one-time temporal evaluation and must be reported as started.
        _EVALUATION_STARTED = True
        os.fchmod(descriptor, 0o600)
        strict.p2_audit._write_all(descriptor, payload)
        os.fsync(descriptor)
        os.fsync(parent_fd)
    except FileExistsError as exc:
        raise PreflightBlocked("temporal evaluation attempt already exists") from exc
    except OSError as exc:
        raise PreflightBlocked("temporal evaluation attempt reservation failed") from exc
    finally:
        if descriptor >= 0:
            os.close(descriptor)


def _write_report_reserved(
    report: Mapping[str, Any], output_path: Path, *, parent_fd: int
) -> Path:
    validate_report(report)
    target = output_path.absolute()
    payload = (
        json.dumps(
            report, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False
        )
        + "\n"
    ).encode("utf-8")
    temp_fd = -1; temp_name = None
    try:
        try:
            os.stat(target.name, dir_fd=parent_fd, follow_symlinks=False)
        except FileNotFoundError:
            pass
        else:
            raise PreflightBlocked("temporal output already exists")
        temp_name = f".p3-temporal-{secrets.token_hex(16)}.tmp"
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        if hasattr(os, "O_CLOEXEC"): flags |= os.O_CLOEXEC
        if hasattr(os, "O_NOFOLLOW"): flags |= os.O_NOFOLLOW
        temp_fd = os.open(temp_name, flags, 0o600, dir_fd=parent_fd)
        os.fchmod(temp_fd, 0o600)
        strict.p2_audit._write_all(temp_fd, payload)
        os.fsync(temp_fd); os.close(temp_fd); temp_fd = -1
        os.link(temp_name, target.name, src_dir_fd=parent_fd, dst_dir_fd=parent_fd, follow_symlinks=False)
        os.fsync(parent_fd)
    except FileExistsError as exc:
        raise PreflightBlocked("temporal output already exists") from exc
    except OSError as exc:
        raise PreflightBlocked("temporal report write failed") from exc
    finally:
        if temp_fd >= 0: os.close(temp_fd)
        if temp_name:
            try: os.unlink(temp_name, dir_fd=parent_fd)
            except OSError: pass
    return target


def run_temporal(config: Mapping[str, Any], *, config_path: Path, config_sha: str, stream: TextIO | None = None) -> tuple[Path, dict[str, Any]]:
    global _ACTIVE_PARENT_FD, _EVALUATION_STARTED
    _progress("LOCK_AND_CONFIG_VERIFICATION")
    current, current_sha = _read_toml_snapshot(config_path)
    if dict(config) != current or not hmac.compare_digest(config_sha, current_sha): raise PreflightBlocked("temporal config snapshot changed")
    settings = validate_config(current)
    if _runtime_versions() != EXPECTED_RUNTIME:
        raise PreflightBlocked("temporal runtime mismatch")
    # Refuse an existing/completed report before opening any protected input or
    # fitting any model.  A temporal result is immutable and never replaced.
    strict.p2_audit._validate_output_path(
        settings.report_path,
        (
            settings.stage12_path,
            settings.canonical_artifact_path,
            settings.fold_artifact_path,
            settings.calibration_lock_report_path,
        ),
    )
    _ACTIVE_PARENT_FD = strict.p2_audit._open_private_parent_directory(
        settings.report_path
    )
    temporal_code_sha = _sha(Path(__file__)); strict_code_sha = _sha(Path(strict.__file__)); lgbm_code_sha = _sha(Path(lgbm_strict.__file__)); calibration_code_sha = _sha(Path(calibration.__file__)); calibration_config_sha = _sha(settings.calibration_lock_config_path)
    if temporal_code_sha != settings.temporal_runner_sha256 or strict_code_sha != EXPECTED_STRICT_CODE_SHA256 or lgbm_code_sha != EXPECTED_LGBM_CODE_SHA256: raise PreflightBlocked("shared/temporal code SHA mismatch")
    lgb_report, lgb_sha = _read_json_locked(settings.lightgbm_selection_report_path, calibration.EXPECTED_LGBM_SELECTION_SHA256, lgbm_strict.validate_report)
    lr_report, lr_sha = _read_json_locked(settings.logistic_selection_report_path, calibration.EXPECTED_LR_SELECTION_SHA256, strict.validate_report)
    calibration._validate_selection_report_payloads(lgb_report, lr_report)
    calibration_report, calibration_sha = _read_json_locked(settings.calibration_lock_report_path, EXPECTED_CALIBRATION_REPORT_SHA256, _validate_calibration_lock)
    cal_integrity = _mapping(calibration_report["integrity"], "calibration integrity missing")
    if cal_integrity.get("code_sha256") != calibration_code_sha or cal_integrity.get("config_sha256") != calibration_config_sha: raise PreflightBlocked("calibration code/config lineage mismatch")
    nested_config, nested_file_sha = _read_toml_snapshot(
        settings.nested_fold_config_path
    ); nested_settings = strict.validate_nested_config_exact(nested_config); nested_sha = strict.nested._config_sha256(nested_config)
    # All non-data locks and the private output parent have passed.  Atomically
    # consume the one permitted attempt before any protected loader/unpickle or
    # temporal-label access.  A loser in a concurrent launch stops here.
    _progress("ADJUDICATED_ATTEMPT_SEAL")
    _reserve_attempt(_ACTIVE_PARENT_FD, settings.report_path, current_sha)
    _EVALUATION_STARTED = True
    nondata_snapshots = (
        (settings.lightgbm_selection_report_path, lgb_sha),
        (settings.logistic_selection_report_path, lr_sha),
        (settings.calibration_lock_report_path, calibration_sha),
        (settings.calibration_lock_config_path, calibration_config_sha),
        (settings.nested_fold_config_path, nested_file_sha),
        (Path(strict.__file__), strict_code_sha),
        (Path(lgbm_strict.__file__), lgbm_code_sha),
        (Path(calibration.__file__), calibration_code_sha),
        (Path(__file__), temporal_code_sha),
        (config_path, current_sha),
    )
    _assert_snapshots_unchanged(
        nondata_snapshots, message="verified lock changed before protected load"
    )
    _progress("CANONICAL_ARTIFACT_LOAD")
    canonical_frame, canonical_manifest, canonical_sha, canonical_manifest_sha = strict.nested.load_verified_canonical_bundle(settings.canonical_artifact_path, settings.canonical_manifest_path, expected_counts=strict.canonical.PRODUCTION_COUNTS, expected_outcome_version=strict.EXPECTED_OUTCOME_VERSION)
    strict_settings = lgbm_strict._as_strict_settings(calibration._as_lgbm_settings(_as_calibration_settings(settings)))
    strict._precheck_fold_config_binding(strict_settings, nested_sha)
    _progress("NESTED_FOLD_ARTIFACT_LOAD")
    fold_frame, fold_manifest, fold_sha, fold_manifest_sha = calibration._load_verified_fold_bundle_with_manifest_digest(strict_settings, nested_settings=nested_settings, canonical_frame=canonical_frame, canonical_manifest=canonical_manifest, canonical_artifact_sha=canonical_sha, canonical_sidecar_sha=canonical_manifest_sha)
    counts = _mapping(fold_manifest.get("counts"), "fold counts missing")
    carryover_excluded = counts.get("excluded_cross_period_history_episodes")
    if counts.get("training_episodes") != EXPECTED_TRAIN_EPISODES or counts.get("temporal_validation_episodes") != EXPECTED_TEMPORAL_EPISODES or not _strict_int(carryover_excluded) or not 0 < int(carryover_excluded) < settings.min_cell_count: raise PreflightBlocked("fold count lock mismatch")
    _progress("STAGE12_FEATURE_LOAD")
    stage12_frame, stage12_sha, semantic_manifest_sha = calibration._load_stage12_bound_to_semantic_manifest_snapshot(strict_settings)
    hashes = {"canonical_artifact_sha256": canonical_sha, "canonical_manifest_sha256": canonical_manifest_sha, "fold_artifact_sha256": fold_sha, "fold_manifest_sha256": fold_manifest_sha, "stage12_sha256": stage12_sha, "semantic_manifest_sha256": semantic_manifest_sha, "nested_config_sha256": nested_sha, "temporal_code_sha256": temporal_code_sha, "temporal_config_sha256": current_sha, "calibration_code_sha256": calibration_code_sha, "calibration_config_sha256": calibration_config_sha, "logistic_strict_code_sha256": strict_code_sha, "lightgbm_strict_code_sha256": lgbm_code_sha}
    for name, observed in (("canonical_artifact_sha256", canonical_sha), ("fold_artifact_sha256", fold_sha), ("stage12_sha256", stage12_sha), ("nested_config_sha256", nested_sha), ("semantic_manifest_sha256", semantic_manifest_sha), ("canonical_manifest_sha256", canonical_manifest_sha), ("fold_manifest_sha256", fold_manifest_sha)):
        if cal_integrity.get(name) != observed: raise PreflightBlocked("calibration input lineage mismatch")
    # This is the final gate.  No temporal labels are scored before all immutable
    # development inputs, reports, code, configuration, and manifests pass it.
    _assert_snapshots_unchanged(
        nondata_snapshots, message="verified lock changed before scoring"
    )
    _progress("END_TO_END_TEMPORAL_EXPERIMENT")
    report = build_report(
        canonical_frame,
        fold_frame,
        stage12_frame,
        settings=settings,
        calibration_report=calibration_report,
        hashes=hashes,
        temporal_carryover_excluded=int(carryover_excluded),
    )
    for path, expected in (
        (settings.canonical_artifact_path, canonical_sha),
        (settings.canonical_manifest_path, canonical_manifest_sha),
        (settings.fold_artifact_path, fold_sha),
        (settings.fold_manifest_path, fold_manifest_sha),
        (settings.stage12_path, stage12_sha),
        (settings.semantic_manifest_path, semantic_manifest_sha),
        (settings.nested_fold_config_path, nested_file_sha),
        (settings.lightgbm_selection_report_path, lgb_sha),
        (settings.logistic_selection_report_path, lr_sha),
        (settings.calibration_lock_report_path, calibration_sha),
        (settings.calibration_lock_config_path, calibration_config_sha),
        (Path(strict.__file__), strict_code_sha),
        (Path(lgbm_strict.__file__), lgbm_code_sha),
        (Path(calibration.__file__), calibration_code_sha),
        (Path(__file__), temporal_code_sha),
        (config_path, current_sha),
    ):
        if not hmac.compare_digest(_sha(path), expected): raise PreflightBlocked("verified input changed during scoring")
    _progress("IMMUTABLE_REPORT_WRITE")
    written = _write_report_reserved(
        report, settings.report_path, parent_fd=_ACTIVE_PARENT_FD
    )
    _close_active_parent()
    _progress("COMPLETE")
    print("[p3.stage1.temporal] status=PASS, report_written=1, temporal_evaluation_count=1, primary=calibrated_lightgbm, comparator=uncalibrated_logistic, retuning=0, predictions_saved=0, models_saved=0", file=stream)
    for metric_name, display_name in (
        ("failure_auroc", "AUROC"),
        ("failure_average_precision", "AUPRC"),
        ("brier_score", "BRIER"),
        ("calibration_intercept_in_large", "CALIBRATION_INTERCEPT"),
        ("calibration_slope", "CALIBRATION_SLOPE"),
    ):
        item = report["overall_performance"][metric_name]
        print(
            f"[p3.stage1.temporal.result] metric={display_name}, "
            f"estimate={float(item['point_estimate']):.6f}, "
            f"lower95={float(item['lower_95']):.6f}, "
            f"upper95={float(item['upper_95']):.6f}, "
            f"valid_bootstrap={int(item['valid_replicates'])}",
            file=stream,
        )
    print(
        f"[p3.stage1.temporal.output] report={written}", file=stream
    )
    return written, report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the one-time sealed Stage 1 temporal validation")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG); parser.add_argument("--validate-config-only", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    global _EVALUATION_STARTED
    _close_active_parent()
    _EVALUATION_STARTED = False
    args = build_parser().parse_args(argv)
    try:
        path = Path(args.config).absolute(); config, digest = _read_toml_snapshot(path); settings = validate_config(config)
        if args.validate_config_only:
            # Deliberately no protected artifact/report reads and no model fit.
            if _runtime_versions() != EXPECTED_RUNTIME:
                raise PreflightBlocked("temporal runtime mismatch")
            if _sha(Path(__file__)) != settings.temporal_runner_sha256:
                raise PreflightBlocked("temporal runner SHA mismatch")
            if not hmac.compare_digest(_sha(path), digest):
                raise PreflightBlocked("temporal config changed during validation")
            print("[p3.stage1.temporal.config] status=READY, primary=calibrated_lightgbm, comparator=uncalibrated_logistic, locked_rounds=62, bootstrap_replicates=2000, loader_calls=0, files_written=0, training_run=0, temporal_evaluation_run=0")
            return 0
        run_temporal(config, config_path=path, config_sha=digest)
        return 0
    except Exception as exc:
        _close_active_parent()
        blocked = exc if isinstance(exc, TemporalValidationBlocked) else TemporalValidationBlocked(_CURRENT_STAGE, "TEMPORAL_VALIDATION_BLOCKED", exc.__class__.__name__)
        print(f"[p3.stage1.temporal] status=BLOCKED, failure_stage={blocked.stage}, blocker_code={blocked.blocker_code}, exception_type={blocked.exception_type}, report_written=0, evaluation_started={int(_EVALUATION_STARTED)}, evaluation_completed=0, predictions_saved=0, models_saved=0, row_level_output=0, identifiers_rendered=0")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
