"""Lock Stage 1 LightGBM calibration and research operating points.

This is the last development-only step before the sealed temporal evaluation.
It replays the already-selected ``lgbm_01`` model on the five patient-pure
inner folds, creates transient out-of-fold (OOF) probabilities, selects a
calibration method by cross-fitted Brier score, and locks two *research-only*
operating points.  It never evaluates the temporal validation cohort and it
never persists a fitted model or row-level predictions.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import io
import json
import math
import os
import secrets
import tomllib
import warnings
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence, TextIO

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss
from p1_preflight import PreflightBlocked
import p3_stage1_lightgbm_strict as lgbm_strict
import p3_stage1_logistic_strict as strict


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_ROOT = (PROJECT_ROOT / "configs").absolute()
DEFAULT_CONFIG = CONFIG_ROOT / "p3_stage1_calibration_lock_v3_1.toml"
EXPECTED_OUTPUT = (
    strict.protected.P2_OUTPUT_ROOT
    / "p3_stage1_calibration_lock_v3_1_2512.json"
).absolute()
EXPECTED_LGBM_SELECTION_REPORT = (
    strict.protected.P2_OUTPUT_ROOT
    / "p3_stage1_lightgbm_strict_inner5_v3_1_2512.json"
).absolute()
EXPECTED_LR_SELECTION_REPORT = (
    strict.protected.P2_OUTPUT_ROOT
    / "p3_stage1_logistic_strict_inner5_v3_1_2512.json"
).absolute()

EXPECTED_LGBM_SELECTION_SHA256 = (
    "131d8881b91e36ce97714cafc4834d401d6f32a4c08a7058a284630d51bbcdc6"
)
EXPECTED_LR_SELECTION_SHA256 = (
    "7b91350063a210c598fa23f1e51890f7d7c4e1e31f963b6392c85fc02671b7f2"
)

EXPECTED_OUTCOME_VERSION = strict.EXPECTED_OUTCOME_VERSION
EXPECTED_STAGE12_PATH = strict.EXPECTED_STAGE12_PATH
EXPECTED_SCHEMA_MANIFEST = strict.EXPECTED_SCHEMA_MANIFEST
EXPECTED_CANONICAL_ARTIFACT = strict.EXPECTED_CANONICAL_ARTIFACT
EXPECTED_CANONICAL_MANIFEST = strict.EXPECTED_CANONICAL_MANIFEST
EXPECTED_FOLD_ARTIFACT = strict.EXPECTED_FOLD_ARTIFACT
EXPECTED_FOLD_MANIFEST = strict.EXPECTED_FOLD_MANIFEST
EXPECTED_NESTED_CONFIG = strict.EXPECTED_NESTED_CONFIG

canonical = strict.canonical
nested = strict.nested
p2_audit = strict.p2_audit

REPORT_VERSION = "p3_stage1_calibration_lock_v1"
EXPERIMENT_VERSION = "stage1_preop_calibration_lock_v3_1_v1"
MODE = "development_oof_calibration_and_operating_point_lock"
LOCK_STATUS = "RESEARCH_OPERATING_POINTS_PENDING_CLINICAL_APPROVAL"
POSITIVE_CLASS = strict.POSITIVE_CLASS
PREDICTION_TIME = strict.PREDICTION_TIME
PREDICTION_TIME_ANCHOR = strict.PREDICTION_TIME_ANCHOR
FEATURE_POLICY_VERSION = strict.FEATURE_POLICY_VERSION
FEATURE_MANIFEST_SHA256 = strict.FEATURE_MANIFEST_SHA256
FEATURE_COUNT = strict.FEATURE_COUNT
TRANSFORMED_FEATURE_COUNT = strict.TRANSFORMED_FEATURE_COUNT
FEATURE_COLUMNS = strict.FEATURE_COLUMNS
PATIENT_COLUMN = strict.PATIENT_COLUMN
SURGERY_DATE_COLUMN = strict.SURGERY_DATE_COLUMN

MODEL_FAMILY = "lightgbm"
MODEL_CANDIDATE_ID = "lgbm_01"
SELECTED_CANDIDATE = dict(lgbm_strict.CANDIDATES[0])
N_SPLITS = 5
SEED = 42
NUM_THREADS = 1
NUM_BOOST_ROUND = lgbm_strict.NUM_BOOST_ROUND
EARLY_STOPPING_ROUNDS = lgbm_strict.EARLY_STOPPING_ROUNDS

CALIBRATORS = ("identity", "platt", "isotonic")
CALIBRATOR_PREFERENCE = {name: rank for rank, name in enumerate(CALIBRATORS)}
CALIBRATION_PRIMARY_METRIC = "rounded_pooled_cross_fitted_brier_4dp"
CALIBRATION_TIE_BREAK = (
    "rounded_absolute_calibration_slope_error_4dp",
    "identity_then_platt_then_isotonic",
)
CLIP_EPSILON = 1e-6
CALIBRATOR_PARAMETER_CONTRACT_VERSION = "p3_calibrator_parameters_v1"
TEMPORAL_REFIT_VERIFICATION = (
    "refit_selected_method_on_identical_locked_oof_and_require_parameter_sha256_match_before_temporal_scoring"
)
METRIC_ROUND_DIGITS = 4
SCREENING_SENSITIVITY_TARGET = 0.80
HIGH_SPECIFICITY_TARGET = 0.80
THRESHOLD_CANDIDATE_SET = (
    "sorted_unique_cross_fitted_calibrated_probabilities_plus_0_and_1"
)
THRESHOLD_RULE = "predict_failure_when_probability_greater_than_or_equal_to_threshold"

HASH_PATTERN = strict.HASH_PATTERN
ROOT_REPORT_KEYS = {
    "report_version", "status", "lock_status", "experiment",
    "feature_contract", "model_lock", "calibration_selection",
    "operating_points", "cohort", "integrity", "execution", "privacy",
}
COHORT_KEYS = {
    "outer_role_used", "outer_training_episodes", "outer_training_patients",
    "outer_temporal_validation_episodes_used", "patient_overlap",
    "forbidden_2026_episodes",
}
BASE_FOLD_KEYS = {
    "inner_fold", "training_episodes", "training_patients",
    "training_failure", "training_success", "validation_episodes",
    "validation_patients", "validation_failure", "validation_success",
    "best_iteration", "raw_brier_score",
}
CALIBRATION_FOLD_KEYS = {
    "inner_fold", "calibration_fit_episodes", "evaluation_episodes",
    "evaluation_failure", "evaluation_success", "brier_score",
    "calibration_intercept", "calibration_slope",
}
CALIBRATION_SUMMARY_KEYS = {
    "method", "pooled_cross_fitted_brier",
    "rounded_pooled_cross_fitted_brier_4dp", "calibration_intercept",
    "calibration_slope", "absolute_calibration_slope_error",
    "rounded_absolute_calibration_slope_error_4dp", "folds",
}
OPERATING_POINT_KEYS = {
    "role", "threshold", "target_metric", "target_minimum",
    "selection_rule", "sensitivity", "specificity", "ppv", "npv",
    "true_positive", "false_negative", "true_negative", "false_positive",
    "evaluated_episodes",
}


@dataclass(frozen=True)
class CalibrationSettings:
    stage12_path: Path
    semantic_manifest_path: Path
    canonical_artifact_path: Path
    canonical_manifest_path: Path
    fold_artifact_path: Path
    fold_manifest_path: Path
    nested_fold_config_path: Path
    lightgbm_selection_report_path: Path
    logistic_selection_report_path: Path
    report_path: Path
    min_cell_count: int
    n_splits: int
    seed: int
    num_threads: int
    num_boost_round: int
    early_stopping_rounds: int


class CalibrationLockBlocked(PreflightBlocked):
    def __init__(self, stage: str, blocker_code: str, exception_type: str) -> None:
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


def _resolve_config_path(raw: object) -> Path:
    if not isinstance(raw, str) or not raw or "\x00" in raw:
        raise PreflightBlocked("calibration lock path invalid")
    path = Path(raw)
    if path.is_absolute() or ".." in path.parts:
        raise PreflightBlocked("calibration lock path invalid")
    return (PROJECT_ROOT / path).absolute()


def _read_toml(path: Path) -> dict[str, Any]:
    return _read_toml_snapshot(path)[0]


def _read_toml_snapshot(path: Path) -> tuple[dict[str, Any], str]:
    """Hash and parse one immutable in-memory byte snapshot."""
    payload = path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if not _valid_nonzero_hash(digest):
        raise PreflightBlocked("TOML snapshot SHA invalid")
    parsed = tomllib.loads(payload.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise PreflightBlocked("TOML snapshot invalid")
    return parsed, digest


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _valid_nonzero_hash(value: object) -> bool:
    return strict._valid_nonzero_hash(value)


def _round4(value: float) -> float:
    return float(f"{float(value):.4f}")


def _as_lgbm_settings(settings: CalibrationSettings) -> lgbm_strict.LightGBMSettings:
    return lgbm_strict.LightGBMSettings(
        stage12_path=settings.stage12_path,
        semantic_manifest_path=settings.semantic_manifest_path,
        canonical_artifact_path=settings.canonical_artifact_path,
        canonical_manifest_path=settings.canonical_manifest_path,
        fold_artifact_path=settings.fold_artifact_path,
        fold_manifest_path=settings.fold_manifest_path,
        nested_fold_config_path=settings.nested_fold_config_path,
        report_path=lgbm_strict.EXPECTED_OUTPUT,
        min_cell_count=settings.min_cell_count,
        n_splits=settings.n_splits,
        candidates=(dict(SELECTED_CANDIDATE),),
        num_boost_round=settings.num_boost_round,
        early_stopping_rounds=settings.early_stopping_rounds,
        seed=settings.seed,
        num_threads=settings.num_threads,
    )


def validate_config(config: Mapping[str, Any]) -> CalibrationSettings:
    if set(config) != {
        "experiment", "source", "features", "model_lock", "calibration",
        "operating_points", "privacy", "output",
    }:
        raise PreflightBlocked("calibration lock configuration invalid")
    experiment = _mapping(config.get("experiment"), "experiment invalid")
    source = _mapping(config.get("source"), "source invalid")
    features = _mapping(config.get("features"), "features invalid")
    model = _mapping(config.get("model_lock"), "model lock invalid")
    calibration = _mapping(config.get("calibration"), "calibration invalid")
    operating = _mapping(config.get("operating_points"), "operating points invalid")
    privacy = _mapping(config.get("privacy"), "privacy invalid")
    output = _mapping(config.get("output"), "output invalid")

    if experiment != {
        "version": EXPERIMENT_VERSION,
        "mode": MODE,
        "outcome_version": EXPECTED_OUTCOME_VERSION,
        "positive_class": POSITIVE_CLASS,
        "prediction_time": PREDICTION_TIME,
        "prediction_time_anchor": PREDICTION_TIME_ANCHOR,
        "analysis_population": "pooled_primary",
        "outer_temporal_validation_used": False,
        "deployment_use": False,
    }:
        raise PreflightBlocked("calibration lock experiment contract invalid")

    path_names = (
        "stage12_path", "semantic_manifest_path", "canonical_artifact_path",
        "canonical_manifest_path", "fold_artifact_path", "fold_manifest_path",
        "nested_fold_config_path", "lightgbm_selection_report_path",
        "logistic_selection_report_path",
    )
    if set(source) != {
        *path_names, "patient_column", "surgery_date_column",
        "lightgbm_selection_report_sha256", "logistic_selection_report_sha256",
    }:
        raise PreflightBlocked("calibration lock source contract invalid")
    paths = {name: _resolve_config_path(source.get(name)) for name in path_names}
    expected_paths = {
        "stage12_path": EXPECTED_STAGE12_PATH,
        "semantic_manifest_path": EXPECTED_SCHEMA_MANIFEST,
        "canonical_artifact_path": EXPECTED_CANONICAL_ARTIFACT,
        "canonical_manifest_path": EXPECTED_CANONICAL_MANIFEST,
        "fold_artifact_path": EXPECTED_FOLD_ARTIFACT,
        "fold_manifest_path": EXPECTED_FOLD_MANIFEST,
        "nested_fold_config_path": EXPECTED_NESTED_CONFIG,
        "lightgbm_selection_report_path": EXPECTED_LGBM_SELECTION_REPORT,
        "logistic_selection_report_path": EXPECTED_LR_SELECTION_REPORT,
    }
    if (
        paths != expected_paths
        or source.get("patient_column") != PATIENT_COLUMN
        or source.get("surgery_date_column") != SURGERY_DATE_COLUMN
        or source.get("lightgbm_selection_report_sha256")
        != EXPECTED_LGBM_SELECTION_SHA256
        or source.get("logistic_selection_report_sha256")
        != EXPECTED_LR_SELECTION_SHA256
    ):
        raise PreflightBlocked("calibration lock source contract invalid")

    if features != {
        "policy_version": FEATURE_POLICY_VERSION,
        "manifest_sha256": FEATURE_MANIFEST_SHA256,
        "feature_count": FEATURE_COUNT,
        "transformed_feature_count": TRANSFORMED_FEATURE_COUNT,
        "shared_strict19_contract": True,
        "preprocessing_fit_scope": "inner_training_only",
    }:
        raise PreflightBlocked("calibration lock feature contract invalid")
    strict.protected.assert_no_identifier_features(
        FEATURE_COLUMNS, context="p3.stage1.calibration.lock.features"
    )

    if (
        set(model) != {
            "family", "candidate_id", "candidate_parameters", "n_splits",
            "seed", "num_threads", "num_boost_round", "early_stopping_rounds",
            "early_stopping_validation_scope", "early_stopping_metric",
            "selected_family_locked", "selected_candidate_locked",
            "full_training_round_policy", "models_saved",
        }
        or model.get("family") != MODEL_FAMILY
        or model.get("candidate_id") != MODEL_CANDIDATE_ID
        or model.get("candidate_parameters") != SELECTED_CANDIDATE
        or model.get("n_splits") != N_SPLITS
        or model.get("seed") != SEED
        or model.get("num_threads") != NUM_THREADS
        or model.get("num_boost_round") != NUM_BOOST_ROUND
        or model.get("early_stopping_rounds") != EARLY_STOPPING_ROUNDS
        or model.get("early_stopping_validation_scope") != "inner_validation_only"
        or model.get("early_stopping_metric") != "auc"
        or model.get("selected_family_locked") is not True
        or model.get("selected_candidate_locked") is not True
        or model.get("full_training_round_policy")
        != "deterministic_integer_median_of_five_fold_best_iterations"
        or model.get("models_saved") is not False
    ):
        raise PreflightBlocked("calibration lock model contract invalid")

    if calibration != {
        "methods": list(CALIBRATORS),
        "cross_fit_policy": "fit_on_other_four_oof_folds_evaluate_held_fold",
        "platt_input": "clipped_logit_raw_probability",
        "clip_epsilon": CLIP_EPSILON,
        "isotonic_out_of_bounds": "clip",
        "calibration_diagnostic_model": "unpenalized_logistic_newton",
        "diagnostic_nonidentifiable_action": "hard_fail",
        "primary_metric": CALIBRATION_PRIMARY_METRIC,
        "metric_round_digits": METRIC_ROUND_DIGITS,
        "tie_break": list(CALIBRATION_TIE_BREAK),
        "auroc_used_for_calibration_selection": False,
        "selected_calibrator_full_oof_fit": "memory_only_not_saved",
        "parameter_contract_version": CALIBRATOR_PARAMETER_CONTRACT_VERSION,
        "temporal_refit_verification": TEMPORAL_REFIT_VERIFICATION,
    }:
        raise PreflightBlocked("calibration method contract invalid")

    if operating != {
        "classification_rule": THRESHOLD_RULE,
        "threshold_candidate_set": THRESHOLD_CANDIDATE_SET,
        "screening_sensitivity_minimum": SCREENING_SENSITIVITY_TARGET,
        "screening_selection_rule":
            "highest_threshold_with_sensitivity_at_least_target",
        "high_specificity_minimum": HIGH_SPECIFICITY_TARGET,
        "high_specificity_selection_rule":
            "lowest_threshold_with_specificity_at_least_target",
        "source": "selected_cross_fitted_calibrated_oof_only",
        "status": LOCK_STATUS,
        "clinical_approval": False,
        "deployment_use": False,
    }:
        raise PreflightBlocked("operating point contract invalid")

    threshold = privacy.get("min_cell_count")
    if (
        set(privacy) != {
            "min_cell_count", "small_cell_action", "aggregate_only",
            "row_level_output", "predictions_saved", "model_saved",
        }
        or not _strict_int(threshold) or int(threshold) < 10
        or privacy.get("small_cell_action") != "hard_fail"
        or privacy.get("aggregate_only") is not True
        or privacy.get("row_level_output") is not False
        or privacy.get("predictions_saved") is not False
        or privacy.get("model_saved") is not False
        or set(output) != {"report_path"}
        or _resolve_config_path(output.get("report_path")) != EXPECTED_OUTPUT
    ):
        raise PreflightBlocked("calibration privacy/output contract invalid")

    return CalibrationSettings(
        **paths,
        report_path=EXPECTED_OUTPUT,
        min_cell_count=int(threshold),
        n_splits=N_SPLITS,
        seed=SEED,
        num_threads=NUM_THREADS,
        num_boost_round=NUM_BOOST_ROUND,
        early_stopping_rounds=EARLY_STOPPING_ROUNDS,
    )


def deterministic_integer_median(values: Sequence[int]) -> int:
    if len(values) != N_SPLITS or any(
        not _strict_int(value) or not 1 <= int(value) <= NUM_BOOST_ROUND
        for value in values
    ):
        raise PreflightBlocked("best iteration median contract invalid")
    ordered = sorted(int(value) for value in values)
    return ordered[len(ordered) // 2]


def _sigmoid(value: np.ndarray) -> np.ndarray:
    value = np.asarray(value, dtype=float)
    result = np.empty_like(value)
    positive = value >= 0
    result[positive] = 1.0 / (1.0 + np.exp(-value[positive]))
    exponential = np.exp(value[~positive])
    result[~positive] = exponential / (1.0 + exponential)
    return result


def _logit(probability: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(probability, dtype=float), CLIP_EPSILON, 1.0 - CLIP_EPSILON)
    return np.log(clipped / (1.0 - clipped))


def _fit_logistic_coefficients(
    probability: np.ndarray, outcome: np.ndarray
) -> tuple[float, float]:
    """Fit unpenalized y ~ intercept + slope*logit(p) by Newton scoring."""
    p = np.asarray(probability, dtype=float)
    y = _validated_binary_outcome(outcome)
    if (
        p.ndim != 1 or y.ndim != 1 or len(p) != len(y) or len(p) < 2
        or not np.isfinite(p).all() or ((p < 0.0) | (p > 1.0)).any()
        or set(np.unique(y)) != {0, 1}
    ):
        raise PreflightBlocked("calibration logistic input invalid")
    design = np.column_stack([np.ones(len(p), dtype=float), _logit(p)])
    if np.linalg.matrix_rank(design) != 2:
        raise PreflightBlocked("calibration logistic diagnostic nonidentifiable")

    def negative_log_likelihood(beta: np.ndarray) -> float:
        linear = design @ beta
        return float(np.sum(np.logaddexp(0.0, linear) - y * linear))

    beta = np.zeros(2, dtype=float)
    converged = False
    for _ in range(200):
        fitted = _sigmoid(design @ beta)
        weights = fitted * (1.0 - fitted)
        information = design.T @ (design * weights[:, None])
        score = design.T @ (y - fitted)
        if (
            not np.isfinite(information).all()
            or not np.isfinite(score).all()
            or np.linalg.matrix_rank(information, tol=1e-12) != 2
        ):
            raise PreflightBlocked("calibration logistic diagnostic nonidentifiable")
        try:
            newton_step = np.linalg.solve(information, score)
        except np.linalg.LinAlgError as exc:
            raise PreflightBlocked(
                "calibration logistic diagnostic nonidentifiable"
            ) from exc
        if not np.isfinite(newton_step).all():
            raise PreflightBlocked("calibration logistic diagnostic nonidentifiable")
        old_loss = negative_log_likelihood(beta)
        scale = 1.0
        accepted = False
        while scale >= 2.0 ** -30:
            candidate = beta + scale * newton_step
            candidate_loss = negative_log_likelihood(candidate)
            if np.isfinite(candidate_loss) and candidate_loss <= old_loss + 1e-12:
                beta = candidate
                accepted = True
                break
            scale *= 0.5
        if not accepted:
            raise PreflightBlocked("calibration logistic diagnostic did not converge")
        if (
            float(np.max(np.abs(scale * newton_step))) < 1e-9
            and float(np.max(np.abs(score))) < 1e-7
        ):
            converged = True
            break
    if not converged or not np.isfinite(beta).all():
        raise PreflightBlocked("calibration logistic fit did not converge")
    fitted = _sigmoid(design @ beta)
    final_information = design.T @ (
        design * (fitted * (1.0 - fitted))[:, None]
    )
    eigenvalues = np.linalg.eigvalsh(final_information)
    if (
        not np.isfinite(eigenvalues).all()
        or float(np.min(eigenvalues)) <= 1e-10
        or float(np.max(eigenvalues) / np.min(eigenvalues)) >= 1e12
    ):
        raise PreflightBlocked("calibration logistic diagnostic nonidentifiable")
    return float(beta[0]), float(beta[1])


def _validated_binary_outcome(outcome: object) -> np.ndarray:
    try:
        numeric = np.asarray(outcome, dtype=float)
    except (TypeError, ValueError) as exc:
        raise PreflightBlocked("binary outcome domain invalid") from exc
    if (
        numeric.ndim != 1 or not np.isfinite(numeric).all()
        or not np.equal(numeric, np.floor(numeric)).all()
        or not np.isin(numeric, [0.0, 1.0]).all()
        or set(np.unique(numeric)) != {0.0, 1.0}
    ):
        raise PreflightBlocked("binary outcome domain invalid")
    return numeric.astype(np.int8)


def _validated_inner_folds(inner_folds: object) -> np.ndarray:
    try:
        numeric = np.asarray(inner_folds, dtype=float)
    except (TypeError, ValueError) as exc:
        raise PreflightBlocked("inner fold domain invalid") from exc
    if (
        numeric.ndim != 1 or not np.isfinite(numeric).all()
        or not np.equal(numeric, np.floor(numeric)).all()
        or not np.isin(numeric, np.arange(N_SPLITS, dtype=float)).all()
        or set(np.unique(numeric)) != set(float(value) for value in range(N_SPLITS))
    ):
        raise PreflightBlocked("inner fold domain invalid")
    return numeric.astype(np.int8)


def _canonical_calibrator_parameter_payload(model: Mapping[str, Any]) -> bytes:
    method = model.get("method")
    if method == "identity":
        payload: dict[str, Any] = {
            "contract_version": CALIBRATOR_PARAMETER_CONTRACT_VERSION,
            "method": "identity",
            "parameters": "fixed_identity_mapping",
        }
    elif method == "platt":
        intercept = float(model.get("intercept", math.nan))
        slope = float(model.get("slope", math.nan))
        if not np.isfinite([intercept, slope]).all():
            raise PreflightBlocked("Platt parameter serialization invalid")
        payload = {
            "contract_version": CALIBRATOR_PARAMETER_CONTRACT_VERSION,
            "method": "platt",
            "intercept_float_hex": intercept.hex(),
            "slope_float_hex": slope.hex(),
        }
    elif method == "isotonic":
        estimator = model.get("estimator")
        x_values = np.asarray(getattr(estimator, "X_thresholds_", []), dtype=float)
        y_values = np.asarray(getattr(estimator, "y_thresholds_", []), dtype=float)
        if (
            x_values.ndim != 1 or y_values.ndim != 1
            or len(x_values) == 0 or len(x_values) != len(y_values)
            or not np.isfinite(x_values).all() or not np.isfinite(y_values).all()
        ):
            raise PreflightBlocked("isotonic parameter serialization invalid")
        payload = {
            "contract_version": CALIBRATOR_PARAMETER_CONTRACT_VERSION,
            "method": "isotonic",
            "x_thresholds_float_hex": [float(value).hex() for value in x_values],
            "y_thresholds_float_hex": [float(value).hex() for value in y_values],
        }
    else:
        raise PreflightBlocked("calibrator parameter serialization invalid")
    return json.dumps(
        payload, ensure_ascii=True, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def calibrator_parameter_sha256(model: Mapping[str, Any]) -> str:
    digest = hashlib.sha256(_canonical_calibrator_parameter_payload(model)).hexdigest()
    if not _valid_nonzero_hash(digest):
        raise PreflightBlocked("calibrator parameter SHA invalid")
    return digest


def _fit_calibrator(
    method: str, probability: np.ndarray, outcome: np.ndarray
) -> Mapping[str, Any]:
    if method == "identity":
        return {"method": method}
    if method == "platt":
        intercept, slope = _fit_logistic_coefficients(probability, outcome)
        return {"method": method, "intercept": intercept, "slope": slope}
    if method == "isotonic":
        y = _validated_binary_outcome(outcome)
        estimator = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        estimator.fit(np.asarray(probability, dtype=float), y)
        return {"method": method, "estimator": estimator}
    raise PreflightBlocked("calibration method invalid")


def _apply_calibrator(model: Mapping[str, Any], probability: np.ndarray) -> np.ndarray:
    method = model.get("method")
    p = np.asarray(probability, dtype=float)
    if method == "identity":
        calibrated = p.copy()
    elif method == "platt":
        calibrated = _sigmoid(
            float(model["intercept"]) + float(model["slope"]) * _logit(p)
        )
    elif method == "isotonic":
        calibrated = np.asarray(model["estimator"].predict(p), dtype=float)
    else:
        raise PreflightBlocked("calibration application invalid")
    if (
        calibrated.ndim != 1 or len(calibrated) != len(p)
        or not np.isfinite(calibrated).all()
        or ((calibrated < 0.0) | (calibrated > 1.0)).any()
    ):
        raise PreflightBlocked("calibrated probability invalid")
    return calibrated


def _calibration_metrics(probability: np.ndarray, outcome: np.ndarray) -> dict[str, float]:
    intercept, slope = _fit_logistic_coefficients(probability, outcome)
    return {
        "brier_score": float(brier_score_loss(outcome, probability)),
        "calibration_intercept": intercept,
        "calibration_slope": slope,
    }


def cross_fit_calibrator(
    method: str,
    raw_oof_probability: np.ndarray,
    outcome: np.ndarray,
    inner_folds: np.ndarray,
    *,
    min_cell_count: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    raw = np.asarray(raw_oof_probability, dtype=float)
    y = _validated_binary_outcome(outcome)
    folds = _validated_inner_folds(inner_folds)
    if (
        method not in CALIBRATORS or raw.ndim != 1 or y.ndim != 1
        or folds.ndim != 1 or not (len(raw) == len(y) == len(folds))
        or set(np.unique(folds)) != set(range(N_SPLITS))
        or set(np.unique(y)) != {0, 1}
    ):
        raise PreflightBlocked("cross-fitted calibration input invalid")
    cross_fitted = np.full(len(raw), np.nan, dtype=float)
    fold_reports: list[dict[str, Any]] = []
    for held_fold in range(N_SPLITS):
        evaluation_mask = folds == held_fold
        fit_mask = ~evaluation_mask
        fit_count = int(fit_mask.sum())
        evaluation_count = int(evaluation_mask.sum())
        failure_count = int(y[evaluation_mask].sum())
        success_count = evaluation_count - failure_count
        fit_failure = int(y[fit_mask].sum())
        fit_success = fit_count - fit_failure
        if min(fit_count, evaluation_count, failure_count, success_count, fit_failure, fit_success) < min_cell_count:
            raise PreflightBlocked("calibration fold small cell")
        calibrator = _fit_calibrator(method, raw[fit_mask], y[fit_mask])
        held_probability = _apply_calibrator(calibrator, raw[evaluation_mask])
        cross_fitted[evaluation_mask] = held_probability
        metrics = _calibration_metrics(held_probability, y[evaluation_mask])
        fold_reports.append({
            "inner_fold": held_fold,
            "calibration_fit_episodes": fit_count,
            "evaluation_episodes": evaluation_count,
            "evaluation_failure": failure_count,
            "evaluation_success": success_count,
            **metrics,
        })
    if not np.isfinite(cross_fitted).all():
        raise PreflightBlocked("cross-fitted calibration coverage invalid")
    pooled = _calibration_metrics(cross_fitted, y)
    slope_error = abs(float(pooled["calibration_slope"]) - 1.0)
    summary = {
        "method": method,
        "pooled_cross_fitted_brier": float(pooled["brier_score"]),
        "rounded_pooled_cross_fitted_brier_4dp": _round4(pooled["brier_score"]),
        "calibration_intercept": float(pooled["calibration_intercept"]),
        "calibration_slope": float(pooled["calibration_slope"]),
        "absolute_calibration_slope_error": slope_error,
        "rounded_absolute_calibration_slope_error_4dp": _round4(slope_error),
        "folds": fold_reports,
    }
    return cross_fitted, summary


def select_calibration_method(
    candidates: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    if len(candidates) != len(CALIBRATORS) or {
        str(item.get("method")) for item in candidates
    } != set(CALIBRATORS):
        raise PreflightBlocked("calibration candidate set invalid")
    selected = min(
        candidates,
        key=lambda item: (
            float(item["rounded_pooled_cross_fitted_brier_4dp"]),
            float(item["rounded_absolute_calibration_slope_error_4dp"]),
            CALIBRATOR_PREFERENCE[str(item["method"])],
        ),
    )
    return {
        "method": str(selected["method"]),
        "rounded_pooled_cross_fitted_brier_4dp": float(
            selected["rounded_pooled_cross_fitted_brier_4dp"]
        ),
        "rounded_absolute_calibration_slope_error_4dp": float(
            selected["rounded_absolute_calibration_slope_error_4dp"]
        ),
    }


def _confusion_at_threshold(
    probability: np.ndarray, outcome: np.ndarray, threshold: float
) -> dict[str, Any]:
    prediction = np.asarray(probability, dtype=float) >= float(threshold)
    y = _validated_binary_outcome(outcome)
    tp = int(np.sum(prediction & (y == 1)))
    fn = int(np.sum((~prediction) & (y == 1)))
    tn = int(np.sum((~prediction) & (y == 0)))
    fp = int(np.sum(prediction & (y == 0)))
    sensitivity = tp / (tp + fn) if tp + fn else math.nan
    specificity = tn / (tn + fp) if tn + fp else math.nan
    ppv = tp / (tp + fp) if tp + fp else math.nan
    npv = tn / (tn + fn) if tn + fn else math.nan
    return {
        "threshold": float(threshold),
        "sensitivity": float(sensitivity), "specificity": float(specificity),
        "ppv": float(ppv), "npv": float(npv),
        "true_positive": tp, "false_negative": fn,
        "true_negative": tn, "false_positive": fp,
        "evaluated_episodes": int(len(y)),
    }


def lock_operating_points(
    probability: np.ndarray, outcome: np.ndarray, *, min_cell_count: int
) -> dict[str, Any]:
    p = np.asarray(probability, dtype=float)
    y = _validated_binary_outcome(outcome)
    if (
        p.ndim != 1 or y.ndim != 1 or len(p) != len(y)
        or not np.isfinite(p).all() or ((p < 0.0) | (p > 1.0)).any()
        or set(np.unique(y)) != {0, 1}
    ):
        raise PreflightBlocked("operating point input invalid")
    thresholds = np.unique(np.concatenate([np.array([0.0, 1.0]), p]))
    evaluations = [_confusion_at_threshold(p, y, float(value)) for value in thresholds]
    screening_candidates = [
        item for item in evaluations
        if item["sensitivity"] >= SCREENING_SENSITIVITY_TARGET
    ]
    specificity_candidates = [
        item for item in evaluations
        if item["specificity"] >= HIGH_SPECIFICITY_TARGET
    ]
    if not screening_candidates or not specificity_candidates:
        raise PreflightBlocked("operating point target unattainable")
    screening = max(screening_candidates, key=lambda item: item["threshold"])
    high_specificity = min(specificity_candidates, key=lambda item: item["threshold"])
    for item in (screening, high_specificity):
        cells = [
            int(item[name]) for name in (
                "true_positive", "false_negative", "true_negative", "false_positive"
            )
        ]
        if min(cells) < min_cell_count:
            raise PreflightBlocked("operating point small cell")
        if not all(np.isfinite(float(item[name])) for name in (
            "sensitivity", "specificity", "ppv", "npv"
        )):
            raise PreflightBlocked("operating point metric invalid")
    return {
        "screening": {
            "role": "research_screening",
            "target_metric": "sensitivity",
            "target_minimum": SCREENING_SENSITIVITY_TARGET,
            "selection_rule": "highest_threshold_with_sensitivity_at_least_target",
            **screening,
        },
        "high_specificity": {
            "role": "research_high_specificity",
            "target_metric": "specificity",
            "target_minimum": HIGH_SPECIFICITY_TARGET,
            "selection_rule": "lowest_threshold_with_specificity_at_least_target",
            **high_specificity,
        },
    }


def _fold_counts(
    selected: pd.DataFrame,
    outcome: pd.Series,
    train_mask: pd.Series,
    validation_mask: pd.Series,
    *,
    min_cell_count: int,
) -> dict[str, int]:
    y_train = outcome.loc[train_mask]
    y_validation = outcome.loc[validation_mask]
    result = {
        "training_episodes": int(train_mask.sum()),
        "training_patients": int(
            selected.loc[train_mask, canonical.PROTECTED_PATIENT_KEY].nunique()
        ),
        "training_failure": int(y_train.sum()),
        "training_success": int(len(y_train) - y_train.sum()),
        "validation_episodes": int(validation_mask.sum()),
        "validation_patients": int(
            selected.loc[validation_mask, canonical.PROTECTED_PATIENT_KEY].nunique()
        ),
        "validation_failure": int(y_validation.sum()),
        "validation_success": int(len(y_validation) - y_validation.sum()),
    }
    if min(result.values()) < min_cell_count:
        raise PreflightBlocked("base OOF fold small cell")
    train_patients = set(selected.loc[train_mask, canonical.PROTECTED_PATIENT_KEY])
    validation_patients = set(
        selected.loc[validation_mask, canonical.PROTECTED_PATIENT_KEY]
    )
    if train_patients.intersection(validation_patients):
        raise PreflightBlocked("base OOF patient overlap")
    return result


def generate_base_oof_predictions(
    selected: pd.DataFrame,
    x_all: pd.DataFrame,
    y_all: pd.Series,
    inner_folds: pd.Series,
    *,
    settings: CalibrationSettings,
) -> tuple[np.ndarray, list[dict[str, Any]], int]:
    if not (
        selected.index.equals(x_all.index)
        and x_all.index.equals(y_all.index)
        and y_all.index.equals(inner_folds.index)
    ):
        raise PreflightBlocked("base OOF index contract invalid")
    # Revalidate domains at this boundary before any comparison or cast.  This
    # prevents values such as outcome=1.2 or inner_fold=2.9 from being silently
    # truncated by NumPy/Pandas integer conversion.
    validated_outcome = _validated_binary_outcome(y_all.to_numpy())
    validated_folds = _validated_inner_folds(inner_folds.to_numpy())
    y_all = pd.Series(validated_outcome, index=y_all.index, dtype="int8")
    inner_folds = pd.Series(validated_folds, index=inner_folds.index, dtype="int8")
    lgb_settings = _as_lgbm_settings(settings)
    raw_oof = pd.Series(np.nan, index=x_all.index, dtype=float)
    fold_reports: list[dict[str, Any]] = []
    best_iterations: list[int] = []
    for fold in range(N_SPLITS):
        validation_mask = inner_folds.eq(fold)
        train_mask = ~validation_mask
        counts = _fold_counts(
            selected, y_all, train_mask, validation_mask,
            min_cell_count=settings.min_cell_count,
        )
        all_missing = list(
            x_all.loc[train_mask, list(strict.NUMERIC_MODEL_FEATURES)].columns[
                x_all.loc[train_mask, list(strict.NUMERIC_MODEL_FEATURES)]
                .notna().sum().eq(0)
            ]
        )
        if all_missing:
            raise strict.StrictFeatureBlocked("ALL_MISSING_TRAIN_FEATURE", all_missing)
        preprocessor = clone(lgbm_strict._make_preprocessor(lgb_settings))
        x_train = np.asarray(preprocessor.fit_transform(x_all.loc[train_mask]), dtype=float)
        x_validation = np.asarray(preprocessor.transform(x_all.loc[validation_mask]), dtype=float)
        if (
            x_train.shape != (int(train_mask.sum()), TRANSFORMED_FEATURE_COUNT)
            or x_validation.shape
            != (int(validation_mask.sum()), TRANSFORMED_FEATURE_COUNT)
            or not np.isfinite(x_train).all()
            or not np.isfinite(x_validation).all()
        ):
            raise PreflightBlocked("base OOF transformed feature contract invalid")
        probability, best_iteration = lgbm_strict._train_lightgbm_fold(
            x_train,
            y_all.loc[train_mask],
            x_validation,
            y_all.loc[validation_mask],
            settings=lgb_settings,
            candidate=SELECTED_CANDIDATE,
        )
        raw_oof.loc[validation_mask] = probability
        best_iterations.append(int(best_iteration))
        fold_reports.append({
            "inner_fold": fold,
            **counts,
            "best_iteration": int(best_iteration),
            "raw_brier_score": float(
                brier_score_loss(y_all.loc[validation_mask], probability)
            ),
        })
    if raw_oof.isna().any() or not np.isfinite(raw_oof.to_numpy()).all():
        raise PreflightBlocked("base OOF coverage invalid")
    return raw_oof.to_numpy(dtype=float), fold_reports, deterministic_integer_median(best_iterations)


def _validate_selection_report_payloads(
    lightgbm_report: Mapping[str, Any], logistic_report: Mapping[str, Any]
) -> None:
    lgbm_strict.validate_report(lightgbm_report)
    strict.validate_report(logistic_report)
    lgbm_selected = _mapping(
        _mapping(lightgbm_report.get("selection"), "selection missing").get(
            "selected_candidate"
        ),
        "selected candidate missing",
    )
    if (
        lgbm_selected.get("candidate_id") != MODEL_CANDIDATE_ID
        or {name: lgbm_selected.get(name) for name in lgbm_strict.CANDIDATE_FIELDS}
        != SELECTED_CANDIDATE
        or _mapping(lightgbm_report.get("execution"), "execution missing").get(
            "outer_temporal_validation_evaluated"
        ) is not False
        or _mapping(logistic_report.get("execution"), "execution missing").get(
            "outer_temporal_validation_evaluated"
        ) is not False
    ):
        raise PreflightBlocked("completed model selection report contract invalid")


def _read_verified_selection_report(
    path: Path, expected_sha256: str, *, validator: Any
) -> tuple[dict[str, Any], str]:
    # One read snapshot is both hashed and parsed; there is no hash/open gap.
    payload = path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if not hmac.compare_digest(digest.lower(), expected_sha256.lower()):
        raise PreflightBlocked("selection report SHA mismatch")
    parsed = json.loads(payload.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise PreflightBlocked("selection report JSON invalid")
    validator(parsed)
    return parsed, digest


def _require_hashes(values: Mapping[str, str]) -> None:
    if not values or any(not _valid_nonzero_hash(value) for value in values.values()):
        raise PreflightBlocked("calibration report hash contract invalid")


def _assert_snapshot_unchanged(path: Path, expected_sha256: str) -> None:
    if not hmac.compare_digest(_sha256_file(path).lower(), expected_sha256.lower()):
        raise PreflightBlocked("verified input snapshot changed during run")


def _load_stage12_bound_to_semantic_manifest_snapshot(
    settings: strict.StrictSettings,
) -> tuple[pd.DataFrame, str, str]:
    """Load stage12 using the exact semantic-manifest bytes we hash/report."""
    manifest_payload = settings.semantic_manifest_path.read_bytes()
    manifest_sha = hashlib.sha256(manifest_payload).hexdigest()
    try:
        manifest = json.loads(manifest_payload.decode("utf-8"))
        artifacts = manifest.get("artifacts") if isinstance(manifest, Mapping) else None
        stage = artifacts.get("modality_stage12") if isinstance(artifacts, Mapping) else None
        expected_stage12_sha = stage.get("sha256") if isinstance(stage, Mapping) else None
    except (UnicodeError, json.JSONDecodeError, TypeError) as exc:
        raise PreflightBlocked("stage12 semantic manifest snapshot invalid") from exc
    if not _valid_nonzero_hash(expected_stage12_sha):
        raise PreflightBlocked("stage12 semantic manifest SHA contract invalid")
    frame = strict.p1_audit.load_table(
        settings.stage12_path,
        patient_columns=(PATIENT_COLUMN,),
        expected_sha256=str(expected_stage12_sha),
        columns=strict.SOURCE_COLUMNS,
    )
    frame = strict.protected.add_episode_identity(
        frame,
        patient_col=PATIENT_COLUMN,
        surgery_date_col=SURGERY_DATE_COLUMN,
        context="p3.stage1.calibration.lock.stage12",
    )
    if frame["episode_key"].duplicated().any():
        raise PreflightBlocked("calibration stage12 episode duplicate")
    _assert_snapshot_unchanged(settings.semantic_manifest_path, manifest_sha)
    return frame, str(expected_stage12_sha), manifest_sha


def _load_verified_fold_bundle_with_manifest_digest(
    settings: strict.StrictSettings,
    *,
    nested_settings: Any,
    canonical_frame: pd.DataFrame,
    canonical_manifest: Mapping[str, Any],
    canonical_artifact_sha: str,
    canonical_sidecar_sha: str,
) -> tuple[pd.DataFrame, dict[str, Any], str, str]:
    """Existing protected fold-loader contract plus consumed manifest digest."""
    artifact_target = settings.fold_artifact_path.absolute()
    manifest_target = settings.fold_manifest_path.absolute()
    if artifact_target.parent != manifest_target.parent:
        raise PreflightBlocked("calibration fold bundle path invalid")
    parent_descriptor = nested._open_existing_private_parent(artifact_target.parent)
    try:
        manifest_payload = canonical._read_private_payload(
            parent_descriptor, manifest_target.name
        )
        manifest_sha = hashlib.sha256(manifest_payload).hexdigest()
        try:
            manifest = json.loads(manifest_payload.decode("utf-8"))
        except (UnicodeError, json.JSONDecodeError) as exc:
            raise PreflightBlocked("calibration fold sidecar invalid") from exc
        nested._validate_fold_manifest(manifest)
        if (
            manifest.get("canonical_outcome_version") != EXPECTED_OUTCOME_VERSION
            or not hmac.compare_digest(
                str(manifest.get("canonical_artifact_sha256", "")).lower(),
                canonical_artifact_sha.lower(),
            )
            or not hmac.compare_digest(
                str(manifest.get("canonical_sidecar_sha256", "")).lower(),
                canonical_sidecar_sha.lower(),
            )
            or canonical_manifest.get("outcome_version") != EXPECTED_OUTCOME_VERSION
        ):
            raise PreflightBlocked("calibration fold lineage mismatch")
        artifact_payload = canonical._read_private_payload(
            parent_descriptor, artifact_target.name
        )
    finally:
        os.close(parent_descriptor)
    observed_sha = hashlib.sha256(artifact_payload).hexdigest()
    expected_sha = manifest.get("fold_artifact_sha256")
    if not isinstance(expected_sha, str) or not hmac.compare_digest(
        observed_sha.lower(), expected_sha.lower()
    ):
        raise PreflightBlocked("calibration fold artifact SHA mismatch")
    captured_stdout = io.StringIO()
    captured_stderr = io.StringIO()
    with warnings.catch_warnings(record=True) as captured_warnings, redirect_stdout(
        captured_stdout
    ), redirect_stderr(captured_stderr):
        warnings.simplefilter("always")
        frame = strict.p1_audit._load_restricted_dataframe_pickle(artifact_payload)
    if captured_warnings or captured_stdout.getvalue() or captured_stderr.getvalue():
        raise PreflightBlocked("calibration fold input emitted unsafe diagnostics")
    counts = nested.validate_nested_fold_invariants(
        canonical_frame, frame, settings=nested_settings
    )
    declared = _mapping(manifest.get("counts"), "calibration fold sidecar invalid")
    if (
        counts["included_episode_count"] != declared.get("included_episodes")
        or counts["training_episode_count"] != declared.get("training_episodes")
        or counts["validation_episode_count"]
        != declared.get("temporal_validation_episodes")
        or counts["included_patient_count"] != declared.get("included_patients")
    ):
        raise PreflightBlocked("calibration fold count mismatch")
    _assert_snapshot_unchanged(manifest_target, manifest_sha)
    return frame, dict(manifest), observed_sha, manifest_sha


def build_report_from_frames(
    canonical_frame: pd.DataFrame,
    fold_frame: pd.DataFrame,
    stage12_frame: pd.DataFrame,
    *,
    settings: CalibrationSettings,
    hashes: Mapping[str, str],
) -> dict[str, Any]:
    _require_hashes(hashes)
    selected, x_all, y_all, inner_folds = lgbm_strict.prepare_inner_training_data(
        canonical_frame, fold_frame, stage12_frame,
        settings=_as_lgbm_settings(settings),
    )
    raw_oof, base_folds, locked_rounds = generate_base_oof_predictions(
        selected, x_all, y_all, inner_folds, settings=settings
    )
    y = y_all.to_numpy(dtype=int)
    fold_values = inner_folds.to_numpy(dtype=int)
    cross_fitted_by_method: dict[str, np.ndarray] = {}
    candidate_summaries: list[dict[str, Any]] = []
    for method in CALIBRATORS:
        predictions, summary = cross_fit_calibrator(
            method, raw_oof, y, fold_values,
            min_cell_count=settings.min_cell_count,
        )
        cross_fitted_by_method[method] = predictions
        candidate_summaries.append(summary)
    selected_calibration = select_calibration_method(candidate_summaries)
    selected_method = selected_calibration["method"]
    full_oof_calibrator = _fit_calibrator(selected_method, raw_oof, y)
    if full_oof_calibrator.get("method") != selected_method:
        raise PreflightBlocked("selected calibrator full OOF fit invalid")
    operating = lock_operating_points(
        cross_fitted_by_method[selected_method], y,
        min_cell_count=settings.min_cell_count,
    )
    report = {
        "report_version": REPORT_VERSION,
        "status": "PASS",
        "lock_status": LOCK_STATUS,
        "experiment": {
            "version": EXPERIMENT_VERSION,
            "mode": MODE,
            "outcome_version": EXPECTED_OUTCOME_VERSION,
            "positive_class": POSITIVE_CLASS,
            "prediction_time": PREDICTION_TIME,
            "prediction_time_anchor": PREDICTION_TIME_ANCHOR,
            "analysis_population": "pooled_primary",
            "inner_folds_used": N_SPLITS,
        },
        "feature_contract": {
            "policy_version": FEATURE_POLICY_VERSION,
            "manifest_sha256": FEATURE_MANIFEST_SHA256,
            "feature_count": FEATURE_COUNT,
            "transformed_feature_count": TRANSFORMED_FEATURE_COUNT,
            "shared_with_completed_strict_logistic_and_lightgbm": True,
        },
        "model_lock": {
            "family": MODEL_FAMILY,
            "candidate_id": MODEL_CANDIDATE_ID,
            "candidate_parameters": dict(SELECTED_CANDIDATE),
            "selection_reports_verified_before_training": True,
            "base_oof_fit_count": N_SPLITS,
            "early_stopping_validation_scope": "inner_validation_only",
            "early_stopping_metric": "auc",
            "early_stopping_rounds": settings.early_stopping_rounds,
            "base_fold_summaries": base_folds,
            "full_training_round_policy":
                "deterministic_integer_median_of_five_fold_best_iterations",
            "locked_full_training_num_boost_round": locked_rounds,
        },
        "calibration_selection": {
            "methods": list(CALIBRATORS),
            "cross_fit_policy": "fit_on_other_four_oof_folds_evaluate_held_fold",
            "primary_metric": CALIBRATION_PRIMARY_METRIC,
            "tie_break": list(CALIBRATION_TIE_BREAK),
            "metric_round_digits": METRIC_ROUND_DIGITS,
            "calibration_intercept_slope_diagnostic":
                "unpenalized_logistic_newton",
            "diagnostic_nonidentifiable_action": "hard_fail",
            "auroc_used_for_selection": False,
            "candidate_summaries": candidate_summaries,
            "selected_method": selected_calibration,
            "selected_method_full_oof_fit": {
                "method": selected_method,
                "status": "FIT_IN_MEMORY_NOT_SAVED",
                "training_source": "all_inner_oof_raw_probabilities_only",
                "parameter_contract_version": CALIBRATOR_PARAMETER_CONTRACT_VERSION,
                "parameter_sha256": calibrator_parameter_sha256(full_oof_calibrator),
                "temporal_refit_verification": TEMPORAL_REFIT_VERIFICATION,
                "model_saved": False,
                "parameters_saved": False,
            },
        },
        "operating_points": {
            "status": LOCK_STATUS,
            "source": "selected_cross_fitted_calibrated_oof_only",
            "classification_rule": THRESHOLD_RULE,
            "threshold_candidate_set": THRESHOLD_CANDIDATE_SET,
            "clinical_approval": False,
            "deployment_use": False,
            **operating,
        },
        "cohort": {
            "outer_role_used": "training",
            "outer_training_episodes": int(len(selected)),
            "outer_training_patients": int(
                selected[canonical.PROTECTED_PATIENT_KEY].nunique()
            ),
            "outer_temporal_validation_episodes_used": 0,
            "patient_overlap": 0,
            "forbidden_2026_episodes": 0,
        },
        "integrity": {
            **dict(hashes),
            "feature_manifest_sha256": FEATURE_MANIFEST_SHA256,
            "lightgbm_selection_report_sha256": EXPECTED_LGBM_SELECTION_SHA256,
            "logistic_selection_report_sha256": EXPECTED_LR_SELECTION_SHA256,
            "canonical_manifest_verified": True,
            "fold_manifest_verified": True,
            "fold_config_sha256_bound_before_unpickle": True,
            "stage12_sha256_verified": True,
            "selection_reports_verified": True,
        },
        "execution": {
            "outer_temporal_validation_evaluated": False,
            "full_training_model_fitted": False,
            "model_saved": False,
            "predictions_saved": False,
            "row_level_output": False,
        },
        "privacy": {
            "min_cell_count": settings.min_cell_count,
            "small_cell_action": "hard_fail",
            "aggregate_only": True,
            "row_level_output": False,
            "identifiers_rendered": False,
            "predictions_saved": False,
            "model_saved": False,
        },
    }
    validate_report(report)
    return report


def validate_report(report: Mapping[str, Any]) -> None:
    if (
        set(report) != ROOT_REPORT_KEYS
        or report.get("report_version") != REPORT_VERSION
        or report.get("status") != "PASS"
        or report.get("lock_status") != LOCK_STATUS
    ):
        raise PreflightBlocked("calibration lock report schema invalid")
    experiment = _mapping(report.get("experiment"), "experiment report invalid")
    features = _mapping(report.get("feature_contract"), "feature report invalid")
    model = _mapping(report.get("model_lock"), "model report invalid")
    calibration = _mapping(
        report.get("calibration_selection"), "calibration report invalid"
    )
    operating = _mapping(report.get("operating_points"), "operating report invalid")
    cohort = _mapping(report.get("cohort"), "cohort report invalid")
    integrity = _mapping(report.get("integrity"), "integrity report invalid")
    execution = _mapping(report.get("execution"), "execution report invalid")
    privacy = _mapping(report.get("privacy"), "privacy report invalid")

    if experiment != {
        "version": EXPERIMENT_VERSION, "mode": MODE,
        "outcome_version": EXPECTED_OUTCOME_VERSION,
        "positive_class": POSITIVE_CLASS, "prediction_time": PREDICTION_TIME,
        "prediction_time_anchor": PREDICTION_TIME_ANCHOR,
        "analysis_population": "pooled_primary", "inner_folds_used": N_SPLITS,
    } or features != {
        "policy_version": FEATURE_POLICY_VERSION,
        "manifest_sha256": FEATURE_MANIFEST_SHA256,
        "feature_count": FEATURE_COUNT,
        "transformed_feature_count": TRANSFORMED_FEATURE_COUNT,
        "shared_with_completed_strict_logistic_and_lightgbm": True,
    }:
        raise PreflightBlocked("calibration lock report contract invalid")

    if set(model) != {
        "family", "candidate_id", "candidate_parameters",
        "selection_reports_verified_before_training", "base_oof_fit_count",
        "early_stopping_validation_scope", "early_stopping_metric",
        "early_stopping_rounds", "base_fold_summaries",
        "full_training_round_policy", "locked_full_training_num_boost_round",
    } or any((
        model.get("family") != MODEL_FAMILY,
        model.get("candidate_id") != MODEL_CANDIDATE_ID,
        model.get("candidate_parameters") != SELECTED_CANDIDATE,
        model.get("selection_reports_verified_before_training") is not True,
        model.get("base_oof_fit_count") != N_SPLITS,
        model.get("early_stopping_validation_scope") != "inner_validation_only",
        model.get("early_stopping_metric") != "auc",
        model.get("early_stopping_rounds") != EARLY_STOPPING_ROUNDS,
        model.get("full_training_round_policy")
        != "deterministic_integer_median_of_five_fold_best_iterations",
    )):
        raise PreflightBlocked("calibration model report invalid")
    base_folds = model.get("base_fold_summaries")
    if (
        not isinstance(base_folds, list) or len(base_folds) != N_SPLITS
        or {item.get("inner_fold") for item in base_folds} != set(range(N_SPLITS))
    ):
        raise PreflightBlocked("base fold report invalid")
    threshold = int(privacy.get("min_cell_count", -1))
    for fold in base_folds:
        if (
            set(fold) != BASE_FOLD_KEYS
            or any(
                not _strict_int(fold.get(name)) or int(fold[name]) < threshold
                for name in BASE_FOLD_KEYS
                - {"inner_fold", "best_iteration", "raw_brier_score"}
            )
            or not _strict_int(fold.get("best_iteration"))
            or not 1 <= int(fold["best_iteration"]) <= NUM_BOOST_ROUND
            or not isinstance(fold.get("raw_brier_score"), (int, float))
            or not 0.0 <= float(fold["raw_brier_score"]) <= 1.0
        ):
            raise PreflightBlocked("base fold report invalid")
    iterations = [int(item["best_iteration"]) for item in base_folds]
    if model.get("locked_full_training_num_boost_round") != deterministic_integer_median(iterations):
        raise PreflightBlocked("locked full training rounds invalid")

    if set(calibration) != {
        "methods", "cross_fit_policy", "primary_metric", "tie_break",
        "metric_round_digits", "calibration_intercept_slope_diagnostic",
        "diagnostic_nonidentifiable_action", "auroc_used_for_selection",
        "candidate_summaries", "selected_method", "selected_method_full_oof_fit",
    } or any((
        calibration.get("methods") != list(CALIBRATORS),
        calibration.get("cross_fit_policy")
        != "fit_on_other_four_oof_folds_evaluate_held_fold",
        calibration.get("primary_metric") != CALIBRATION_PRIMARY_METRIC,
        calibration.get("tie_break") != list(CALIBRATION_TIE_BREAK),
        calibration.get("metric_round_digits") != METRIC_ROUND_DIGITS,
        calibration.get("calibration_intercept_slope_diagnostic")
        != "unpenalized_logistic_newton",
        calibration.get("diagnostic_nonidentifiable_action") != "hard_fail",
        calibration.get("auroc_used_for_selection") is not False,
    )):
        raise PreflightBlocked("calibration selection report invalid")
    summaries = calibration.get("candidate_summaries")
    if not isinstance(summaries, list) or len(summaries) != len(CALIBRATORS):
        raise PreflightBlocked("calibration candidate report invalid")
    for summary in summaries:
        if set(summary) != CALIBRATION_SUMMARY_KEYS or summary.get("method") not in CALIBRATORS:
            raise PreflightBlocked("calibration candidate report invalid")
        for key in (
            "pooled_cross_fitted_brier", "rounded_pooled_cross_fitted_brier_4dp"
        ):
            if not isinstance(summary.get(key), (int, float)) or not 0.0 <= float(summary[key]) <= 1.0:
                raise PreflightBlocked("calibration metric invalid")
        for key in (
            "calibration_intercept", "calibration_slope",
            "absolute_calibration_slope_error",
            "rounded_absolute_calibration_slope_error_4dp",
        ):
            if not isinstance(summary.get(key), (int, float)) or not np.isfinite(float(summary[key])):
                raise PreflightBlocked("calibration metric invalid")
        if (
            summary["rounded_pooled_cross_fitted_brier_4dp"]
            != _round4(summary["pooled_cross_fitted_brier"])
            or summary["rounded_absolute_calibration_slope_error_4dp"]
            != _round4(abs(float(summary["calibration_slope"]) - 1.0))
        ):
            raise PreflightBlocked("rounded calibration metric invalid")
        folds = summary.get("folds")
        if (
            not isinstance(folds, list) or len(folds) != N_SPLITS
            or {item.get("inner_fold") for item in folds} != set(range(N_SPLITS))
        ):
            raise PreflightBlocked("calibration fold report invalid")
        for fold in folds:
            if set(fold) != CALIBRATION_FOLD_KEYS:
                raise PreflightBlocked("calibration fold report invalid")
            if (
                any(
                    not _strict_int(fold.get(name)) or int(fold[name]) < threshold
                    for name in (
                        "calibration_fit_episodes", "evaluation_episodes",
                        "evaluation_failure", "evaluation_success",
                    )
                )
                or not isinstance(fold.get("brier_score"), (int, float))
                or not 0.0 <= float(fold["brier_score"]) <= 1.0
                or any(
                    not isinstance(fold.get(name), (int, float))
                    or not np.isfinite(float(fold[name]))
                    for name in ("calibration_intercept", "calibration_slope")
                )
            ):
                raise PreflightBlocked("calibration fold report invalid")
    if calibration.get("selected_method") != select_calibration_method(summaries):
        raise PreflightBlocked("selected calibration method invalid")
    selected_fit = _mapping(
        calibration.get("selected_method_full_oof_fit"), "selected fit invalid"
    )
    if selected_fit != {
        "method": calibration["selected_method"]["method"],
        "status": "FIT_IN_MEMORY_NOT_SAVED",
        "training_source": "all_inner_oof_raw_probabilities_only",
        "parameter_contract_version": CALIBRATOR_PARAMETER_CONTRACT_VERSION,
        "parameter_sha256": selected_fit.get("parameter_sha256"),
        "temporal_refit_verification": TEMPORAL_REFIT_VERIFICATION,
        "model_saved": False,
        "parameters_saved": False,
    } or not _valid_nonzero_hash(selected_fit.get("parameter_sha256")):
        raise PreflightBlocked("selected full OOF calibration fit invalid")

    if set(operating) != {
        "status", "source", "classification_rule", "threshold_candidate_set",
        "clinical_approval", "deployment_use", "screening", "high_specificity",
    } or any((
        operating.get("status") != LOCK_STATUS,
        operating.get("source") != "selected_cross_fitted_calibrated_oof_only",
        operating.get("classification_rule") != THRESHOLD_RULE,
        operating.get("threshold_candidate_set") != THRESHOLD_CANDIDATE_SET,
        operating.get("clinical_approval") is not False,
        operating.get("deployment_use") is not False,
    )):
        raise PreflightBlocked("operating point report invalid")
    for name, target_metric, rule in (
        ("screening", "sensitivity", "highest_threshold_with_sensitivity_at_least_target"),
        ("high_specificity", "specificity", "lowest_threshold_with_specificity_at_least_target"),
    ):
        point = _mapping(operating.get(name), "operating point invalid")
        if set(point) != OPERATING_POINT_KEYS or point.get("target_metric") != target_metric or point.get("selection_rule") != rule:
            raise PreflightBlocked("operating point report invalid")
        if any(
            not _strict_int(point.get(key)) or int(point[key]) < threshold
            for key in (
                "true_positive", "false_negative", "true_negative", "false_positive"
            )
        ) or point.get("evaluated_episodes") != sum(
            int(point[key]) for key in (
                "true_positive", "false_negative", "true_negative", "false_positive"
            )
        ) or any(
            not isinstance(point.get(key), (int, float))
            or not 0.0 <= float(point[key]) <= 1.0
            for key in ("threshold", "sensitivity", "specificity", "ppv", "npv")
        ):
            raise PreflightBlocked("operating point report invalid")
    if (
        float(operating["screening"]["sensitivity"]) < SCREENING_SENSITIVITY_TARGET
        or float(operating["high_specificity"]["specificity"]) < HIGH_SPECIFICITY_TARGET
    ):
        raise PreflightBlocked("operating point target invalid")

    expected_integrity_keys = {
        "canonical_artifact_sha256", "fold_artifact_sha256", "stage12_sha256",
        "code_sha256", "config_sha256", "nested_config_sha256",
        "semantic_manifest_sha256", "canonical_manifest_sha256",
        "fold_manifest_sha256", "feature_manifest_sha256",
        "lightgbm_selection_report_sha256", "logistic_selection_report_sha256",
        "canonical_manifest_verified", "fold_manifest_verified",
        "fold_config_sha256_bound_before_unpickle", "stage12_sha256_verified",
        "selection_reports_verified",
    }
    if set(integrity) != expected_integrity_keys:
        raise PreflightBlocked("calibration integrity report invalid")
    _require_hashes({
        name: str(integrity.get(name, ""))
        for name in expected_integrity_keys if name.endswith("sha256")
    })
    if (
        integrity.get("feature_manifest_sha256") != FEATURE_MANIFEST_SHA256
        or integrity.get("lightgbm_selection_report_sha256")
        != EXPECTED_LGBM_SELECTION_SHA256
        or integrity.get("logistic_selection_report_sha256")
        != EXPECTED_LR_SELECTION_SHA256
        or any(
            integrity.get(name) is not True for name in (
                "canonical_manifest_verified", "fold_manifest_verified",
                "fold_config_sha256_bound_before_unpickle",
                "stage12_sha256_verified", "selection_reports_verified",
            )
        )
    ):
        raise PreflightBlocked("calibration integrity report invalid")
    if (
        set(cohort) != COHORT_KEYS
        or cohort.get("outer_role_used") != "training"
        or any(
            not _strict_int(cohort.get(name)) for name in COHORT_KEYS - {"outer_role_used"}
        )
        or int(cohort.get("outer_training_episodes", -1)) < threshold
        or int(cohort.get("outer_training_patients", -1)) < threshold
        or int(cohort["outer_training_episodes"])
        < int(cohort["outer_training_patients"])
        or any(
            int(cohort[name]) != 0 for name in (
                "outer_temporal_validation_episodes_used", "patient_overlap",
                "forbidden_2026_episodes",
            )
        )
    ):
        raise PreflightBlocked("calibration cohort report invalid")
    if execution != {
        "outer_temporal_validation_evaluated": False,
        "full_training_model_fitted": False,
        "model_saved": False, "predictions_saved": False,
        "row_level_output": False,
    } or privacy != {
        "min_cell_count": threshold, "small_cell_action": "hard_fail",
        "aggregate_only": True, "row_level_output": False,
        "identifiers_rendered": False, "predictions_saved": False,
        "model_saved": False,
    }:
        raise PreflightBlocked("calibration execution/privacy report invalid")

    forbidden = {
        canonical.PROTECTED_EPISODE_KEY, canonical.PROTECTED_PATIENT_KEY,
        "episode_key", "patient_id", PATIENT_COLUMN, SURGERY_DATE_COLUMN,
        "predictions", "model_artifact", "index_surgery_date",
    }

    def visit(value: object) -> None:
        if isinstance(value, Mapping):
            if forbidden.intersection(str(key) for key in value):
                raise PreflightBlocked("calibration report contains row data")
            for child in value.values():
                visit(child)
        elif isinstance(value, (list, tuple)):
            for child in value:
                visit(child)
        elif isinstance(value, str) and any(
            token in value for token in ("patient-", "episode-")
        ):
            raise PreflightBlocked("calibration report contains row data")

    visit(report)


def _write_report(report: Mapping[str, Any], output_path: Path) -> Path:
    validate_report(report)
    target = p2_audit._validate_output_path(output_path, ())
    payload = (
        json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    ).encode("utf-8")
    parent_fd = -1
    temp_fd = -1
    temp_name: str | None = None
    try:
        parent_fd = p2_audit._open_private_parent_directory(target)
        target = p2_audit._validate_output_path(output_path, ())
        temp_name = f".p3-calibration-lock-{secrets.token_hex(16)}.tmp"
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        if hasattr(os, "O_CLOEXEC"):
            flags |= os.O_CLOEXEC
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        temp_fd = os.open(temp_name, flags, 0o600, dir_fd=parent_fd)
        os.fchmod(temp_fd, 0o600)
        p2_audit._write_all(temp_fd, payload)
        os.fsync(temp_fd)
        os.close(temp_fd)
        temp_fd = -1
        os.link(
            temp_name, target.name, src_dir_fd=parent_fd,
            dst_dir_fd=parent_fd, follow_symlinks=False,
        )
        try:
            os.fsync(parent_fd)
        except OSError:
            pass
    except FileExistsError as exc:
        raise PreflightBlocked("calibration lock output already exists") from exc
    except PreflightBlocked:
        raise
    except OSError as exc:
        raise PreflightBlocked("calibration lock output write failed") from exc
    finally:
        if temp_fd >= 0:
            try:
                os.close(temp_fd)
            except OSError:
                pass
        if parent_fd >= 0:
            if temp_name is not None:
                try:
                    os.unlink(temp_name, dir_fd=parent_fd)
                except OSError:
                    pass
            os.close(parent_fd)
    return target


def run_lock(
    config: Mapping[str, Any], *, config_path: Path,
    config_snapshot_sha256: str | None = None,
    stream: TextIO | None = None,
) -> tuple[Path, dict[str, Any]]:
    # Bind the supplied mapping to the exact bytes used for provenance.
    snapshot_config, snapshot_sha = _read_toml_snapshot(config_path)
    if dict(config) != snapshot_config or (
        config_snapshot_sha256 is not None
        and not hmac.compare_digest(config_snapshot_sha256, snapshot_sha)
    ):
        raise PreflightBlocked("calibration config snapshot binding invalid")
    config = snapshot_config
    settings = validate_config(config)
    lgbm_strict._lightgbm()
    p2_audit._validate_output_path(
        settings.report_path,
        (
            settings.stage12_path, settings.canonical_artifact_path,
            settings.fold_artifact_path, settings.lightgbm_selection_report_path,
            settings.logistic_selection_report_path,
        ),
    )
    lgbm_report, lgbm_report_sha = _read_verified_selection_report(
        settings.lightgbm_selection_report_path,
        EXPECTED_LGBM_SELECTION_SHA256,
        validator=lgbm_strict.validate_report,
    )
    lr_report, lr_report_sha = _read_verified_selection_report(
        settings.logistic_selection_report_path,
        EXPECTED_LR_SELECTION_SHA256,
        validator=strict.validate_report,
    )
    _validate_selection_report_payloads(lgbm_report, lr_report)
    nested_config = _read_toml(settings.nested_fold_config_path)
    nested_settings = strict.validate_nested_config_exact(nested_config)
    nested_config_sha = nested._config_sha256(nested_config)
    code_sha = _sha256_file(Path(__file__))
    config_sha = snapshot_sha
    canonical_frame, canonical_manifest, canonical_sha, canonical_sidecar_sha = (
        nested.load_verified_canonical_bundle(
            settings.canonical_artifact_path,
            settings.canonical_manifest_path,
            expected_counts=canonical.PRODUCTION_COUNTS,
            expected_outcome_version=EXPECTED_OUTCOME_VERSION,
        )
    )
    lgb_settings = _as_lgbm_settings(settings)
    strict_settings = lgbm_strict._as_strict_settings(lgb_settings)
    strict._precheck_fold_config_binding(strict_settings, nested_config_sha)
    fold_frame, fold_manifest, fold_sha, fold_manifest_sha = (
        _load_verified_fold_bundle_with_manifest_digest(
        strict_settings,
        nested_settings=nested_settings,
        canonical_frame=canonical_frame,
        canonical_manifest=canonical_manifest,
        canonical_artifact_sha=canonical_sha,
        canonical_sidecar_sha=canonical_sidecar_sha,
        )
    )
    if not hmac.compare_digest(
        str(fold_manifest.get("config_sha256", "")).lower(),
        nested_config_sha.lower(),
    ):
        raise PreflightBlocked("calibration fold nested config SHA changed")
    stage12_frame, stage12_sha, semantic_manifest_sha = (
        _load_stage12_bound_to_semantic_manifest_snapshot(strict_settings)
    )
    hashes = {
        "canonical_artifact_sha256": canonical_sha,
        "fold_artifact_sha256": fold_sha,
        "stage12_sha256": stage12_sha,
        "code_sha256": code_sha,
        "config_sha256": config_sha,
        "nested_config_sha256": nested_config_sha,
        "semantic_manifest_sha256": semantic_manifest_sha,
        "canonical_manifest_sha256": canonical_sidecar_sha,
        "fold_manifest_sha256": fold_manifest_sha,
    }
    report = build_report_from_frames(
        canonical_frame, fold_frame, stage12_frame,
        settings=settings, hashes=hashes,
    )
    if (
        not hmac.compare_digest(lgbm_report_sha, _sha256_file(settings.lightgbm_selection_report_path))
        or not hmac.compare_digest(lr_report_sha, _sha256_file(settings.logistic_selection_report_path))
        or not hmac.compare_digest(code_sha, _sha256_file(Path(__file__)))
        or not hmac.compare_digest(config_sha, _sha256_file(config_path))
        or not hmac.compare_digest(
            semantic_manifest_sha, _sha256_file(settings.semantic_manifest_path)
        )
        or not hmac.compare_digest(
            canonical_sidecar_sha, _sha256_file(settings.canonical_manifest_path)
        )
        or not hmac.compare_digest(
            fold_manifest_sha, _sha256_file(settings.fold_manifest_path)
        )
    ):
        raise PreflightBlocked("calibration lock input changed during run")
    written = _write_report(report, settings.report_path)
    chosen = report["calibration_selection"]["selected_method"]
    print(
        "[p3.stage1.calibration.lock] status=PASS, report_written=1, "
        f"model_family={MODEL_FAMILY}, candidate_id={MODEL_CANDIDATE_ID}, "
        f"selected_calibrator={chosen['method']}, "
        f"locked_num_boost_round={report['model_lock']['locked_full_training_num_boost_round']}, "
        f"lock_status={LOCK_STATUS}, outer_temporal_evaluated=0, "
        "predictions_saved=0, model_saved=0",
        file=stream,
    )
    return written, report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Lock strict V3.1 Stage 1 calibration and research operating points"
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--validate-config-only", action="store_true")
    return parser


def _print_blocked(exc: CalibrationLockBlocked) -> None:
    print(
        "[p3.stage1.calibration.lock] status=BLOCKED, "
        f"failure_stage={exc.stage}, blocker_code={exc.blocker_code}, "
        f"exception_type={exc.exception_type}, report_written=0, "
        "outer_temporal_evaluated=0, predictions_saved=0, model_saved=0, "
        "row_level_output=0, identifiers_rendered=0"
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config_path = Path(args.config).absolute()
        config, config_snapshot_sha = _read_toml_snapshot(config_path)
        settings = validate_config(config)
        if args.validate_config_only:
            nested_config = _read_toml(settings.nested_fold_config_path)
            strict.validate_nested_config_exact(nested_config)
            _require_hashes({
                "code_sha256": _sha256_file(Path(__file__)),
                "config_sha256": config_snapshot_sha,
                "nested_config_sha256": nested._config_sha256(nested_config),
                "feature_manifest_sha256": FEATURE_MANIFEST_SHA256,
                "lightgbm_selection_report_sha256": EXPECTED_LGBM_SELECTION_SHA256,
                "logistic_selection_report_sha256": EXPECTED_LR_SELECTION_SHA256,
            })
            _assert_snapshot_unchanged(config_path, config_snapshot_sha)
            print(
                "[p3.stage1.calibration.lock.config] status=READY, "
                f"model_family={MODEL_FAMILY}, candidate_id={MODEL_CANDIDATE_ID}, "
                "inner_folds=5, calibrators=3, feature_count=19, "
                "transformed_feature_count=23, loader_calls=0, files_written=0, "
                "training_run=0, outer_temporal_evaluated=0"
            )
            return 0
        run_lock(
            config, config_path=config_path,
            config_snapshot_sha256=config_snapshot_sha,
        )
        return 0
    except strict.StrictFeatureBlocked as exc:
        _print_blocked(
            CalibrationLockBlocked("FEATURE_CONTRACT", exc.code, exc.__class__.__name__)
        )
        return 2
    except Exception as exc:
        _print_blocked(
            CalibrationLockBlocked(
                "CALIBRATION_LOCK", "CALIBRATION_LOCK_RUN_BLOCKED",
                exc.__class__.__name__,
            )
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
