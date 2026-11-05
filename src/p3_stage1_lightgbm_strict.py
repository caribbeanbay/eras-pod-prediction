"""Strict V3.1 Stage 1 LightGBM inner-five-fold model selection.

The protected outcome, nested patient-pure folds, strict preoperative
19-feature contract, and 23-column fold-local transformation are imported
from :mod:`p3_stage1_logistic_strict`.  This runner changes only the model
family.  It never evaluates the sealed outer temporal validation cohort and
never writes predictions or a fitted model.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import io
import json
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
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from p1_preflight import PreflightBlocked
import p3_stage1_logistic_strict as strict


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_ROOT = (PROJECT_ROOT / "configs").absolute()
DEFAULT_CONFIG = CONFIG_ROOT / "p3_stage1_lightgbm_strict_v3_1.toml"
EXPECTED_OUTPUT = (
    strict.protected.P2_OUTPUT_ROOT
    / "p3_stage1_lightgbm_strict_inner5_v3_1_2512.json"
).absolute()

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

FEATURE_COLUMNS = strict.FEATURE_COLUMNS
FEATURE_COUNT = strict.FEATURE_COUNT
TRANSFORMED_FEATURE_COUNT = strict.TRANSFORMED_FEATURE_COUNT
FEATURE_POLICY_VERSION = strict.FEATURE_POLICY_VERSION
FEATURE_MANIFEST_PAYLOAD = strict.FEATURE_MANIFEST_PAYLOAD
FEATURE_MANIFEST_SHA256 = strict.FEATURE_MANIFEST_SHA256
CONTINUOUS_FEATURES = strict.CONTINUOUS_FEATURES
CLEAN_BINARY_FEATURES = strict.CLEAN_BINARY_FEATURES
STRICT_ORDINAL_FEATURES = strict.STRICT_ORDINAL_FEATURES
DOMAIN_VALUES = strict.DOMAIN_VALUES
CRP_COLUMN = strict.CRP_COLUMN
BT_COLUMN = strict.BT_COLUMN
EUS_N_COLUMN = strict.EUS_N_COLUMN
PATIENT_COLUMN = strict.PATIENT_COLUMN
SURGERY_DATE_COLUMN = strict.SURGERY_DATE_COLUMN

REPORT_VERSION = "p3_stage1_lightgbm_strict_v1"
EXPERIMENT_VERSION = "stage1_preop_lightgbm_strict_v3_1_v1"
PREDICTION_TIME = strict.PREDICTION_TIME
PREDICTION_TIME_ANCHOR = strict.PREDICTION_TIME_ANCHOR
POSITIVE_CLASS = strict.POSITIVE_CLASS
MODE = "inner_5fold_model_selection"
LIBRARY_NAME = "lightgbm"
LIGHTGBM_VERSION = "4.5.0"
N_SPLITS = 5
SEED = 42
NUM_THREADS = 1
NUM_BOOST_ROUND = 1000
EARLY_STOPPING_ROUNDS = 50
PRIMARY_SELECTION_METRIC = "rounded_mean_failure_auroc_4dp"
SELECTION_TIE_BREAK = (
    "rounded_mean_failure_auprc_4dp",
    "simpler_model_complexity_rank",
    "candidate_id",
)

# The ordering is the pre-specified simplicity ranking used only after the
# rounded AUROC and AUPRC ties.  It must not be changed after data are seen.
CANDIDATES: tuple[dict[str, Any], ...] = (
    {"candidate_id": "lgbm_01", "complexity_rank": 1, "num_leaves": 7,
     "max_depth": 3, "min_data_in_leaf": 80, "learning_rate": 0.03,
     "feature_fraction": 1.0, "bagging_fraction": 1.0, "bagging_freq": 0,
     "lambda_l1": 0.0, "lambda_l2": 5.0},
    {"candidate_id": "lgbm_02", "complexity_rank": 2, "num_leaves": 15,
     "max_depth": 4, "min_data_in_leaf": 80, "learning_rate": 0.03,
     "feature_fraction": 1.0, "bagging_fraction": 1.0, "bagging_freq": 0,
     "lambda_l1": 0.0, "lambda_l2": 5.0},
    {"candidate_id": "lgbm_03", "complexity_rank": 3, "num_leaves": 15,
     "max_depth": 4, "min_data_in_leaf": 40, "learning_rate": 0.05,
     "feature_fraction": 0.9, "bagging_fraction": 1.0, "bagging_freq": 0,
     "lambda_l1": 0.0, "lambda_l2": 1.0},
    {"candidate_id": "lgbm_04", "complexity_rank": 4, "num_leaves": 31,
     "max_depth": 5, "min_data_in_leaf": 120, "learning_rate": 0.03,
     "feature_fraction": 1.0, "bagging_fraction": 1.0, "bagging_freq": 0,
     "lambda_l1": 0.0, "lambda_l2": 10.0},
    {"candidate_id": "lgbm_05", "complexity_rank": 5, "num_leaves": 31,
     "max_depth": 5, "min_data_in_leaf": 80, "learning_rate": 0.05,
     "feature_fraction": 0.9, "bagging_fraction": 0.9, "bagging_freq": 1,
     "lambda_l1": 0.0, "lambda_l2": 5.0},
    {"candidate_id": "lgbm_06", "complexity_rank": 6, "num_leaves": 31,
     "max_depth": 5, "min_data_in_leaf": 40, "learning_rate": 0.03,
     "feature_fraction": 0.8, "bagging_fraction": 0.9, "bagging_freq": 1,
     "lambda_l1": 0.0, "lambda_l2": 1.0},
    {"candidate_id": "lgbm_07", "complexity_rank": 7, "num_leaves": 63,
     "max_depth": 6, "min_data_in_leaf": 80, "learning_rate": 0.03,
     "feature_fraction": 0.8, "bagging_fraction": 0.9, "bagging_freq": 1,
     "lambda_l1": 0.0, "lambda_l2": 5.0},
    {"candidate_id": "lgbm_08", "complexity_rank": 8, "num_leaves": 63,
     "max_depth": 6, "min_data_in_leaf": 40, "learning_rate": 0.05,
     "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1,
     "lambda_l1": 0.0, "lambda_l2": 1.0},
)
CANDIDATE_FIELDS = tuple(CANDIDATES[0])

HASH_PATTERN = strict.HASH_PATTERN
FOLD_COUNT_KEYS = strict.FOLD_COUNT_KEYS
FOLD_SUMMARY_KEYS = {
    "inner_fold", "failure_auroc", "failure_auprc", "brier_score",
    "best_iteration", *FOLD_COUNT_KEYS,
}
CANDIDATE_SUMMARY_KEYS = {
    *CANDIDATE_FIELDS,
    "mean_failure_auroc", "std_failure_auroc",
    "mean_failure_auprc", "std_failure_auprc",
    "mean_brier_score", "std_brier_score",
    "rounded_mean_failure_auroc_4dp",
    "rounded_mean_failure_auprc_4dp",
    "mean_best_iteration", "min_best_iteration", "max_best_iteration",
    "folds",
}
SELECTED_CANDIDATE_KEYS = {
    *CANDIDATE_FIELDS,
    "mean_failure_auroc", "mean_failure_auprc",
    "rounded_mean_failure_auroc_4dp",
    "rounded_mean_failure_auprc_4dp",
    "mean_best_iteration",
}


@dataclass(frozen=True)
class LightGBMSettings:
    stage12_path: Path
    semantic_manifest_path: Path
    canonical_artifact_path: Path
    canonical_manifest_path: Path
    fold_artifact_path: Path
    fold_manifest_path: Path
    nested_fold_config_path: Path
    report_path: Path
    min_cell_count: int
    n_splits: int
    candidates: tuple[dict[str, Any], ...]
    num_boost_round: int
    early_stopping_rounds: int
    seed: int
    num_threads: int


class LightGBMRunnerBlocked(PreflightBlocked):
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


def _exact_list(value: object, expected: Sequence[object]) -> bool:
    return isinstance(value, list) and value == list(expected)


def _resolve_config_path(raw: object) -> Path:
    if not isinstance(raw, str) or not raw.strip():
        raise PreflightBlocked("strict LightGBM path contract invalid")
    path = Path(raw)
    return path.absolute() if path.is_absolute() else (PROJECT_ROOT / path).absolute()


def _read_toml(path: Path) -> dict[str, Any]:
    with path.open("rb") as handle:
        return tomllib.load(handle)


def _sha256_file(path: Path) -> str:
    return strict._sha256_file(path)


def _valid_nonzero_hash(value: object) -> bool:
    return strict._valid_nonzero_hash(value)


def _candidate_config_payload() -> list[dict[str, Any]]:
    return [dict(candidate) for candidate in CANDIDATES]


def validate_config(config: Mapping[str, Any]) -> LightGBMSettings:
    if set(config) != {"experiment", "source", "features", "model", "privacy", "output"}:
        raise PreflightBlocked("strict LightGBM configuration invalid")
    experiment = _mapping(config.get("experiment"), "experiment invalid")
    source = _mapping(config.get("source"), "source invalid")
    features = _mapping(config.get("features"), "features invalid")
    model = _mapping(config.get("model"), "model invalid")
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
        "surgery_group_role": "subgroup_evaluation_only",
        "actual_surgery_group_model_input": False,
        "outer_temporal_validation_used": False,
    }:
        raise PreflightBlocked("strict LightGBM experiment contract invalid")

    source_names = (
        "stage12_path", "semantic_manifest_path", "canonical_artifact_path",
        "canonical_manifest_path", "fold_artifact_path", "fold_manifest_path",
        "nested_fold_config_path",
    )
    if set(source) != {*source_names, "patient_column", "surgery_date_column"}:
        raise PreflightBlocked("strict LightGBM source contract invalid")
    paths = {name: _resolve_config_path(source.get(name)) for name in source_names}
    expected_paths = {
        "stage12_path": EXPECTED_STAGE12_PATH,
        "semantic_manifest_path": EXPECTED_SCHEMA_MANIFEST,
        "canonical_artifact_path": EXPECTED_CANONICAL_ARTIFACT,
        "canonical_manifest_path": EXPECTED_CANONICAL_MANIFEST,
        "fold_artifact_path": EXPECTED_FOLD_ARTIFACT,
        "fold_manifest_path": EXPECTED_FOLD_MANIFEST,
        "nested_fold_config_path": EXPECTED_NESTED_CONFIG,
    }
    if paths != expected_paths or source.get("patient_column") != PATIENT_COLUMN or source.get("surgery_date_column") != SURGERY_DATE_COLUMN:
        raise PreflightBlocked("strict LightGBM source contract invalid")

    expected_feature_keys = {
        "policy_version", "policy_confirmed", "manifest_sha256",
        "prediction_time", "prediction_time_anchor", "continuous", "binary",
        "ordinal", "domains", "crp_half_limit_map", "crp_left_censor_policy",
        "crp_left_censor_pattern", "bt_valid_range", "imputer", "scaler",
        "eus_n_encoding", "numeric_missing_indicator", "preprocessing_fit_scope",
    }
    domains = _mapping(features.get("domains"), "domains invalid")
    if (
        set(features) != expected_feature_keys
        or features.get("policy_version") != FEATURE_POLICY_VERSION
        or features.get("policy_confirmed") is not True
        or features.get("manifest_sha256") != FEATURE_MANIFEST_SHA256
        or features.get("prediction_time") != PREDICTION_TIME
        or features.get("prediction_time_anchor") != PREDICTION_TIME_ANCHOR
        or not _exact_list(features.get("continuous"), CONTINUOUS_FEATURES)
        or not _exact_list(features.get("binary"), CLEAN_BINARY_FEATURES)
        or not _exact_list(features.get("ordinal"), STRICT_ORDINAL_FEATURES)
        or set(domains) != set(DOMAIN_VALUES)
        or any(domains.get(name) != list(values) for name, values in DOMAIN_VALUES.items())
        or features.get("crp_half_limit_map") != {"<0.01": 0.005, "<0.30": 0.15}
        or features.get("crp_left_censor_policy") != strict.CRP_LEFT_CENSOR_POLICY
        or features.get("crp_left_censor_pattern") != strict.CRP_LEFT_CENSOR_PATTERN
        or features.get("bt_valid_range") != [34.0, 42.0]
        or features.get("imputer") != "median_numeric_only"
        or features.get("scaler") != "standard_numeric_only"
        or features.get("eus_n_encoding") != "one_hot_levels_0_1_2_3_explicit_missing"
        or features.get("numeric_missing_indicator") is not False
        or features.get("preprocessing_fit_scope") != "inner_training_only"
        or len(FEATURE_COLUMNS) != 19
        or TRANSFORMED_FEATURE_COUNT != 23
        or strict.FORBIDDEN_FEATURES.intersection(FEATURE_COLUMNS)
    ):
        raise PreflightBlocked("strict LightGBM feature contract invalid")
    strict.protected.assert_no_identifier_features(FEATURE_COLUMNS, context="p3.stage1.lightgbm.strict.features")

    if set(model) != {
        "type", "library_version", "boosting_type", "objective", "n_splits",
        "seed", "num_threads", "deterministic", "force_col_wise",
        "num_boost_round", "early_stopping_rounds",
        "early_stopping_validation_scope", "early_stopping_metric",
        "primary_selection_metric",
        "selection_tie_break", "metric_round_digits", "candidates",
        "post_selection_calibration", "calibration_run",
    }:
        raise PreflightBlocked("strict LightGBM model contract invalid")
    candidates = model.get("candidates")
    if (
        model.get("type") != LIBRARY_NAME
        or model.get("library_version") != LIGHTGBM_VERSION
        or model.get("boosting_type") != "gbdt"
        or model.get("objective") != "binary"
        or model.get("n_splits") != N_SPLITS
        or model.get("seed") != SEED
        or model.get("num_threads") != NUM_THREADS
        or model.get("deterministic") is not True
        or model.get("force_col_wise") is not True
        or model.get("num_boost_round") != NUM_BOOST_ROUND
        or model.get("early_stopping_rounds") != EARLY_STOPPING_ROUNDS
        or model.get("early_stopping_validation_scope") != "inner_validation_only"
        or model.get("early_stopping_metric") != "auc"
        or model.get("primary_selection_metric") != PRIMARY_SELECTION_METRIC
        or model.get("selection_tie_break") != list(SELECTION_TIE_BREAK)
        or model.get("metric_round_digits") != 4
        or candidates != _candidate_config_payload()
        or model.get("post_selection_calibration") != "planned_outer_training_oof_before_temporal"
        or model.get("calibration_run") is not False
        or not all(_strict_int(model.get(name)) for name in (
            "n_splits", "seed", "num_threads", "num_boost_round",
            "early_stopping_rounds", "metric_round_digits",
        ))
    ):
        raise PreflightBlocked("strict LightGBM model contract invalid")

    threshold = privacy.get("min_cell_count")
    if (
        set(privacy) != {"min_cell_count", "row_level_output", "predictions_saved", "model_saved"}
        or not _strict_int(threshold) or int(threshold) < 10
        or privacy.get("row_level_output") is not False
        or privacy.get("predictions_saved") is not False
        or privacy.get("model_saved") is not False
        or set(output) != {"report_path"}
        or _resolve_config_path(output.get("report_path")) != EXPECTED_OUTPUT
    ):
        raise PreflightBlocked("strict LightGBM privacy/output contract invalid")

    return LightGBMSettings(
        **paths,
        report_path=EXPECTED_OUTPUT,
        min_cell_count=int(threshold),
        n_splits=N_SPLITS,
        candidates=tuple(dict(item) for item in CANDIDATES),
        num_boost_round=NUM_BOOST_ROUND,
        early_stopping_rounds=EARLY_STOPPING_ROUNDS,
        seed=SEED,
        num_threads=NUM_THREADS,
    )


def _as_strict_settings(settings: LightGBMSettings) -> strict.StrictSettings:
    return strict.StrictSettings(
        stage12_path=settings.stage12_path,
        semantic_manifest_path=settings.semantic_manifest_path,
        canonical_artifact_path=settings.canonical_artifact_path,
        canonical_manifest_path=settings.canonical_manifest_path,
        fold_artifact_path=settings.fold_artifact_path,
        fold_manifest_path=settings.fold_manifest_path,
        nested_fold_config_path=settings.nested_fold_config_path,
        report_path=strict.EXPECTED_OUTPUT,
        min_cell_count=settings.min_cell_count,
        n_splits=settings.n_splits,
        c_values=strict.C_VALUES,
        class_weight_names=strict.CLASS_WEIGHT_NAMES,
        max_iter=2000,
        seed=settings.seed,
    )


def prepare_inner_training_data(
    canonical_frame: pd.DataFrame,
    fold_frame: pd.DataFrame,
    stage12_frame: pd.DataFrame,
    *,
    settings: LightGBMSettings,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Reuse the exact strict LR outcome, split, join, and feature contract."""
    return strict.prepare_inner_training_data(
        canonical_frame,
        fold_frame,
        stage12_frame,
        settings=_as_strict_settings(settings),
    )


def _make_preprocessor(settings: LightGBMSettings) -> Any:
    # This is deliberately obtained from the strict LR contract so the model
    # family cannot silently fork preprocessing semantics.
    pipeline = strict._make_pipeline(
        _as_strict_settings(settings), c_value=0.01, class_weight_name="none"
    )
    return clone(pipeline.named_steps["preprocessor"])


def _lightgbm() -> Any:
    try:
        import lightgbm as lgb  # type: ignore
    except ImportError as exc:
        raise PreflightBlocked("LightGBM 4.5.0 is required") from exc
    if str(getattr(lgb, "__version__", "")) != LIGHTGBM_VERSION:
        raise PreflightBlocked("LightGBM version contract invalid")
    return lgb


def _base_lgb_params(settings: LightGBMSettings, candidate: Mapping[str, Any]) -> dict[str, Any]:
    if dict(candidate) not in [dict(item) for item in CANDIDATES]:
        raise PreflightBlocked("strict LightGBM candidate invalid")
    return {
        "objective": "binary",
        "metric": ["auc", "binary_logloss"],
        "boosting_type": "gbdt",
        "verbosity": -1,
        "seed": settings.seed,
        "feature_fraction_seed": settings.seed,
        "bagging_seed": settings.seed,
        "data_random_seed": settings.seed,
        "deterministic": True,
        "force_col_wise": True,
        "num_threads": settings.num_threads,
        "num_leaves": int(candidate["num_leaves"]),
        "max_depth": int(candidate["max_depth"]),
        "min_data_in_leaf": int(candidate["min_data_in_leaf"]),
        "learning_rate": float(candidate["learning_rate"]),
        "feature_fraction": float(candidate["feature_fraction"]),
        "bagging_fraction": float(candidate["bagging_fraction"]),
        "bagging_freq": int(candidate["bagging_freq"]),
        "lambda_l1": float(candidate["lambda_l1"]),
        "lambda_l2": float(candidate["lambda_l2"]),
    }


def _train_lightgbm_fold(
    x_train: np.ndarray,
    y_train: pd.Series,
    x_validation: np.ndarray,
    y_validation: pd.Series,
    *,
    settings: LightGBMSettings,
    candidate: Mapping[str, Any],
) -> tuple[np.ndarray, int]:
    lgb = _lightgbm()
    train_set = lgb.Dataset(x_train, label=np.asarray(y_train, dtype=int), free_raw_data=True)
    validation_set = lgb.Dataset(
        x_validation,
        label=np.asarray(y_validation, dtype=int),
        reference=train_set,
        free_raw_data=True,
    )
    callbacks = [
        lgb.early_stopping(
            settings.early_stopping_rounds,
            first_metric_only=True,
            verbose=False,
        ),
        lgb.log_evaluation(period=0),
    ]
    captured_stdout = io.StringIO()
    captured_stderr = io.StringIO()
    with warnings.catch_warnings(record=True) as captured, redirect_stdout(captured_stdout), redirect_stderr(captured_stderr):
        warnings.simplefilter("always")
        booster = lgb.train(
            _base_lgb_params(settings, candidate),
            train_set,
            num_boost_round=settings.num_boost_round,
            valid_sets=[validation_set],
            valid_names=["inner_validation"],
            callbacks=callbacks,
        )
        best_iteration = int(getattr(booster, "best_iteration", 0))
        probability = np.asarray(
            booster.predict(x_validation, num_iteration=best_iteration), dtype=float
        )
    if captured_stdout.getvalue() or captured_stderr.getvalue() or captured:
        raise PreflightBlocked("strict LightGBM fit diagnostics invalid")
    if not 1 <= best_iteration <= settings.num_boost_round:
        raise PreflightBlocked("strict LightGBM best iteration invalid")
    if (
        probability.ndim != 1
        or len(probability) != len(y_validation)
        or not np.isfinite(probability).all()
        or ((probability < 0.0) | (probability > 1.0)).any()
    ):
        raise PreflightBlocked("strict LightGBM prediction invalid")
    return probability, best_iteration


def _fold_counts(
    train_mask: pd.Series,
    validation_mask: pd.Series,
    y_train: pd.Series,
    y_validation: pd.Series,
    train_patients: pd.Series,
    validation_patients: pd.Series,
) -> dict[str, int]:
    train_class = y_train.value_counts().reindex([0, 1], fill_value=0)
    validation_class = y_validation.value_counts().reindex([0, 1], fill_value=0)
    return {
        "training_episodes": int(train_mask.sum()),
        "validation_episodes": int(validation_mask.sum()),
        "training_patients": int(train_patients.nunique()),
        "validation_patients": int(validation_patients.nunique()),
        "training_success_episodes": int(train_class.loc[0]),
        "training_failure_episodes": int(train_class.loc[1]),
        "validation_success_episodes": int(validation_class.loc[0]),
        "validation_failure_episodes": int(validation_class.loc[1]),
        "training_success_patients": int(train_patients.loc[y_train.eq(0)].nunique()),
        "training_failure_patients": int(train_patients.loc[y_train.eq(1)].nunique()),
        "validation_success_patients": int(validation_patients.loc[y_validation.eq(0)].nunique()),
        "validation_failure_patients": int(validation_patients.loc[y_validation.eq(1)].nunique()),
    }


def _fit_candidate(
    x_all: pd.DataFrame,
    y_all: pd.Series,
    inner_folds: pd.Series,
    patients: pd.Series,
    *,
    settings: LightGBMSettings,
    candidate: Mapping[str, Any],
) -> dict[str, Any]:
    folds: list[dict[str, Any]] = []
    for fold in range(settings.n_splits):
        validation_mask = inner_folds.eq(fold)
        train_mask = ~validation_mask
        train_patients = patients.loc[train_mask]
        validation_patients = patients.loc[validation_mask]
        if not train_mask.any() or not validation_mask.any() or set(train_patients) & set(validation_patients):
            raise PreflightBlocked("strict LightGBM inner patient partition invalid")
        y_train = y_all.loc[train_mask]
        y_validation = y_all.loc[validation_mask]
        if set(y_train.unique()) != {0, 1} or set(y_validation.unique()) != {0, 1}:
            raise PreflightBlocked("strict LightGBM class support invalid")
        counts = _fold_counts(
            train_mask, validation_mask, y_train, y_validation,
            train_patients, validation_patients,
        )
        if any(value < settings.min_cell_count for value in counts.values()):
            raise PreflightBlocked("strict LightGBM privacy support invalid")
        all_missing = tuple(
            x_all.loc[train_mask, list(strict.NUMERIC_MODEL_FEATURES)].columns[
                x_all.loc[train_mask, list(strict.NUMERIC_MODEL_FEATURES)].notna().sum().eq(0)
            ]
        )
        if all_missing:
            raise strict.StrictFeatureBlocked("ALL_MISSING_TRAIN_FEATURE", all_missing)
        preprocessor = _make_preprocessor(settings)
        x_train = np.asarray(preprocessor.fit_transform(x_all.loc[train_mask]), dtype=float)
        x_validation = np.asarray(preprocessor.transform(x_all.loc[validation_mask]), dtype=float)
        if (
            x_train.shape != (int(train_mask.sum()), TRANSFORMED_FEATURE_COUNT)
            or x_validation.shape != (int(validation_mask.sum()), TRANSFORMED_FEATURE_COUNT)
            or not np.isfinite(x_train).all()
            or not np.isfinite(x_validation).all()
        ):
            raise PreflightBlocked("strict LightGBM transformed feature contract invalid")
        probability, best_iteration = _train_lightgbm_fold(
            x_train, y_train, x_validation, y_validation,
            settings=settings, candidate=candidate,
        )
        folds.append({
            "inner_fold": fold,
            "failure_auroc": float(roc_auc_score(y_validation, probability)),
            "failure_auprc": float(average_precision_score(y_validation, probability)),
            "brier_score": float(brier_score_loss(y_validation, probability)),
            "best_iteration": int(best_iteration),
            **counts,
        })
    aurocs = [float(item["failure_auroc"]) for item in folds]
    auprcs = [float(item["failure_auprc"]) for item in folds]
    briers = [float(item["brier_score"]) for item in folds]
    iterations = [int(item["best_iteration"]) for item in folds]
    mean_auroc = float(np.mean(aurocs))
    mean_auprc = float(np.mean(auprcs))
    return {
        **dict(candidate),
        "mean_failure_auroc": mean_auroc,
        "std_failure_auroc": float(np.std(aurocs, ddof=0)),
        "mean_failure_auprc": mean_auprc,
        "std_failure_auprc": float(np.std(auprcs, ddof=0)),
        "mean_brier_score": float(np.mean(briers)),
        "std_brier_score": float(np.std(briers, ddof=0)),
        "rounded_mean_failure_auroc_4dp": strict._round_metric(mean_auroc),
        "rounded_mean_failure_auprc_4dp": strict._round_metric(mean_auprc),
        "mean_best_iteration": float(np.mean(iterations)),
        "min_best_iteration": int(min(iterations)),
        "max_best_iteration": int(max(iterations)),
        "folds": folds,
    }


def select_candidate(candidates: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    expected_ids = {item["candidate_id"] for item in CANDIDATES}
    observed_ids = {item.get("candidate_id") for item in candidates}
    if len(candidates) != len(CANDIDATES) or observed_ids != expected_ids:
        raise PreflightBlocked("strict LightGBM candidate grid invalid")

    def rank(item: Mapping[str, Any]) -> tuple[float, float, int, str]:
        auc = float(item["rounded_mean_failure_auroc_4dp"])
        auprc = float(item["rounded_mean_failure_auprc_4dp"])
        complexity = int(item["complexity_rank"])
        candidate_id = str(item["candidate_id"])
        if not np.isfinite(auc) or not np.isfinite(auprc):
            raise PreflightBlocked("strict LightGBM candidate metric invalid")
        return (-auc, -auprc, complexity, candidate_id)

    best = min(candidates, key=rank)
    return {key: best[key] for key in SELECTED_CANDIDATE_KEYS}


def _require_report_hashes(values: Mapping[str, str]) -> None:
    if not values or any(not _valid_nonzero_hash(value) for value in values.values()):
        raise PreflightBlocked("strict LightGBM report hash contract invalid")


def build_report_from_frames(
    canonical_frame: pd.DataFrame,
    fold_frame: pd.DataFrame,
    stage12_frame: pd.DataFrame,
    *,
    settings: LightGBMSettings,
    canonical_artifact_sha256: str,
    fold_artifact_sha256: str,
    stage12_sha256: str,
    code_sha256: str,
    config_sha256: str,
    nested_config_sha256: str,
) -> dict[str, Any]:
    hashes = {
        "canonical_artifact_sha256": canonical_artifact_sha256,
        "fold_artifact_sha256": fold_artifact_sha256,
        "stage12_sha256": stage12_sha256,
        "code_sha256": code_sha256,
        "config_sha256": config_sha256,
        "nested_config_sha256": nested_config_sha256,
    }
    _require_report_hashes(hashes)
    selected, x_all, y_all, inner_folds = prepare_inner_training_data(
        canonical_frame, fold_frame, stage12_frame, settings=settings
    )
    candidates = [
        _fit_candidate(
            x_all, y_all, inner_folds,
            selected[canonical.PROTECTED_PATIENT_KEY],
            settings=settings, candidate=candidate,
        )
        for candidate in settings.candidates
    ]
    selected_candidate = select_candidate(candidates)
    report = {
        "report_version": REPORT_VERSION,
        "status": "PASS",
        "experiment": {
            "version": EXPERIMENT_VERSION,
            "mode": MODE,
            "outcome_version": EXPECTED_OUTCOME_VERSION,
            "positive_class": POSITIVE_CLASS,
            "prediction_time": PREDICTION_TIME,
            "prediction_time_anchor": PREDICTION_TIME_ANCHOR,
            "analysis_population": "pooled_primary",
            "surgery_group_role": "subgroup_evaluation_only",
            "actual_surgery_group_model_input": False,
            "inner_folds_used": N_SPLITS,
        },
        "features": {
            "policy_version": FEATURE_POLICY_VERSION,
            "manifest_sha256": FEATURE_MANIFEST_SHA256,
            "feature_count": FEATURE_COUNT,
            "transformed_feature_count": TRANSFORMED_FEATURE_COUNT,
            "shared_with_strict_logistic": True,
            "eus_n_median_imputed": False,
        },
        "model": {
            "type": LIBRARY_NAME,
            "library_version": LIGHTGBM_VERSION,
            "boosting_type": "gbdt",
            "objective": "binary",
            "deterministic": True,
            "force_col_wise": True,
            "num_threads": settings.num_threads,
            "seed": settings.seed,
            "num_boost_round": settings.num_boost_round,
            "early_stopping_rounds": settings.early_stopping_rounds,
            "early_stopping_validation_scope": "inner_validation_only",
            "early_stopping_metric": "auc",
            "early_stopping_first_metric_only": True,
            "candidate_grid": _candidate_config_payload(),
        },
        "cohort": {
            "outer_role_used": "training",
            "outer_training_episodes": int(len(selected)),
            "outer_training_patients": int(selected[canonical.PROTECTED_PATIENT_KEY].nunique()),
            "outer_temporal_validation_episodes_used": 0,
            "patient_overlap": 0,
            "forbidden_2026_episodes": 0,
        },
        "integrity": {
            **hashes,
            "feature_manifest_sha256": FEATURE_MANIFEST_SHA256,
            "canonical_manifest_verified": True,
            "fold_manifest_verified": True,
            "fold_config_sha256_bound_before_unpickle": True,
            "stage12_sha256_verified": True,
        },
        "selection": {
            "primary_metric": PRIMARY_SELECTION_METRIC,
            "tie_break": list(SELECTION_TIE_BREAK),
            "metric_round_digits": 4,
            "evaluated_candidate_count": len(CANDIDATES),
            "evaluated_model_fits": len(CANDIDATES) * N_SPLITS,
            "candidate_summaries": candidates,
            "selected_candidate": selected_candidate,
        },
        "calibration": {
            "status": "PLANNED_NOT_RUN",
            "method_selection_scope": "outer_training_oof_after_model_selection",
            "locked_before_temporal_evaluation": True,
            "temporal_evaluation_this_run": False,
        },
        "execution": {
            "outer_temporal_validation_evaluated": False,
            "model_saved": False,
            "predictions_saved": False,
            "row_level_output": False,
        },
        "privacy": {
            "min_cell_count": settings.min_cell_count,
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
    if set(report) != {
        "report_version", "status", "experiment", "features", "model",
        "cohort", "integrity", "selection", "calibration", "execution", "privacy",
    } or report.get("report_version") != REPORT_VERSION or report.get("status") != "PASS":
        raise PreflightBlocked("strict LightGBM aggregate report invalid")
    experiment = _mapping(report.get("experiment"), "experiment report invalid")
    features = _mapping(report.get("features"), "feature report invalid")
    model = _mapping(report.get("model"), "model report invalid")
    cohort = _mapping(report.get("cohort"), "cohort report invalid")
    if (
        experiment != {
            "version": EXPERIMENT_VERSION, "mode": MODE,
            "outcome_version": EXPECTED_OUTCOME_VERSION,
            "positive_class": POSITIVE_CLASS, "prediction_time": PREDICTION_TIME,
            "prediction_time_anchor": PREDICTION_TIME_ANCHOR,
            "analysis_population": "pooled_primary",
            "surgery_group_role": "subgroup_evaluation_only",
            "actual_surgery_group_model_input": False, "inner_folds_used": N_SPLITS,
        }
        or features != {
            "policy_version": FEATURE_POLICY_VERSION,
            "manifest_sha256": FEATURE_MANIFEST_SHA256,
            "feature_count": FEATURE_COUNT,
            "transformed_feature_count": TRANSFORMED_FEATURE_COUNT,
            "shared_with_strict_logistic": True,
            "eus_n_median_imputed": False,
        }
        or set(model) != {
            "type", "library_version", "boosting_type", "deterministic",
            "objective", "force_col_wise", "num_threads", "seed",
            "num_boost_round", "early_stopping_rounds",
            "early_stopping_validation_scope", "early_stopping_metric",
            "early_stopping_first_metric_only",
            "candidate_grid",
        }
        or model.get("type") != LIBRARY_NAME
        or model.get("library_version") != LIGHTGBM_VERSION
        or model.get("objective") != "binary"
        or model.get("deterministic") is not True
        or model.get("force_col_wise") is not True
        or model.get("num_threads") != NUM_THREADS
        or model.get("early_stopping_validation_scope") != "inner_validation_only"
        or model.get("early_stopping_metric") != "auc"
        or model.get("early_stopping_first_metric_only") is not True
        or model.get("candidate_grid") != _candidate_config_payload()
        or set(cohort) != {
            "outer_role_used", "outer_training_episodes",
            "outer_training_patients", "outer_temporal_validation_episodes_used",
            "patient_overlap", "forbidden_2026_episodes",
        }
        or cohort.get("outer_role_used") != "training"
        or cohort.get("outer_temporal_validation_episodes_used") != 0
        or cohort.get("patient_overlap") != 0
        or cohort.get("forbidden_2026_episodes") != 0
    ):
        raise PreflightBlocked("strict LightGBM aggregate report invalid")
    integrity = _mapping(report.get("integrity"), "integrity invalid")
    if set(integrity) != {
        "canonical_artifact_sha256", "fold_artifact_sha256", "stage12_sha256",
        "code_sha256", "config_sha256", "nested_config_sha256",
        "feature_manifest_sha256", "canonical_manifest_verified",
        "fold_manifest_verified", "fold_config_sha256_bound_before_unpickle",
        "stage12_sha256_verified",
    }:
        raise PreflightBlocked("strict LightGBM integrity invalid")
    _require_report_hashes({
        name: str(integrity.get(name, "")) for name in (
            "canonical_artifact_sha256", "fold_artifact_sha256", "stage12_sha256",
            "code_sha256", "config_sha256", "nested_config_sha256",
            "feature_manifest_sha256",
        )
    })
    if integrity.get("feature_manifest_sha256") != FEATURE_MANIFEST_SHA256 or any(
        integrity.get(name) is not True for name in (
            "canonical_manifest_verified", "fold_manifest_verified",
            "fold_config_sha256_bound_before_unpickle", "stage12_sha256_verified",
        )
    ):
        raise PreflightBlocked("strict LightGBM integrity invalid")
    selection = _mapping(report.get("selection"), "selection invalid")
    candidates = selection.get("candidate_summaries")
    if (
        set(selection) != {
            "primary_metric", "tie_break", "metric_round_digits",
            "evaluated_candidate_count", "evaluated_model_fits",
            "candidate_summaries", "selected_candidate",
        }
        or selection.get("primary_metric") != PRIMARY_SELECTION_METRIC
        or selection.get("tie_break") != list(SELECTION_TIE_BREAK)
        or selection.get("metric_round_digits") != 4
        or selection.get("evaluated_candidate_count") != 8
        or selection.get("evaluated_model_fits") != 40
        or not isinstance(candidates, list) or len(candidates) != 8
    ):
        raise PreflightBlocked("strict LightGBM selection report invalid")
    if _mapping(selection.get("selected_candidate"), "selected invalid") != select_candidate(candidates):
        raise PreflightBlocked("strict LightGBM selection report invalid")
    threshold = int(_mapping(report.get("privacy"), "privacy invalid").get("min_cell_count", -1))
    for candidate in candidates:
        candidate = _mapping(candidate, "candidate invalid")
        candidate_id = str(candidate.get("candidate_id", ""))
        expected_candidate = next(
            (item for item in CANDIDATES if item["candidate_id"] == candidate_id),
            None,
        )
        if (
            set(candidate) != CANDIDATE_SUMMARY_KEYS
            or expected_candidate is None
            or {name: candidate.get(name) for name in CANDIDATE_FIELDS}
            != dict(expected_candidate)
        ):
            raise PreflightBlocked("strict LightGBM candidate aggregate invalid")
        folds = candidate.get("folds")
        if not isinstance(folds, list) or len(folds) != N_SPLITS or {item.get("inner_fold") for item in folds} != set(range(N_SPLITS)):
            raise PreflightBlocked("strict LightGBM fold aggregate invalid")
        for fold in folds:
            if (
                set(fold) != FOLD_SUMMARY_KEYS
                or not _strict_int(fold.get("best_iteration"))
                or not 1 <= int(fold["best_iteration"]) <= NUM_BOOST_ROUND
                or any(not _strict_int(fold.get(name)) or int(fold[name]) < threshold for name in FOLD_COUNT_KEYS)
                or any(not isinstance(fold.get(name), (int, float)) or not 0.0 <= float(fold[name]) <= 1.0 for name in ("failure_auroc", "failure_auprc", "brier_score"))
            ):
                raise PreflightBlocked("strict LightGBM fold aggregate invalid")
        aurocs = [float(item["failure_auroc"]) for item in folds]
        auprcs = [float(item["failure_auprc"]) for item in folds]
        briers = [float(item["brier_score"]) for item in folds]
        iterations = [int(item["best_iteration"]) for item in folds]
        if (
            not np.isclose(candidate["mean_failure_auroc"], np.mean(aurocs))
            or not np.isclose(candidate["std_failure_auroc"], np.std(aurocs))
            or not np.isclose(candidate["mean_failure_auprc"], np.mean(auprcs))
            or not np.isclose(candidate["std_failure_auprc"], np.std(auprcs))
            or not np.isclose(candidate["mean_brier_score"], np.mean(briers))
            or not np.isclose(candidate["std_brier_score"], np.std(briers))
            or candidate["rounded_mean_failure_auroc_4dp"] != strict._round_metric(candidate["mean_failure_auroc"])
            or candidate["rounded_mean_failure_auprc_4dp"] != strict._round_metric(candidate["mean_failure_auprc"])
            or not np.isclose(candidate["mean_best_iteration"], np.mean(iterations))
            or not _strict_int(candidate["min_best_iteration"])
            or not _strict_int(candidate["max_best_iteration"])
            or candidate["min_best_iteration"] != min(iterations)
            or candidate["max_best_iteration"] != max(iterations)
        ):
            raise PreflightBlocked("strict LightGBM candidate aggregate invalid")
    execution = _mapping(report.get("execution"), "execution invalid")
    privacy = _mapping(report.get("privacy"), "privacy invalid")
    if execution != {
        "outer_temporal_validation_evaluated": False, "model_saved": False,
        "predictions_saved": False, "row_level_output": False,
    } or privacy != {
        "min_cell_count": threshold, "aggregate_only": True,
        "row_level_output": False, "identifiers_rendered": False,
        "predictions_saved": False, "model_saved": False,
    } or report.get("calibration") != {
        "status": "PLANNED_NOT_RUN",
        "method_selection_scope": "outer_training_oof_after_model_selection",
        "locked_before_temporal_evaluation": True,
        "temporal_evaluation_this_run": False,
    }:
        raise PreflightBlocked("strict LightGBM privacy invalid")

    forbidden = {
        canonical.PROTECTED_EPISODE_KEY, canonical.PROTECTED_PATIENT_KEY,
        "episode_key", "patient_id", PATIENT_COLUMN, SURGERY_DATE_COLUMN,
        "predictions", "model_artifact",
    }

    def visit(value: object) -> None:
        if isinstance(value, Mapping):
            if forbidden.intersection(str(key) for key in value):
                raise PreflightBlocked("strict LightGBM report contains row data")
            for child in value.values():
                visit(child)
        elif isinstance(value, (list, tuple)):
            for child in value:
                visit(child)
        elif isinstance(value, str) and any(token in value for token in ("patient-", "episode-")):
            raise PreflightBlocked("strict LightGBM report contains row data")

    visit(report)


def _write_report(report: Mapping[str, Any], output_path: Path) -> Path:
    validate_report(report)
    target = p2_audit._validate_output_path(output_path, ())
    payload = (json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
    parent_fd = -1
    temp_fd = -1
    temp_name: str | None = None
    try:
        parent_fd = p2_audit._open_private_parent_directory(target)
        target = p2_audit._validate_output_path(output_path, ())
        temp_name = f".p3-lightgbm-strict-{secrets.token_hex(16)}.tmp"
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
        os.link(temp_name, target.name, src_dir_fd=parent_fd, dst_dir_fd=parent_fd, follow_symlinks=False)
        try:
            os.fsync(parent_fd)
        except OSError:
            pass
    except FileExistsError as exc:
        raise PreflightBlocked("strict LightGBM output already exists") from exc
    except PreflightBlocked:
        raise
    except OSError as exc:
        raise PreflightBlocked("strict LightGBM output write failed") from exc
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


def run_strict(
    config: Mapping[str, Any], *, config_path: Path, stream: TextIO | None = None
) -> tuple[Path, dict[str, Any]]:
    settings = validate_config(config)
    _lightgbm()
    p2_audit._validate_output_path(
        settings.report_path,
        (settings.stage12_path, settings.canonical_artifact_path, settings.fold_artifact_path),
    )
    nested_config = _read_toml(settings.nested_fold_config_path)
    nested_settings = strict.validate_nested_config_exact(nested_config)
    nested_config_sha = nested._config_sha256(nested_config)
    _require_report_hashes({"nested_config_sha256": nested_config_sha})
    code_sha = _sha256_file(Path(__file__))
    config_sha = _sha256_file(config_path)
    canonical_frame, canonical_manifest, canonical_sha, canonical_sidecar_sha = nested.load_verified_canonical_bundle(
        settings.canonical_artifact_path,
        settings.canonical_manifest_path,
        expected_counts=canonical.PRODUCTION_COUNTS,
        expected_outcome_version=EXPECTED_OUTCOME_VERSION,
    )
    strict._precheck_fold_config_binding(_as_strict_settings(settings), nested_config_sha)
    fold_frame, fold_manifest, fold_sha = strict.protected._load_verified_fold_bundle(
        _as_strict_settings(settings),
        nested_settings=nested_settings,
        canonical_frame=canonical_frame,
        canonical_manifest=canonical_manifest,
        canonical_artifact_sha=canonical_sha,
        canonical_sidecar_sha=canonical_sidecar_sha,
    )
    if not hmac.compare_digest(str(fold_manifest.get("config_sha256", "")).lower(), nested_config_sha.lower()):
        raise PreflightBlocked("strict LightGBM fold nested config SHA changed")
    stage12_frame, stage12_sha = strict._load_stage12(_as_strict_settings(settings))
    report = build_report_from_frames(
        canonical_frame, fold_frame, stage12_frame,
        settings=settings,
        canonical_artifact_sha256=canonical_sha,
        fold_artifact_sha256=fold_sha,
        stage12_sha256=stage12_sha,
        code_sha256=code_sha,
        config_sha256=config_sha,
        nested_config_sha256=nested_config_sha,
    )
    if not hmac.compare_digest(code_sha, _sha256_file(Path(__file__))) or not hmac.compare_digest(config_sha, _sha256_file(config_path)):
        raise PreflightBlocked("strict LightGBM code/config changed during run")
    written = _write_report(report, settings.report_path)
    chosen = report["selection"]["selected_candidate"]
    print(
        "[p3.stage1.lightgbm.strict] status=PASS, report_written=1, "
        f"inner_folds=5, candidates=8, selected_candidate={chosen['candidate_id']}, "
        f"rounded_failure_auroc={chosen['rounded_mean_failure_auroc_4dp']:.4f}, "
        f"rounded_failure_auprc={chosen['rounded_mean_failure_auprc_4dp']:.4f}, "
        "outer_temporal_evaluated=0, predictions_saved=0, model_saved=0",
        file=stream,
    )
    return written, report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Strict V3.1 Stage 1 LightGBM inner-five-fold selection")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--validate-config-only", action="store_true")
    return parser


def _print_blocked(exc: LightGBMRunnerBlocked) -> None:
    print(
        "[p3.stage1.lightgbm.strict] status=BLOCKED, "
        f"failure_stage={exc.stage}, blocker_code={exc.blocker_code}, "
        f"exception_type={exc.exception_type}, report_written=0, "
        "outer_temporal_evaluated=0, predictions_saved=0, model_saved=0, "
        "row_level_output=0, identifiers_rendered=0"
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config_path = Path(args.config).absolute()
        config = _read_toml(config_path)
        settings = validate_config(config)
        if args.validate_config_only:
            nested_config = _read_toml(settings.nested_fold_config_path)
            strict.validate_nested_config_exact(nested_config)
            nested_sha = nested._config_sha256(nested_config)
            _require_report_hashes({
                "code_sha256": _sha256_file(Path(__file__)),
                "config_sha256": _sha256_file(config_path),
                "nested_config_sha256": nested_sha,
                "feature_manifest_sha256": FEATURE_MANIFEST_SHA256,
            })
            print(
                "[p3.stage1.lightgbm.strict.config] status=READY, "
                f"library_version={LIGHTGBM_VERSION}, outcome_version={EXPECTED_OUTCOME_VERSION}, "
                "inner_folds=5, candidate_count=8, feature_count=19, "
                "transformed_feature_count=23, nested_exact_schema=1, "
                "loader_calls=0, files_written=0, training_run=0, "
                "outer_temporal_evaluated=0"
            )
            return 0
        run_strict(config, config_path=config_path)
        return 0
    except strict.StrictFeatureBlocked as exc:
        _print_blocked(LightGBMRunnerBlocked("FEATURE_CONTRACT", exc.code, exc.__class__.__name__))
        return 2
    except Exception as exc:
        _print_blocked(LightGBMRunnerBlocked("STRICT_RUN", "STRICT_LIGHTGBM_RUN_BLOCKED", exc.__class__.__name__))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
