"""Strict V3.1 Stage 1 Logistic Regression inner-five-fold selection.

This runner uses a versioned 19-feature preoperative contract.  It verifies
the protected canonical/fold lineage, joins approved Stage12 features one to
one by episode, performs all preprocessing inside each inner-training fold,
and writes aggregate metrics only.  Outer temporal validation is never used.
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
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.compose import ColumnTransformer
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from p1_preflight import PreflightBlocked
import p3_stage1_logistic_smoke as protected


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_ROOT = (PROJECT_ROOT / "configs").absolute()
DEFAULT_CONFIG = CONFIG_ROOT / "p3_stage1_logistic_strict_v3_1.toml"
EXPECTED_OUTPUT = (
    protected.P2_OUTPUT_ROOT
    / "p3_stage1_logistic_strict_inner5_v3_1_2512.json"
).absolute()

EXPECTED_OUTCOME_VERSION = protected.EXPECTED_OUTCOME_VERSION
EXPECTED_STAGE12_PATH = protected.EXPECTED_STAGE12_PATH
EXPECTED_SCHEMA_MANIFEST = protected.EXPECTED_SCHEMA_MANIFEST
EXPECTED_CANONICAL_ARTIFACT = protected.EXPECTED_CANONICAL_ARTIFACT
EXPECTED_CANONICAL_MANIFEST = protected.EXPECTED_CANONICAL_MANIFEST
EXPECTED_FOLD_ARTIFACT = protected.EXPECTED_FOLD_ARTIFACT
EXPECTED_FOLD_MANIFEST = protected.EXPECTED_FOLD_MANIFEST
EXPECTED_NESTED_CONFIG = protected.EXPECTED_NESTED_CONFIG

PATIENT_COLUMN = protected.PATIENT_COLUMN
SURGERY_DATE_COLUMN = protected.SURGERY_DATE_COLUMN
canonical = protected.canonical
nested = protected.nested
p1_audit = protected.p1_audit
p2_audit = protected.p2_audit

CONTINUOUS_FEATURES = protected.CONTINUOUS_FEATURES
CLEAN_BINARY_FEATURES = (
    "A_술전EMR,ESD",
    "A_History of Malignancy of other organs",
    "A_History of abdominal operations",
    "A_History of gastric operations",
    "A_Family history of gastric cancer",
    "A_Preop.Chemotherapy",
)
STRICT_ORDINAL_FEATURES = (
    "A_Precop.CT M stage",
    "A_Preop.EUS N stage",
)
EUS_N_COLUMN = "A_Preop.EUS N stage"
CT_M_COLUMN = "A_Precop.CT M stage"
FEATURE_COLUMNS = (
    CONTINUOUS_FEATURES + CLEAN_BINARY_FEATURES + STRICT_ORDINAL_FEATURES
)
NUMERIC_MODEL_FEATURES = tuple(
    column for column in FEATURE_COLUMNS if column != EUS_N_COLUMN
)
SOURCE_COLUMNS = (PATIENT_COLUMN, SURGERY_DATE_COLUMN, *FEATURE_COLUMNS)
FEATURE_COUNT = 19
TRANSFORMED_FEATURE_COUNT = 23

EXCLUDED_DOMAIN_MISMATCH_FEATURES = (
    protected.DERIVED_SURGERY_FEATURE,
    "A_Smoking",
    "A_ASA score",
    "A_CT_T",
    "A_Preop.CT N stage",
    "A_EUS_T",
)
DOMAIN_VALUES = {
    **{column: (0, 1) for column in CLEAN_BINARY_FEATURES},
    "A_Precop.CT M stage": (0, 1),
    "A_Preop.EUS N stage": (0, 1, 2, 3),
}
CRP_COLUMN = "D_pre op HS CRP"
BT_COLUMN = "E_BT_max_PODpre-op"
CRP_HALF_LIMIT_MAP = {"<0.01": 0.005, "<0.30": 0.15}
CRP_LEFT_CENSOR_POLICY = "half_reported_detection_limit"
CRP_LEFT_CENSOR_PATTERN = r"^<\s*(?P<limit>(?:\d+(?:\.\d+)?|\.\d+))$"

REPORT_VERSION = "p3_stage1_logistic_strict_v2"
EXPERIMENT_VERSION = "stage1_preop_logistic_strict_v3_1_v2"
FEATURE_POLICY_VERSION = "stage1_preoperative_strict_19_v2"
PREDICTION_TIME = "preoperative_before_index_surgery"
PREDICTION_TIME_ANCHOR = "index_surgery_start_exclusive"
POSITIVE_CLASS = "failure"
MODE = "inner_5fold_model_selection"
N_SPLITS = 5
C_VALUES = (0.01, 0.1, 1.0, 10.0)
CLASS_WEIGHT_NAMES = ("none", "balanced")
CLASS_WEIGHT_VALUES = (None, "balanced")
PRIMARY_SELECTION_METRIC = "rounded_mean_failure_auroc_4dp"
SELECTION_TIE_BREAK = (
    "rounded_mean_failure_auprc_4dp",
    "smaller_c",
    "none_class_weight",
)
FEATURE_MANIFEST_PAYLOAD = {
    "version": FEATURE_POLICY_VERSION,
    "prediction_time": {
        "name": PREDICTION_TIME,
        "anchor": PREDICTION_TIME_ANCHOR,
        "availability_rule": "available_strictly_before_index_surgery_start",
    },
    "positive_class": POSITIVE_CLASS,
    "analysis": {
        "primary_population": "pooled",
        "surgery_group": "subgroup_evaluation_only_not_model_input",
    },
    "features": {
        "continuous": list(CONTINUOUS_FEATURES),
        "binary": list(CLEAN_BINARY_FEATURES),
        "ordinal": list(STRICT_ORDINAL_FEATURES),
    },
    "domains": {
        column: list(values) for column, values in DOMAIN_VALUES.items()
    },
    "variable_metadata": {
        column: {
            "availability": "preoperative_before_index_surgery_start",
            "source": "approved_stage12",
            "unit_or_recorded_unit": (
                "recorded_code"
                if column in DOMAIN_VALUES
                else "stage12_recorded_unit_not_reinferred"
            ),
            "repeated_value_policy": (
                "one_value_per_episode_after_episode_key_join; "
                "duplicate_episode_hard_fail"
            ),
        }
        for column in FEATURE_COLUMNS
    },
    "transforms": {
        CRP_COLUMN: {
            "unit": "stage12_recorded_hs_crp_unit_not_reinferred",
            "left_censor_policy": CRP_LEFT_CENSOR_POLICY,
            "left_censor_token_pattern": CRP_LEFT_CENSOR_PATTERN,
            "left_censor_threshold_requirement": "finite_positive_decimal",
            "confirmed_examples": CRP_HALF_LIMIT_MAP,
            "empty_or_dash": "not_reclassified_as_missing;hard_fail_when_nonmissing",
            "other_non_numeric": "hard_fail",
        },
        BT_COLUMN: {
            "valid_range_inclusive": [34.0, 42.0],
            "outside_range": "explicit_missing",
        },
        "other_continuous_non_numeric": "hard_fail",
        "nonmissing_domain_invalid": "hard_fail",
    },
    "preprocessing": {
        "numeric_features": {
            "imputer": "median_inner_training_only",
            "missing_indicator": "none",
            "scaler": "standard_inner_training_only",
        },
        EUS_N_COLUMN: {
            "type": "categorical",
            "levels": [0, 1, 2, 3, "explicit_missing"],
            "encoding": "one_hot_inner_training_only",
            "median_imputation": False,
            "scaler": "none",
        },
        "fit_scope": "inner_training_only",
    },
    "missingness": {
        "numeric": "median_imputation_without_missing_indicator",
        EUS_N_COLUMN: "explicit_missing_one_hot_level",
        BT_COLUMN: "outside_34_42_converted_to_explicit_missing_then_median",
    },
    "indicator_policy": {
        "numeric_missing_indicators": False,
        "eus_n_explicit_missing_one_hot_indicator": True,
    },
    "planned_downstream": {
        "calibration": "outer_training_oof_after_model_selection",
        "locked_before_temporal_evaluation": True,
        "performed_in_this_runner": False,
    },
}
FEATURE_MANIFEST_SHA256 = hashlib.sha256(
    json.dumps(
        FEATURE_MANIFEST_PAYLOAD,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
).hexdigest()

FORBIDDEN_FEATURES = protected.FORBIDDEN_FEATURES.union(
    EXCLUDED_DOMAIN_MISMATCH_FEATURES
)
HASH_PATTERN = p2_audit.SHA256_PATTERN
FOLD_COUNT_KEYS = (
    "training_episodes",
    "validation_episodes",
    "training_patients",
    "validation_patients",
    "training_success_episodes",
    "training_failure_episodes",
    "validation_success_episodes",
    "validation_failure_episodes",
    "training_success_patients",
    "training_failure_patients",
    "validation_success_patients",
    "validation_failure_patients",
)
FOLD_SUMMARY_KEYS = {
    "inner_fold", "failure_auroc", "failure_auprc", "brier_score",
    *FOLD_COUNT_KEYS,
}
CANDIDATE_SUMMARY_KEYS = {
    "c_value", "class_weight", "mean_failure_auroc", "std_failure_auroc",
    "mean_failure_auprc", "std_failure_auprc", "mean_brier_score",
    "std_brier_score", "rounded_mean_failure_auroc_4dp",
    "rounded_mean_failure_auprc_4dp", "folds",
}
SELECTED_CANDIDATE_KEYS = {
    "c_value", "class_weight", "mean_failure_auroc", "mean_failure_auprc",
    "rounded_mean_failure_auroc_4dp", "rounded_mean_failure_auprc_4dp",
}


@dataclass(frozen=True)
class StrictSettings:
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
    c_values: tuple[float, ...]
    class_weight_names: tuple[str, ...]
    max_iter: int
    seed: int


class StrictFeatureBlocked(PreflightBlocked):
    def __init__(self, code: str, feature_names: Sequence[str]) -> None:
        super().__init__(code)
        names = tuple(str(value) for value in feature_names)
        if not names or any(value not in FEATURE_COLUMNS for value in names):
            raise ValueError("unsafe strict feature diagnostic")
        self.code = code
        self.feature_names = names


class StrictRunnerBlocked(PreflightBlocked):
    def __init__(
        self,
        stage: str,
        blocker_code: str,
        *,
        exception_type: str = "PreflightBlocked",
        feature_names: Sequence[str] = (),
    ) -> None:
        super().__init__(blocker_code)
        self.stage = stage
        self.blocker_code = blocker_code
        self.exception_type = exception_type
        names = tuple(str(value) for value in feature_names)
        if any(value not in FEATURE_COLUMNS for value in names):
            raise ValueError("unsafe strict feature diagnostic")
        self.feature_names = names


def _mapping(value: object, message: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise PreflightBlocked(message)
    return value


def _strict_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _resolve_config_path(raw: object) -> Path:
    if not isinstance(raw, str) or not raw.strip():
        raise PreflightBlocked("strict Stage 1 path contract invalid")
    path = Path(raw)
    return (
        path.absolute()
        if path.is_absolute()
        else (PROJECT_ROOT / path).absolute()
    )


def _exact_list(value: object, expected: Sequence[object]) -> bool:
    return isinstance(value, list) and value == list(expected)


def _sha256_file(path: Path) -> str:
    target = path.absolute()
    if target.is_symlink() or not target.is_file():
        raise PreflightBlocked("strict Stage 1 code/config path invalid")
    digest = hashlib.sha256()
    with target.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _valid_nonzero_hash(value: object) -> bool:
    return (
        isinstance(value, str)
        and HASH_PATTERN.fullmatch(value) is not None
        and value.lower() != "0" * 64
    )


def validate_config(config: Mapping[str, Any]) -> StrictSettings:
    if set(config) != {
        "experiment", "source", "features", "model", "privacy", "output"
    }:
        raise PreflightBlocked("strict Stage 1 configuration invalid")
    experiment = _mapping(config.get("experiment"), "experiment invalid")
    source = _mapping(config.get("source"), "source invalid")
    features = _mapping(config.get("features"), "features invalid")
    model = _mapping(config.get("model"), "model invalid")
    privacy = _mapping(config.get("privacy"), "privacy invalid")
    output = _mapping(config.get("output"), "output invalid")

    if set(experiment) != {
        "version", "mode", "outcome_version", "positive_class",
        "prediction_time", "prediction_time_anchor", "analysis_population",
        "surgery_group_role", "actual_surgery_group_model_input",
        "outer_temporal_validation_used",
    } or experiment != {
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
        raise PreflightBlocked("strict Stage 1 experiment contract invalid")

    if set(source) != {
        "stage12_path", "semantic_manifest_path", "canonical_artifact_path",
        "canonical_manifest_path", "fold_artifact_path", "fold_manifest_path",
        "nested_fold_config_path", "patient_column", "surgery_date_column",
    }:
        raise PreflightBlocked("strict Stage 1 source contract invalid")
    paths = {
        name: _resolve_config_path(source.get(name))
        for name in (
            "stage12_path", "semantic_manifest_path", "canonical_artifact_path",
            "canonical_manifest_path", "fold_artifact_path", "fold_manifest_path",
            "nested_fold_config_path",
        )
    }
    expected_paths = {
        "stage12_path": EXPECTED_STAGE12_PATH,
        "semantic_manifest_path": EXPECTED_SCHEMA_MANIFEST,
        "canonical_artifact_path": EXPECTED_CANONICAL_ARTIFACT,
        "canonical_manifest_path": EXPECTED_CANONICAL_MANIFEST,
        "fold_artifact_path": EXPECTED_FOLD_ARTIFACT,
        "fold_manifest_path": EXPECTED_FOLD_MANIFEST,
        "nested_fold_config_path": EXPECTED_NESTED_CONFIG,
    }
    if (
        paths != expected_paths
        or source.get("patient_column") != PATIENT_COLUMN
        or source.get("surgery_date_column") != SURGERY_DATE_COLUMN
    ):
        raise PreflightBlocked("strict Stage 1 source contract invalid")

    if set(features) != {
        "policy_version", "policy_confirmed", "manifest_sha256",
        "prediction_time", "prediction_time_anchor", "continuous", "binary",
        "ordinal", "domains",
        "crp_half_limit_map", "crp_left_censor_policy",
        "crp_left_censor_pattern", "bt_valid_range", "imputer", "scaler",
        "eus_n_encoding", "numeric_missing_indicator",
        "preprocessing_fit_scope",
    }:
        raise PreflightBlocked("strict Stage 1 feature contract invalid")
    domains = _mapping(features.get("domains"), "domains invalid")
    if (
        features.get("policy_version") != FEATURE_POLICY_VERSION
        or features.get("policy_confirmed") is not True
        or features.get("manifest_sha256") != FEATURE_MANIFEST_SHA256
        or features.get("prediction_time") != PREDICTION_TIME
        or features.get("prediction_time_anchor") != PREDICTION_TIME_ANCHOR
        or not _exact_list(features.get("continuous"), CONTINUOUS_FEATURES)
        or not _exact_list(features.get("binary"), CLEAN_BINARY_FEATURES)
        or not _exact_list(features.get("ordinal"), STRICT_ORDINAL_FEATURES)
        or set(domains) != set(DOMAIN_VALUES)
        or any(
            domains.get(column) != list(values)
            for column, values in DOMAIN_VALUES.items()
        )
        or features.get("crp_half_limit_map")
        != {"<0.01": 0.005, "<0.30": 0.15}
        or features.get("crp_left_censor_policy") != CRP_LEFT_CENSOR_POLICY
        or features.get("crp_left_censor_pattern") != CRP_LEFT_CENSOR_PATTERN
        or features.get("bt_valid_range") != [34.0, 42.0]
        or features.get("imputer") != "median_numeric_only"
        or features.get("scaler") != "standard_numeric_only"
        or features.get("eus_n_encoding")
        != "one_hot_levels_0_1_2_3_explicit_missing"
        or features.get("numeric_missing_indicator") is not False
        or features.get("preprocessing_fit_scope") != "inner_training_only"
        or len(FEATURE_COLUMNS) != FEATURE_COUNT
        or len(set(FEATURE_COLUMNS)) != FEATURE_COUNT
        or FORBIDDEN_FEATURES.intersection(FEATURE_COLUMNS)
    ):
        raise PreflightBlocked("strict Stage 1 feature contract invalid")
    protected.assert_no_identifier_features(
        FEATURE_COLUMNS, context="p3.stage1.strict.features"
    )

    if set(model) != {
        "type", "solver", "penalty", "c_values", "class_weights", "n_splits",
        "primary_selection_metric", "selection_tie_break", "metric_round_digits",
        "max_iter", "seed", "post_selection_calibration", "calibration_run",
    }:
        raise PreflightBlocked("strict Stage 1 model contract invalid")
    c_values = model.get("c_values")
    class_weights = model.get("class_weights")
    if (
        model.get("type") != "logistic_regression"
        or model.get("solver") != "lbfgs"
        or model.get("penalty") != "l2"
        or not _exact_list(c_values, C_VALUES)
        or not _exact_list(class_weights, CLASS_WEIGHT_NAMES)
        or model.get("n_splits") != N_SPLITS
        or model.get("primary_selection_metric") != PRIMARY_SELECTION_METRIC
        or model.get("selection_tie_break") != list(SELECTION_TIE_BREAK)
        or model.get("metric_round_digits") != 4
        or model.get("max_iter") != 2000
        or model.get("seed") != 42
        or model.get("post_selection_calibration")
        != "planned_outer_training_oof_before_temporal"
        or model.get("calibration_run") is not False
        or not all(_strict_int(value) for value in (
            model.get("n_splits"), model.get("metric_round_digits"),
            model.get("max_iter"), model.get("seed"),
        ))
    ):
        raise PreflightBlocked("strict Stage 1 model contract invalid")

    threshold = privacy.get("min_cell_count")
    if (
        set(privacy) != {
            "min_cell_count", "row_level_output", "predictions_saved", "model_saved"
        }
        or not _strict_int(threshold)
        or int(threshold) < 10
        or privacy.get("row_level_output") is not False
        or privacy.get("predictions_saved") is not False
        or privacy.get("model_saved") is not False
        or set(output) != {"report_path"}
        or _resolve_config_path(output.get("report_path")) != EXPECTED_OUTPUT
    ):
        raise PreflightBlocked("strict Stage 1 privacy/output contract invalid")

    return StrictSettings(
        stage12_path=paths["stage12_path"],
        semantic_manifest_path=paths["semantic_manifest_path"],
        canonical_artifact_path=paths["canonical_artifact_path"],
        canonical_manifest_path=paths["canonical_manifest_path"],
        fold_artifact_path=paths["fold_artifact_path"],
        fold_manifest_path=paths["fold_manifest_path"],
        nested_fold_config_path=paths["nested_fold_config_path"],
        report_path=EXPECTED_OUTPUT,
        min_cell_count=int(threshold),
        n_splits=N_SPLITS,
        c_values=C_VALUES,
        class_weight_names=CLASS_WEIGHT_NAMES,
        max_iter=2000,
        seed=42,
    )


def validate_nested_config_exact(
    config: Mapping[str, Any],
) -> nested.NestedFoldSettings:
    if set(config) != {"canonical", "split", "output"}:
        raise PreflightBlocked("strict nested schema invalid")
    canonical_section = _mapping(config.get("canonical"), "nested canonical invalid")
    if set(canonical_section) != {
        "artifact_path", "manifest_path", "outcome_version",
        "expected_episode_count", "expected_patient_count",
    }:
        raise PreflightBlocked("strict nested schema invalid")
    return nested.validate_nested_fold_config(config)


def _read_toml(path: Path) -> dict[str, Any]:
    with path.open("rb") as handle:
        return tomllib.load(handle)


def _normalize_numeric_nonmissing(
    series: pd.Series, *, feature: str
) -> pd.Series:
    numeric = pd.to_numeric(series.astype("string").str.strip(), errors="coerce")
    invalid = series.notna() & numeric.isna()
    if invalid.any():
        raise StrictFeatureBlocked("NON_NUMERIC_FEATURE_VALUE", (feature,))
    return numeric.astype(float)


def _transform_crp(series: pd.Series) -> pd.Series:
    text = series.astype("string").str.strip()
    numeric = pd.to_numeric(text, errors="coerce")
    reported_limit = pd.to_numeric(
        text.str.extract(CRP_LEFT_CENSOR_PATTERN, expand=False),
        errors="coerce",
    )
    valid_left_censor = (
        reported_limit.notna()
        & np.isfinite(reported_limit)
        & reported_limit.gt(0)
    )
    numeric = numeric.mask(valid_left_censor, reported_limit / 2.0)
    invalid = series.notna() & numeric.isna()
    if invalid.any():
        raise StrictFeatureBlocked("CRP_NON_NUMERIC_VALUE", (CRP_COLUMN,))
    return numeric.astype(float)


def strict_numeric_features(frame: pd.DataFrame) -> pd.DataFrame:
    if not set(FEATURE_COLUMNS).issubset(frame.columns):
        raise PreflightBlocked("strict Stage 1 feature schema invalid")
    out = pd.DataFrame(index=frame.index)
    for column in CONTINUOUS_FEATURES:
        out[column] = (
            _transform_crp(frame[column])
            if column == CRP_COLUMN
            else _normalize_numeric_nonmissing(frame[column], feature=column)
        )
    out.loc[~out[BT_COLUMN].between(34.0, 42.0), BT_COLUMN] = np.nan
    for column, allowed in DOMAIN_VALUES.items():
        numeric = _normalize_numeric_nonmissing(frame[column], feature=column)
        invalid = numeric.notna() & ~numeric.isin(allowed)
        if invalid.any():
            raise StrictFeatureBlocked("FEATURE_DOMAIN_INVALID", (column,))
        out[column] = numeric.fillna(-1.0) if column == EUS_N_COLUMN else numeric
    if list(out.columns) != list(FEATURE_COLUMNS):
        raise PreflightBlocked("strict Stage 1 feature order invalid")
    return out


def prepare_inner_training_data(
    canonical_frame: pd.DataFrame,
    fold_frame: pd.DataFrame,
    stage12_frame: pd.DataFrame,
    *,
    settings: StrictSettings,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    required_canonical = {
        canonical.PROTECTED_EPISODE_KEY,
        canonical.PROTECTED_PATIENT_KEY,
        "index_surgery_date",
        canonical.CANONICAL_LABEL,
        canonical.MODELING_ELIGIBLE,
        "outcome_version",
    }
    if not required_canonical.issubset(canonical_frame.columns):
        raise PreflightBlocked("strict canonical schema invalid")
    if (
        list(fold_frame.columns) != list(nested.FOLD_COLUMNS)
        or fold_frame[canonical.PROTECTED_EPISODE_KEY].duplicated().any()
        or not fold_frame["split_policy_version"].eq(
            nested.SPLIT_POLICY_VERSION
        ).all()
        or set(fold_frame["outer_role"].dropna().unique())
        != {"training", "temporal_validation"}
        or fold_frame.loc[
            fold_frame["outer_role"].eq("training"), "inner_fold"
        ].isna().any()
        or fold_frame.loc[
            fold_frame["outer_role"].eq("temporal_validation"), "inner_fold"
        ].notna().any()
        or "episode_key" not in stage12_frame.columns
        or not set(FEATURE_COLUMNS).issubset(stage12_frame.columns)
    ):
        raise PreflightBlocked("strict nested/input schema invalid")

    outer_training = fold_frame.loc[
        fold_frame["outer_role"].eq("training"),
        [
            canonical.PROTECTED_EPISODE_KEY,
            canonical.PROTECTED_PATIENT_KEY,
            "inner_fold",
        ],
    ].copy()
    selected = outer_training.merge(
        canonical_frame[
            [
                canonical.PROTECTED_EPISODE_KEY,
                canonical.PROTECTED_PATIENT_KEY,
                "index_surgery_date",
                canonical.CANONICAL_LABEL,
                canonical.MODELING_ELIGIBLE,
                "outcome_version",
            ]
        ],
        on=[canonical.PROTECTED_EPISODE_KEY, canonical.PROTECTED_PATIENT_KEY],
        how="left",
        validate="one_to_one",
    )
    if (
        selected.empty
        or selected[canonical.CANONICAL_LABEL].isna().any()
        or not selected[canonical.CANONICAL_LABEL].isin([0, 1]).all()
        or not selected[canonical.MODELING_ELIGIBLE].eq(True).all()
        or not selected["outcome_version"].eq(EXPECTED_OUTCOME_VERSION).all()
        or pd.to_datetime(
            selected["index_surgery_date"], errors="coerce"
        ).ge(pd.Timestamp("2026-01-01")).any()
    ):
        raise PreflightBlocked("strict canonical selection invalid")

    source = stage12_frame[["episode_key", *FEATURE_COLUMNS]].copy()
    if source["episode_key"].duplicated().any():
        raise PreflightBlocked("strict source episode duplicate")
    selected = selected.merge(
        source,
        left_on=canonical.PROTECTED_EPISODE_KEY,
        right_on="episode_key",
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    if not selected["_merge"].eq("both").all():
        raise PreflightBlocked("strict feature join incomplete")
    selected = selected.drop(columns=["_merge", "episode_key"])

    raw_folds = pd.to_numeric(selected["inner_fold"], errors="coerce")
    if (
        raw_folds.isna().any()
        or not raw_folds.mod(1).eq(0).all()
        or set(raw_folds.astype(int)) != set(range(settings.n_splits))
    ):
        raise PreflightBlocked("strict inner fold contract invalid")
    inner_folds = raw_folds.astype(int)
    x_all = strict_numeric_features(selected)
    y_all = 1 - selected[canonical.CANONICAL_LABEL].astype(int)
    if set(y_all.unique()) != {0, 1}:
        raise PreflightBlocked("strict class support invalid")
    return selected, x_all, y_all.astype(int), inner_folds


def _make_pipeline(
    settings: StrictSettings, *, c_value: float, class_weight_name: str
) -> Pipeline:
    if c_value not in C_VALUES or class_weight_name not in CLASS_WEIGHT_NAMES:
        raise PreflightBlocked("strict model candidate invalid")
    return Pipeline(
        steps=[
            (
                "preprocessor",
                ColumnTransformer(
                    transformers=[
                        (
                            "numeric",
                            Pipeline(
                                steps=[
                                    ("imputer", SimpleImputer(strategy="median")),
                                    ("scaler", StandardScaler()),
                                ]
                            ),
                            list(NUMERIC_MODEL_FEATURES),
                        ),
                        (
                            "eus_n",
                            OneHotEncoder(
                                categories=[[-1.0, 0.0, 1.0, 2.0, 3.0]],
                                handle_unknown="error",
                                sparse_output=False,
                                dtype=float,
                            ),
                            [EUS_N_COLUMN],
                        ),
                    ],
                    remainder="drop",
                    sparse_threshold=0.0,
                    verbose_feature_names_out=False,
                ),
            ),
            (
                "model",
                LogisticRegression(
                    C=float(c_value),
                    penalty="l2",
                    solver="lbfgs",
                    class_weight=(
                        None if class_weight_name == "none" else "balanced"
                    ),
                    max_iter=settings.max_iter,
                    random_state=settings.seed,
                ),
            ),
        ]
    )


def _round_metric(value: float) -> float:
    return float(f"{float(value):.4f}")


def _fit_candidate(
    x_all: pd.DataFrame,
    y_all: pd.Series,
    inner_folds: pd.Series,
    patients: pd.Series,
    *,
    settings: StrictSettings,
    c_value: float,
    class_weight_name: str,
) -> dict[str, Any]:
    folds: list[dict[str, Any]] = []
    for fold in range(settings.n_splits):
        validation_mask = inner_folds.eq(fold)
        train_mask = ~validation_mask
        train_patients = patients.loc[train_mask]
        validation_patients = patients.loc[validation_mask]
        if (
            not train_mask.any()
            or not validation_mask.any()
            or set(train_patients) & set(validation_patients)
        ):
            raise PreflightBlocked("strict inner patient partition invalid")
        y_train = y_all.loc[train_mask]
        y_validation = y_all.loc[validation_mask]
        if set(y_train.unique()) != {0, 1} or set(y_validation.unique()) != {0, 1}:
            raise PreflightBlocked("strict class support invalid")
        train_class_counts = y_train.value_counts().reindex([0, 1], fill_value=0)
        validation_class_counts = y_validation.value_counts().reindex(
            [0, 1], fill_value=0
        )
        aggregate_counts = {
            "training_episodes": int(train_mask.sum()),
            "validation_episodes": int(validation_mask.sum()),
            "training_patients": int(train_patients.nunique()),
            "validation_patients": int(validation_patients.nunique()),
            "training_success_episodes": int(train_class_counts.loc[0]),
            "training_failure_episodes": int(train_class_counts.loc[1]),
            "validation_success_episodes": int(validation_class_counts.loc[0]),
            "validation_failure_episodes": int(validation_class_counts.loc[1]),
            "training_success_patients": int(
                train_patients.loc[y_train.eq(0)].nunique()
            ),
            "training_failure_patients": int(
                train_patients.loc[y_train.eq(1)].nunique()
            ),
            "validation_success_patients": int(
                validation_patients.loc[y_validation.eq(0)].nunique()
            ),
            "validation_failure_patients": int(
                validation_patients.loc[y_validation.eq(1)].nunique()
            ),
        }
        if any(
            value < settings.min_cell_count for value in aggregate_counts.values()
        ):
            raise PreflightBlocked("strict privacy support invalid")
        all_missing = tuple(
            x_all.loc[train_mask, list(NUMERIC_MODEL_FEATURES)]
            .columns[
                x_all.loc[train_mask, list(NUMERIC_MODEL_FEATURES)]
                .notna()
                .sum()
                .eq(0)
            ]
        )
        if all_missing:
            raise StrictFeatureBlocked("ALL_MISSING_TRAIN_FEATURE", all_missing)

        pipeline = _make_pipeline(
            settings,
            c_value=c_value,
            class_weight_name=class_weight_name,
        )
        captured_stdout = io.StringIO()
        captured_stderr = io.StringIO()
        with warnings.catch_warnings(record=True) as captured, redirect_stdout(
            captured_stdout
        ), redirect_stderr(captured_stderr):
            warnings.simplefilter("always")
            pipeline.fit(x_all.loc[train_mask], y_train)
            probability = pipeline.predict_proba(x_all.loc[validation_mask])[:, 1]
        if (
            captured_stdout.getvalue()
            or captured_stderr.getvalue()
            or any(issubclass(item.category, ConvergenceWarning) for item in captured)
        ):
            raise PreflightBlocked("strict model fit diagnostics invalid")
        if (
            probability.ndim != 1
            or len(probability) != int(validation_mask.sum())
            or not np.isfinite(probability).all()
            or ((probability < 0.0) | (probability > 1.0)).any()
        ):
            raise PreflightBlocked("strict prediction invalid")
        folds.append(
            {
                "inner_fold": fold,
                "failure_auroc": float(
                    roc_auc_score(y_validation, probability)
                ),
                "failure_auprc": float(
                    average_precision_score(y_validation, probability)
                ),
                "brier_score": float(
                    brier_score_loss(y_validation, probability)
                ),
                **aggregate_counts,
            }
        )
    aurocs = [float(item["failure_auroc"]) for item in folds]
    auprcs = [float(item["failure_auprc"]) for item in folds]
    briers = [float(item["brier_score"]) for item in folds]
    mean_auroc = float(np.mean(aurocs))
    mean_auprc = float(np.mean(auprcs))
    return {
        "c_value": float(c_value),
        "class_weight": None if class_weight_name == "none" else "balanced",
        "mean_failure_auroc": mean_auroc,
        "std_failure_auroc": float(np.std(aurocs, ddof=0)),
        "mean_failure_auprc": mean_auprc,
        "std_failure_auprc": float(np.std(auprcs, ddof=0)),
        "mean_brier_score": float(np.mean(briers)),
        "std_brier_score": float(np.std(briers, ddof=0)),
        "rounded_mean_failure_auroc_4dp": _round_metric(mean_auroc),
        "rounded_mean_failure_auprc_4dp": _round_metric(mean_auprc),
        "folds": folds,
    }


def select_candidate(candidates: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    expected_grid = {
        (c_value, class_weight)
        for c_value in C_VALUES
        for class_weight in CLASS_WEIGHT_VALUES
    }
    observed_grid = {
        (float(item.get("c_value", -1.0)), item.get("class_weight"))
        for item in candidates
    }
    if len(candidates) != 8 or observed_grid != expected_grid:
        raise PreflightBlocked("strict candidate grid invalid")

    def rank(item: Mapping[str, Any]) -> tuple[float, float, float, int]:
        auc = float(item["rounded_mean_failure_auroc_4dp"])
        auprc = float(item["rounded_mean_failure_auprc_4dp"])
        c_value = float(item["c_value"])
        class_weight = item["class_weight"]
        if not all(np.isfinite(value) for value in (auc, auprc, c_value)):
            raise PreflightBlocked("strict candidate metric invalid")
        return (-auc, -auprc, c_value, 0 if class_weight is None else 1)

    best = min(candidates, key=rank)
    return {
        key: best[key]
        for key in (
            "c_value", "class_weight", "mean_failure_auroc",
            "mean_failure_auprc", "rounded_mean_failure_auroc_4dp",
            "rounded_mean_failure_auprc_4dp",
        )
    }


def _require_report_hashes(values: Mapping[str, str]) -> None:
    if not values or any(not _valid_nonzero_hash(value) for value in values.values()):
        raise PreflightBlocked("strict report hash contract invalid")


def build_report_from_frames(
    canonical_frame: pd.DataFrame,
    fold_frame: pd.DataFrame,
    stage12_frame: pd.DataFrame,
    *,
    settings: StrictSettings,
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
            x_all,
            y_all,
            inner_folds,
            selected[canonical.PROTECTED_PATIENT_KEY],
            settings=settings,
            c_value=c_value,
            class_weight_name=class_weight,
        )
        for c_value in settings.c_values
        for class_weight in settings.class_weight_names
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
        "integrity": {
            **hashes,
            "canonical_manifest_verified": True,
            "fold_manifest_verified": True,
            "fold_config_sha256_bound_before_unpickle": True,
            "stage12_sha256_verified": True,
        },
        "cohort": {
            "outer_role_used": "training",
            "outer_temporal_validation_episodes_used": 0,
            "outer_training_episodes": int(len(selected)),
            "outer_training_patients": int(
                selected[canonical.PROTECTED_PATIENT_KEY].nunique()
            ),
            "inner_fold_count": N_SPLITS,
            "patient_overlap": 0,
            "forbidden_2026_episodes": 0,
        },
        "features": {
            "policy_version": FEATURE_POLICY_VERSION,
            "manifest_sha256": FEATURE_MANIFEST_SHA256,
            "feature_count": FEATURE_COUNT,
            "transformed_feature_count": TRANSFORMED_FEATURE_COUNT,
            "prediction_time": PREDICTION_TIME,
            "excluded_domain_mismatch_feature_count": len(
                EXCLUDED_DOMAIN_MISMATCH_FEATURES
            ),
            "numeric_imputer": "median",
            "numeric_scaler": "standard",
            "numeric_missing_indicator": False,
            "eus_n_encoding": "one_hot_levels_0_1_2_3_explicit_missing",
            "eus_n_median_imputed": False,
            "preprocessing_fit_scope": "inner_training_only",
            "nonmissing_invalid_values": 0,
        },
        "model": {
            "type": "logistic_regression",
            "solver": "lbfgs",
            "penalty": "l2",
            "c_values": list(C_VALUES),
            "class_weights": list(CLASS_WEIGHT_VALUES),
            "n_splits": N_SPLITS,
            "max_iter": settings.max_iter,
            "seed": settings.seed,
        },
        "selection": {
            "primary_metric": PRIMARY_SELECTION_METRIC,
            "tie_break": list(SELECTION_TIE_BREAK),
            "metric_round_digits": 4,
            "evaluated_candidate_count": 8,
            "evaluated_model_fits": 40,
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
            "training_run": True,
        },
        "privacy": {
            "min_cell_count": settings.min_cell_count,
            "all_published_counts_at_least_threshold": True,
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
        "report_version", "status", "experiment", "integrity", "cohort",
        "features", "model", "selection", "calibration", "execution", "privacy",
    }:
        raise PreflightBlocked("strict aggregate report invalid")
    if report.get("report_version") != REPORT_VERSION or report.get("status") != "PASS":
        raise PreflightBlocked("strict aggregate report invalid")
    experiment = _mapping(report.get("experiment"), "experiment report invalid")
    features = _mapping(report.get("features"), "feature report invalid")
    model = _mapping(report.get("model"), "model report invalid")
    cohort = _mapping(report.get("cohort"), "cohort report invalid")
    if (
        experiment.get("version") != EXPERIMENT_VERSION
        or experiment.get("mode") != MODE
        or experiment.get("outcome_version") != EXPECTED_OUTCOME_VERSION
        or experiment.get("positive_class") != POSITIVE_CLASS
        or experiment.get("prediction_time") != PREDICTION_TIME
        or experiment.get("prediction_time_anchor") != PREDICTION_TIME_ANCHOR
        or experiment.get("analysis_population") != "pooled_primary"
        or experiment.get("surgery_group_role") != "subgroup_evaluation_only"
        or experiment.get("actual_surgery_group_model_input") is not False
        or experiment.get("inner_folds_used") != N_SPLITS
        or features.get("policy_version") != FEATURE_POLICY_VERSION
        or features.get("manifest_sha256") != FEATURE_MANIFEST_SHA256
        or features.get("feature_count") != FEATURE_COUNT
        or features.get("transformed_feature_count") != TRANSFORMED_FEATURE_COUNT
        or features.get("eus_n_median_imputed") is not False
        or model.get("c_values") != list(C_VALUES)
        or model.get("class_weights") != list(CLASS_WEIGHT_VALUES)
        or model.get("n_splits") != N_SPLITS
        or cohort.get("outer_role_used") != "training"
        or cohort.get("outer_temporal_validation_episodes_used") != 0
        or cohort.get("patient_overlap") != 0
        or cohort.get("forbidden_2026_episodes") != 0
    ):
        raise PreflightBlocked("strict aggregate report invalid")
    integrity = _mapping(report.get("integrity"), "report integrity invalid")
    _require_report_hashes({
        key: str(integrity.get(key, ""))
        for key in (
            "canonical_artifact_sha256", "fold_artifact_sha256", "stage12_sha256",
            "code_sha256", "config_sha256", "nested_config_sha256",
        )
    })
    if any(
        integrity.get(key) is not True
        for key in (
            "canonical_manifest_verified", "fold_manifest_verified",
            "fold_config_sha256_bound_before_unpickle",
            "stage12_sha256_verified",
        )
    ):
        raise PreflightBlocked("strict report integrity invalid")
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
        or not isinstance(candidates, list)
        or len(candidates) != 8
    ):
        raise PreflightBlocked("strict selection report invalid")
    expected_selected = select_candidate(candidates)
    selected_mapping = _mapping(
        selection.get("selected_candidate"), "selection invalid"
    )
    if (
        set(selected_mapping) != SELECTED_CANDIDATE_KEYS
        or dict(selected_mapping) != expected_selected
    ):
        raise PreflightBlocked("strict selection report invalid")
    threshold = int(_mapping(report.get("privacy"), "privacy invalid").get("min_cell_count", -1))
    for candidate in candidates:
        candidate = _mapping(candidate, "strict candidate aggregate invalid")
        if set(candidate) != CANDIDATE_SUMMARY_KEYS:
            raise PreflightBlocked("strict candidate aggregate invalid")
        folds = candidate.get("folds")
        if not isinstance(folds, list) or len(folds) != N_SPLITS:
            raise PreflightBlocked("strict fold aggregate invalid")
        if {int(item.get("inner_fold", -1)) for item in folds} != set(range(N_SPLITS)):
            raise PreflightBlocked("strict fold aggregate invalid")
        for item in folds:
            if set(item) != FOLD_SUMMARY_KEYS or any(
                not _strict_int(item.get(name)) or int(item[name]) < threshold
                for name in FOLD_COUNT_KEYS
            ) or any(
                not isinstance(item.get(name), (int, float))
                or not 0.0 <= float(item[name]) <= 1.0
                for name in ("failure_auroc", "failure_auprc", "brier_score")
            ):
                raise PreflightBlocked("strict fold aggregate invalid")
        fold_aurocs = [float(item["failure_auroc"]) for item in folds]
        fold_auprcs = [float(item["failure_auprc"]) for item in folds]
        fold_briers = [float(item["brier_score"]) for item in folds]
        if (
            not np.isclose(candidate["mean_failure_auroc"], np.mean(fold_aurocs))
            or not np.isclose(candidate["std_failure_auroc"], np.std(fold_aurocs))
            or not np.isclose(candidate["mean_failure_auprc"], np.mean(fold_auprcs))
            or not np.isclose(candidate["std_failure_auprc"], np.std(fold_auprcs))
            or not np.isclose(candidate["mean_brier_score"], np.mean(fold_briers))
            or not np.isclose(candidate["std_brier_score"], np.std(fold_briers))
            or candidate["rounded_mean_failure_auroc_4dp"]
            != _round_metric(candidate["mean_failure_auroc"])
            or candidate["rounded_mean_failure_auprc_4dp"]
            != _round_metric(candidate["mean_failure_auprc"])
        ):
            raise PreflightBlocked("strict candidate aggregate invalid")

    execution = _mapping(report.get("execution"), "execution invalid")
    privacy = _mapping(report.get("privacy"), "privacy invalid")
    calibration = _mapping(report.get("calibration"), "calibration invalid")
    if (
        execution.get("outer_temporal_validation_evaluated") is not False
        or execution.get("model_saved") is not False
        or execution.get("predictions_saved") is not False
        or execution.get("row_level_output") is not False
        or privacy.get("row_level_output") is not False
        or privacy.get("identifiers_rendered") is not False
        or privacy.get("predictions_saved") is not False
        or privacy.get("model_saved") is not False
        or calibration != {
            "status": "PLANNED_NOT_RUN",
            "method_selection_scope": "outer_training_oof_after_model_selection",
            "locked_before_temporal_evaluation": True,
            "temporal_evaluation_this_run": False,
        }
    ):
        raise PreflightBlocked("strict report privacy invalid")
    forbidden = {
        canonical.PROTECTED_EPISODE_KEY,
        canonical.PROTECTED_PATIENT_KEY,
        "episode_key", "patient_id", PATIENT_COLUMN, SURGERY_DATE_COLUMN,
        "predictions", "model_artifact",
    }

    def visit(value: object) -> None:
        if isinstance(value, Mapping):
            if forbidden.intersection(str(key) for key in value):
                raise PreflightBlocked("strict report contains row data")
            for child in value.values():
                visit(child)
        elif isinstance(value, (list, tuple)):
            for child in value:
                visit(child)
        elif isinstance(value, str) and any(
            token in value for token in ("patient-", "episode-")
        ):
            raise PreflightBlocked("strict report contains row data")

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
        temp_name = f".p3-strict-{secrets.token_hex(16)}.tmp"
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
            temp_name,
            target.name,
            src_dir_fd=parent_fd,
            dst_dir_fd=parent_fd,
            follow_symlinks=False,
        )
        try:
            os.fsync(parent_fd)
        except OSError:
            pass
    except FileExistsError as exc:
        raise PreflightBlocked("strict output already exists") from exc
    except PreflightBlocked:
        raise
    except OSError as exc:
        raise PreflightBlocked("strict output write failed") from exc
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


def _load_stage12(settings: StrictSettings) -> tuple[pd.DataFrame, str]:
    original_manifest = p2_audit.DEFAULT_SEMANTIC_MANIFEST
    try:
        p2_audit.DEFAULT_SEMANTIC_MANIFEST = settings.semantic_manifest_path
        expected_sha = p2_audit._required_artifact_sha256(
            "stage12", settings.stage12_path
        )
    finally:
        p2_audit.DEFAULT_SEMANTIC_MANIFEST = original_manifest
    frame = p1_audit.load_table(
        settings.stage12_path,
        patient_columns=(PATIENT_COLUMN,),
        expected_sha256=expected_sha,
        columns=SOURCE_COLUMNS,
    )
    frame = protected.add_episode_identity(
        frame,
        patient_col=PATIENT_COLUMN,
        surgery_date_col=SURGERY_DATE_COLUMN,
        context="p3.stage1.strict.stage12",
    )
    if frame["episode_key"].duplicated().any():
        raise PreflightBlocked("strict source episode duplicate")
    return frame, expected_sha


def _precheck_fold_config_binding(
    settings: StrictSettings, nested_config_sha256: str
) -> None:
    parent_fd = nested._open_existing_private_parent(
        settings.fold_manifest_path.parent
    )
    try:
        payload = canonical._read_private_payload(
            parent_fd, settings.fold_manifest_path.name
        )
    finally:
        os.close(parent_fd)
    try:
        manifest = json.loads(payload.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise PreflightBlocked("strict fold manifest invalid") from exc
    nested._validate_fold_manifest(manifest)
    declared = manifest.get("config_sha256")
    if not isinstance(declared, str) or not hmac.compare_digest(
        declared.lower(), nested_config_sha256.lower()
    ):
        raise PreflightBlocked("strict fold nested config SHA mismatch")


def run_strict(
    config: Mapping[str, Any], *, config_path: Path, stream: TextIO | None = None
) -> tuple[Path, dict[str, Any]]:
    settings = validate_config(config)
    p2_audit._validate_output_path(
        settings.report_path,
        (
            settings.stage12_path,
            settings.canonical_artifact_path,
            settings.fold_artifact_path,
        ),
    )
    nested_config = _read_toml(settings.nested_fold_config_path)
    nested_settings = validate_nested_config_exact(nested_config)
    nested_config_sha = nested._config_sha256(nested_config)
    _require_report_hashes({"nested_config_sha256": nested_config_sha})
    code_sha = _sha256_file(Path(__file__))
    config_sha = _sha256_file(config_path)

    canonical_frame, canonical_manifest, canonical_sha, canonical_sidecar_sha = (
        nested.load_verified_canonical_bundle(
            settings.canonical_artifact_path,
            settings.canonical_manifest_path,
            expected_counts=canonical.PRODUCTION_COUNTS,
            expected_outcome_version=EXPECTED_OUTCOME_VERSION,
        )
    )
    _precheck_fold_config_binding(settings, nested_config_sha)
    fold_frame, fold_manifest, fold_sha = protected._load_verified_fold_bundle(
        settings,
        nested_settings=nested_settings,
        canonical_frame=canonical_frame,
        canonical_manifest=canonical_manifest,
        canonical_artifact_sha=canonical_sha,
        canonical_sidecar_sha=canonical_sidecar_sha,
    )
    if not hmac.compare_digest(
        str(fold_manifest.get("config_sha256", "")).lower(),
        nested_config_sha.lower(),
    ):
        raise PreflightBlocked("strict fold nested config SHA changed")
    stage12_frame, stage12_sha = _load_stage12(settings)
    report = build_report_from_frames(
        canonical_frame,
        fold_frame,
        stage12_frame,
        settings=settings,
        canonical_artifact_sha256=canonical_sha,
        fold_artifact_sha256=fold_sha,
        stage12_sha256=stage12_sha,
        code_sha256=code_sha,
        config_sha256=config_sha,
        nested_config_sha256=nested_config_sha,
    )
    if (
        not hmac.compare_digest(code_sha, _sha256_file(Path(__file__)))
        or not hmac.compare_digest(config_sha, _sha256_file(config_path))
    ):
        raise PreflightBlocked("strict code/config changed during run")
    written = _write_report(report, settings.report_path)
    selected = report["selection"]["selected_candidate"]
    print(
        "[p3.stage1.strict] status=PASS, report_written=1, "
        f"inner_folds=5, candidates=8, selected_C={selected['c_value']}, "
        f"selected_class_weight={selected['class_weight']}, "
        f"rounded_failure_auroc={selected['rounded_mean_failure_auroc_4dp']:.4f}, "
        f"rounded_failure_auprc={selected['rounded_mean_failure_auprc_4dp']:.4f}, "
        "outer_temporal_evaluated=0, predictions_saved=0, model_saved=0",
        file=stream,
    )
    return written, report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Strict V3.1 Stage 1 Logistic inner-five-fold selection"
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--validate-config-only", action="store_true")
    return parser


def _print_blocked(exc: StrictRunnerBlocked) -> None:
    features = ",".join(exc.feature_names) if exc.feature_names else "NONE"
    print(
        "[p3.stage1.strict] status=BLOCKED, "
        f"failure_stage={exc.stage}, blocker_code={exc.blocker_code}, "
        f"exception_type={exc.exception_type}, feature_names={features}, "
        "report_written=0, outer_temporal_evaluated=0, predictions_saved=0, "
        "model_saved=0, row_level_output=0, identifiers_rendered=0"
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config_path = Path(args.config).absolute()
        config = _read_toml(config_path)
        settings = validate_config(config)
        if args.validate_config_only:
            nested_config = _read_toml(settings.nested_fold_config_path)
            validate_nested_config_exact(nested_config)
            nested_sha = nested._config_sha256(nested_config)
            _require_report_hashes({
                "code_sha256": _sha256_file(Path(__file__)),
                "config_sha256": _sha256_file(config_path),
                "nested_config_sha256": nested_sha,
            })
            print(
                "[p3.stage1.strict.config] status=READY, "
                f"outcome_version={EXPECTED_OUTCOME_VERSION}, inner_folds=5, "
                f"candidate_count=8, feature_policy_version={FEATURE_POLICY_VERSION}, "
                "feature_count=19, nested_exact_schema=1, loader_calls=0, "
                "files_written=0, training_run=0, outer_temporal_evaluated=0"
            )
            return 0
        run_strict(config, config_path=config_path)
        return 0
    except StrictFeatureBlocked as exc:
        _print_blocked(
            StrictRunnerBlocked(
                "FEATURE_CONTRACT",
                exc.code,
                exception_type=exc.__class__.__name__,
                feature_names=exc.feature_names,
            )
        )
        return 2
    except Exception as exc:
        _print_blocked(
            StrictRunnerBlocked(
                "STRICT_RUN",
                "STRICT_RUN_BLOCKED",
                exception_type=exc.__class__.__name__,
            )
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
