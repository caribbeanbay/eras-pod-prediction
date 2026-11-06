"""Run V3.1 Stage 1 inner-five-fold Logistic Regression selection.

The command verifies the protected canonical and nested-fold bundles before
restricted unpickling, joins only the approved preoperative Stage 1 columns,
and evaluates every approved inner validation fold for model selection.  It
never evaluates the outer temporal validation cohort and never persists
row-level predictions or a model.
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
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from p0_episode import add_episode_identity, assert_no_identifier_features
from p1_preflight import PreflightBlocked
import p1_preflight_audit as p1_audit
import p2_finalize_canonical as canonical
import p2_finalize_nested_folds as nested
import p2_v3_reconciliation_audit as p2_audit


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_ROOT = (PROJECT_ROOT / "configs").absolute()
P2_OUTPUT_ROOT = (
    PROJECT_ROOT / "data" / "processed" / ".p2_v3_reconciliation"
).absolute()
DEFAULT_CONFIG = CONFIG_ROOT / "p3_stage1_logistic_smoke_v3_1.toml"
EXPECTED_OUTCOME_VERSION = canonical.p2.DERIVED_READMISSION_OUTCOME_VERSION
EXPECTED_STAGE12_PATH = (
    PROJECT_ROOT / "data" / "processed" / "stage3_gru_features_2512.csv"
).absolute()
EXPECTED_SCHEMA_MANIFEST = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / ".p1_schema_manifest"
    / "p1_schema_manifest_2512.json"
).absolute()
EXPECTED_CANONICAL_ARTIFACT = nested.DERIVED_CANONICAL_ARTIFACT.absolute()
EXPECTED_CANONICAL_MANIFEST = nested.DERIVED_CANONICAL_MANIFEST.absolute()
EXPECTED_FOLD_ARTIFACT = nested.DERIVED_FOLD_ARTIFACT.absolute()
EXPECTED_FOLD_MANIFEST = nested.DERIVED_FOLD_MANIFEST.absolute()
EXPECTED_NESTED_CONFIG = (
    CONFIG_ROOT
    / "p2_nested_development_validation_v3_1_derived_readmission.toml"
).absolute()
EXPECTED_OUTPUT = (
    P2_OUTPUT_ROOT / "p3_stage1_logistic_inner5_selection_v3_1_2512.json"
).absolute()

PATIENT_COLUMN = "환자번호"
SURGERY_DATE_COLUMN = "수술일"
DERIVED_SURGERY_FEATURE = "surgery_type_encoded"

CONTINUOUS_FEATURES = (
    "나이",
    "BMI",
    "D_pre op WBC",
    "D_pre op Hb",
    "D_pre op HS CRP",
    "D_pre op Albumin",
    "E_Creatinine_PODpre-op",
    "E_AST_PODpre-op",
    "E_ALT_PODpre-op",
    "E_Total_bilirubin_PODpre-op",
    "E_BT_max_PODpre-op",
)
BINARY_FEATURES = (
    DERIVED_SURGERY_FEATURE,
    "A_술전EMR,ESD",
    "A_History of Malignancy of other organs",
    "A_History of abdominal operations",
    "A_History of gastric operations",
    "A_Family history of gastric cancer",
    "A_Smoking",
    "A_Preop.Chemotherapy",
)
ORDINAL_FEATURES = (
    "A_ASA score",
    "A_CT_T",
    "A_Preop.CT N stage",
    "A_Precop.CT M stage",
    "A_EUS_T",
    "A_Preop.EUS N stage",
)
FEATURE_COLUMNS = CONTINUOUS_FEATURES + BINARY_FEATURES + ORDINAL_FEATURES
EXPECTED_FEATURE_COUNT = 25
SOURCE_FEATURE_COLUMNS = tuple(
    column for column in FEATURE_COLUMNS if column != DERIVED_SURGERY_FEATURE
)
SOURCE_COLUMNS = (PATIENT_COLUMN, SURGERY_DATE_COLUMN, *SOURCE_FEATURE_COLUMNS)

FORBIDDEN_FEATURES = frozenset(
    {
        "ERAS_success",
        canonical.CANONICAL_LABEL,
        "D_가장 높은 C-D Grade",
        "D_Early Cx 발생 유무",
        "퇴원일",
        "LOS_POD",
        "readmit_30d",
        "readmit_date",
        "D_퇴원 후 Readmission 여부",
        "D_Readmission Date",
        "complication_status",
        "discharge_status",
        "readmission_status",
        "composite_outcome_status",
    }
)
FEATURE_MANIFEST_PAYLOAD = {
    "continuous": list(CONTINUOUS_FEATURES),
    "binary": list(BINARY_FEATURES),
    "ordinal": list(ORDINAL_FEATURES),
    "derived_surgery_feature": DERIVED_SURGERY_FEATURE,
}
FEATURE_MANIFEST_SHA256 = hashlib.sha256(
    json.dumps(
        FEATURE_MANIFEST_PAYLOAD,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
).hexdigest()

REPORT_VERSION = "p3_stage1_logistic_inner5_selection_v1"
EXPERIMENT_VERSION = "stage1_preop_logistic_v3_1_inner5_selection_v1"
FEATURE_POLICY_VERSION = "stage1_preoperative_25_v1"
MODE = "inner_5fold_model_selection"
POSITIVE_CLASS = "failure"
N_SPLITS = 5
C_VALUES = (0.01, 0.1, 1.0, 10.0)
CLASS_WEIGHT_NAMES = ("none", "balanced")
CLASS_WEIGHT_VALUES = (None, "balanced")
PRIMARY_SELECTION_METRIC = "mean_failure_auroc"
SELECTION_TIE_BREAK = (
    "mean_failure_auprc",
    "smaller_c",
    "none_class_weight",
)
SMOKE_FAILURE_CODES = {
    "Stage 1 canonical schema invalid": (
        "CANONICAL_SELECT",
        "CANONICAL_SCHEMA_INVALID",
    ),
    "Stage 1 input schema invalid": (
        "INPUT_SCHEMA",
        "INPUT_SCHEMA_INVALID",
    ),
    "Stage 1 canonical selection invalid": (
        "CANONICAL_SELECT",
        "CANONICAL_SELECTION_INVALID",
    ),
    "Stage 1 source episode key duplicate": (
        "FEATURE_JOIN",
        "SOURCE_EPISODE_KEY_DUPLICATE",
    ),
    "Stage 1 feature join incomplete": (
        "FEATURE_JOIN",
        "FEATURE_JOIN_INCOMPLETE",
    ),
    "Stage 1 surgery feature invalid": (
        "FEATURE_PREPROCESS",
        "SURGERY_FEATURE_INVALID",
    ),
    "Stage 1 inner fold contract invalid": (
        "INNER_SPLIT",
        "INNER_SPLIT_INVALID",
    ),
    "Stage 1 patient overlap": (
        "INNER_SPLIT",
        "INNER_PATIENT_OVERLAP",
    ),
    "Stage 1 all-missing training feature": (
        "FEATURE_PREPROCESS",
        "ALL_MISSING_TRAINING_FEATURE",
    ),
    "Stage 1 class support invalid": (
        "INNER_CLASS_SUPPORT",
        "INNER_CLASS_SUPPORT_INVALID",
    ),
    "Stage 1 privacy class support invalid": (
        "INNER_CLASS_SUPPORT",
        "PRIVACY_CLASS_SUPPORT_INVALID",
    ),
    "Stage 1 training warning": (
        "MODEL_FIT",
        "MODEL_FIT_WARNING",
    ),
    "Stage 1 prediction invalid": (
        "MODEL_PREDICT",
        "PREDICTION_INVALID",
    ),
    "Stage 1 metric invalid": (
        "METRIC",
        "METRIC_INVALID",
    ),
    "Stage 1 model selection invalid": (
        "MODEL_SELECTION",
        "MODEL_SELECTION_INVALID",
    ),
}


class Stage1SmokeBlocked(PreflightBlocked):
    """PHI-safe Stage 1 smoke failure."""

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
        normalized = tuple(str(name) for name in feature_names)
        if any(name not in FEATURE_COLUMNS for name in normalized):
            raise ValueError("unsafe Stage 1 feature diagnostic")
        self.feature_names = normalized


class Stage1AllMissingFeatureBlocked(PreflightBlocked):
    def __init__(self, feature_names: Sequence[str]) -> None:
        super().__init__("Stage 1 all-missing training feature")
        normalized = tuple(str(name) for name in feature_names)
        if not normalized or any(name not in FEATURE_COLUMNS for name in normalized):
            raise ValueError("unsafe Stage 1 feature diagnostic")
        self.feature_names = normalized


@dataclass(frozen=True)
class SmokeSettings:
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
    primary_selection_metric: str
    selection_tie_break: tuple[str, ...]
    max_iter: int
    seed: int


def _mapping(value: object, message: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise PreflightBlocked(message)
    return value


def _strict_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _resolve_config_path(raw: object) -> Path:
    if not isinstance(raw, str) or not raw.strip():
        raise PreflightBlocked("Stage 1 path contract invalid")
    candidate = Path(raw)
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    return candidate.absolute()


def _expect_exact_list(value: object, expected: Sequence[str]) -> None:
    if not isinstance(value, list) or value != list(expected):
        raise PreflightBlocked("Stage 1 feature contract invalid")


def validate_smoke_config(config: Mapping[str, Any]) -> SmokeSettings:
    if set(config) != {
        "experiment",
        "source",
        "features",
        "model",
        "privacy",
        "output",
    }:
        raise PreflightBlocked("Stage 1 configuration invalid")
    experiment = _mapping(config.get("experiment"), "Stage 1 experiment contract invalid")
    source = _mapping(config.get("source"), "Stage 1 source contract invalid")
    features = _mapping(config.get("features"), "Stage 1 feature contract invalid")
    model = _mapping(config.get("model"), "Stage 1 model contract invalid")
    privacy = _mapping(config.get("privacy"), "Stage 1 privacy contract invalid")
    output = _mapping(config.get("output"), "Stage 1 output contract invalid")

    if set(experiment) != {
        "version",
        "mode",
        "outcome_version",
        "positive_class",
        "outer_temporal_validation_used",
    }:
        raise PreflightBlocked("Stage 1 experiment contract invalid")
    if (
        experiment.get("version") != EXPERIMENT_VERSION
        or experiment.get("mode") != MODE
        or experiment.get("outcome_version") != EXPECTED_OUTCOME_VERSION
        or experiment.get("positive_class") != POSITIVE_CLASS
        or experiment.get("outer_temporal_validation_used") is not False
    ):
        raise PreflightBlocked("Stage 1 experiment contract invalid")

    if set(source) != {
        "stage12_path",
        "semantic_manifest_path",
        "canonical_artifact_path",
        "canonical_manifest_path",
        "fold_artifact_path",
        "fold_manifest_path",
        "nested_fold_config_path",
        "patient_column",
        "surgery_date_column",
    }:
        raise PreflightBlocked("Stage 1 source contract invalid")
    resolved_paths = {
        name: _resolve_config_path(source.get(name))
        for name in (
            "stage12_path",
            "semantic_manifest_path",
            "canonical_artifact_path",
            "canonical_manifest_path",
            "fold_artifact_path",
            "fold_manifest_path",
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
        resolved_paths != expected_paths
        or source.get("patient_column") != PATIENT_COLUMN
        or source.get("surgery_date_column") != SURGERY_DATE_COLUMN
    ):
        raise PreflightBlocked("Stage 1 source contract invalid")

    if set(features) != {
        "policy_version",
        "policy_confirmed",
        "continuous",
        "binary",
        "ordinal",
        "derived_surgery_feature",
        "manifest_sha256",
        "preprocessing_fit_scope",
    }:
        raise PreflightBlocked("Stage 1 feature contract invalid")
    _expect_exact_list(features.get("continuous"), CONTINUOUS_FEATURES)
    _expect_exact_list(features.get("binary"), BINARY_FEATURES)
    _expect_exact_list(features.get("ordinal"), ORDINAL_FEATURES)
    if (
        features.get("policy_version") != FEATURE_POLICY_VERSION
        or features.get("policy_confirmed") is not True
        or features.get("derived_surgery_feature") != DERIVED_SURGERY_FEATURE
        or features.get("manifest_sha256") != FEATURE_MANIFEST_SHA256
        or features.get("preprocessing_fit_scope") != "inner_training_only"
        or len(FEATURE_COLUMNS) != EXPECTED_FEATURE_COUNT
        or len(FEATURE_COLUMNS) != len(set(FEATURE_COLUMNS))
        or FORBIDDEN_FEATURES.intersection(FEATURE_COLUMNS)
    ):
        raise PreflightBlocked("Stage 1 feature contract invalid")
    assert_no_identifier_features(FEATURE_COLUMNS, context="p3.stage1.features")

    if set(model) != {
        "type",
        "solver",
        "penalty",
        "c_values",
        "class_weights",
        "n_splits",
        "primary_selection_metric",
        "selection_tie_break",
        "max_iter",
        "seed",
    }:
        raise PreflightBlocked("Stage 1 model contract invalid")
    c_values = model.get("c_values")
    class_weights = model.get("class_weights")
    n_splits = model.get("n_splits")
    max_iter = model.get("max_iter")
    seed = model.get("seed")
    if (
        model.get("type") != "logistic_regression"
        or model.get("solver") != "lbfgs"
        or model.get("penalty") != "l2"
        or not isinstance(c_values, list)
        or any(
            not isinstance(value, (int, float)) or isinstance(value, bool)
            for value in c_values
        )
        or tuple(float(value) for value in c_values) != C_VALUES
        or class_weights != list(CLASS_WEIGHT_NAMES)
        or not _strict_int(n_splits)
        or int(n_splits) != N_SPLITS
        or model.get("primary_selection_metric") != PRIMARY_SELECTION_METRIC
        or model.get("selection_tie_break") != list(SELECTION_TIE_BREAK)
        or not _strict_int(max_iter)
        or int(max_iter) != 2000
        or not _strict_int(seed)
        or int(seed) != 42
    ):
        raise PreflightBlocked("Stage 1 model contract invalid")

    if set(privacy) != {"min_cell_count", "row_level_output", "predictions_saved"}:
        raise PreflightBlocked("Stage 1 privacy contract invalid")
    threshold = privacy.get("min_cell_count")
    if (
        not _strict_int(threshold)
        or int(threshold) < 10
        or privacy.get("row_level_output") is not False
        or privacy.get("predictions_saved") is not False
    ):
        raise PreflightBlocked("Stage 1 privacy contract invalid")
    if set(output) != {"report_path"}:
        raise PreflightBlocked("Stage 1 output contract invalid")
    report_path = _resolve_config_path(output.get("report_path"))
    if report_path != EXPECTED_OUTPUT:
        raise PreflightBlocked("Stage 1 output contract invalid")

    return SmokeSettings(
        stage12_path=resolved_paths["stage12_path"],
        semantic_manifest_path=resolved_paths["semantic_manifest_path"],
        canonical_artifact_path=resolved_paths["canonical_artifact_path"],
        canonical_manifest_path=resolved_paths["canonical_manifest_path"],
        fold_artifact_path=resolved_paths["fold_artifact_path"],
        fold_manifest_path=resolved_paths["fold_manifest_path"],
        nested_fold_config_path=resolved_paths["nested_fold_config_path"],
        report_path=report_path,
        min_cell_count=int(threshold),
        n_splits=int(n_splits),
        c_values=tuple(float(value) for value in c_values),
        class_weight_names=tuple(str(value) for value in class_weights),
        primary_selection_metric=str(model.get("primary_selection_metric")),
        selection_tie_break=tuple(str(value) for value in model.get("selection_tie_break", [])),
        max_iter=int(max_iter),
        seed=int(seed),
    )


def _read_toml(path: Path) -> dict[str, Any]:
    with path.open("rb") as handle:
        return tomllib.load(handle)


def _safe_count(value: int, threshold: int) -> int | str:
    return int(value) if value == 0 or value >= threshold else "SUPPRESSED"


def _validate_smoke_report(report: Mapping[str, Any]) -> None:
    if set(report) != {
        "report_version",
        "status",
        "experiment",
        "integrity",
        "cohort",
        "features",
        "model",
        "selection",
        "metrics",
        "execution",
        "privacy",
    }:
        raise PreflightBlocked("Stage 1 smoke report invalid")
    experiment = _mapping(
        report.get("experiment"), "Stage 1 smoke report invalid"
    )
    execution = _mapping(
        report.get("execution"), "Stage 1 smoke report invalid"
    )
    privacy = _mapping(report.get("privacy"), "Stage 1 smoke report invalid")
    metrics = _mapping(report.get("metrics"), "Stage 1 smoke report invalid")
    selection = _mapping(
        report.get("selection"), "Stage 1 smoke report invalid"
    )
    model = _mapping(report.get("model"), "Stage 1 smoke report invalid")
    features = _mapping(report.get("features"), "Stage 1 smoke report invalid")
    integrity = _mapping(report.get("integrity"), "Stage 1 smoke report invalid")
    candidates = selection.get("candidate_summaries")
    selected = _mapping(
        selection.get("selected_candidate"), "Stage 1 smoke report invalid"
    )
    metric_names = {
        "selected_mean_failure_auroc",
        "selected_std_failure_auroc",
        "selected_mean_failure_auprc",
        "selected_std_failure_auprc",
    }
    candidate_keys = {
        "c_value",
        "class_weight",
        "mean_failure_auroc",
        "std_failure_auroc",
        "mean_failure_auprc",
        "std_failure_auprc",
    }
    selected_keys = {
        "c_value",
        "class_weight",
        "mean_failure_auroc",
        "mean_failure_auprc",
    }
    if (
        report.get("report_version") != REPORT_VERSION
        or report.get("status") != "PASS"
        or experiment.get("version") != EXPERIMENT_VERSION
        or experiment.get("outcome_version") != EXPECTED_OUTCOME_VERSION
        or experiment.get("mode") != MODE
        or experiment.get("inner_folds_used") != N_SPLITS
        or experiment.get("positive_class") != POSITIVE_CLASS
        or execution.get("outer_temporal_validation_evaluated") is not False
        or execution.get("model_saved") is not False
        or execution.get("predictions_saved") is not False
        or execution.get("row_level_output") is not False
        or execution.get("training_run") is not True
        or privacy.get("row_level_output") is not False
        or privacy.get("identifiers_rendered") is not False
        or privacy.get("predictions_saved") is not False
        or not _strict_int(privacy.get("min_cell_count"))
        or int(privacy.get("min_cell_count")) < 10
        or features.get("policy_version") != FEATURE_POLICY_VERSION
        or features.get("manifest_sha256") != FEATURE_MANIFEST_SHA256
        or features.get("feature_count") != EXPECTED_FEATURE_COUNT
        or features.get("preprocessing_fit_scope") != "inner_training_only"
        or model.get("type") != "logistic_regression"
        or model.get("penalty") != "l2"
        or model.get("solver") != "lbfgs"
        or model.get("c_values") != list(C_VALUES)
        or model.get("class_weights") != list(CLASS_WEIGHT_VALUES)
        or model.get("n_splits") != N_SPLITS
        or model.get("max_iter") != 2000
        or model.get("seed") != 42
        or selection.get("primary_metric") != PRIMARY_SELECTION_METRIC
        or selection.get("tie_break") != list(SELECTION_TIE_BREAK)
        or selection.get("evaluated_candidate_count")
        != len(C_VALUES) * len(CLASS_WEIGHT_NAMES)
        or selection.get("evaluated_model_fits")
        != len(C_VALUES) * len(CLASS_WEIGHT_NAMES) * N_SPLITS
        or not isinstance(candidates, list)
        or len(candidates) != len(C_VALUES) * len(CLASS_WEIGHT_NAMES)
        or set(selected) != selected_keys
        or set(metrics) != metric_names
        or any(
            integrity.get(name) is not True
            for name in (
                "canonical_manifest_verified",
                "fold_manifest_verified",
                "stage12_sha256_verified",
            )
        )
        or any(
            not isinstance(integrity.get(name), str)
            or p2_audit.SHA256_PATTERN.fullmatch(str(integrity[name])) is None
            for name in (
                "canonical_artifact_sha256",
                "fold_artifact_sha256",
                "stage12_sha256",
            )
        )
        or any(
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not np.isfinite(float(value))
            for value in metrics.values()
        )
    ):
        raise PreflightBlocked("Stage 1 smoke report invalid")
    for candidate in candidates:
        item = _mapping(candidate, "Stage 1 smoke report invalid")
        if (
            set(item) != candidate_keys
            or float(item.get("c_value", -1.0)) not in C_VALUES
            or item.get("class_weight") not in CLASS_WEIGHT_VALUES
            or any(
                not isinstance(item.get(name), (int, float))
                or isinstance(item.get(name), bool)
                or not np.isfinite(float(item[name]))
                or not 0.0 <= float(item[name]) <= 1.0
                for name in candidate_keys - {"c_value", "class_weight"}
            )
        ):
            raise PreflightBlocked("Stage 1 smoke report invalid")
    candidate_grid = {
        (float(item["c_value"]), item["class_weight"])
        for item in candidates
    }
    if candidate_grid != {
        (c_value, class_weight)
        for c_value in C_VALUES
        for class_weight in CLASS_WEIGHT_VALUES
    }:
        raise PreflightBlocked("Stage 1 smoke report invalid")
    expected_selected = _select_best_candidate(candidates)
    if (
        float(selected.get("c_value", -1.0)) not in C_VALUES
        or selected.get("class_weight") not in CLASS_WEIGHT_VALUES
        or any(
            not isinstance(selected.get(name), (int, float))
            or isinstance(selected.get(name), bool)
            or not np.isfinite(float(selected[name]))
            or not 0.0 <= float(selected[name]) <= 1.0
            for name in ("mean_failure_auroc", "mean_failure_auprc")
        )
        or any(not 0.0 <= float(value) <= 1.0 for value in metrics.values())
        or dict(selected) != expected_selected
        or float(metrics["selected_mean_failure_auroc"])
        != float(selected["mean_failure_auroc"])
        or float(metrics["selected_mean_failure_auprc"])
        != float(selected["mean_failure_auprc"])
    ):
        raise PreflightBlocked("Stage 1 smoke report invalid")
    forbidden_keys = {
        canonical.PROTECTED_EPISODE_KEY,
        canonical.PROTECTED_PATIENT_KEY,
        "episode_key",
        "patient_id",
        PATIENT_COLUMN,
        SURGERY_DATE_COLUMN,
        "predictions",
    }

    def visit(value: object) -> None:
        if isinstance(value, Mapping):
            if forbidden_keys.intersection(str(key) for key in value):
                raise PreflightBlocked("Stage 1 smoke report contains row data")
            for item in value.values():
                visit(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                visit(item)
        elif isinstance(value, str) and any(
            token in value for token in ("patient-", "episode-")
        ):
            raise PreflightBlocked("Stage 1 smoke report contains row data")

    visit(report)


def _write_smoke_report(report: Mapping[str, Any], output_path: Path) -> Path:
    """Write one private aggregate JSON without overwrite."""

    _validate_smoke_report(report)
    target = p2_audit._validate_output_path(output_path, ())
    payload = (
        json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    ).encode("utf-8")
    parent_descriptor = -1
    temp_descriptor = -1
    temp_name: str | None = None
    try:
        parent_descriptor = p2_audit._open_private_parent_directory(target)
        target = p2_audit._validate_output_path(output_path, ())
        temp_name = f".p3-stage1-{secrets.token_hex(16)}.tmp"
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        if hasattr(os, "O_CLOEXEC"):
            flags |= os.O_CLOEXEC
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        temp_descriptor = os.open(
            temp_name, flags, 0o600, dir_fd=parent_descriptor
        )
        os.fchmod(temp_descriptor, 0o600)
        p2_audit._write_all(temp_descriptor, payload)
        os.fsync(temp_descriptor)
        os.close(temp_descriptor)
        temp_descriptor = -1
        os.link(
            temp_name,
            target.name,
            src_dir_fd=parent_descriptor,
            dst_dir_fd=parent_descriptor,
            follow_symlinks=False,
        )
        try:
            os.fsync(parent_descriptor)
        except OSError:
            pass
    except FileExistsError as exc:
        raise PreflightBlocked("Stage 1 smoke output already exists") from exc
    except PreflightBlocked:
        raise
    except OSError as exc:
        raise PreflightBlocked("Stage 1 smoke output write failed") from exc
    finally:
        if temp_descriptor >= 0:
            try:
                os.close(temp_descriptor)
            except OSError:
                pass
        if parent_descriptor >= 0:
            if temp_name is not None:
                try:
                    os.unlink(temp_name, dir_fd=parent_descriptor)
                except OSError:
                    pass
            try:
                os.close(parent_descriptor)
            except OSError:
                pass
    return target


def _load_verified_fold_bundle(
    settings: SmokeSettings,
    *,
    nested_settings: nested.NestedFoldSettings,
    canonical_frame: pd.DataFrame,
    canonical_manifest: Mapping[str, Any],
    canonical_artifact_sha: str,
    canonical_sidecar_sha: str,
) -> tuple[pd.DataFrame, dict[str, Any], str]:
    artifact_target = settings.fold_artifact_path.absolute()
    manifest_target = settings.fold_manifest_path.absolute()
    if artifact_target.parent != manifest_target.parent:
        raise PreflightBlocked("Stage 1 fold bundle path invalid")
    parent_descriptor = nested._open_existing_private_parent(artifact_target.parent)
    try:
        manifest_payload = canonical._read_private_payload(
            parent_descriptor, manifest_target.name
        )
        try:
            manifest = json.loads(manifest_payload.decode("utf-8"))
        except (UnicodeError, json.JSONDecodeError) as exc:
            raise PreflightBlocked("Stage 1 fold sidecar invalid") from exc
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
            raise PreflightBlocked("Stage 1 fold lineage mismatch")
        artifact_payload = canonical._read_private_payload(
            parent_descriptor, artifact_target.name
        )
    finally:
        os.close(parent_descriptor)
    observed_sha = hashlib.sha256(artifact_payload).hexdigest()
    expected_sha = manifest.get("fold_artifact_sha256")
    if not isinstance(expected_sha, str) or not hmac.compare_digest(
        observed_sha, expected_sha.lower()
    ):
        raise PreflightBlocked("Stage 1 fold artifact SHA mismatch")

    captured_stdout = io.StringIO()
    captured_stderr = io.StringIO()
    with warnings.catch_warnings(record=True) as captured_warnings, redirect_stdout(
        captured_stdout
    ), redirect_stderr(captured_stderr):
        warnings.simplefilter("always")
        frame = p1_audit._load_restricted_dataframe_pickle(artifact_payload)
    if captured_warnings or captured_stdout.getvalue() or captured_stderr.getvalue():
        raise PreflightBlocked("Stage 1 fold input emitted unsafe diagnostics")
    counts = nested.validate_nested_fold_invariants(
        canonical_frame,
        frame,
        settings=nested_settings,
    )
    declared = _mapping(manifest.get("counts"), "Stage 1 fold sidecar invalid")
    if (
        counts["included_episode_count"] != declared.get("included_episodes")
        or counts["training_episode_count"] != declared.get("training_episodes")
        or counts["validation_episode_count"]
        != declared.get("temporal_validation_episodes")
        or counts["included_patient_count"] != declared.get("included_patients")
    ):
        raise PreflightBlocked("Stage 1 fold count mismatch")
    return frame, dict(manifest), observed_sha


def _load_stage12(settings: SmokeSettings) -> tuple[pd.DataFrame, str]:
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
    original_manifest = p2_audit.DEFAULT_SEMANTIC_MANIFEST
    try:
        p2_audit.DEFAULT_SEMANTIC_MANIFEST = settings.semantic_manifest_path
        verified_after_load = p2_audit._required_artifact_sha256(
            "stage12", settings.stage12_path
        )
    finally:
        p2_audit.DEFAULT_SEMANTIC_MANIFEST = original_manifest
    if not hmac.compare_digest(expected_sha.lower(), verified_after_load.lower()):
        raise PreflightBlocked("Stage 1 stage12 changed during load")
    frame = add_episode_identity(
        frame,
        patient_col=PATIENT_COLUMN,
        surgery_date_col=SURGERY_DATE_COLUMN,
        context="p3.stage1.stage12",
    )
    if frame["episode_key"].duplicated().any():
        raise PreflightBlocked("Stage 1 source episode key duplicate")
    return frame, expected_sha


def _parse_ct_t(value: object) -> float:
    if pd.isna(value):
        return np.nan
    parsed: list[float] = []
    for token in str(value).split(","):
        try:
            parsed.append(float(token.strip()))
        except ValueError:
            continue
    return max(parsed) if parsed else np.nan


def _numeric_features(frame: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=frame.index)
    for column in FEATURE_COLUMNS:
        if column == "A_CT_T":
            out[column] = frame[column].map(_parse_ct_t)
        else:
            out[column] = pd.to_numeric(frame[column], errors="coerce")
    bt = "E_BT_max_PODpre-op"
    out.loc[~out[bt].between(34.0, 42.0), bt] = np.nan
    return out


def _make_pipeline(
    settings: SmokeSettings,
    *,
    c_value: float,
    class_weight_name: str,
) -> Pipeline:
    if class_weight_name not in CLASS_WEIGHT_NAMES or c_value not in C_VALUES:
        raise PreflightBlocked("Stage 1 model selection invalid")
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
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


def _fit_candidate_across_inner_folds(
    x_all: pd.DataFrame,
    y_all: pd.Series,
    inner_folds: pd.Series,
    patients: pd.Series,
    *,
    settings: SmokeSettings,
    c_value: float,
    class_weight_name: str,
) -> dict[str, float | str]:
    aurocs: list[float] = []
    auprcs: list[float] = []
    for fold in range(settings.n_splits):
        validation_mask = inner_folds.eq(fold)
        train_mask = ~validation_mask
        if not validation_mask.any() or not train_mask.any():
            raise PreflightBlocked("Stage 1 inner fold contract invalid")
        train_patients = set(patients.loc[train_mask])
        validation_patients = set(patients.loc[validation_mask])
        if train_patients & validation_patients:
            raise PreflightBlocked("Stage 1 patient overlap")

        y_train = y_all.loc[train_mask]
        y_validation = y_all.loc[validation_mask]
        if set(y_train.unique()) != {0, 1} or set(y_validation.unique()) != {0, 1}:
            raise PreflightBlocked("Stage 1 class support invalid")
        class_counts = (
            y_train.value_counts().reindex([0, 1], fill_value=0).tolist()
            + y_validation.value_counts().reindex([0, 1], fill_value=0).tolist()
        )
        if any(int(count) < settings.min_cell_count for count in class_counts):
            raise PreflightBlocked("Stage 1 privacy class support invalid")

        all_missing = tuple(
            x_all.columns[x_all.loc[train_mask].notna().sum().eq(0)]
        )
        if all_missing:
            raise Stage1AllMissingFeatureBlocked(all_missing)
        pipeline = _make_pipeline(
            settings,
            c_value=c_value,
            class_weight_name=class_weight_name,
        )
        with warnings.catch_warnings(record=True) as captured_warnings:
            warnings.simplefilter("always")
            pipeline.fit(
                x_all.loc[train_mask, list(FEATURE_COLUMNS)], y_train
            )
            probability = pipeline.predict_proba(
                x_all.loc[validation_mask, list(FEATURE_COLUMNS)]
            )[:, 1]
        if any(
            issubclass(item.category, ConvergenceWarning)
            for item in captured_warnings
        ):
            raise PreflightBlocked("Stage 1 training warning")
        if (
            probability.ndim != 1
            or len(probability) != int(validation_mask.sum())
            or not np.isfinite(probability).all()
            or ((probability < 0.0) | (probability > 1.0)).any()
        ):
            raise PreflightBlocked("Stage 1 prediction invalid")
        auroc = float(roc_auc_score(y_validation, probability))
        auprc = float(average_precision_score(y_validation, probability))
        if not np.isfinite(auroc) or not np.isfinite(auprc):
            raise PreflightBlocked("Stage 1 metric invalid")
        aurocs.append(auroc)
        auprcs.append(auprc)
    if len(aurocs) != settings.n_splits or len(auprcs) != settings.n_splits:
        raise PreflightBlocked("Stage 1 inner fold contract invalid")
    return {
        "c_value": float(c_value),
        "class_weight": (
            None if class_weight_name == "none" else "balanced"
        ),
        "mean_failure_auroc": float(np.mean(aurocs)),
        "std_failure_auroc": float(np.std(aurocs, ddof=0)),
        "mean_failure_auprc": float(np.mean(auprcs)),
        "std_failure_auprc": float(np.std(auprcs, ddof=0)),
    }


def _select_best_candidate(
    candidates: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    if len(candidates) != len(C_VALUES) * len(CLASS_WEIGHT_NAMES):
        raise PreflightBlocked("Stage 1 model selection invalid")

    def rank(item: Mapping[str, Any]) -> tuple[float, float, float, int]:
        try:
            c_value = float(item["c_value"])
            class_weight_value = item["class_weight"]
            class_weight = (
                "none" if class_weight_value is None else str(class_weight_value)
            )
            auroc = float(item["mean_failure_auroc"])
            auprc = float(item["mean_failure_auprc"])
        except (KeyError, TypeError, ValueError) as exc:
            raise PreflightBlocked("Stage 1 model selection invalid") from exc
        if (
            c_value not in C_VALUES
            or class_weight not in CLASS_WEIGHT_NAMES
            or not np.isfinite(auroc)
            or not np.isfinite(auprc)
        ):
            raise PreflightBlocked("Stage 1 model selection invalid")
        return (
            -auroc,
            -auprc,
            c_value,
            0 if class_weight == "none" else 1,
        )

    best = min(candidates, key=rank)
    return {
        "c_value": float(best["c_value"]),
        "class_weight": best["class_weight"],
        "mean_failure_auroc": float(best["mean_failure_auroc"]),
        "mean_failure_auprc": float(best["mean_failure_auprc"]),
    }


def build_smoke_report_from_frames(
    canonical_frame: pd.DataFrame,
    fold_frame: pd.DataFrame,
    stage12_frame: pd.DataFrame,
    *,
    settings: SmokeSettings,
    canonical_artifact_sha: str = "0" * 64,
    fold_artifact_sha: str = "0" * 64,
    stage12_sha: str = "0" * 64,
) -> dict[str, Any]:
    """Select one model through all five inner folds; never touch outer validation."""

    required_canonical = {
        canonical.PROTECTED_EPISODE_KEY,
        canonical.PROTECTED_PATIENT_KEY,
        "index_surgery_date",
        "surgery_group",
        canonical.CANONICAL_LABEL,
        canonical.MODELING_ELIGIBLE,
        "outcome_version",
    }
    if not required_canonical.issubset(canonical_frame.columns):
        raise PreflightBlocked("Stage 1 canonical schema invalid")
    if (
        list(fold_frame.columns) != list(nested.FOLD_COLUMNS)
        or not set(SOURCE_COLUMNS).issubset(stage12_frame.columns)
        or "episode_key" not in stage12_frame.columns
    ):
        raise PreflightBlocked("Stage 1 input schema invalid")

    outer_training = fold_frame.loc[
        fold_frame["outer_role"].eq("training")
    ].copy()
    selected = outer_training[
        [
            canonical.PROTECTED_EPISODE_KEY,
            canonical.PROTECTED_PATIENT_KEY,
            "inner_fold",
        ]
    ].merge(
        canonical_frame[
            [
                canonical.PROTECTED_EPISODE_KEY,
                canonical.PROTECTED_PATIENT_KEY,
                "index_surgery_date",
                "surgery_group",
                canonical.CANONICAL_LABEL,
                canonical.MODELING_ELIGIBLE,
                "outcome_version",
            ]
        ],
        on=[
            canonical.PROTECTED_EPISODE_KEY,
            canonical.PROTECTED_PATIENT_KEY,
        ],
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
        raise PreflightBlocked("Stage 1 canonical selection invalid")

    source = stage12_frame[["episode_key", *SOURCE_FEATURE_COLUMNS]].copy()
    if source["episode_key"].duplicated().any():
        raise PreflightBlocked("Stage 1 source episode key duplicate")
    selected = selected.merge(
        source,
        left_on=canonical.PROTECTED_EPISODE_KEY,
        right_on="episode_key",
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    if not selected["_merge"].eq("both").all():
        raise PreflightBlocked("Stage 1 feature join incomplete")
    selected = selected.drop(columns=["_merge", "episode_key"])
    selected[DERIVED_SURGERY_FEATURE] = selected["surgery_group"].map(
        {"DG_PPG": 0, "TG_PG": 1}
    )
    if selected[DERIVED_SURGERY_FEATURE].isna().any():
        raise PreflightBlocked("Stage 1 surgery feature invalid")

    raw_inner_folds = pd.to_numeric(selected["inner_fold"], errors="coerce")
    if (
        raw_inner_folds.isna().any()
        or not raw_inner_folds.mod(1).eq(0).all()
        or set(raw_inner_folds.astype(int)) != set(range(settings.n_splits))
    ):
        raise PreflightBlocked("Stage 1 inner fold contract invalid")
    inner_folds = raw_inner_folds.astype(int)
    x_all = _numeric_features(selected)
    success_label = selected[canonical.CANONICAL_LABEL].astype(int)
    y_all = (1 - success_label).astype(int)
    if set(y_all.unique()) != {0, 1}:
        raise PreflightBlocked("Stage 1 class support invalid")
    candidate_summaries = [
        _fit_candidate_across_inner_folds(
            x_all,
            y_all,
            inner_folds,
            selected[canonical.PROTECTED_PATIENT_KEY],
            settings=settings,
            c_value=c_value,
            class_weight_name=class_weight_name,
        )
        for c_value in settings.c_values
        for class_weight_name in settings.class_weight_names
    ]
    selected_candidate = _select_best_candidate(candidate_summaries)
    metrics = {
        "selected_mean_failure_auroc": selected_candidate[
            "mean_failure_auroc"
        ],
        "selected_std_failure_auroc": next(
            float(item["std_failure_auroc"])
            for item in candidate_summaries
            if item["c_value"] == selected_candidate["c_value"]
            and item["class_weight"] == selected_candidate["class_weight"]
        ),
        "selected_mean_failure_auprc": selected_candidate[
            "mean_failure_auprc"
        ],
        "selected_std_failure_auprc": next(
            float(item["std_failure_auprc"])
            for item in candidate_summaries
            if item["c_value"] == selected_candidate["c_value"]
            and item["class_weight"] == selected_candidate["class_weight"]
        ),
    }
    if not all(np.isfinite(value) for value in metrics.values()):
        raise PreflightBlocked("Stage 1 metric invalid")

    threshold = settings.min_cell_count
    return {
        "report_version": REPORT_VERSION,
        "status": "PASS",
        "experiment": {
            "version": EXPERIMENT_VERSION,
            "mode": MODE,
            "outcome_version": EXPECTED_OUTCOME_VERSION,
            "positive_class": POSITIVE_CLASS,
            "inner_folds_used": settings.n_splits,
        },
        "integrity": {
            "canonical_manifest_verified": True,
            "fold_manifest_verified": True,
            "stage12_sha256_verified": True,
            "canonical_artifact_sha256": canonical_artifact_sha,
            "fold_artifact_sha256": fold_artifact_sha,
            "stage12_sha256": stage12_sha,
        },
        "cohort": {
            "outer_role_used": "training",
            "outer_temporal_validation_episodes_used": 0,
            "outer_training_episodes": _safe_count(
                int(len(selected)), threshold
            ),
            "outer_training_patients": _safe_count(
                int(selected[canonical.PROTECTED_PATIENT_KEY].nunique()),
                threshold,
            ),
            "inner_fold_count": settings.n_splits,
            "patient_overlap": 0,
            "forbidden_2026_episodes": 0,
        },
        "features": {
            "policy_version": FEATURE_POLICY_VERSION,
            "manifest_sha256": FEATURE_MANIFEST_SHA256,
            "feature_count": len(FEATURE_COLUMNS),
            "preoperative_only": True,
            "identifier_features": 0,
            "outcome_component_features": 0,
            "all_missing_training_features": 0,
            "preprocessing_fit_scope": "inner_training_only",
        },
        "model": {
            "type": "logistic_regression",
            "penalty": "l2",
            "solver": "lbfgs",
            "c_values": list(settings.c_values),
            "class_weights": list(CLASS_WEIGHT_VALUES),
            "n_splits": settings.n_splits,
            "max_iter": settings.max_iter,
            "seed": settings.seed,
        },
        "selection": {
            "primary_metric": settings.primary_selection_metric,
            "tie_break": list(settings.selection_tie_break),
            "evaluated_candidate_count": len(candidate_summaries),
            "evaluated_model_fits": len(candidate_summaries)
            * settings.n_splits,
            "candidate_summaries": candidate_summaries,
            "selected_candidate": selected_candidate,
        },
        "metrics": metrics,
        "execution": {
            "outer_temporal_validation_evaluated": False,
            "model_saved": False,
            "predictions_saved": False,
            "row_level_output": False,
            "training_run": True,
        },
        "privacy": {
            "min_cell_count": threshold,
            "row_level_output": False,
            "identifiers_rendered": False,
            "predictions_saved": False,
        },
    }


def run_smoke(
    config: Mapping[str, Any],
    *,
    stream: TextIO | None = None,
) -> tuple[Path, dict[str, Any]]:
    try:
        settings = validate_smoke_config(config)
        input_paths = (
            settings.stage12_path,
            settings.semantic_manifest_path,
            settings.canonical_artifact_path,
            settings.canonical_manifest_path,
            settings.fold_artifact_path,
            settings.fold_manifest_path,
        )
        p2_audit._validate_output_path(settings.report_path, input_paths)
    except Exception as exc:
        raise Stage1SmokeBlocked(
            "CONFIG_AND_PATH_VALIDATE",
            "CONFIG_OR_OUTPUT_INVALID",
            exception_type=exc.__class__.__name__,
        ) from exc

    try:
        nested_config = _read_toml(settings.nested_fold_config_path)
        nested_settings = nested.validate_nested_fold_config(nested_config)
        canonical_frame, canonical_manifest, canonical_sha, canonical_sidecar_sha = (
            nested.load_verified_canonical_bundle(
                settings.canonical_artifact_path,
                settings.canonical_manifest_path,
                expected_counts=canonical.PRODUCTION_COUNTS,
                expected_outcome_version=EXPECTED_OUTCOME_VERSION,
            )
        )
    except Exception as exc:
        raise Stage1SmokeBlocked(
            "CANONICAL_VERIFY", "CANONICAL_BUNDLE_INVALID",
            exception_type=exc.__class__.__name__,
        ) from exc
    try:
        fold_frame, _fold_manifest, fold_sha = _load_verified_fold_bundle(
            settings,
            nested_settings=nested_settings,
            canonical_frame=canonical_frame,
            canonical_manifest=canonical_manifest,
            canonical_artifact_sha=canonical_sha,
            canonical_sidecar_sha=canonical_sidecar_sha,
        )
    except Exception as exc:
        raise Stage1SmokeBlocked(
            "FOLD_VERIFY", "FOLD_BUNDLE_INVALID",
            exception_type=exc.__class__.__name__,
        ) from exc
    try:
        stage12_frame, stage12_sha = _load_stage12(settings)
    except Exception as exc:
        raise Stage1SmokeBlocked(
            "FEATURE_LOAD", "STAGE12_FEATURE_LOAD_FAILED",
            exception_type=exc.__class__.__name__,
        ) from exc
    try:
        report = build_smoke_report_from_frames(
            canonical_frame,
            fold_frame,
            stage12_frame,
            settings=settings,
            canonical_artifact_sha=canonical_sha,
            fold_artifact_sha=fold_sha,
            stage12_sha=stage12_sha,
        )
    except Exception as exc:
        if isinstance(exc, Stage1AllMissingFeatureBlocked):
            raise Stage1SmokeBlocked(
                "FEATURE_PREPROCESS",
                "ALL_MISSING_TRAINING_FEATURE",
                exception_type=exc.__class__.__name__,
                feature_names=exc.feature_names,
            ) from exc
        mapped = SMOKE_FAILURE_CODES.get(str(exc))
        if mapped is not None:
            failure_stage, blocker_code = mapped
            raise Stage1SmokeBlocked(
                failure_stage,
                blocker_code,
                exception_type=exc.__class__.__name__,
            ) from exc
        raise Stage1SmokeBlocked(
            "INNER_FOLD_SMOKE", "SMOKE_INVARIANT_OR_TRAINING_FAILED",
            exception_type=exc.__class__.__name__,
        ) from exc
    try:
        written = _write_smoke_report(report, settings.report_path)
    except Exception as exc:
        raise Stage1SmokeBlocked(
            "REPORT_WRITE", "SMOKE_REPORT_WRITE_FAILED",
            exception_type=exc.__class__.__name__,
        ) from exc
    metrics = report["metrics"]
    selected_candidate = report["selection"]["selected_candidate"]
    print(
        "[p3.stage1.selection] status=PASS, report_written=1, "
        f"inner_folds={settings.n_splits}, candidates="
        f"{len(settings.c_values) * len(settings.class_weight_names)}, "
        f"selected_C={selected_candidate['c_value']}, "
        f"selected_class_weight={selected_candidate['class_weight']}, "
        f"mean_failure_auroc="
        f"{metrics['selected_mean_failure_auroc']:.4f}, "
        f"mean_failure_auprc="
        f"{metrics['selected_mean_failure_auprc']:.4f}, "
        "outer_temporal_evaluated=0, predictions_saved=0, model_saved=0",
        file=stream,
    )
    return written, report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "V3.1 Stage 1 Logistic Regression inner-five-fold model "
            "selection; outer temporal validation is never evaluated"
        )
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--validate-config-only", action="store_true")
    return parser


def _print_blocked(exc: Stage1SmokeBlocked) -> None:
    feature_diagnostic = (
        ",".join(exc.feature_names) if exc.feature_names else "NONE"
    )
    print(
        "[p3.stage1.smoke] status=BLOCKED, "
        f"failure_stage={exc.stage}, blocker_code={exc.blocker_code}, "
        f"exception_type={exc.exception_type}, "
        f"all_missing_features={feature_diagnostic}, report_written=0, "
        "outer_temporal_evaluated=0, predictions_saved=0, model_saved=0, "
        "row_level_output=0, identifiers_rendered=0"
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config_path = Path(args.config).absolute()
        config = _read_toml(config_path)
        settings = validate_smoke_config(config)
        if args.validate_config_only:
            print(
                "[p3.stage1.selection.config] status=READY, "
                f"outcome_version={EXPECTED_OUTCOME_VERSION}, "
                f"inner_folds={settings.n_splits}, "
                f"candidate_count="
                f"{len(settings.c_values) * len(settings.class_weight_names)}, "
                f"feature_policy_version={FEATURE_POLICY_VERSION}, "
                f"feature_count={len(FEATURE_COLUMNS)}, loader_calls=0, "
                "files_written=0, training_run=0, "
                "outer_temporal_evaluated=0"
            )
            return 0
        run_smoke(config)
        return 0
    except Stage1SmokeBlocked as exc:
        _print_blocked(exc)
        return 2
    except Exception as exc:
        _print_blocked(
            Stage1SmokeBlocked(
                "CONFIG_READ",
                "CONFIG_READ_OR_STRUCTURE_INVALID",
                exception_type=exc.__class__.__name__,
            )
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
