"""Stage 2 structured dynamic GRU development on the locked V3.1 split.

This runner is deliberately development-only.  It consumes the exact canonical
cohort and patient-pure nested folds that were used by the completed Stage 1
experiment, performs five inner-fold GRU development, and writes aggregate
metrics only.  The 2024--2025 temporal partition is never scored, no prediction
or model artifact is saved, and no new split is generated.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import importlib
import json
import math
import os
import random
import secrets
import stat
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence, TextIO

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

import p3_stage2_feature_contract_v3_1 as features


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = (
    PROJECT_ROOT / "configs" / "p3_stage2_structured_dynamic_development_v3_1.toml"
)
EXPECTED_OUTPUT = (
    PROJECT_ROOT
    / "data/processed/.p2_v3_reconciliation/"
    "p3_stage2_structured_dynamic_inner5_v3_1_v2_2512.json"
).absolute()

REPORT_VERSION = "p3_stage2_structured_dynamic_development_v2"
EXPERIMENT_VERSION = "stage2_structured_dynamic_development_v3_1_v2"
OUTCOME_VERSION = "eras_canonical_outcome_v3_1_derived_readmission"
STAGE1_REPORT_SHA256 = (
    "bbe23037833b5bad40cbac4fad5835e12199b672f4f82d4af56726e123a22cc0"
)
EXPECTED_COUNTS = {
    "canonical_episodes": 6857,
    "outer_training_episodes": 5424,
    "outer_training_patients": 5386,
    "temporal_validation_episodes": 941,
    "temporal_validation_patients": 935,
    "excluded_or_temporal_carryover": 492,
    "patient_overlap": 0,
    "forbidden_2026_episodes": 0,
}


class Stage2Blocked(RuntimeError):
    """PHI-safe failure with an allowlisted public code."""

    ALLOWED = {
        "CONFIG_INVALID",
        "STAGE1_REPORT_SHA_MISMATCH",
        "STAGE1_REPORT_CONTRACT_INVALID",
        "CANONICAL_LINEAGE_MISMATCH",
        "FOLD_LINEAGE_MISMATCH",
        "SPLIT_MEMBERSHIP_MISMATCH",
        "FEATURE_MANIFEST_UNRESOLVED",
        "FEATURE_SEMANTICS_UNRESOLVED",
        "FEATURE_DOMAIN_INVALID",
        "TIME_AXIS_CONTRACT_INVALID",
        "FUTURE_FEATURE_PRESENT",
        "OUTCOME_PROXY_FEATURE_PRESENT",
        "INNER_SCOPE_VIOLATION",
        "CLASS_SUPPORT_INVALID",
        "NO_UPDATE_EVENT_PRESENT",
        "CUDA_REQUIRED",
        "TRAINING_FAILED",
        "REPORT_CONTRACT_INVALID",
        "OUTPUT_EXISTS",
        "OUTPUT_PATH_INVALID",
        "PRIVACY_CELL_TOO_SMALL",
        "REPORT_WRITE_FAILED",
    }

    def __init__(self, stage: str, code: str) -> None:
        if code not in self.ALLOWED:
            code = "TRAINING_FAILED"
        super().__init__(code)
        self.stage = stage
        self.code = code


@dataclass(frozen=True)
class Settings:
    stage1_report_path: Path
    stage1_report_sha256: str
    strict_config_path: Path
    stage12_path: Path
    semantic_manifest_path: Path
    canonical_artifact_path: Path
    canonical_manifest_path: Path
    fold_artifact_path: Path
    fold_manifest_path: Path
    nested_fold_config_path: Path
    report_path: Path
    n_splits: int
    seed: int
    batch_size: int
    max_epochs: int
    early_stopping_patience: int
    scheduler_patience: int
    scheduler_factor: float
    learning_rate: float
    weight_decay: float
    gradient_clip_norm: float
    static_hidden_1: int
    static_hidden_2: int
    gru_hidden: int
    gru_layers: int
    fusion_hidden: int
    dropout: float
    require_cuda: bool
    expected_device_contains: str
    min_cell_count: int


def _mapping(value: object, message: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise Stage2Blocked("CONFIG_VALIDATE", "CONFIG_INVALID")
    return value


def _strict_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _resolve(value: object) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise Stage2Blocked("CONFIG_VALIDATE", "CONFIG_INVALID")
    path = Path(value)
    return path.absolute() if path.is_absolute() else (PROJECT_ROOT / path).absolute()


def _valid_hash(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and value != "0" * 64
        and all(character in "0123456789abcdef" for character in value.lower())
    )


def _read_toml(path: Path) -> dict[str, Any]:
    with path.open("rb") as handle:
        value = tomllib.load(handle)
    if not isinstance(value, dict):
        raise Stage2Blocked("CONFIG_READ", "CONFIG_INVALID")
    return value


def _sha256_file(path: Path) -> str:
    target = path.absolute()
    if target.is_symlink() or not target.is_file():
        raise Stage2Blocked("INTEGRITY", "CANONICAL_LINEAGE_MISMATCH")
    digest = hashlib.sha256()
    with target.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _precheck_private_output(target: Path) -> None:
    """Validate the immutable output before any protected input is opened."""

    target = target.absolute()
    parent = target.parent
    if target.is_symlink() or target.exists():
        raise Stage2Blocked("OUTPUT_PRECHECK", "OUTPUT_EXISTS")
    try:
        parent_stat = parent.lstat()
    except OSError as exc:
        raise Stage2Blocked("OUTPUT_PRECHECK", "OUTPUT_PATH_INVALID") from exc
    if stat.S_ISLNK(parent_stat.st_mode) or not stat.S_ISDIR(parent_stat.st_mode):
        raise Stage2Blocked("OUTPUT_PRECHECK", "OUTPUT_PATH_INVALID")
    if os.name == "posix":
        if stat.S_IMODE(parent_stat.st_mode) != 0o700:
            raise Stage2Blocked("OUTPUT_PRECHECK", "OUTPUT_PATH_INVALID")
        if hasattr(os, "getuid") and parent_stat.st_uid != os.getuid():
            raise Stage2Blocked("OUTPUT_PRECHECK", "OUTPUT_PATH_INVALID")


def validate_config(config: Mapping[str, Any]) -> Settings:
    expected_sections = {
        "experiment",
        "stage1_anchor",
        "source",
        "feature_contract",
        "model",
        "training",
        "expected_counts",
        "privacy",
        "output",
    }
    if set(config) != expected_sections:
        raise Stage2Blocked("CONFIG_VALIDATE", "CONFIG_INVALID")
    experiment = _mapping(config["experiment"], "experiment")
    anchor = _mapping(config["stage1_anchor"], "stage1_anchor")
    source = _mapping(config["source"], "source")
    feature = _mapping(config["feature_contract"], "feature_contract")
    model = _mapping(config["model"], "model")
    training = _mapping(config["training"], "training")
    counts = _mapping(config["expected_counts"], "expected_counts")
    privacy = _mapping(config["privacy"], "privacy")
    output = _mapping(config["output"], "output")

    if experiment != {
        "version": EXPERIMENT_VERSION,
        "mode": "inner_5fold_development_lock",
        "outcome_version": OUTCOME_VERSION,
        "positive_class": "failure",
        "prediction_role": "end_of_pod_cumulative_prediction_of_final_eras_outcome",
        "new_split_generated": False,
        "temporal_evaluation": False,
    }:
        raise Stage2Blocked("CONFIG_VALIDATE", "CONFIG_INVALID")
    if (
        set(anchor) != {"report_path", "report_sha256"}
        or anchor.get("report_sha256") != STAGE1_REPORT_SHA256
    ):
        raise Stage2Blocked("CONFIG_VALIDATE", "CONFIG_INVALID")
    expected_source_keys = {
        "strict_stage1_config_path",
        "stage12_path",
        "semantic_manifest_path",
        "canonical_artifact_path",
        "canonical_manifest_path",
        "fold_artifact_path",
        "fold_manifest_path",
        "nested_fold_config_path",
    }
    if set(source) != expected_source_keys:
        raise Stage2Blocked("CONFIG_VALIDATE", "CONFIG_INVALID")
    if feature != {
        "policy_version": features.FEATURE_POLICY_VERSION,
        "manifest_sha256": features.FEATURE_MANIFEST_SHA256,
        "stage1_raw_feature_count": 19,
        "intraoperative_source_feature_count": 4,
        "dynamic_feature_count": 13,
        "time_steps": list(features.TIME_STEPS),
        "dg_ppg_last_input_pod": 4,
        "tg_pg_last_input_pod": 6,
        "observed_mask_channels": False,
        "primary_landmark_confirmed": True,
        "primary_landmark": "last_actual_update_on_or_before_group_cutoff",
    }:
        raise Stage2Blocked("CONFIG_VALIDATE", "CONFIG_INVALID")
    expected_model = {
        "family": "static_encoder_plus_event_gru",
        "static_hidden_1": 64,
        "static_hidden_2": 32,
        "gru_hidden": 64,
        "gru_layers": 2,
        "fusion_hidden": 64,
        "dropout": 0.3,
        "loss": "unweighted_bce_with_logits_episode_mean_over_actual_update_events",
        "class_weight": "none",
    }
    if model != expected_model:
        raise Stage2Blocked("CONFIG_VALIDATE", "CONFIG_INVALID")
    required_training = {
        "n_splits",
        "seed",
        "batch_size",
        "max_epochs",
        "early_stopping_patience",
        "early_stopping_metric",
        "scheduler",
        "scheduler_patience",
        "scheduler_factor",
        "learning_rate",
        "weight_decay",
        "gradient_clip_norm",
        "preprocessing_fit_scope",
        "model_selection_scope",
        "require_cuda",
        "expected_device_contains",
    }
    if set(training) != required_training:
        raise Stage2Blocked("CONFIG_VALIDATE", "CONFIG_INVALID")
    if (
        training.get("n_splits") != 5
        or training.get("seed") != 42
        or training.get("batch_size") != 128
        or training.get("max_epochs") != 100
        or training.get("early_stopping_patience") != 20
        or training.get("early_stopping_metric") != "failure_auroc"
        or training.get("scheduler") != "reduce_lr_on_plateau"
        or training.get("scheduler_patience") != 8
        or float(training.get("scheduler_factor", -1)) != 0.5
        or float(training.get("learning_rate", -1)) != 0.001
        or float(training.get("weight_decay", -1)) != 0.0001
        or float(training.get("gradient_clip_norm", -1)) != 1.0
        or training.get("preprocessing_fit_scope") != "inner_training_only"
        or training.get("model_selection_scope") != "inner_folds_only"
        or training.get("require_cuda") is not True
        or not isinstance(training.get("expected_device_contains"), str)
        or not training["expected_device_contains"]
    ):
        raise Stage2Blocked("CONFIG_VALIDATE", "CONFIG_INVALID")
    if dict(counts) != EXPECTED_COUNTS:
        raise Stage2Blocked("CONFIG_VALIDATE", "CONFIG_INVALID")
    if privacy != {
        "min_cell_count": 10,
        "aggregate_only": True,
        "row_level_output": False,
        "identifiers_rendered": False,
        "predictions_saved": False,
        "models_saved": False,
    }:
        raise Stage2Blocked("CONFIG_VALIDATE", "CONFIG_INVALID")
    if set(output) != {"report_path", "no_overwrite"} or output.get("no_overwrite") is not True:
        raise Stage2Blocked("CONFIG_VALIDATE", "CONFIG_INVALID")

    paths = {name: _resolve(source[name]) for name in expected_source_keys}
    report_path = _resolve(output["report_path"])
    if report_path != EXPECTED_OUTPUT:
        raise Stage2Blocked("CONFIG_VALIDATE", "CONFIG_INVALID")
    try:
        features.validate_feature_contract()
    except features.FeatureContractError as exc:
        raise Stage2Blocked("FEATURE_CONTRACT", "FEATURE_SEMANTICS_UNRESOLVED") from exc
    return Settings(
        stage1_report_path=_resolve(anchor["report_path"]),
        stage1_report_sha256=str(anchor["report_sha256"]),
        strict_config_path=paths["strict_stage1_config_path"],
        stage12_path=paths["stage12_path"],
        semantic_manifest_path=paths["semantic_manifest_path"],
        canonical_artifact_path=paths["canonical_artifact_path"],
        canonical_manifest_path=paths["canonical_manifest_path"],
        fold_artifact_path=paths["fold_artifact_path"],
        fold_manifest_path=paths["fold_manifest_path"],
        nested_fold_config_path=paths["nested_fold_config_path"],
        report_path=report_path,
        n_splits=5,
        seed=42,
        batch_size=128,
        max_epochs=100,
        early_stopping_patience=20,
        scheduler_patience=8,
        scheduler_factor=0.5,
        learning_rate=0.001,
        weight_decay=0.0001,
        gradient_clip_norm=1.0,
        static_hidden_1=64,
        static_hidden_2=32,
        gru_hidden=64,
        gru_layers=2,
        fusion_hidden=64,
        dropout=0.3,
        require_cuda=True,
        expected_device_contains=str(training["expected_device_contains"]),
        min_cell_count=10,
    )


def _shared_modules() -> tuple[Any, Any, Any]:
    strict = importlib.import_module("p3_stage1_logistic_strict")
    temporal = importlib.import_module("p3_stage1_temporal_validation_v2")
    calibration = importlib.import_module("p3_stage1_calibration_lock")
    return strict, temporal, calibration


def _read_stage1_anchor(settings: Settings, temporal: Any) -> tuple[dict[str, Any], str]:
    payload = settings.stage1_report_path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if not hmac.compare_digest(digest, settings.stage1_report_sha256):
        raise Stage2Blocked("STAGE1_ANCHOR", "STAGE1_REPORT_SHA_MISMATCH")
    try:
        report = json.loads(payload.decode("utf-8"))
        temporal.validate_report(report)
    except Exception as exc:
        raise Stage2Blocked("STAGE1_ANCHOR", "STAGE1_REPORT_CONTRACT_INVALID") from exc
    cohort = report.get("cohort", {})
    execution = report.get("execution", {})
    if (
        report.get("status") != "PASS"
        or cohort.get("canonical_eligible_episodes") != 6857
        or cohort.get("outer_training_episodes") != 5424
        or cohort.get("outer_training_patients") != 5386
        or cohort.get("temporal_validation_episodes") != 941
        or cohort.get("temporal_validation_patients") != 935
        or cohort.get("patient_overlap") != 0
        or cohort.get("forbidden_2026_episodes") != 0
        or execution.get("temporal_evaluation_count") != 1
    ):
        raise Stage2Blocked("STAGE1_ANCHOR", "STAGE1_REPORT_CONTRACT_INVALID")
    return report, digest


def _verify_stage1_source_lineage(
    report: Mapping[str, Any], *, strict: Any, temporal: Any, calibration: Any
) -> dict[str, str]:
    integrity = _mapping(report.get("integrity"), "integrity")
    sources = {
        "logistic_strict_code_sha256": Path(strict.__file__).resolve(),
        "calibration_code_sha256": Path(calibration.__file__).resolve(),
        "temporal_code_sha256": Path(temporal.__file__).resolve(),
    }
    observed: dict[str, str] = {}
    for name, path in sources.items():
        expected = integrity.get(name)
        if not _valid_hash(expected):
            raise Stage2Blocked("STAGE1_SOURCE_LINEAGE", "STAGE1_REPORT_CONTRACT_INVALID")
        digest = _sha256_file(path)
        if not hmac.compare_digest(digest, str(expected)):
            raise Stage2Blocked("STAGE1_SOURCE_LINEAGE", "CANONICAL_LINEAGE_MISMATCH")
        observed[name] = digest
    return observed


def _load_stage12(settings: Settings, strict: Any) -> tuple[pd.DataFrame, str, str]:
    manifest_payload = settings.semantic_manifest_path.read_bytes()
    manifest_sha = hashlib.sha256(manifest_payload).hexdigest()
    try:
        manifest = json.loads(manifest_payload.decode("utf-8"))
        stage = manifest["artifacts"]["modality_stage12"]
        expected_sha = stage["sha256"]
    except Exception as exc:
        raise Stage2Blocked("STAGE12_LOAD", "FEATURE_MANIFEST_UNRESOLVED") from exc
    if not _valid_hash(expected_sha):
        raise Stage2Blocked("STAGE12_LOAD", "FEATURE_MANIFEST_UNRESOLVED")
    try:
        frame = strict.p1_audit.load_table(
            settings.stage12_path,
            patient_columns=(strict.PATIENT_COLUMN,),
            expected_sha256=str(expected_sha),
            columns=(
                strict.PATIENT_COLUMN,
                strict.SURGERY_DATE_COLUMN,
                *features.STAGE2_SOURCE_COLUMNS,
            ),
        )
        frame = strict.protected.add_episode_identity(
            frame,
            patient_col=strict.PATIENT_COLUMN,
            surgery_date_col=strict.SURGERY_DATE_COLUMN,
            context="p3.stage2.structured.dynamic.stage12",
        )
    except Exception as exc:
        raise Stage2Blocked("STAGE12_LOAD", "FEATURE_MANIFEST_UNRESOLVED") from exc
    if frame["episode_key"].duplicated().any():
        raise Stage2Blocked("STAGE12_LOAD", "SPLIT_MEMBERSHIP_MISMATCH")
    if _sha256_file(settings.semantic_manifest_path) != manifest_sha:
        raise Stage2Blocked("STAGE12_LOAD", "CANONICAL_LINEAGE_MISMATCH")
    return frame, str(expected_sha), manifest_sha


def _prepare_outer_training(
    canonical_frame: pd.DataFrame,
    fold_frame: pd.DataFrame,
    stage12_frame: pd.DataFrame,
    *,
    strict_settings: Any,
    strict: Any,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    selected, x_preop, y, inner_folds = strict.prepare_inner_training_data(
        canonical_frame,
        fold_frame,
        stage12_frame,
        settings=strict_settings,
    )
    episode_key = strict.canonical.PROTECTED_EPISODE_KEY
    patient_key = strict.canonical.PROTECTED_PATIENT_KEY
    if (
        len(selected) != EXPECTED_COUNTS["outer_training_episodes"]
        or selected[patient_key].nunique() != EXPECTED_COUNTS["outer_training_patients"]
        or set(inner_folds.unique()) != set(range(5))
        or selected[episode_key].duplicated().any()
    ):
        raise Stage2Blocked("OUTER_TRAIN_PREPARE", "SPLIT_MEMBERSHIP_MISMATCH")
    original_episode_order = selected[episode_key].astype("string").tolist()
    group_source = canonical_frame[[episode_key, patient_key, "surgery_group"]].copy()
    selected = selected.merge(
        group_source,
        on=[episode_key, patient_key],
        how="left",
        validate="one_to_one",
    )
    source = stage12_frame[["episode_key", *features.NON_STAGE1_SOURCE_COLUMNS]].copy()
    selected = selected.merge(
        source,
        left_on=episode_key,
        right_on="episode_key",
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    if (
        not selected["_merge"].eq("both").all()
        or not selected["surgery_group"].isin(features.GROUP_LAST_INDEX).all()
        or selected[episode_key].astype("string").tolist() != original_episode_order
    ):
        raise Stage2Blocked("OUTER_TRAIN_PREPARE", "SPLIT_MEMBERSHIP_MISMATCH")
    selected = selected.drop(columns=["_merge", "episode_key"])
    return selected, x_preop, y, inner_folds


def fit_static_state(
    x_preop: pd.DataFrame,
    intraoperative: pd.DataFrame,
    surgery_groups: Sequence[str],
    train_index: np.ndarray,
    *,
    strict: Any,
) -> dict[str, Any]:
    numeric_columns = [*strict.NUMERIC_MODEL_FEATURES, *features.INTRAOPERATIVE_NUMERIC_COLUMNS]
    combined = pd.concat([x_preop.reset_index(drop=True), intraoperative.reset_index(drop=True)], axis=1)
    normalized_groups = np.asarray(tuple(surgery_groups), dtype=object)
    if len(normalized_groups) != len(combined) or not np.isin(
        normalized_groups, tuple(features.GROUP_LAST_INDEX)
    ).all():
        raise Stage2Blocked("STATIC_PREPROCESS", "FEATURE_DOMAIN_INVALID")
    numeric = combined[numeric_columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    train_numeric = numeric[train_index]
    medians = np.nanmedian(train_numeric, axis=0)
    if not np.isfinite(medians).all():
        raise Stage2Blocked("STATIC_PREPROCESS", "FEATURE_DOMAIN_INVALID")
    filled_train = np.where(np.isnan(train_numeric), medians, train_numeric)
    means = filled_train.mean(axis=0)
    scales = filled_train.std(axis=0)
    scales = np.where(scales > 0.0, scales, 1.0)
    categorical_groups = tuple(
        tuple(group) for group in features.INTRAOPERATIVE_CATEGORICAL_GROUPS
    )
    categorical_modes: list[int] = []
    for group in categorical_groups:
        values = combined[list(group)].to_numpy(dtype=float, copy=True)
        missing = np.isnan(values).all(axis=1)
        valid = ~missing
        if np.isnan(values[valid]).any() or not np.isin(values[valid], (0.0, 1.0)).all():
            raise Stage2Blocked("STATIC_PREPROCESS", "FEATURE_DOMAIN_INVALID")
        if np.any(values[valid].sum(axis=1) != 1.0):
            raise Stage2Blocked("STATIC_PREPROCESS", "FEATURE_DOMAIN_INVALID")
        training_valid = valid[train_index]
        if not training_valid.any():
            raise Stage2Blocked("STATIC_PREPROCESS", "FEATURE_DOMAIN_INVALID")
        training_categories = np.argmax(values[train_index][training_valid], axis=1)
        categorical_modes.append(
            int(np.argmax(np.bincount(training_categories, minlength=len(group))))
        )
    return {
        "numeric_columns": tuple(numeric_columns),
        "medians": medians,
        "means": means,
        "scales": scales,
        "eus_column": strict.EUS_N_COLUMN,
        "categorical_groups": categorical_groups,
        "categorical_mode_indices": tuple(categorical_modes),
        "surgery_group_levels": tuple(features.GROUP_LAST_INDEX),
    }


def transform_static(
    x_preop: pd.DataFrame,
    intraoperative: pd.DataFrame,
    surgery_groups: Sequence[str],
    state: Mapping[str, Any],
) -> np.ndarray:
    combined = pd.concat([x_preop.reset_index(drop=True), intraoperative.reset_index(drop=True)], axis=1)
    numeric = combined[list(state["numeric_columns"])].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    filled = np.where(np.isnan(numeric), state["medians"], numeric)
    scaled = (filled - state["means"]) / state["scales"]
    eus = pd.to_numeric(combined[str(state["eus_column"])], errors="coerce").fillna(-1).to_numpy(dtype=int)
    levels = np.asarray([-1, 0, 1, 2, 3], dtype=int)
    if not np.isin(eus, levels).all():
        raise Stage2Blocked("STATIC_PREPROCESS", "FEATURE_DOMAIN_INVALID")
    eus_onehot = (eus[:, None] == levels[None, :]).astype(float)
    categorical_parts: list[np.ndarray] = []
    for group, mode_index in zip(
        state["categorical_groups"], state["categorical_mode_indices"]
    ):
        values = combined[list(group)].to_numpy(dtype=float, copy=True)
        missing = np.isnan(values).all(axis=1)
        valid = ~missing
        if np.isnan(values[valid]).any() or not np.isin(values[valid], (0.0, 1.0)).all():
            raise Stage2Blocked("STATIC_PREPROCESS", "FEATURE_DOMAIN_INVALID")
        if np.any(values[valid].sum(axis=1) != 1.0):
            raise Stage2Blocked("STATIC_PREPROCESS", "FEATURE_DOMAIN_INVALID")
        values[missing] = 0.0
        values[missing, int(mode_index)] = 1.0
        categorical_parts.append(values)
    passthrough = np.concatenate(categorical_parts, axis=1)
    normalized_groups = np.asarray(tuple(surgery_groups), dtype=object)
    group_levels = np.asarray(tuple(state["surgery_group_levels"]), dtype=object)
    if len(normalized_groups) != len(combined) or not np.isin(
        normalized_groups, group_levels
    ).all():
        raise Stage2Blocked("STATIC_PREPROCESS", "FEATURE_DOMAIN_INVALID")
    surgery_group_onehot = (
        normalized_groups[:, None] == group_levels[None, :]
    ).astype(float)
    result = np.concatenate(
        [scaled, eus_onehot, passthrough, surgery_group_onehot], axis=1
    ).astype(np.float32)
    if not np.isfinite(result).all():
        raise Stage2Blocked("STATIC_PREPROCESS", "FEATURE_DOMAIN_INVALID")
    return result


def _metrics(y: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    if set(np.unique(y)) != {0, 1} or len(y) != len(probability):
        raise Stage2Blocked("METRICS", "CLASS_SUPPORT_INVALID")
    if not np.isfinite(probability).all() or np.any((probability < 0) | (probability > 1)):
        raise Stage2Blocked("METRICS", "TRAINING_FAILED")
    return {
        "failure_auroc": float(roc_auc_score(y, probability)),
        "failure_average_precision": float(average_precision_score(y, probability)),
        "brier_score": float(brier_score_loss(y, probability)),
    }


def _set_determinism(seed: int, torch: Any) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _carry_event_predictions_to_pods(
    event_probability: np.ndarray,
    event_pod_indices: np.ndarray,
    event_lengths: np.ndarray,
    groups: Sequence[str],
) -> np.ndarray:
    """Carry the most recent event prediction for reporting only.

    The GRU is evaluated exclusively at actual update events.  This helper does
    not invoke the model or add a loss term: it labels an event prediction as
    available from the *end* of that POD until the next event (or the locked
    group-specific cutoff).  PODs before the first update remain unavailable.
    """

    probability = np.asarray(event_probability, dtype=float)
    pod_indices = np.asarray(event_pod_indices, dtype=np.int64)
    lengths = np.asarray(event_lengths, dtype=np.int64)
    normalized_groups = tuple(str(value) for value in groups)
    if (
        probability.ndim != 2
        or pod_indices.shape != probability.shape
        or lengths.shape != (len(probability),)
        or len(normalized_groups) != len(probability)
    ):
        raise Stage2Blocked("EVENT_REPORT", "TIME_AXIS_CONTRACT_INVALID")
    dense = np.full((len(probability), len(features.TIME_STEPS)), np.nan, dtype=float)
    for row, (length, group) in enumerate(zip(lengths, normalized_groups)):
        if group not in features.GROUP_LAST_INDEX or length < 0 or length > probability.shape[1]:
            raise Stage2Blocked("EVENT_REPORT", "TIME_AXIS_CONTRACT_INVALID")
        if length == 0:
            continue
        cutoff = int(features.GROUP_LAST_INDEX[group])
        event_pods = pod_indices[row, :length]
        event_values = probability[row, :length]
        if (
            np.any(event_pods < 0)
            or np.any(event_pods > cutoff)
            or np.any(np.diff(event_pods) <= 0)
            or not np.isfinite(event_values).all()
            or np.any((event_values < 0.0) | (event_values > 1.0))
        ):
            raise Stage2Blocked("EVENT_REPORT", "TIME_AXIS_CONTRACT_INVALID")
        for event_position, pod in enumerate(event_pods):
            next_pod = (
                int(event_pods[event_position + 1])
                if event_position + 1 < length
                else cutoff + 1
            )
            dense[row, int(pod) : next_pod] = float(event_values[event_position])
    return dense


def _fit_fold(
    x_static: np.ndarray,
    event_values: np.ndarray,
    event_pod_indices: np.ndarray,
    event_lengths: np.ndarray,
    y: np.ndarray,
    groups: Sequence[str],
    train_index: np.ndarray,
    validation_index: np.ndarray,
    *,
    fold: int,
    settings: Settings,
    stream: TextIO | None,
) -> tuple[np.ndarray, dict[str, Any]]:
    try:
        import torch
        from torch import nn
        from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
        from torch.utils.data import DataLoader, TensorDataset
    except Exception as exc:
        raise Stage2Blocked("TORCH_IMPORT", "TRAINING_FAILED") from exc
    if settings.require_cuda and not torch.cuda.is_available():
        raise Stage2Blocked("DEVICE", "CUDA_REQUIRED")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    if settings.expected_device_contains not in device_name:
        raise Stage2Blocked("DEVICE", "CUDA_REQUIRED")
    _set_determinism(settings.seed + fold, torch)

    class Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.static_encoder = nn.Sequential(
                nn.Linear(x_static.shape[1], settings.static_hidden_1),
                nn.ReLU(),
                nn.Dropout(settings.dropout),
                nn.Linear(settings.static_hidden_1, settings.static_hidden_2),
                nn.ReLU(),
            )
            self.gru = nn.GRU(
                input_size=event_values.shape[2],
                hidden_size=settings.gru_hidden,
                num_layers=settings.gru_layers,
                dropout=settings.dropout if settings.gru_layers > 1 else 0.0,
                batch_first=True,
            )
            self.head = nn.Sequential(
                nn.Linear(settings.gru_hidden + settings.static_hidden_2, settings.fusion_hidden),
                nn.ReLU(),
                nn.Dropout(settings.dropout),
                nn.Linear(settings.fusion_hidden, 1),
            )

        def forward(self, static: Any, dynamic: Any, lengths: Any) -> Any:
            static_encoded = self.static_encoder(static)
            packed = pack_padded_sequence(
                dynamic,
                lengths.detach().cpu(),
                batch_first=True,
                enforce_sorted=False,
            )
            packed_sequence, _ = self.gru(packed)
            sequence, _ = pad_packed_sequence(
                packed_sequence,
                batch_first=True,
                total_length=dynamic.shape[1],
            )
            expanded = static_encoded.unsqueeze(1).expand(-1, sequence.shape[1], -1)
            return self.head(torch.cat([sequence, expanded], dim=2)).squeeze(-1)

    event_values = np.asarray(event_values, dtype=np.float32)
    event_pod_indices = np.asarray(event_pod_indices, dtype=np.int64)
    event_lengths = np.asarray(event_lengths, dtype=np.int64)
    if (
        event_values.ndim != 3
        or event_values.shape[1] != len(features.TIME_STEPS)
        or event_values.shape[2] != len(features.DYNAMIC_FEATURES)
        or event_pod_indices.shape != event_values.shape[:2]
        or event_lengths.shape != (len(event_values),)
        or np.any(event_lengths < 0)
        or np.any(event_lengths > event_values.shape[1])
        or not np.isfinite(event_values).all()
    ):
        raise Stage2Blocked("EVENT_TENSOR", "TIME_AXIS_CONTRACT_INVALID")
    active_train_index = train_index[event_lengths[train_index] > 0]
    if not len(active_train_index) or set(y[active_train_index]) != {0, 1}:
        raise Stage2Blocked("TRAIN_FOLD", "CLASS_SUPPORT_INVALID")
    train_dataset = TensorDataset(
        torch.from_numpy(x_static[active_train_index]),
        torch.from_numpy(event_values[active_train_index]),
        torch.from_numpy(y[active_train_index].astype(np.float32)),
        torch.from_numpy(event_lengths[active_train_index]),
    )
    generator = torch.Generator()
    generator.manual_seed(settings.seed + fold)
    train_loader = DataLoader(
        train_dataset,
        batch_size=settings.batch_size,
        shuffle=True,
        generator=generator,
        num_workers=0,
        drop_last=False,
    )
    model = Model().to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=settings.learning_rate, weight_decay=settings.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=settings.scheduler_factor,
        patience=settings.scheduler_patience,
    )
    criterion = nn.BCEWithLogitsLoss(reduction="none")
    best_metric = -math.inf
    best_epoch = 0
    best_state: dict[str, Any] | None = None
    epochs_without_improvement = 0

    def predict(indices: np.ndarray) -> np.ndarray:
        result = np.full((len(indices), event_values.shape[1]), np.nan, dtype=float)
        active_position = np.flatnonzero(event_lengths[indices] > 0)
        model.eval()
        with torch.no_grad():
            if not len(active_position):
                return result
            active_indices = indices[active_position]
            logits = model(
                torch.from_numpy(x_static[active_indices]).to(device),
                torch.from_numpy(event_values[active_indices]).to(device),
                torch.from_numpy(event_lengths[active_indices]).to(device),
            )
            values = torch.sigmoid(logits).cpu().numpy().astype(float)
        for local_row, length in enumerate(event_lengths[active_indices]):
            result[active_position[local_row], : int(length)] = values[
                local_row, : int(length)
            ]
        return result

    for epoch in range(1, settings.max_epochs + 1):
        model.train()
        for static_batch, dynamic_batch, y_batch, length_batch in train_loader:
            static_batch = static_batch.to(device)
            dynamic_batch = dynamic_batch.to(device)
            y_batch = y_batch.to(device)
            length_batch = length_batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(static_batch, dynamic_batch, length_batch)
            target = y_batch[:, None].expand_as(logits)
            raw_loss = criterion(logits, target)
            step_index = torch.arange(logits.shape[1], device=device)[None, :]
            valid = step_index < length_batch[:, None]
            episode_loss = (raw_loss * valid).sum(dim=1) / valid.sum(dim=1)
            loss = episode_loss.mean()
            if not torch.isfinite(loss):
                raise Stage2Blocked("TRAIN_FOLD", "TRAINING_FAILED")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), settings.gradient_clip_norm)
            optimizer.step()
        validation_all_steps = predict(validation_index)
        validation_dense = _carry_event_predictions_to_pods(
            validation_all_steps,
            event_pod_indices[validation_index],
            event_lengths[validation_index],
            np.asarray(groups, dtype=object)[validation_index],
        )
        validation_cutoff = np.asarray(
            [features.GROUP_LAST_INDEX[str(value)] for value in np.asarray(groups, dtype=object)[validation_index]],
            dtype=np.int64,
        )
        validation_probability = validation_dense[
            np.arange(len(validation_index)), validation_cutoff
        ]
        validation_available = np.isfinite(validation_probability)
        if set(y[validation_index][validation_available]) != {0, 1}:
            raise Stage2Blocked("INNER_SPLIT", "CLASS_SUPPORT_INVALID")
        validation_metrics = _metrics(
            y[validation_index][validation_available],
            validation_probability[validation_available],
        )
        score = validation_metrics["failure_auroc"]
        scheduler.step(score)
        if score > best_metric + 1e-7:
            best_metric = score
            best_epoch = epoch
            best_state = {
                name: value.detach().cpu().clone() for name, value in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if epoch == 1 or epoch % 10 == 0 or epochs_without_improvement == settings.early_stopping_patience:
            print(
                "[p3.stage2.progress] "
                f"fold={fold}, epoch={epoch}, val_auroc={score:.6f}, "
                f"val_auprc={validation_metrics['failure_average_precision']:.6f}",
                file=stream,
            )
        if epochs_without_improvement >= settings.early_stopping_patience:
            break
    if best_state is None or best_epoch < 1:
        raise Stage2Blocked("TRAIN_FOLD", "TRAINING_FAILED")
    model.load_state_dict(best_state)
    event_probability = predict(validation_index)
    dense_probability = _carry_event_predictions_to_pods(
        event_probability,
        event_pod_indices[validation_index],
        event_lengths[validation_index],
        np.asarray(groups, dtype=object)[validation_index],
    )
    validation_cutoff = np.asarray(
        [features.GROUP_LAST_INDEX[str(value)] for value in np.asarray(groups, dtype=object)[validation_index]],
        dtype=np.int64,
    )
    probability = dense_probability[np.arange(len(validation_index)), validation_cutoff]
    available = np.isfinite(probability)
    metrics = _metrics(y[validation_index][available], probability[available])
    return dense_probability, {
        "inner_fold": fold,
        "best_epoch": best_epoch,
        "training_episodes": int(len(train_index)),
        "validation_episodes": int(len(validation_index)),
        "training_failure_episodes": int(y[train_index].sum()),
        "validation_failure_episodes": int(y[validation_index].sum()),
        "training_update_event_episodes": int(len(active_train_index)),
        "training_no_update_event_episodes": int(len(train_index) - len(active_train_index)),
        "validation_prediction_available_episodes": int(available.sum()),
        "validation_no_update_event_episodes": int(
            (event_lengths[validation_index] == 0).sum()
        ),
        **metrics,
    }


def _runtime() -> dict[str, str | bool]:
    import sklearn
    import torch

    return {
        "python": ".".join(map(str, sys.version_info[:3])),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
    }


def _assert_privacy_counts(
    counts: Sequence[int], *, min_cell_count: int, stage: str
) -> None:
    """Reject every positive exact cell below the configured patient threshold."""

    for value in counts:
        if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, np.integer)
        ):
            raise Stage2Blocked(stage, "REPORT_CONTRACT_INVALID")
        normalized = int(value)
        if normalized < 0 or 0 < normalized < min_cell_count:
            raise Stage2Blocked(stage, "PRIVACY_CELL_TOO_SMALL")


def _build_report(
    *,
    settings: Settings,
    stage1_report: Mapping[str, Any],
    hashes: Mapping[str, str],
    selected: pd.DataFrame,
    y: np.ndarray,
    inner_folds: np.ndarray,
    oof_probability: np.ndarray,
    oof_all_steps: np.ndarray,
    event_pod_indices: np.ndarray,
    event_lengths: np.ndarray,
    fold_summaries: Sequence[Mapping[str, Any]],
    static_dimension: int,
    dynamic_dimension: int,
    strict: Any,
) -> dict[str, Any]:
    patient_key = strict.canonical.PROTECTED_PATIENT_KEY
    final_available = np.isfinite(oof_probability)
    if set(y[final_available]) != {0, 1}:
        raise Stage2Blocked("REPORT_VALIDATE", "CLASS_SUPPORT_INVALID")
    metrics = _metrics(y[final_available], oof_probability[final_available])
    pooled_counts = {
        "eligible_episodes": int(len(y)),
        "prediction_available_episodes": int(final_available.sum()),
        "no_update_event_episodes": int((event_lengths == 0).sum()),
        "failure_episodes": int(y[final_available].sum()),
        "success_episodes": int(final_available.sum() - y[final_available].sum()),
        "patients": int(selected.loc[final_available, patient_key].nunique()),
    }
    _assert_privacy_counts(
        tuple(pooled_counts.values()),
        min_cell_count=settings.min_cell_count,
        stage="POOLED_PRIVACY",
    )
    best_epochs = [int(item["best_epoch"]) for item in fold_summaries]
    for item in fold_summaries:
        training_total = int(item["training_episodes"])
        validation_total = int(item["validation_episodes"])
        training_failure = int(item["training_failure_episodes"])
        validation_failure = int(item["validation_failure_episodes"])
        _assert_privacy_counts(
            (
                training_total,
                validation_total,
                training_failure,
                training_total - training_failure,
                validation_failure,
                validation_total - validation_failure,
                int(item["training_update_event_episodes"]),
                int(item["training_no_update_event_episodes"]),
                int(item["validation_prediction_available_episodes"]),
                int(item["validation_no_update_event_episodes"]),
                int(item["training_patients"]),
                int(item["validation_patients"]),
            ),
            min_cell_count=settings.min_cell_count,
            stage="FOLD_PRIVACY",
        )
    per_time_point: list[dict[str, Any]] = []
    selected_groups = selected["surgery_group"].astype(str).to_numpy()
    for time_index, time_name in enumerate(features.TIME_STEPS):
        group_evaluable = np.asarray(
            [features.GROUP_LAST_INDEX[group] >= time_index for group in selected_groups],
            dtype=bool,
        )
        prediction_available = group_evaluable & np.isfinite(oof_all_steps[:, time_index])
        if set(np.unique(y[prediction_available])) != {0, 1}:
            raise Stage2Blocked("REPORT_VALIDATE", "CLASS_SUPPORT_INVALID")
        values = _metrics(
            y[prediction_available],
            oof_all_steps[prediction_available, time_index],
        )
        counts = {
            "eligible_episodes": int(group_evaluable.sum()),
            "prediction_available_episodes": int(prediction_available.sum()),
            "prediction_unavailable_before_first_update_episodes": int(
                sum(
                    1
                    for row in np.flatnonzero(group_evaluable)
                    if event_lengths[row] == 0
                    or int(event_pod_indices[row, 0]) > time_index
                )
            ),
            "patients": int(selected.loc[prediction_available, patient_key].nunique()),
            "failure_episodes": int(y[prediction_available].sum()),
            "success_episodes": int(
                prediction_available.sum() - y[prediction_available].sum()
            ),
        }
        _assert_privacy_counts(
            tuple(counts.values()),
            min_cell_count=settings.min_cell_count,
            stage="POD_PRIVACY",
        )
        per_time_point.append(
            {
                "time_step": time_name,
                "input_available_through": time_name,
                "label_timing": "end_of_pod",
                "model_invoked_only_if_new_approved_value_arrived": True,
                "between_event_probability": "last_event_prediction_carried_forward_outside_model",
                **counts,
                **values,
            }
        )
    group_specific: list[dict[str, Any]] = []
    for group in features.GROUP_LAST_INDEX:
        group_mask = selected_groups == group
        available = group_mask & final_available
        if set(np.unique(y[available])) != {0, 1}:
            raise Stage2Blocked("REPORT_VALIDATE", "CLASS_SUPPORT_INVALID")
        counts = {
            "eligible_episodes": int(group_mask.sum()),
            "prediction_available_episodes": int(available.sum()),
            "no_update_event_episodes": int(
                (group_mask & (event_lengths == 0)).sum()
            ),
            "patients": int(selected.loc[available, patient_key].nunique()),
            "failure_episodes": int(y[available].sum()),
            "success_episodes": int(available.sum() - y[available].sum()),
        }
        _assert_privacy_counts(
            tuple(counts.values()),
            min_cell_count=settings.min_cell_count,
            stage="GROUP_PRIVACY",
        )
        group_specific.append(
            {
                "surgery_group": group,
                "group_cutoff": features.TIME_STEPS[
                    int(features.GROUP_LAST_INDEX[group])
                ],
                "primary_prediction": "last_actual_update_on_or_before_group_cutoff",
                **counts,
                **_metrics(y[available], oof_probability[available]),
            }
        )
    report = {
        "report_version": REPORT_VERSION,
        "status": "PASS",
        "experiment": {
            "version": EXPERIMENT_VERSION,
            "mode": "inner_5fold_development_lock",
            "outcome_version": OUTCOME_VERSION,
            "positive_class": "failure",
            "model_score": "p_failure",
            "clinical_display_score": "p_success_equals_one_minus_p_failure",
            "prediction_role": "end_of_pod_cumulative_prediction_of_final_eras_outcome",
            "prediction_clock": "end_of_pod_not_intraday_realtime",
            "estimand": "episode_weighted",
        },
        "stage1_anchor": {
            "report_sha256": hashes["stage1_report_sha256"],
            "status": stage1_report["status"],
            "same_canonical_and_split_required": True,
        },
        "integrity": dict(hashes),
        "cohort_and_split": {
            **EXPECTED_COUNTS,
            "observed_outer_training_episodes": int(len(selected)),
            "observed_outer_training_patients": int(selected[patient_key].nunique()),
            "inner_folds": sorted(map(int, np.unique(inner_folds))),
            "new_split_generated": False,
            "temporal_partition_scored": False,
        },
        "feature_manifest": {
            "policy_version": features.FEATURE_POLICY_VERSION,
            "sha256": features.FEATURE_MANIFEST_SHA256,
            "stage1_raw_features": 19,
            "intraoperative_source_features": 4,
            "dynamic_features": list(features.DYNAMIC_FEATURES),
            "time_steps": list(features.TIME_STEPS),
            "dynamic_value_channels": len(features.DYNAMIC_FEATURES),
            "dynamic_observed_mask_channels": 0,
            "mask_used_as_model_input": False,
            "event_sequence": "actual_approved_value_update_pods_only",
            "event_pod_index_is_model_metadata_not_feature_channel": True,
            "missing_value_policy": "causal_forward_fill_then_inner_training_derived_scaling_and_imputation",
            "static_transformed_dimension": static_dimension,
            "static_surgery_group_onehot_columns": list(features.GROUP_LAST_INDEX),
            "stage2_missingness_indicator_columns": [],
            "stage1_eus_missing_category_retained": True,
            "intraoperative_missing_categorical_policy": "inner_training_modal_whole_group_imputation",
            "dynamic_input_dimension": dynamic_dimension,
            "zero_padding_used_only_for_batch_storage": True,
            "packed_variable_length_gru": True,
            "outcome_proxy_features": False,
        },
        "model_and_training": {
            "family": "static_encoder_plus_event_gru",
            "architecture": {
                "static_hidden": [64, 32],
                "gru_hidden": 64,
                "gru_layers": 2,
                "gru_direction": "unidirectional_causal",
                "fusion_hidden": 64,
                "dropout": 0.3,
            },
            "loss": "unweighted_bce_with_logits_episode_mean_over_actual_update_events",
            "label_application": "final_episode_label_applied_only_to_actual_end_of_pod_update_events",
            "between_event_reporting": "carry_last_prediction_outside_model_without_loss_or_forward_call",
            "optimizer": "adam",
            "learning_rate": settings.learning_rate,
            "weight_decay": settings.weight_decay,
            "gradient_clip_norm": settings.gradient_clip_norm,
            "preprocessing_fit_scope": "inner_training_only",
            "selection_scope": "inner_folds_only",
            "best_epoch_policy_for_future_full_refit": "median_of_five_inner_best_epochs",
            "locked_full_refit_epochs": int(np.median(best_epochs)),
        },
        "development_inner_cv": {
            "role": "development_only_not_temporal_performance",
            "folds": list(fold_summaries),
            "pooled_oof": {**pooled_counts, **metrics},
            "final_group_specific_oof": group_specific,
            "cumulative_end_of_pod_oof_by_pod": per_time_point,
            "mean_fold_failure_auroc": float(np.mean([item["failure_auroc"] for item in fold_summaries])),
            "mean_fold_failure_average_precision": float(np.mean([item["failure_average_precision"] for item in fold_summaries])),
            "mean_fold_brier_score": float(np.mean([item["brier_score"] for item in fold_summaries])),
        },
        "runtime": _runtime(),
        "execution": {
            "inner_cv_completed": True,
            "temporal_evaluation_run": False,
            "temporal_retuning": False,
            "predictions_saved": False,
            "models_saved": False,
            "row_level_output": False,
        },
        "privacy": {
            "min_cell_count": settings.min_cell_count,
            "aggregate_only": True,
            "identifiers_rendered": False,
            "dates_rendered": False,
            "predictions_saved": False,
            "models_saved": False,
        },
    }
    validate_report(report)
    return report


def validate_report(report: Mapping[str, Any]) -> None:
    required = {
        "report_version",
        "status",
        "experiment",
        "stage1_anchor",
        "integrity",
        "cohort_and_split",
        "feature_manifest",
        "model_and_training",
        "development_inner_cv",
        "runtime",
        "execution",
        "privacy",
    }
    if set(report) != required or report.get("report_version") != REPORT_VERSION or report.get("status") != "PASS":
        raise Stage2Blocked("REPORT_VALIDATE", "REPORT_CONTRACT_INVALID")
    cohort = _mapping(report["cohort_and_split"], "cohort")
    execution = _mapping(report["execution"], "execution")
    development = _mapping(report["development_inner_cv"], "development")
    feature_manifest = _mapping(report["feature_manifest"], "feature_manifest")
    model_and_training = _mapping(report["model_and_training"], "model_and_training")
    integrity = _mapping(report["integrity"], "integrity")
    folds = development.get("folds")
    pod_results = development.get("cumulative_end_of_pod_oof_by_pod")
    group_results = development.get("final_group_specific_oof")
    if (
        cohort.get("observed_outer_training_episodes") != 5424
        or cohort.get("observed_outer_training_patients") != 5386
        or cohort.get("inner_folds") != [0, 1, 2, 3, 4]
        or cohort.get("new_split_generated") is not False
        or cohort.get("temporal_partition_scored") is not False
        or execution.get("inner_cv_completed") is not True
        or execution.get("temporal_evaluation_run") is not False
        or execution.get("predictions_saved") is not False
        or execution.get("models_saved") is not False
        or not isinstance(folds, list)
        or len(folds) != 5
        or {item.get("inner_fold") for item in folds if isinstance(item, Mapping)} != set(range(5))
        or not isinstance(pod_results, list)
        or len(pod_results) != len(features.TIME_STEPS)
        or [item.get("time_step") for item in pod_results if isinstance(item, Mapping)]
        != list(features.TIME_STEPS)
        or not isinstance(group_results, list)
        or {item.get("surgery_group") for item in group_results if isinstance(item, Mapping)}
        != set(features.GROUP_LAST_INDEX)
        or feature_manifest.get("mask_used_as_model_input") is not False
        or feature_manifest.get("dynamic_observed_mask_channels") != 0
        or feature_manifest.get("packed_variable_length_gru") is not True
        or feature_manifest.get("static_surgery_group_onehot_columns")
        != list(features.GROUP_LAST_INDEX)
        or feature_manifest.get("stage2_missingness_indicator_columns") != []
        or feature_manifest.get("stage1_eus_missing_category_retained") is not True
        or model_and_training.get("loss")
        != "unweighted_bce_with_logits_episode_mean_over_actual_update_events"
        or model_and_training.get("label_application")
        != "final_episode_label_applied_only_to_actual_end_of_pod_update_events"
        or not _valid_hash(integrity.get("feature_contract_code_sha256"))
        or integrity.get("feature_manifest_sha256") != features.FEATURE_MANIFEST_SHA256
    ):
        raise Stage2Blocked("REPORT_VALIDATE", "REPORT_CONTRACT_INVALID")
    for item in folds:
        if not isinstance(item, Mapping):
            raise Stage2Blocked("REPORT_VALIDATE", "REPORT_CONTRACT_INVALID")
        for name in ("failure_auroc", "failure_average_precision", "brier_score"):
            value = item.get(name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise Stage2Blocked("REPORT_VALIDATE", "REPORT_CONTRACT_INVALID")
    for item in [*pod_results, *group_results]:
        if not isinstance(item, Mapping):
            raise Stage2Blocked("REPORT_VALIDATE", "REPORT_CONTRACT_INVALID")
        for name in ("failure_auroc", "failure_average_precision", "brier_score"):
            value = item.get(name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise Stage2Blocked("REPORT_VALIDATE", "REPORT_CONTRACT_INVALID")


def _write_report(report: Mapping[str, Any], target: Path) -> Path:
    """Atomically publish one private, immutable, no-overwrite JSON report."""

    _precheck_private_output(target)
    try:
        payload = (
            json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise Stage2Blocked("REPORT_WRITE", "REPORT_WRITE_FAILED") from exc
    temporary = target.parent / f".{target.name}.{secrets.token_hex(16)}.tmp"
    descriptor: int | None = None
    published = False
    completed = False
    try:
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        descriptor = os.open(temporary, flags, 0o600)
        with os.fdopen(descriptor, "wb", closefd=True) as handle:
            descriptor = None
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, 0o600)
        # A hard-link publication is atomic and, unlike replace(), cannot
        # overwrite a target introduced between precheck and publication.
        os.link(temporary, target, follow_symlinks=False)
        published = True
        os.chmod(target, 0o600)
        if os.name == "posix":
            directory_descriptor = os.open(target.parent, os.O_RDONLY)
            try:
                os.fsync(directory_descriptor)
            finally:
                os.close(directory_descriptor)
        temporary.unlink()
        completed = True
        return target
    except FileExistsError as exc:
        raise Stage2Blocked("REPORT_WRITE", "OUTPUT_EXISTS") from exc
    except Stage2Blocked:
        raise
    except OSError as exc:
        raise Stage2Blocked("REPORT_WRITE", "REPORT_WRITE_FAILED") from exc
    finally:
        if descriptor is not None:
            try:
                os.close(descriptor)
            except OSError:
                pass
        if temporary.exists() or temporary.is_symlink():
            try:
                temporary.unlink()
            except OSError:
                pass
        if published and not completed and target.exists():
            # Defensive rollback for the narrow post-publication/pre-cleanup
            # failure window.  A successful return never enters this branch.
            try:
                target.unlink()
            except OSError:
                pass


def run_development(
    config: Mapping[str, Any], *, config_path: Path, stream: TextIO | None = None
) -> tuple[Path, dict[str, Any]]:
    settings = validate_config(config)
    _precheck_private_output(settings.report_path)
    strict, temporal, calibration = _shared_modules()
    print("[p3.stage2.progress] stage=STAGE1_ANCHOR_VERIFY", file=stream)
    stage1_report, stage1_sha = _read_stage1_anchor(settings, temporal)
    stage1_source_hashes = _verify_stage1_source_lineage(
        stage1_report,
        strict=strict,
        temporal=temporal,
        calibration=calibration,
    )
    strict_config = strict._read_toml(settings.strict_config_path)
    strict_settings = strict.validate_config(strict_config)
    if (
        strict_settings.stage12_path != settings.stage12_path
        or strict_settings.semantic_manifest_path != settings.semantic_manifest_path
        or strict_settings.canonical_artifact_path != settings.canonical_artifact_path
        or strict_settings.canonical_manifest_path != settings.canonical_manifest_path
        or strict_settings.fold_artifact_path != settings.fold_artifact_path
        or strict_settings.fold_manifest_path != settings.fold_manifest_path
        or strict_settings.nested_fold_config_path != settings.nested_fold_config_path
    ):
        raise Stage2Blocked("CONFIG_BIND", "CANONICAL_LINEAGE_MISMATCH")
    nested_config = strict._read_toml(settings.nested_fold_config_path)
    nested_settings = strict.validate_nested_config_exact(nested_config)
    nested_sha = strict.nested._config_sha256(nested_config)
    nested_file_sha = _sha256_file(settings.nested_fold_config_path)

    print("[p3.stage2.progress] stage=CANONICAL_AND_FOLD_LOAD", file=stream)
    canonical_frame, canonical_manifest, canonical_sha, canonical_manifest_sha = (
        strict.nested.load_verified_canonical_bundle(
            settings.canonical_artifact_path,
            settings.canonical_manifest_path,
            expected_counts=strict.canonical.PRODUCTION_COUNTS,
            expected_outcome_version=OUTCOME_VERSION,
        )
    )
    strict._precheck_fold_config_binding(strict_settings, nested_sha)
    fold_frame, fold_manifest, fold_sha, fold_manifest_sha = (
        calibration._load_verified_fold_bundle_with_manifest_digest(
            strict_settings,
            nested_settings=nested_settings,
            canonical_frame=canonical_frame,
            canonical_manifest=canonical_manifest,
            canonical_artifact_sha=canonical_sha,
            canonical_sidecar_sha=canonical_manifest_sha,
        )
    )
    integrity = _mapping(stage1_report.get("integrity"), "integrity")
    observed_lineage = {
        "canonical_artifact_sha256": canonical_sha,
        "canonical_manifest_sha256": canonical_manifest_sha,
        "fold_artifact_sha256": fold_sha,
        "fold_manifest_sha256": fold_manifest_sha,
        "nested_config_sha256": nested_sha,
    }
    if any(integrity.get(name) != value for name, value in observed_lineage.items()):
        raise Stage2Blocked("LINEAGE", "FOLD_LINEAGE_MISMATCH")

    print("[p3.stage2.progress] stage=STAGE12_FEATURE_LOAD", file=stream)
    stage12_frame, stage12_sha, semantic_manifest_sha = _load_stage12(settings, strict)
    if (
        integrity.get("stage12_sha256") != stage12_sha
        or integrity.get("semantic_manifest_sha256") != semantic_manifest_sha
    ):
        raise Stage2Blocked("LINEAGE", "CANONICAL_LINEAGE_MISMATCH")
    selected, x_preop, y_series, inner_series = _prepare_outer_training(
        canonical_frame,
        fold_frame,
        stage12_frame,
        strict_settings=strict_settings,
        strict=strict,
    )
    try:
        intraoperative = features.parse_intraoperative(selected)
    except features.FeatureContractError as exc:
        raise Stage2Blocked(
            "INTRAOPERATIVE_FEATURE_PARSE", "FEATURE_DOMAIN_INVALID"
        ) from exc
    try:
        raw_dynamic = features.build_dynamic_raw(selected)
    except features.FeatureContractError as exc:
        raise Stage2Blocked("DYNAMIC_FEATURE_PARSE", "FEATURE_DOMAIN_INVALID") from exc
    y = y_series.to_numpy(dtype=int)
    inner_folds = inner_series.to_numpy(dtype=int)
    groups = selected["surgery_group"].astype(str).to_numpy()
    if set(y) != {0, 1}:
        raise Stage2Blocked("OUTER_TRAIN", "CLASS_SUPPORT_INVALID")

    print("[p3.stage2.progress] stage=INNER_5FOLD_GRU", file=stream)
    oof = np.full(len(y), np.nan, dtype=float)
    oof_all_steps = np.full((len(y), len(features.TIME_STEPS)), np.nan, dtype=float)
    oof_assignment_count = np.zeros(len(y), dtype=np.int8)
    summaries: list[dict[str, Any]] = []
    static_dimension = 0
    dynamic_dimension = 0
    event_pod_indices_reference: np.ndarray | None = None
    event_lengths_reference: np.ndarray | None = None
    for fold in range(settings.n_splits):
        validation_index = np.flatnonzero(inner_folds == fold)
        train_index = np.flatnonzero(inner_folds != fold)
        if (
            not len(train_index)
            or not len(validation_index)
            or set(y[train_index]) != {0, 1}
            or set(y[validation_index]) != {0, 1}
        ):
            raise Stage2Blocked("INNER_SPLIT", "CLASS_SUPPORT_INVALID")
        static_state = fit_static_state(
            x_preop,
            intraoperative,
            groups,
            train_index,
            strict=strict,
        )
        x_static = transform_static(x_preop, intraoperative, groups, static_state)
        try:
            dynamic_state = features.fit_dynamic_scaler(
                raw_dynamic, train_index, groups
            )
            event_batch = features.transform_dynamic_events(
                raw_dynamic, dynamic_state, groups
            )
        except features.FeatureContractError as exc:
            raise Stage2Blocked("DYNAMIC_PREPROCESS", "FEATURE_DOMAIN_INVALID") from exc
        if np.any(np.asarray(event_batch.lengths) == 0):
            raise Stage2Blocked("DYNAMIC_PREPROCESS", "NO_UPDATE_EVENT_PRESENT")
        static_dimension = int(x_static.shape[1])
        dynamic_dimension = int(event_batch.values.shape[2])
        if event_pod_indices_reference is None:
            event_pod_indices_reference = np.asarray(event_batch.pod_indices).copy()
            event_lengths_reference = np.asarray(event_batch.lengths).copy()
        elif not (
            np.array_equal(event_pod_indices_reference, event_batch.pod_indices)
            and np.array_equal(event_lengths_reference, event_batch.lengths)
        ):
            raise Stage2Blocked("DYNAMIC_PREPROCESS", "TIME_AXIS_CONTRACT_INVALID")
        all_step_probability, summary = _fit_fold(
            x_static,
            event_batch.values,
            event_batch.pod_indices,
            event_batch.lengths,
            y,
            groups,
            train_index,
            validation_index,
            fold=fold,
            settings=settings,
            stream=stream,
        )
        oof_all_steps[validation_index] = all_step_probability
        oof_assignment_count[validation_index] += 1
        cutoff = np.asarray(
            [features.GROUP_LAST_INDEX[str(value)] for value in groups[validation_index]],
            dtype=int,
        )
        oof[validation_index] = all_step_probability[
            np.arange(len(validation_index)), cutoff
        ]
        patient_key = strict.canonical.PROTECTED_PATIENT_KEY
        summary["training_patients"] = int(selected.iloc[train_index][patient_key].nunique())
        summary["validation_patients"] = int(selected.iloc[validation_index][patient_key].nunique())
        summary["training_failure_patients"] = int(
            selected.iloc[train_index][y[train_index] == 1][patient_key].nunique()
        )
        summary["training_success_patients"] = int(
            selected.iloc[train_index][y[train_index] == 0][patient_key].nunique()
        )
        summary["validation_failure_patients"] = int(
            selected.iloc[validation_index][y[validation_index] == 1][patient_key].nunique()
        )
        summary["validation_success_patients"] = int(
            selected.iloc[validation_index][y[validation_index] == 0][patient_key].nunique()
        )
        summaries.append(summary)
        print(
            "[p3.stage2.fold] status=PASS, "
            f"fold={fold}, best_epoch={summary['best_epoch']}, "
            f"auroc={summary['failure_auroc']:.6f}, "
            f"auprc={summary['failure_average_precision']:.6f}, "
            f"brier={summary['brier_score']:.6f}",
            file=stream,
        )
    if not np.all(oof_assignment_count == 1):
        raise Stage2Blocked("INNER_SPLIT", "SPLIT_MEMBERSHIP_MISMATCH")
    if event_pod_indices_reference is None or event_lengths_reference is None:
        raise Stage2Blocked("INNER_SPLIT", "TIME_AXIS_CONTRACT_INVALID")

    code_sha = _sha256_file(Path(__file__))
    config_sha = _sha256_file(config_path)
    feature_contract_code_sha = _sha256_file(Path(features.__file__).resolve())
    hashes = {
        "stage1_report_sha256": stage1_sha,
        **stage1_source_hashes,
        **observed_lineage,
        "stage12_sha256": stage12_sha,
        "semantic_manifest_sha256": semantic_manifest_sha,
        "strict_stage1_config_sha256": _sha256_file(settings.strict_config_path),
        "stage2_code_sha256": code_sha,
        "stage2_config_sha256": config_sha,
        "feature_manifest_sha256": features.FEATURE_MANIFEST_SHA256,
        "feature_contract_code_sha256": feature_contract_code_sha,
    }
    report = _build_report(
        settings=settings,
        stage1_report=stage1_report,
        hashes=hashes,
        selected=selected,
        y=y,
        inner_folds=inner_folds,
        oof_probability=oof,
        oof_all_steps=oof_all_steps,
        event_pod_indices=event_pod_indices_reference,
        event_lengths=event_lengths_reference,
        fold_summaries=summaries,
        static_dimension=static_dimension,
        dynamic_dimension=dynamic_dimension,
        strict=strict,
    )
    for path, expected in (
        (settings.stage1_report_path, stage1_sha),
        (settings.canonical_artifact_path, canonical_sha),
        (settings.canonical_manifest_path, canonical_manifest_sha),
        (settings.fold_artifact_path, fold_sha),
        (settings.fold_manifest_path, fold_manifest_sha),
        (settings.stage12_path, stage12_sha),
        (settings.semantic_manifest_path, semantic_manifest_sha),
        (settings.nested_fold_config_path, nested_file_sha),
        (Path(strict.__file__).resolve(), stage1_source_hashes["logistic_strict_code_sha256"]),
        (Path(calibration.__file__).resolve(), stage1_source_hashes["calibration_code_sha256"]),
        (Path(temporal.__file__).resolve(), stage1_source_hashes["temporal_code_sha256"]),
        (Path(features.__file__).resolve(), feature_contract_code_sha),
        (Path(__file__), code_sha),
        (config_path, config_sha),
    ):
        if not hmac.compare_digest(_sha256_file(path), expected):
            raise Stage2Blocked("FINAL_INTEGRITY", "CANONICAL_LINEAGE_MISMATCH")
    print("[p3.stage2.progress] stage=AGGREGATE_REPORT_WRITE", file=stream)
    written = _write_report(report, settings.report_path)
    pooled = report["development_inner_cv"]["pooled_oof"]
    print(
        "[p3.stage2.development] status=PASS, report_written=1, inner_folds=5, "
        "temporal_evaluation_run=0, predictions_saved=0, models_saved=0",
        file=stream,
    )
    print(
        "[p3.stage2.development.result] "
        f"auroc={pooled['failure_auroc']:.6f}, "
        f"auprc={pooled['failure_average_precision']:.6f}, "
        f"brier={pooled['brier_score']:.6f}, "
        f"locked_full_refit_epochs={report['model_and_training']['locked_full_refit_epochs']}",
        file=stream,
    )
    print(f"[p3.stage2.development.output] report={written}", file=stream)
    return written, report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Stage 2 structured dynamic GRU development on the locked split"
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--validate-config-only", action="store_true")
    return parser


def _print_blocked(exc: Stage2Blocked, stream: TextIO | None = None) -> None:
    print(
        "[p3.stage2.development] status=BLOCKED, "
        f"failure_stage={exc.stage}, blocker_code={exc.code}, "
        "report_written=0, temporal_evaluation_run=0, "
        "row_level_output=0, identifiers_rendered=0",
        file=stream,
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config_path = Path(args.config).absolute()
        config = _read_toml(config_path)
        settings = validate_config(config)
        if args.validate_config_only:
            print(
                "[p3.stage2.development.config] status=READY, "
                f"feature_manifest_sha256={features.FEATURE_MANIFEST_SHA256}, "
                "same_canonical_split=1, inner_folds=5, temporal_evaluation_run=0, "
                "loader_calls=0, files_written=0, training_run=0",
            )
            return 0
        run_development(config, config_path=config_path, stream=sys.stdout)
        return 0
    except Stage2Blocked as exc:
        _print_blocked(exc)
        return 2
    except Exception:
        _print_blocked(Stage2Blocked("INTERNAL", "TRAINING_FAILED"))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
