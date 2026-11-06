"""One-time sealed temporal validation for the locked Stage 2 causal GRU.

This entry point is intentionally separate from Stage 2 development.  It
verifies the immutable development report and its canonical/fold/stage12
lineage, fits the already-selected GRU once on the complete 2016--2023
development partition for exactly 21 epochs, and evaluates the untouched
2024--2025 temporal partition once.  It never saves models, predictions,
identifiers, dates, or row-level output.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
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

import p3_stage2_feature_contract_v3_1 as features
import p3_stage2_structured_dynamic_development_v3_1 as development


# Must be established before the first torch/CUDA import or CUDA context.
CUBLAS_WORKSPACE_CONFIG = ":4096:8"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", CUBLAS_WORKSPACE_CONFIG)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = (
    PROJECT_ROOT
    / "configs/p3_stage2_structured_dynamic_temporal_validation_v3_1.toml"
)
EXPECTED_OUTPUT = (
    PROJECT_ROOT
    / "data/processed/.p2_v3_reconciliation/"
    "p3_stage2_structured_dynamic_temporal_validation_v3_1_2512.json"
).absolute()
ATTEMPT_MARKER_NAME = (
    ".p3_stage2_structured_dynamic_temporal_validation_v3_1_2512.attempt.lock"
)

REPORT_VERSION = "p3_stage2_structured_dynamic_temporal_validation_v1"
EXPERIMENT_VERSION = "stage2_structured_dynamic_temporal_validation_v3_1"
OUTCOME_VERSION = development.OUTCOME_VERSION
DEVELOPMENT_REPORT_SHA256 = (
    "a314171f9dde2b6d364272341f186e381c314a90b782c586e84c454973377799"
)
DEVELOPMENT_CODE_SHA256 = (
    "30782d54a5fa9f29cb2f1cd5cde0f64ad1537cc352c78b1a444cde391ed3d9b6"
)
FEATURE_CODE_SHA256 = (
    "40f70675da0b2fc0b49f2baabe6aca8d40e1c8464c8f541b26f68480806ad1b4"
)
FIXED_EPOCHS = 21
N_BOOTSTRAP = 2000
BOOTSTRAP_SEED = 20260830
MIN_VALID_BOOTSTRAP = 1900
MIN_CELL_COUNT = 10
EXPECTED_COUNTS = dict(development.EXPECTED_COUNTS)
CLINICAL_LANDMARKS = {"DG_PPG": 2, "TG_PG": 3}
TEMPORAL_CODE_HASH_ALGORITHM = "sha256_raw_source_bytes_v1"
EXPECTED_RUNTIME = {
    "python": "3.12.3",
    "numpy": "1.26.4",
    "pandas": "2.2.3",
    "scikit_learn": "1.6.1",
    "torch": "2.12.0.dev20260408+cu128",
    "cuda_available": True,
    "device": "NVIDIA GeForce RTX 5090",
}
METRIC_NAMES = (
    "failure_auroc",
    "failure_average_precision",
    "brier_score",
    "calibration_intercept_in_large",
    "calibration_slope",
)

_EVALUATION_STARTED = False


class Stage2TemporalBlocked(RuntimeError):
    """PHI-safe failure carrying only an allowlisted public code."""

    ALLOWED = {
        "CONFIG_INVALID",
        "OUTPUT_EXISTS",
        "OUTPUT_PATH_INVALID",
        "ATTEMPT_ALREADY_EXISTS",
        "ATTEMPT_WRITE_FAILED",
        "DEVELOPMENT_LOCK_MISMATCH",
        "CANONICAL_LINEAGE_MISMATCH",
        "FOLD_LINEAGE_MISMATCH",
        "STAGE12_LINEAGE_MISMATCH",
        "SPLIT_MEMBERSHIP_MISMATCH",
        "PATIENT_OVERLAP",
        "TEMPORAL_WINDOW_INVALID",
        "FEATURE_DOMAIN_INVALID",
        "TIME_AXIS_CONTRACT_INVALID",
        "CLASS_SUPPORT_INVALID",
        "LANDMARK_PREDICTION_UNAVAILABLE",
        "CUDA_REQUIRED",
        "RUNTIME_LOCK_MISMATCH",
        "TEMPORAL_CODE_LOCK_MISMATCH",
        "TRAINING_FAILED",
        "BOOTSTRAP_FAILED",
        "PRIVACY_CELL_TOO_SMALL",
        "REPORT_CONTRACT_INVALID",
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
    development_report_path: Path
    development_report_sha256: str
    development_config_path: Path
    strict_config_path: Path
    stage12_path: Path
    semantic_manifest_path: Path
    canonical_artifact_path: Path
    canonical_manifest_path: Path
    fold_artifact_path: Path
    fold_manifest_path: Path
    nested_fold_config_path: Path
    report_path: Path
    attempt_marker_name: str
    seed: int
    batch_size: int
    fixed_epochs: int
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
    temporal_code_sha256: str
    expected_python: str
    expected_numpy: str
    expected_pandas: str
    expected_scikit_learn: str
    expected_torch: str
    expected_device_name: str
    bootstrap_replicates: int
    bootstrap_seed: int
    minimum_valid_replicates: int
    min_cell_count: int


def _mapping(value: object) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise Stage2TemporalBlocked("CONFIG_VALIDATE", "CONFIG_INVALID")
    return value


def _resolve(value: object) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise Stage2TemporalBlocked("CONFIG_VALIDATE", "CONFIG_INVALID")
    path = Path(value)
    return path.absolute() if path.is_absolute() else (PROJECT_ROOT / path).absolute()


def _valid_hash(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and value != "0" * 64
        and all(character in "0123456789abcdef" for character in value.lower())
    )


def _sha256_file(path: Path) -> str:
    target = path.absolute()
    if target.is_symlink() or not target.is_file():
        raise Stage2TemporalBlocked("INTEGRITY", "CANONICAL_LINEAGE_MISMATCH")
    digest = hashlib.sha256()
    with target.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_toml_snapshot(path: Path) -> tuple[dict[str, Any], str]:
    payload = path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    try:
        value = tomllib.loads(payload.decode("utf-8"))
    except Exception as exc:
        raise Stage2TemporalBlocked("CONFIG_READ", "CONFIG_INVALID") from exc
    if not isinstance(value, dict):
        raise Stage2TemporalBlocked("CONFIG_READ", "CONFIG_INVALID")
    return value, digest


def validate_config(config: Mapping[str, Any]) -> Settings:
    expected_sections = {
        "experiment",
        "development_anchor",
        "source",
        "feature_contract",
        "model",
        "training",
        "bootstrap",
        "expected_counts",
        "privacy",
        "output",
        "integrity",
        "runtime_lock",
    }
    if set(config) != expected_sections:
        raise Stage2TemporalBlocked("CONFIG_VALIDATE", "CONFIG_INVALID")
    experiment = _mapping(config["experiment"])
    anchor = _mapping(config["development_anchor"])
    source = _mapping(config["source"])
    feature = _mapping(config["feature_contract"])
    model = _mapping(config["model"])
    training = _mapping(config["training"])
    bootstrap = _mapping(config["bootstrap"])
    counts = _mapping(config["expected_counts"])
    privacy = _mapping(config["privacy"])
    output = _mapping(config["output"])
    integrity = _mapping(config["integrity"])
    runtime_lock = _mapping(config["runtime_lock"])

    if experiment != {
        "version": EXPERIMENT_VERSION,
        "mode": "one_time_sealed_temporal_validation",
        "outcome_version": OUTCOME_VERSION,
        "positive_class": "failure",
        "development_window": "2016-01-01_through_2023-12-31",
        "temporal_window": "2024-01-01_through_2025-12-31",
        "temporal_evaluation_count": 1,
        "retuning": False,
    }:
        raise Stage2TemporalBlocked("CONFIG_VALIDATE", "CONFIG_INVALID")
    if anchor != {
        "report_path": anchor.get("report_path"),
        "report_sha256": DEVELOPMENT_REPORT_SHA256,
        "locked_full_refit_epochs": FIXED_EPOCHS,
    }:
        raise Stage2TemporalBlocked("CONFIG_VALIDATE", "CONFIG_INVALID")
    source_names = {
        "development_config_path",
        "strict_stage1_config_path",
        "stage12_path",
        "semantic_manifest_path",
        "canonical_artifact_path",
        "canonical_manifest_path",
        "fold_artifact_path",
        "fold_manifest_path",
        "nested_fold_config_path",
    }
    if set(source) != source_names:
        raise Stage2TemporalBlocked("CONFIG_VALIDATE", "CONFIG_INVALID")
    if feature != {
        "policy_version": features.FEATURE_POLICY_VERSION,
        "manifest_sha256": features.FEATURE_MANIFEST_SHA256,
        "dynamic_feature_count": len(features.DYNAMIC_FEATURES),
        "observed_mask_channels": False,
        "causal_event_gru": True,
        "dg_ppg_full_horizon_pod": 4,
        "tg_pg_full_horizon_pod": 6,
        "dg_ppg_clinical_landmark_pod": 2,
        "tg_pg_clinical_landmark_pod": 3,
        "clinical_landmark_role": "descriptive_aggregate_not_model_selection",
        "clinical_landmark_requires_all_group_episodes": True,
        "zero_update_episode_policy": "hard_fail_consumed_attempt",
    }:
        raise Stage2TemporalBlocked("CONFIG_VALIDATE", "CONFIG_INVALID")
    if model != {
        "family": "static_encoder_plus_event_gru",
        "static_hidden_1": 64,
        "static_hidden_2": 32,
        "gru_hidden": 64,
        "gru_layers": 2,
        "fusion_hidden": 64,
        "dropout": 0.3,
        "loss": "unweighted_bce_with_logits_episode_mean_over_actual_update_events",
        "class_weight": "none",
    }:
        raise Stage2TemporalBlocked("CONFIG_VALIDATE", "CONFIG_INVALID")
    if training != {
        "seed": 42,
        "batch_size": 128,
        "fixed_epochs": FIXED_EPOCHS,
        "early_stopping": False,
        "scheduler": "none_full_refit",
        "learning_rate": 0.001,
        "weight_decay": 0.0001,
        "gradient_clip_norm": 1.0,
        "preprocessing_fit_scope": "full_development_only",
        "model_fit_scope": "full_development_only",
        "temporal_retuning": False,
        "deterministic_algorithms": True,
        "tf32_enabled": False,
        "cublas_workspace_config": CUBLAS_WORKSPACE_CONFIG,
        "require_cuda": True,
        "expected_device_contains": "NVIDIA GeForce RTX 5090",
    }:
        raise Stage2TemporalBlocked("CONFIG_VALIDATE", "CONFIG_INVALID")
    if bootstrap != {
        "unit": "patient_cluster",
        "replicates": N_BOOTSTRAP,
        "seed": BOOTSTRAP_SEED,
        "confidence_level": 0.95,
        "interval": "percentile",
        "rng": "PCG64",
        "quantile_method": "linear",
        "exact_replicates_no_redraw": True,
        "episode_sampling": False,
        "deduplication": False,
        "stratification": False,
        "same_draws_for_all_estimands_and_metrics": True,
        "metric_specific_validity": True,
        "minimum_valid_replicates": MIN_VALID_BOOTSTRAP,
        "model_refit_within_bootstrap": False,
    }:
        raise Stage2TemporalBlocked("CONFIG_VALIDATE", "CONFIG_INVALID")
    if dict(counts) != EXPECTED_COUNTS:
        raise Stage2TemporalBlocked("CONFIG_VALIDATE", "CONFIG_INVALID")
    if privacy != {
        "min_cell_count": MIN_CELL_COUNT,
        "aggregate_only": True,
        "row_level_output": False,
        "identifiers_rendered": False,
        "dates_rendered": False,
        "predictions_saved": False,
        "models_saved": False,
        "complementary_suppression": True,
    }:
        raise Stage2TemporalBlocked("CONFIG_VALIDATE", "CONFIG_INVALID")
    if output != {
        "report_path": output.get("report_path"),
        "attempt_marker_name": ATTEMPT_MARKER_NAME,
        "no_overwrite": True,
        "completed_report_immutable": True,
    }:
        raise Stage2TemporalBlocked("CONFIG_VALIDATE", "CONFIG_INVALID")
    if integrity != {
        "development_code_sha256": DEVELOPMENT_CODE_SHA256,
        "feature_contract_code_sha256": FEATURE_CODE_SHA256,
        "feature_manifest_sha256": features.FEATURE_MANIFEST_SHA256,
        "temporal_code_hash_algorithm": TEMPORAL_CODE_HASH_ALGORITHM,
        "temporal_code_sha256": integrity.get("temporal_code_sha256"),
    } or not _valid_hash(integrity.get("temporal_code_sha256")):
        raise Stage2TemporalBlocked("CONFIG_VALIDATE", "CONFIG_INVALID")
    if runtime_lock != {
        **EXPECTED_RUNTIME,
        "deterministic_cuda_gru_smoke_test": True,
    }:
        raise Stage2TemporalBlocked("CONFIG_VALIDATE", "CONFIG_INVALID")
    try:
        features.validate_feature_contract()
    except Exception as exc:
        raise Stage2TemporalBlocked("FEATURE_CONTRACT", "FEATURE_DOMAIN_INVALID") from exc

    paths = {name: _resolve(source[name]) for name in source_names}
    report_path = _resolve(output["report_path"])
    if report_path != EXPECTED_OUTPUT:
        raise Stage2TemporalBlocked("CONFIG_VALIDATE", "CONFIG_INVALID")
    return Settings(
        development_report_path=_resolve(anchor["report_path"]),
        development_report_sha256=DEVELOPMENT_REPORT_SHA256,
        development_config_path=paths["development_config_path"],
        strict_config_path=paths["strict_stage1_config_path"],
        stage12_path=paths["stage12_path"],
        semantic_manifest_path=paths["semantic_manifest_path"],
        canonical_artifact_path=paths["canonical_artifact_path"],
        canonical_manifest_path=paths["canonical_manifest_path"],
        fold_artifact_path=paths["fold_artifact_path"],
        fold_manifest_path=paths["fold_manifest_path"],
        nested_fold_config_path=paths["nested_fold_config_path"],
        report_path=report_path,
        attempt_marker_name=ATTEMPT_MARKER_NAME,
        seed=42,
        batch_size=128,
        fixed_epochs=FIXED_EPOCHS,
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
        expected_device_contains="NVIDIA GeForce RTX 5090",
        temporal_code_sha256=str(integrity["temporal_code_sha256"]),
        expected_python=str(runtime_lock["python"]),
        expected_numpy=str(runtime_lock["numpy"]),
        expected_pandas=str(runtime_lock["pandas"]),
        expected_scikit_learn=str(runtime_lock["scikit_learn"]),
        expected_torch=str(runtime_lock["torch"]),
        expected_device_name=str(runtime_lock["device"]),
        bootstrap_replicates=N_BOOTSTRAP,
        bootstrap_seed=BOOTSTRAP_SEED,
        minimum_valid_replicates=MIN_VALID_BOOTSTRAP,
        min_cell_count=MIN_CELL_COUNT,
    )


def _precheck_output(settings: Settings) -> None:
    target = settings.report_path.absolute()
    parent = target.parent
    marker = parent / settings.attempt_marker_name
    if target.exists() or target.is_symlink() or marker.exists() or marker.is_symlink():
        raise Stage2TemporalBlocked("OUTPUT_PRECHECK", "OUTPUT_EXISTS")
    try:
        parent_stat = parent.lstat()
    except OSError as exc:
        raise Stage2TemporalBlocked("OUTPUT_PRECHECK", "OUTPUT_PATH_INVALID") from exc
    if stat.S_ISLNK(parent_stat.st_mode) or not stat.S_ISDIR(parent_stat.st_mode):
        raise Stage2TemporalBlocked("OUTPUT_PRECHECK", "OUTPUT_PATH_INVALID")
    if os.name == "posix":
        if stat.S_IMODE(parent_stat.st_mode) != 0o700:
            raise Stage2TemporalBlocked("OUTPUT_PRECHECK", "OUTPUT_PATH_INVALID")
        if hasattr(os, "getuid") and parent_stat.st_uid != os.getuid():
            raise Stage2TemporalBlocked("OUTPUT_PRECHECK", "OUTPUT_PATH_INVALID")


def _open_private_parent(settings: Settings) -> int:
    flags = os.O_RDONLY
    if hasattr(os, "O_DIRECTORY"):
        flags |= os.O_DIRECTORY
    if hasattr(os, "O_CLOEXEC"):
        flags |= os.O_CLOEXEC
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        descriptor = os.open(settings.report_path.parent, flags)
        opened = os.fstat(descriptor)
        if not stat.S_ISDIR(opened.st_mode):
            raise OSError("private output parent is not a directory")
        if os.name == "posix":
            if stat.S_IMODE(opened.st_mode) != 0o700:
                raise OSError("private output parent mode invalid")
            if hasattr(os, "getuid") and opened.st_uid != os.getuid():
                raise OSError("private output parent owner invalid")
        return descriptor
    except OSError as exc:
        raise Stage2TemporalBlocked(
            "OUTPUT_PRECHECK", "OUTPUT_PATH_INVALID"
        ) from exc


def _reserve_attempt(
    settings: Settings,
    config_sha256: str,
    *,
    preseal_locks: Mapping[str, str],
    runtime_lock: Mapping[str, str | bool],
) -> Path:
    global _EVALUATION_STARTED
    marker = settings.report_path.parent / settings.attempt_marker_name
    payload = (
        json.dumps(
            {
                "attempt_version": "p3_stage2_temporal_attempt_v1",
                "status": "EVALUATION_STARTED_IMMUTABLE",
                "config_sha256": config_sha256,
                "preseal_locks": dict(preseal_locks),
                "runtime_lock": dict(runtime_lock),
                "retry_policy": "NO_AUTOMATIC_RETRY_REQUIRES_FORMAL_ADJUDICATION",
            },
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_CLOEXEC"):
        flags |= os.O_CLOEXEC
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    parent_fd = -1
    descriptor = -1
    try:
        if os.name == "nt":
            # Windows cannot open a directory with os.open for dir_fd use;
            # O_EXCL still preserves no-overwrite behavior for local tests.
            descriptor = os.open(marker, flags, 0o600)
        else:
            parent_fd = _open_private_parent(settings)
            # Relative-name creation under the verified, no-follow directory
            # descriptor prevents substitution between precheck and seal.
            descriptor = os.open(
                marker.name, flags, 0o600, dir_fd=parent_fd
            )
        _EVALUATION_STARTED = True
        if hasattr(os, "fchmod"):
            os.fchmod(descriptor, 0o600)
        view = memoryview(payload)
        while view:
            written = os.write(descriptor, view)
            if written <= 0:
                raise OSError("attempt write failed")
            view = view[written:]
        os.fsync(descriptor)
        if parent_fd >= 0:
            os.fsync(parent_fd)
        return marker
    except FileExistsError as exc:
        raise Stage2TemporalBlocked(
            "ATTEMPT_SEAL", "ATTEMPT_ALREADY_EXISTS"
        ) from exc
    except OSError as exc:
        raise Stage2TemporalBlocked("ATTEMPT_SEAL", "ATTEMPT_WRITE_FAILED") from exc
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        if parent_fd >= 0:
            os.close(parent_fd)


def _validate_runtime_device(settings: Settings) -> dict[str, str | bool]:
    """Complete CUDA/device/runtime preflight before consuming the attempt."""

    try:
        import sklearn
        import torch
    except Exception as exc:
        raise Stage2TemporalBlocked(
            "DEVICE_PREFLIGHT", "RUNTIME_LOCK_MISMATCH"
        ) from exc
    available = bool(torch.cuda.is_available())
    device = torch.cuda.get_device_name(0) if available else "CPU"
    if settings.require_cuda and not available:
        raise Stage2TemporalBlocked("DEVICE_PREFLIGHT", "CUDA_REQUIRED")
    observed = {
        "python": ".".join(map(str, sys.version_info[:3])),
        "numpy": str(np.__version__),
        "pandas": str(pd.__version__),
        "scikit_learn": str(sklearn.__version__),
        "torch": str(torch.__version__),
        "cuda_available": available,
        "device": str(device),
    }
    expected = {
        "python": settings.expected_python,
        "numpy": settings.expected_numpy,
        "pandas": settings.expected_pandas,
        "scikit_learn": settings.expected_scikit_learn,
        "torch": settings.expected_torch,
        "cuda_available": True,
        "device": settings.expected_device_name,
    }
    if observed != expected:
        raise Stage2TemporalBlocked(
            "DEVICE_PREFLIGHT", "RUNTIME_LOCK_MISMATCH"
        )
    if device != "NVIDIA GeForce RTX 5090":
        raise Stage2TemporalBlocked("DEVICE_PREFLIGHT", "CUDA_REQUIRED")
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != CUBLAS_WORKSPACE_CONFIG:
        raise Stage2TemporalBlocked("DEVICE_PREFLIGHT", "TRAINING_FAILED")
    development._set_determinism(settings.seed, torch)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if (
        not torch.are_deterministic_algorithms_enabled()
        or torch.backends.cuda.matmul.allow_tf32
        or torch.backends.cudnn.allow_tf32
    ):
        raise Stage2TemporalBlocked(
            "DEVICE_PREFLIGHT", "RUNTIME_LOCK_MISMATCH"
        )
    try:
        def smoke_once() -> tuple[Any, Any]:
            development._set_determinism(settings.seed, torch)
            smoke_device = torch.device("cuda:0")
            smoke_gru = torch.nn.GRU(
                input_size=3, hidden_size=4, num_layers=1, batch_first=True
            ).to(smoke_device)
            smoke_input = (
                torch.arange(24, dtype=torch.float32, device=smoke_device)
                .reshape(2, 4, 3)
                .div(24.0)
            )
            smoke_output, _ = smoke_gru(smoke_input)
            smoke_loss = smoke_output.square().mean()
            if not torch.isfinite(smoke_loss):
                raise RuntimeError("non-finite CUDA GRU smoke loss")
            smoke_loss.backward()
            gradients = torch.cat(
                [parameter.grad.reshape(-1) for parameter in smoke_gru.parameters()]
            )
            if not torch.isfinite(gradients).all():
                raise RuntimeError("non-finite CUDA GRU smoke gradient")
            torch.cuda.synchronize()
            return smoke_output.detach().cpu(), gradients.detach().cpu()

        first_output, first_gradients = smoke_once()
        second_output, second_gradients = smoke_once()
        if not torch.equal(first_output, second_output) or not torch.equal(
            first_gradients, second_gradients
        ):
            raise RuntimeError("CUDA GRU smoke is not bitwise deterministic")
        del first_output, first_gradients, second_output, second_gradients
    except Exception as exc:
        raise Stage2TemporalBlocked(
            "DEVICE_PREFLIGHT", "RUNTIME_LOCK_MISMATCH"
        ) from exc
    development._set_determinism(settings.seed, torch)
    return {
        **observed,
        "deterministic_algorithms": bool(
            torch.are_deterministic_algorithms_enabled()
        ),
        "tf32_enabled": bool(
            torch.backends.cuda.matmul.allow_tf32
            or torch.backends.cudnn.allow_tf32
        ),
        "cublas_workspace_config": str(
            os.environ.get("CUBLAS_WORKSPACE_CONFIG", "")
        ),
        "deterministic_cuda_gru_smoke_test": "PASS",
    }


def _read_development_anchor(settings: Settings) -> tuple[dict[str, Any], str]:
    payload = settings.development_report_path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if not hmac.compare_digest(digest, settings.development_report_sha256):
        raise Stage2TemporalBlocked(
            "DEVELOPMENT_ANCHOR", "DEVELOPMENT_LOCK_MISMATCH"
        )
    try:
        report = json.loads(payload.decode("utf-8"))
        development.validate_report(report)
    except Exception as exc:
        raise Stage2TemporalBlocked(
            "DEVELOPMENT_ANCHOR", "DEVELOPMENT_LOCK_MISMATCH"
        ) from exc
    training = _mapping(report.get("model_and_training"))
    execution = _mapping(report.get("execution"))
    integrity = _mapping(report.get("integrity"))
    if (
        report.get("status") != "PASS"
        or training.get("locked_full_refit_epochs") != FIXED_EPOCHS
        or execution.get("temporal_evaluation_run") is not False
        or integrity.get("feature_manifest_sha256") != features.FEATURE_MANIFEST_SHA256
    ):
        raise Stage2TemporalBlocked(
            "DEVELOPMENT_ANCHOR", "DEVELOPMENT_LOCK_MISMATCH"
        )
    return report, digest


def _validate_observed_cohort_accounting(
    canonical_frame: pd.DataFrame,
    fold_frame: pd.DataFrame,
    *,
    strict: Any,
) -> dict[str, int | bool | str]:
    """Verify the protected canonical/fold partition before feature loading."""

    episode_key = strict.canonical.PROTECTED_EPISODE_KEY
    patient_key = strict.canonical.PROTECTED_PATIENT_KEY
    required_canonical = {episode_key, patient_key, "index_surgery_date"}
    required_fold = {episode_key, patient_key, "outer_role"}
    if (
        not required_canonical.issubset(canonical_frame.columns)
        or not required_fold.issubset(fold_frame.columns)
        or canonical_frame[episode_key].isna().any()
        or canonical_frame[patient_key].isna().any()
        or fold_frame[episode_key].isna().any()
        or fold_frame[patient_key].isna().any()
        or canonical_frame[episode_key].duplicated().any()
        or fold_frame[episode_key].duplicated().any()
        or not fold_frame["outer_role"].isin(
            ["training", "temporal_validation"]
        ).all()
    ):
        raise Stage2TemporalBlocked(
            "COHORT_ACCOUNTING", "SPLIT_MEMBERSHIP_MISMATCH"
        )
    binding = fold_frame[[episode_key, patient_key]].merge(
        canonical_frame[[episode_key, patient_key]],
        on=episode_key,
        how="left",
        validate="one_to_one",
        suffixes=("_fold", "_canonical"),
        indicator=True,
    )
    if (
        not binding["_merge"].eq("both").all()
        or not binding[f"{patient_key}_fold"].eq(
            binding[f"{patient_key}_canonical"]
        ).all()
    ):
        raise Stage2TemporalBlocked(
            "COHORT_ACCOUNTING", "SPLIT_MEMBERSHIP_MISMATCH"
        )
    dates = pd.to_datetime(canonical_frame["index_surgery_date"], errors="coerce")
    forbidden_2026 = int(dates.ge(pd.Timestamp("2026-01-01")).sum())
    training = int(fold_frame["outer_role"].eq("training").sum())
    temporal = int(
        fold_frame["outer_role"].eq("temporal_validation").sum()
    )
    canonical = int(len(canonical_frame))
    excluded = int(canonical - len(fold_frame))
    observed = {
        "canonical_episodes_observed": canonical,
        "outer_training_episodes_observed": training,
        "temporal_validation_episodes_observed": temporal,
        "excluded_or_temporal_carryover_observed": excluded,
        "forbidden_2026_episodes_observed": forbidden_2026,
        "accounting_identity": "6857=5424+941+492",
        "accounting_identity_verified": bool(
            canonical == training + temporal + excluded
        ),
    }
    if (
        dates.isna().any()
        or canonical != EXPECTED_COUNTS["canonical_episodes"]
        or training != EXPECTED_COUNTS["outer_training_episodes"]
        or temporal != EXPECTED_COUNTS["temporal_validation_episodes"]
        or excluded != EXPECTED_COUNTS["excluded_or_temporal_carryover"]
        or forbidden_2026 != EXPECTED_COUNTS["forbidden_2026_episodes"]
        or not observed["accounting_identity_verified"]
    ):
        raise Stage2TemporalBlocked(
            "COHORT_ACCOUNTING", "SPLIT_MEMBERSHIP_MISMATCH"
        )
    return observed


def _prepare_partitions(
    canonical_frame: pd.DataFrame,
    fold_frame: pd.DataFrame,
    stage12_frame: pd.DataFrame,
    *,
    strict_settings: Any,
    strict: Any,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    np.ndarray,
    pd.DataFrame,
    pd.DataFrame,
    np.ndarray,
]:
    train, x_train, y_train_series, _ = development._prepare_outer_training(
        canonical_frame,
        fold_frame,
        stage12_frame,
        strict_settings=strict_settings,
        strict=strict,
    )
    episode_key = strict.canonical.PROTECTED_EPISODE_KEY
    patient_key = strict.canonical.PROTECTED_PATIENT_KEY
    temporal_keys = fold_frame.loc[
        fold_frame["outer_role"].eq("temporal_validation"),
        [episode_key, patient_key],
    ].copy()
    canonical_columns = [
        episode_key,
        patient_key,
        "index_surgery_date",
        "surgery_group",
        "composite_outcome_status",
        strict.canonical.CANONICAL_LABEL,
        strict.canonical.MODELING_ELIGIBLE,
        "outcome_version",
    ]
    temporal = temporal_keys.merge(
        canonical_frame[canonical_columns],
        on=[episode_key, patient_key],
        how="left",
        validate="one_to_one",
    )
    stage12_columns = list(
        dict.fromkeys(
            ["episode_key", *strict.FEATURE_COLUMNS, *features.NON_STAGE1_SOURCE_COLUMNS]
        )
    )
    temporal = temporal.merge(
        stage12_frame[stage12_columns],
        left_on=episode_key,
        right_on="episode_key",
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    if (
        len(train) != EXPECTED_COUNTS["outer_training_episodes"]
        or train[patient_key].nunique()
        != EXPECTED_COUNTS["outer_training_patients"]
        or len(temporal) != EXPECTED_COUNTS["temporal_validation_episodes"]
        or temporal[patient_key].nunique()
        != EXPECTED_COUNTS["temporal_validation_patients"]
        or not temporal["_merge"].eq("both").all()
        or temporal[episode_key].duplicated().any()
        or temporal[strict.canonical.CANONICAL_LABEL].isna().any()
        or not temporal[strict.canonical.CANONICAL_LABEL].isin([0, 1]).all()
        or not temporal[strict.canonical.MODELING_ELIGIBLE].eq(True).all()
        or not temporal["outcome_version"].eq(OUTCOME_VERSION).all()
        or not temporal["surgery_group"].isin(features.GROUP_LAST_INDEX).all()
    ):
        raise Stage2TemporalBlocked(
            "PARTITION_PREPARE", "SPLIT_MEMBERSHIP_MISMATCH"
        )
    dates = pd.to_datetime(temporal["index_surgery_date"], errors="coerce")
    if (
        dates.isna().any()
        or dates.lt(pd.Timestamp("2024-01-01")).any()
        or dates.ge(pd.Timestamp("2026-01-01")).any()
    ):
        raise Stage2TemporalBlocked(
            "PARTITION_PREPARE", "TEMPORAL_WINDOW_INVALID"
        )
    if set(train[patient_key]).intersection(set(temporal[patient_key])):
        raise Stage2TemporalBlocked("PARTITION_PREPARE", "PATIENT_OVERLAP")
    temporal = temporal.drop(columns=["_merge", "episode_key"])
    try:
        x_temporal = strict.strict_numeric_features(temporal)
    except Exception as exc:
        raise Stage2TemporalBlocked(
            "PARTITION_PREPARE", "FEATURE_DOMAIN_INVALID"
        ) from exc
    y_train = y_train_series.to_numpy(dtype=int)
    y_temporal = (
        1 - temporal[strict.canonical.CANONICAL_LABEL].astype(int)
    ).to_numpy(dtype=int)
    if (
        set(y_train) != {0, 1}
        or set(y_temporal) != {0, 1}
        or not np.array_equal(
            y_temporal,
            temporal["composite_outcome_status"].eq("failure").to_numpy(dtype=int),
        )
    ):
        raise Stage2TemporalBlocked("PARTITION_PREPARE", "CLASS_SUPPORT_INVALID")
    return train, x_train, y_train, temporal, x_temporal, y_temporal


def _fit_fixed_epochs(
    train_static: np.ndarray,
    train_events: Any,
    y_train: np.ndarray,
    temporal_static: np.ndarray,
    temporal_events: Any,
    *,
    settings: Settings,
    stream: TextIO | None = None,
) -> np.ndarray:
    """Fit the locked model for exactly 21 epochs without validation feedback."""

    try:
        import torch
        from torch import nn
        from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
        from torch.utils.data import DataLoader, TensorDataset
    except Exception as exc:
        raise Stage2TemporalBlocked("TORCH_IMPORT", "TRAINING_FAILED") from exc
    if settings.require_cuda and not torch.cuda.is_available():
        raise Stage2TemporalBlocked("DEVICE", "CUDA_REQUIRED")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    if settings.expected_device_contains not in device_name:
        raise Stage2TemporalBlocked("DEVICE", "CUDA_REQUIRED")
    development._set_determinism(settings.seed, torch)
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != CUBLAS_WORKSPACE_CONFIG:
        raise Stage2TemporalBlocked("DEVICE", "TRAINING_FAILED")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    train_values = np.asarray(train_events.values, dtype=np.float32)
    train_lengths = np.asarray(train_events.lengths, dtype=np.int64)
    temporal_values = np.asarray(temporal_events.values, dtype=np.float32)
    temporal_lengths = np.asarray(temporal_events.lengths, dtype=np.int64)
    if (
        train_values.ndim != 3
        or temporal_values.ndim != 3
        or train_values.shape[1:] != temporal_values.shape[1:]
        or train_values.shape[2] != len(features.DYNAMIC_FEATURES)
        or np.any(train_lengths <= 0)
        or np.any(temporal_lengths <= 0)
        or not np.isfinite(train_values).all()
        or not np.isfinite(temporal_values).all()
    ):
        raise Stage2TemporalBlocked("EVENT_TENSOR", "TIME_AXIS_CONTRACT_INVALID")

    class Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.static_encoder = nn.Sequential(
                nn.Linear(train_static.shape[1], settings.static_hidden_1),
                nn.ReLU(),
                nn.Dropout(settings.dropout),
                nn.Linear(settings.static_hidden_1, settings.static_hidden_2),
                nn.ReLU(),
            )
            self.gru = nn.GRU(
                input_size=train_values.shape[2],
                hidden_size=settings.gru_hidden,
                num_layers=settings.gru_layers,
                dropout=settings.dropout if settings.gru_layers > 1 else 0.0,
                batch_first=True,
            )
            self.head = nn.Sequential(
                nn.Linear(
                    settings.gru_hidden + settings.static_hidden_2,
                    settings.fusion_hidden,
                ),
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
            packed_output, _ = self.gru(packed)
            sequence, _ = pad_packed_sequence(
                packed_output,
                batch_first=True,
                total_length=dynamic.shape[1],
            )
            expanded = static_encoded.unsqueeze(1).expand(-1, sequence.shape[1], -1)
            return self.head(torch.cat([sequence, expanded], dim=2)).squeeze(-1)

    dataset = TensorDataset(
        torch.from_numpy(np.asarray(train_static, dtype=np.float32)),
        torch.from_numpy(train_values),
        torch.from_numpy(y_train.astype(np.float32)),
        torch.from_numpy(train_lengths),
    )
    generator = torch.Generator()
    generator.manual_seed(settings.seed)
    loader = DataLoader(
        dataset,
        batch_size=settings.batch_size,
        shuffle=True,
        generator=generator,
        num_workers=0,
        drop_last=False,
    )
    model = Model().to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=settings.learning_rate,
        weight_decay=settings.weight_decay,
    )
    criterion = nn.BCEWithLogitsLoss(reduction="none")
    epochs_completed = 0
    for epoch in range(1, settings.fixed_epochs + 1):
        model.train()
        for static_batch, dynamic_batch, target_batch, length_batch in loader:
            static_batch = static_batch.to(device)
            dynamic_batch = dynamic_batch.to(device)
            target_batch = target_batch.to(device)
            length_batch = length_batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(static_batch, dynamic_batch, length_batch)
            target = target_batch[:, None].expand_as(logits)
            raw_loss = criterion(logits, target)
            step_index = torch.arange(logits.shape[1], device=device)[None, :]
            valid = step_index < length_batch[:, None]
            episode_loss = (raw_loss * valid).sum(dim=1) / valid.sum(dim=1)
            loss = episode_loss.mean()
            if not torch.isfinite(loss):
                raise Stage2TemporalBlocked("FULL_REFIT", "TRAINING_FAILED")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), settings.gradient_clip_norm
            )
            optimizer.step()
        epochs_completed = epoch
        if epoch == 1 or epoch % 5 == 0 or epoch == settings.fixed_epochs:
            print(
                f"[p3.stage2.temporal.progress] stage=FULL_DEVELOPMENT_REFIT, epoch={epoch}, total={settings.fixed_epochs}",
                file=stream,
                flush=True,
            )
    if epochs_completed != settings.fixed_epochs:
        raise Stage2TemporalBlocked("FULL_REFIT", "TRAINING_FAILED")

    model.eval()
    with torch.no_grad():
        logits = model(
            torch.from_numpy(np.asarray(temporal_static, dtype=np.float32)).to(device),
            torch.from_numpy(temporal_values).to(device),
            torch.from_numpy(temporal_lengths).to(device),
        )
        values = torch.sigmoid(logits).cpu().numpy().astype(float)
    event_probability = np.full(
        (len(temporal_values), temporal_values.shape[1]), np.nan, dtype=float
    )
    for row, length in enumerate(temporal_lengths):
        event_probability[row, : int(length)] = values[row, : int(length)]
    return event_probability


def _assert_private_counts(values: Sequence[int], *, minimum: int) -> None:
    for value in values:
        if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, np.integer)
        ):
            raise Stage2TemporalBlocked("PRIVACY", "REPORT_CONTRACT_INVALID")
        normalized = int(value)
        if normalized < 0 or 0 < normalized < minimum:
            raise Stage2TemporalBlocked("PRIVACY", "PRIVACY_CELL_TOO_SMALL")


def _assert_nonzero_update_event_estimand(
    train_events: Any, temporal_events: Any
) -> None:
    """The locked estimand excludes no-update fallback predictions."""

    train_lengths = np.asarray(train_events.lengths, dtype=int)
    temporal_lengths = np.asarray(temporal_events.lengths, dtype=int)
    if (
        train_lengths.ndim != 1
        or temporal_lengths.ndim != 1
        or len(train_lengths) == 0
        or len(temporal_lengths) == 0
        or np.any(train_lengths <= 0)
        or np.any(temporal_lengths <= 0)
    ):
        raise Stage2TemporalBlocked(
            "EVENT_ESTIMAND", "TIME_AXIS_CONTRACT_INVALID"
        )


def _extract_probability_estimands(
    dense_probability: np.ndarray,
    groups: Sequence[object],
) -> tuple[np.ndarray, dict[str, dict[str, np.ndarray]]]:
    """Extract the locked pooled endpoint and complete descriptive horizons."""

    dense = np.asarray(dense_probability, dtype=float)
    normalized_groups = np.asarray(groups, dtype=object).astype(str)
    if (
        dense.ndim != 2
        or dense.shape[0] != len(normalized_groups)
        or set(normalized_groups) != {"DG_PPG", "TG_PG"}
        or dense.shape[1] <= max(features.GROUP_LAST_INDEX.values())
    ):
        raise Stage2TemporalBlocked(
            "TEMPORAL_SCORE", "TIME_AXIS_CONTRACT_INVALID"
        )
    full_cutoff = np.asarray(
        [features.GROUP_LAST_INDEX[group] for group in normalized_groups],
        dtype=int,
    )
    full_probability = dense[np.arange(len(dense)), full_cutoff]
    if not np.isfinite(full_probability).all():
        raise Stage2TemporalBlocked(
            "TEMPORAL_SCORE", "TIME_AXIS_CONTRACT_INVALID"
        )
    estimands: dict[str, dict[str, np.ndarray]] = {
        "overall": {
            "mask": np.ones(len(normalized_groups), dtype=bool),
            "probability": full_probability,
        }
    }
    for group in ("DG_PPG", "TG_PG"):
        mask = normalized_groups == group
        landmark = dense[:, CLINICAL_LANDMARKS[group]]
        if not mask.any() or not np.isfinite(landmark[mask]).all():
            raise Stage2TemporalBlocked(
                "TEMPORAL_SCORE", "LANDMARK_PREDICTION_UNAVAILABLE"
            )
        estimands[f"{group}_full"] = {
            "mask": mask,
            "probability": full_probability,
        }
        estimands[f"{group}_landmark"] = {
            "mask": mask,
            "probability": landmark,
        }
    return full_probability, estimands


def _validate_descriptive_patient_support(
    selected_temporal: pd.DataFrame,
    y_temporal: Sequence[int],
    groups: Sequence[object],
    *,
    patient_key: str,
    minimum: int,
) -> None:
    outcome = np.asarray(y_temporal, dtype=int)
    normalized_groups = np.asarray(groups, dtype=object).astype(str)
    patients = selected_temporal[patient_key].to_numpy()
    if not (
        len(outcome) == len(normalized_groups) == len(patients)
    ) or pd.isna(patients).any():
        raise Stage2TemporalBlocked("PRIVACY", "REPORT_CONTRACT_INVALID")
    counts: list[int] = []
    for group in ("DG_PPG", "TG_PG"):
        group_mask = normalized_groups == group
        counts.extend(
            [
                int(len(set(patients[group_mask]))),
                int(len(set(patients[group_mask & (outcome == 0)]))),
                int(len(set(patients[group_mask & (outcome == 1)]))),
            ]
        )
    _assert_private_counts(counts, minimum=minimum)


def patient_cluster_bootstrap_suite(
    y: Sequence[int],
    patient_groups: Sequence[object],
    estimands: Mapping[str, Mapping[str, np.ndarray]],
    *,
    temporal: Any,
    replicates: int,
    seed: int,
    minimum_valid: int,
    stream: TextIO | None = None,
) -> dict[str, dict[str, Any]]:
    """Reuse one PCG64 patient-cluster draw stream for every estimand."""

    outcome = np.asarray(y, dtype=int)
    groups = np.asarray(patient_groups, dtype=object)
    if (
        set(outcome) != {0, 1}
        or len(outcome) != len(groups)
        or pd.isna(groups).any()
        or len(pd.unique(groups)) < 2
        or not estimands
    ):
        raise Stage2TemporalBlocked("BOOTSTRAP", "BOOTSTRAP_FAILED")
    normalized: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    point: dict[str, Mapping[str, float]] = {}
    store: dict[str, dict[str, list[float]]] = {}
    for name, contract in estimands.items():
        mask = np.asarray(contract.get("mask"), dtype=bool)
        score = np.asarray(contract.get("probability"), dtype=float)
        if (
            mask.ndim != 1
            or score.ndim != 1
            or len(mask) != len(outcome)
            or len(score) != len(outcome)
            or not mask.any()
            or not np.isfinite(score[mask]).all()
            or set(outcome[mask]) != {0, 1}
        ):
            raise Stage2TemporalBlocked("BOOTSTRAP", "BOOTSTRAP_FAILED")
        normalized[name] = (mask, score)
        point[name] = temporal._metric_values(outcome[mask], score[mask])
        store[name] = {metric: [] for metric in METRIC_NAMES}
    unique = pd.unique(groups)
    locations = {group: np.flatnonzero(groups == group) for group in unique}
    rng = np.random.Generator(np.random.PCG64(seed))
    for replicate_index in range(replicates):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        indices = np.concatenate([locations[group] for group in sampled])
        for estimand_name, (mask, score) in normalized.items():
            selected = indices[mask[indices]]
            for metric in METRIC_NAMES:
                try:
                    value = temporal._single_metric(
                        metric, outcome[selected], score[selected]
                    )
                except Exception:
                    value = math.nan
                store[estimand_name][metric].append(float(value))
        completed = replicate_index + 1
        if completed % 250 == 0 or completed == replicates:
            print(
                "[p3.stage2.temporal.progress] "
                f"stage=PATIENT_CLUSTER_BOOTSTRAP, completed={completed}, total={replicates}",
                file=stream,
                flush=True,
            )
    return {
        name: {
            metric: temporal._ci(
                point[name][metric], store[name][metric], minimum_valid
            )
            for metric in METRIC_NAMES
        }
        for name in normalized
    }


def patient_cluster_bootstrap(
    y: Sequence[int],
    probability: Sequence[float],
    patient_groups: Sequence[object],
    *,
    temporal: Any,
    replicates: int,
    seed: int,
    minimum_valid: int,
    stream: TextIO | None = None,
) -> dict[str, Any]:
    """Backward-compatible single-estimand wrapper for unit tests."""

    score = np.asarray(probability, dtype=float)
    return patient_cluster_bootstrap_suite(
        y,
        patient_groups,
        {
            "overall": {
                "mask": np.ones(len(score), dtype=bool),
                "probability": score,
            }
        },
        temporal=temporal,
        replicates=replicates,
        seed=seed,
        minimum_valid=minimum_valid,
        stream=stream,
    )["overall"]


def _aggregate_metrics(y: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    return development._metrics(np.asarray(y, dtype=int), np.asarray(probability, dtype=float))


def _build_report(
    *,
    settings: Settings,
    selected_train: pd.DataFrame,
    selected_temporal: pd.DataFrame,
    y_train: np.ndarray,
    y_temporal: np.ndarray,
    dense_probability: np.ndarray,
    bootstrap_results: Mapping[str, Mapping[str, Any]],
    hashes: Mapping[str, str],
    observed_accounting: Mapping[str, int | bool | str],
    runtime_lock: Mapping[str, str | bool],
    static_dimension: int,
    dynamic_dimension: int,
    strict: Any,
) -> dict[str, Any]:
    groups = selected_temporal["surgery_group"].astype(str).to_numpy()
    patient_key = strict.canonical.PROTECTED_PATIENT_KEY
    patients = selected_temporal[patient_key].to_numpy()
    full_probability, probability_estimands = _extract_probability_estimands(
        dense_probability, groups
    )

    cohort_counts = {
        "canonical_episodes": int(
            observed_accounting["canonical_episodes_observed"]
        ),
        "development_episodes": int(len(selected_train)),
        "development_patients": int(selected_train[patient_key].nunique()),
        "temporal_validation_episodes": int(len(selected_temporal)),
        "temporal_validation_patients": int(selected_temporal[patient_key].nunique()),
        "temporal_failure_episodes": int(y_temporal.sum()),
        "temporal_success_episodes": int(len(y_temporal) - y_temporal.sum()),
        "patient_overlap": int(
            len(set(selected_train[patient_key]).intersection(set(patients)))
        ),
        "excluded_or_temporal_carryover_episodes": int(
            observed_accounting[
                "excluded_or_temporal_carryover_observed"
            ]
        ),
        "forbidden_2026_episodes": int(
            observed_accounting["forbidden_2026_episodes_observed"]
        ),
        "observed_accounting": dict(observed_accounting),
    }
    _assert_private_counts(
        [
            cohort_counts["development_patients"],
            cohort_counts["temporal_validation_patients"],
            int(selected_temporal.loc[y_temporal == 1, patient_key].nunique()),
            int(selected_temporal.loc[y_temporal == 0, patient_key].nunique()),
        ],
        minimum=settings.min_cell_count,
    )
    if (
        cohort_counts["development_episodes"]
        != EXPECTED_COUNTS["outer_training_episodes"]
        or cohort_counts["development_patients"]
        != EXPECTED_COUNTS["outer_training_patients"]
        or cohort_counts["temporal_validation_episodes"]
        != EXPECTED_COUNTS["temporal_validation_episodes"]
        or cohort_counts["temporal_validation_patients"]
        != EXPECTED_COUNTS["temporal_validation_patients"]
        or cohort_counts["patient_overlap"] != 0
        or cohort_counts["canonical_episodes"]
        != EXPECTED_COUNTS["canonical_episodes"]
        or cohort_counts["excluded_or_temporal_carryover_episodes"]
        != EXPECTED_COUNTS["excluded_or_temporal_carryover"]
        or cohort_counts["forbidden_2026_episodes"] != 0
    ):
        raise Stage2TemporalBlocked(
            "REPORT_BUILD", "SPLIT_MEMBERSHIP_MISMATCH"
        )

    group_full: dict[str, Any] = {}
    landmarks: dict[str, Any] = {}
    for group in ("DG_PPG", "TG_PG"):
        group_mask = groups == group
        group_y = y_temporal[group_mask]
        group_patients = patients[group_mask]
        group_full_probability = full_probability[group_mask]
        landmark_pod = CLINICAL_LANDMARKS[group]
        landmark_probability = probability_estimands[
            f"{group}_landmark"
        ]["probability"][group_mask]
        landmark_available = np.isfinite(landmark_probability)
        privacy_counts = [
            int(len(set(group_patients))),
            int(len(set(group_patients[group_y == 1]))),
            int(len(set(group_patients[group_y == 0]))),
            int(len(set(group_patients[landmark_available]))),
            int(len(set(group_patients[landmark_available & (group_y == 1)]))),
            int(len(set(group_patients[landmark_available & (group_y == 0)]))),
        ]
        _assert_private_counts(privacy_counts, minimum=settings.min_cell_count)
        if (
            set(group_y) != {0, 1}
            or set(group_y[landmark_available]) != {0, 1}
            or not landmark_available.all()
        ):
            raise Stage2TemporalBlocked("REPORT_BUILD", "CLASS_SUPPORT_INVALID")
        group_full[group] = {
            "full_horizon_pod": int(features.GROUP_LAST_INDEX[group]),
            "role": "descriptive_secondary_not_coprimary",
            "episodes": int(group_mask.sum()),
            "patients": int(len(set(group_patients))),
            "probability": "raw_sigmoid_no_recalibration",
            "performance": dict(bootstrap_results[f"{group}_full"]),
        }
        landmarks[group] = {
            "clinical_landmark_pod": int(landmark_pod),
            "role": "descriptive_secondary_not_coprimary",
            "prediction_available_episodes": int(landmark_available.sum()),
            "prediction_required_episodes": int(group_mask.sum()),
            "prediction_available_patients": int(
                len(set(group_patients[landmark_available]))
            ),
            "prediction_required_patients": int(len(set(group_patients))),
            "probability": "raw_sigmoid_no_recalibration",
            "performance": dict(bootstrap_results[f"{group}_landmark"]),
        }

    report = {
        "report_version": REPORT_VERSION,
        "status": "PASS",
        "experiment": {
            "version": EXPERIMENT_VERSION,
            "mode": "one_time_sealed_temporal_validation",
            "positive_class": "failure",
            "outcome_version": OUTCOME_VERSION,
            "temporal_window": "2024-01-01_through_2025-12-31",
            "retuning": False,
            "primary_estimand": "group_specific_final_horizon_pooled",
            "group_full_horizon_role": "descriptive_secondary_not_coprimary",
            "clinical_landmark_role": "descriptive_secondary_not_coprimary",
            "probability": "raw_sigmoid",
            "recalibration": False,
            "threshold_selection": False,
        },
        "cohort": {
            **cohort_counts,
            "temporal_failure_prevalence": float(np.mean(y_temporal)),
        },
        "model_and_training": {
            "family": "static_encoder_plus_event_gru",
            "causal_unidirectional_event_gru": True,
            "mask_channels_used_as_model_input": False,
            "static_transformed_dimension": int(static_dimension),
            "dynamic_value_dimension": int(dynamic_dimension),
            "development_fit_episodes": int(len(y_train)),
            "development_failure_episodes": int(y_train.sum()),
            "fixed_epochs": settings.fixed_epochs,
            "epochs_completed": settings.fixed_epochs,
            "early_stopping": False,
            "scheduler": "none_full_refit",
            "temporal_retuning": False,
            "deterministic_algorithms": True,
            "cudnn_deterministic": True,
            "cudnn_benchmark": False,
            "tf32_enabled": False,
            "cublas_workspace_config": CUBLAS_WORKSPACE_CONFIG,
            "preprocessing_fit_scope": "full_development_only",
            "zero_update_episode_policy": "hard_fail_consumed_attempt",
            "development_zero_update_episodes": 0,
            "temporal_zero_update_episodes": 0,
        },
        "overall_temporal_performance": dict(bootstrap_results["overall"]),
        "surgery_group_full_horizon": group_full,
        "clinical_landmarks_descriptive": landmarks,
        "bootstrap": {
            "estimand": "episode_weighted",
            "unit": "patient_cluster",
            "replicates_requested": settings.bootstrap_replicates,
            "replicates_completed": settings.bootstrap_replicates,
            "seed": settings.bootstrap_seed,
            "confidence_level": 0.95,
            "interval": "percentile",
            "rng": "PCG64",
            "quantile_method": "linear",
            "exact_replicates_no_redraw": True,
            "all_episodes_with_cluster_multiplicity": True,
            "episode_sampling": False,
            "deduplication": False,
            "stratification": False,
            "same_draws_for_all_estimands_and_metrics": True,
            "metric_specific_validity": True,
            "minimum_valid_replicates": settings.minimum_valid_replicates,
            "model_refit": False,
        },
        "integrity": {**dict(hashes), "all_locks_verified_before_scoring": True},
        "runtime": dict(runtime_lock),
        "execution": {
            "full_development_refit_run": True,
            "temporal_evaluation_count": 1,
            "retuning_run": False,
            "predictions_saved": False,
            "models_saved": False,
            "row_level_output": False,
        },
        "privacy": {
            "min_cell_count": settings.min_cell_count,
            "count_basis": "distinct_patients",
            "aggregate_only": True,
            "complementary_suppression": True,
            "row_level_output": False,
            "identifiers_rendered": False,
            "dates_rendered": False,
            "predictions_saved": False,
            "models_saved": False,
        },
    }
    validate_report(report)
    return report


def _validate_ci_metrics(value: object) -> None:
    block = _mapping(value)
    if set(block) != set(METRIC_NAMES):
        raise Stage2TemporalBlocked("REPORT_VALIDATE", "REPORT_CONTRACT_INVALID")
    for item in block.values():
        if (
            not isinstance(item, Mapping)
            or set(item)
            != {
                "point_estimate",
                "ci_status",
                "valid_replicates",
                "lower_95",
                "upper_95",
            }
            or item.get("ci_status") != "ESTIMATED"
            or not isinstance(item.get("valid_replicates"), int)
            or isinstance(item.get("valid_replicates"), bool)
            or int(item["valid_replicates"]) < MIN_VALID_BOOTSTRAP
            or int(item["valid_replicates"]) > N_BOOTSTRAP
            or any(
                not isinstance(item.get(name), (int, float))
                or isinstance(item.get(name), bool)
                or not math.isfinite(float(item[name]))
                for name in ("point_estimate", "lower_95", "upper_95")
            )
        ):
            raise Stage2TemporalBlocked(
                "REPORT_VALIDATE", "REPORT_CONTRACT_INVALID"
            )


def validate_report(report: Mapping[str, Any]) -> None:
    required = {
        "report_version",
        "status",
        "experiment",
        "cohort",
        "model_and_training",
        "overall_temporal_performance",
        "surgery_group_full_horizon",
        "clinical_landmarks_descriptive",
        "bootstrap",
        "integrity",
        "runtime",
        "execution",
        "privacy",
    }
    if (
        set(report) != required
        or report.get("report_version") != REPORT_VERSION
        or report.get("status") != "PASS"
    ):
        raise Stage2TemporalBlocked("REPORT_VALIDATE", "REPORT_CONTRACT_INVALID")
    experiment = _mapping(report["experiment"])
    cohort = _mapping(report["cohort"])
    accounting = _mapping(cohort.get("observed_accounting"))
    model = _mapping(report["model_and_training"])
    execution = _mapping(report["execution"])
    privacy = _mapping(report["privacy"])
    bootstrap = _mapping(report["bootstrap"])
    runtime = _mapping(report["runtime"])
    integrity = _mapping(report["integrity"])
    if experiment != {
        "version": EXPERIMENT_VERSION,
        "mode": "one_time_sealed_temporal_validation",
        "positive_class": "failure",
        "outcome_version": OUTCOME_VERSION,
        "temporal_window": "2024-01-01_through_2025-12-31",
        "retuning": False,
        "primary_estimand": "group_specific_final_horizon_pooled",
        "group_full_horizon_role": "descriptive_secondary_not_coprimary",
        "clinical_landmark_role": "descriptive_secondary_not_coprimary",
        "probability": "raw_sigmoid",
        "recalibration": False,
        "threshold_selection": False,
    }:
        raise Stage2TemporalBlocked("REPORT_VALIDATE", "REPORT_CONTRACT_INVALID")
    if (
        set(cohort)
        != {
            "canonical_episodes",
            "development_episodes",
            "development_patients",
            "temporal_validation_episodes",
            "temporal_validation_patients",
            "temporal_failure_episodes",
            "temporal_success_episodes",
            "patient_overlap",
            "excluded_or_temporal_carryover_episodes",
            "forbidden_2026_episodes",
            "observed_accounting",
            "temporal_failure_prevalence",
        }
        or cohort.get("canonical_episodes") != 6857
        or cohort.get("development_episodes") != 5424
        or cohort.get("development_patients") != 5386
        or cohort.get("temporal_validation_episodes") != 941
        or cohort.get("temporal_validation_patients") != 935
        or cohort.get("excluded_or_temporal_carryover_episodes") != 492
        or cohort.get("patient_overlap") != 0
        or cohort.get("forbidden_2026_episodes") != 0
        or accounting
        != {
            "canonical_episodes_observed": 6857,
            "outer_training_episodes_observed": 5424,
            "temporal_validation_episodes_observed": 941,
            "excluded_or_temporal_carryover_observed": 492,
            "forbidden_2026_episodes_observed": 0,
            "accounting_identity": "6857=5424+941+492",
            "accounting_identity_verified": True,
        }
    ):
        raise Stage2TemporalBlocked("REPORT_VALIDATE", "REPORT_CONTRACT_INVALID")
    if (
        set(model)
        != {
            "family",
            "causal_unidirectional_event_gru",
            "mask_channels_used_as_model_input",
            "static_transformed_dimension",
            "dynamic_value_dimension",
            "development_fit_episodes",
            "development_failure_episodes",
            "fixed_epochs",
            "epochs_completed",
            "early_stopping",
            "scheduler",
            "temporal_retuning",
            "deterministic_algorithms",
            "cudnn_deterministic",
            "cudnn_benchmark",
            "tf32_enabled",
            "cublas_workspace_config",
            "preprocessing_fit_scope",
            "zero_update_episode_policy",
            "development_zero_update_episodes",
            "temporal_zero_update_episodes",
        }
        or model.get("fixed_epochs") != FIXED_EPOCHS
        or model.get("epochs_completed") != FIXED_EPOCHS
        or model.get("early_stopping") is not False
        or model.get("scheduler") != "none_full_refit"
        or model.get("temporal_retuning") is not False
        or model.get("mask_channels_used_as_model_input") is not False
        or model.get("deterministic_algorithms") is not True
        or model.get("cudnn_deterministic") is not True
        or model.get("cudnn_benchmark") is not False
        or model.get("tf32_enabled") is not False
        or model.get("cublas_workspace_config") != CUBLAS_WORKSPACE_CONFIG
        or model.get("zero_update_episode_policy")
        != "hard_fail_consumed_attempt"
        or model.get("development_zero_update_episodes") != 0
        or model.get("temporal_zero_update_episodes") != 0
    ):
        raise Stage2TemporalBlocked("REPORT_VALIDATE", "REPORT_CONTRACT_INVALID")
    if execution != {
        "full_development_refit_run": True,
        "temporal_evaluation_count": 1,
        "retuning_run": False,
        "predictions_saved": False,
        "models_saved": False,
        "row_level_output": False,
    } or privacy != {
        "min_cell_count": MIN_CELL_COUNT,
        "count_basis": "distinct_patients",
        "aggregate_only": True,
        "complementary_suppression": True,
        "row_level_output": False,
        "identifiers_rendered": False,
        "dates_rendered": False,
        "predictions_saved": False,
        "models_saved": False,
    }:
        raise Stage2TemporalBlocked("REPORT_VALIDATE", "REPORT_CONTRACT_INVALID")
    if bootstrap != {
        "estimand": "episode_weighted",
        "unit": "patient_cluster",
        "replicates_requested": N_BOOTSTRAP,
        "replicates_completed": N_BOOTSTRAP,
        "seed": BOOTSTRAP_SEED,
        "confidence_level": 0.95,
        "interval": "percentile",
        "rng": "PCG64",
        "quantile_method": "linear",
        "exact_replicates_no_redraw": True,
        "all_episodes_with_cluster_multiplicity": True,
        "episode_sampling": False,
        "deduplication": False,
        "stratification": False,
        "same_draws_for_all_estimands_and_metrics": True,
        "metric_specific_validity": True,
        "minimum_valid_replicates": MIN_VALID_BOOTSTRAP,
        "model_refit": False,
    }:
        raise Stage2TemporalBlocked("REPORT_VALIDATE", "REPORT_CONTRACT_INVALID")
    expected_runtime = {
        **EXPECTED_RUNTIME,
        "deterministic_algorithms": True,
        "tf32_enabled": False,
        "cublas_workspace_config": CUBLAS_WORKSPACE_CONFIG,
        "deterministic_cuda_gru_smoke_test": "PASS",
    }
    if runtime != expected_runtime:
        raise Stage2TemporalBlocked("REPORT_VALIDATE", "REPORT_CONTRACT_INVALID")
    expected_integrity_keys = {
        "development_report_sha256",
        "development_config_sha256",
        "development_code_sha256",
        "feature_contract_code_sha256",
        "feature_manifest_sha256",
        "canonical_artifact_sha256",
        "canonical_manifest_sha256",
        "fold_artifact_sha256",
        "fold_manifest_sha256",
        "nested_config_sha256",
        "stage12_sha256",
        "semantic_manifest_sha256",
        "nested_config_file_sha256",
        "stage2_temporal_runner_sha256",
        "temporal_config_sha256",
        "strict_stage1_config_sha256",
        "logistic_strict_code_sha256",
        "calibration_code_sha256",
        "stage1_temporal_code_sha256",
        "all_locks_verified_before_scoring",
    }
    if (
        set(integrity) != expected_integrity_keys
        or integrity.get("all_locks_verified_before_scoring") is not True
        or any(
            not _valid_hash(value)
            for key, value in integrity.items()
            if key != "all_locks_verified_before_scoring"
        )
    ):
        raise Stage2TemporalBlocked("REPORT_VALIDATE", "REPORT_CONTRACT_INVALID")
    _validate_ci_metrics(report["overall_temporal_performance"])
    groups = _mapping(report["surgery_group_full_horizon"])
    landmarks = _mapping(report["clinical_landmarks_descriptive"])
    if set(groups) != {"DG_PPG", "TG_PG"} or set(landmarks) != {
        "DG_PPG",
        "TG_PG",
    }:
        raise Stage2TemporalBlocked("REPORT_VALIDATE", "REPORT_CONTRACT_INVALID")
    for group, pod in {"DG_PPG": 4, "TG_PG": 6}.items():
        item = _mapping(groups[group])
        if (
            set(item)
            != {
                "full_horizon_pod",
                "role",
                "episodes",
                "patients",
                "probability",
                "performance",
            }
            or item.get("full_horizon_pod") != pod
            or item.get("role") != "descriptive_secondary_not_coprimary"
            or item.get("probability") != "raw_sigmoid_no_recalibration"
        ):
            raise Stage2TemporalBlocked(
                "REPORT_VALIDATE", "REPORT_CONTRACT_INVALID"
            )
        _validate_ci_metrics(item["performance"])
    for group, pod in CLINICAL_LANDMARKS.items():
        item = _mapping(landmarks[group])
        if (
            set(item)
            != {
                "clinical_landmark_pod",
                "role",
                "prediction_available_episodes",
                "prediction_required_episodes",
                "prediction_available_patients",
                "prediction_required_patients",
                "probability",
                "performance",
            }
            or item.get("clinical_landmark_pod") != pod
            or item.get("role") != "descriptive_secondary_not_coprimary"
            or item.get("probability") != "raw_sigmoid_no_recalibration"
            or item.get("prediction_available_episodes")
            != item.get("prediction_required_episodes")
            or item.get("prediction_available_patients")
            != item.get("prediction_required_patients")
        ):
            raise Stage2TemporalBlocked(
                "REPORT_VALIDATE", "REPORT_CONTRACT_INVALID"
            )
        _validate_ci_metrics(item["performance"])

    forbidden_keys = {
        "episode_key",
        "patient_key",
        "patient_id",
        "환자번호",
        "연구번호",
        "수술번호",
        "index_surgery_date",
        "predictions",
        "model_artifact",
    }

    def visit(value: object) -> None:
        if isinstance(value, Mapping):
            if forbidden_keys.intersection(str(key) for key in value):
                raise Stage2TemporalBlocked(
                    "REPORT_VALIDATE", "REPORT_CONTRACT_INVALID"
                )
            for child in value.values():
                visit(child)
        elif isinstance(value, (list, tuple)):
            for child in value:
                visit(child)

    visit(report)


def _assert_snapshots_unchanged(snapshots: Sequence[tuple[Path, str]]) -> None:
    for path, expected in snapshots:
        if not hmac.compare_digest(_sha256_file(path), expected):
            raise Stage2TemporalBlocked(
                "FINAL_INTEGRITY", "CANONICAL_LINEAGE_MISMATCH"
            )


def run_temporal(
    config: Mapping[str, Any],
    *,
    config_path: Path,
    config_sha256: str,
    stream: TextIO | None = None,
) -> tuple[Path, dict[str, Any]]:
    settings = validate_config(config)
    _precheck_output(settings)
    temporal_code_sha = _sha256_file(Path(__file__).resolve())
    temporal_config_sha = _sha256_file(config_path)
    development_code_sha = _sha256_file(Path(development.__file__).resolve())
    feature_code_sha = _sha256_file(Path(features.__file__).resolve())
    if (
        not hmac.compare_digest(
            temporal_code_sha, settings.temporal_code_sha256
        )
        or not hmac.compare_digest(temporal_config_sha, config_sha256)
    ):
        raise Stage2TemporalBlocked(
            "CODE_LOCK", "TEMPORAL_CODE_LOCK_MISMATCH"
        )
    if (
        development_code_sha != DEVELOPMENT_CODE_SHA256
        or feature_code_sha != FEATURE_CODE_SHA256
    ):
        raise Stage2TemporalBlocked("CODE_LOCK", "DEVELOPMENT_LOCK_MISMATCH")
    development_report, development_report_sha = _read_development_anchor(settings)
    development_config_sha = _sha256_file(settings.development_config_path)
    development_integrity = _mapping(development_report.get("integrity"))
    if development_integrity.get("stage2_config_sha256") != development_config_sha:
        raise Stage2TemporalBlocked("DEVELOPMENT_ANCHOR", "DEVELOPMENT_LOCK_MISMATCH")
    # All imports, code/config contracts, and CUDA/device checks are non-data
    # preflight.  A failure here must not consume the one-time holdout attempt.
    strict, stage1_temporal, calibration = development._shared_modules()
    development.validate_config(development._read_toml(settings.development_config_path))
    raw_stage1_source_hashes = development._verify_stage1_source_lineage(
        development_report,
        strict=strict,
        temporal=stage1_temporal,
        calibration=calibration,
    )
    strict_config = strict._read_toml(settings.strict_config_path)
    strict_config_sha = _sha256_file(settings.strict_config_path)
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
        raise Stage2TemporalBlocked("CONFIG_BIND", "CANONICAL_LINEAGE_MISMATCH")
    nested_config = strict._read_toml(settings.nested_fold_config_path)
    nested_settings = strict.validate_nested_config_exact(nested_config)
    nested_sha = strict.nested._config_sha256(nested_config)
    nested_file_sha = _sha256_file(settings.nested_fold_config_path)
    if (
        development_integrity.get("nested_config_sha256") != nested_sha
        or development_integrity.get("strict_stage1_config_sha256")
        != strict_config_sha
    ):
        raise Stage2TemporalBlocked("CONFIG_BIND", "DEVELOPMENT_LOCK_MISMATCH")
    stage1_source_hashes = {
        "logistic_strict_code_sha256": raw_stage1_source_hashes[
            "logistic_strict_code_sha256"
        ],
        "calibration_code_sha256": raw_stage1_source_hashes[
            "calibration_code_sha256"
        ],
        "stage1_temporal_code_sha256": raw_stage1_source_hashes[
            "temporal_code_sha256"
        ],
    }
    runtime_lock = _validate_runtime_device(settings)
    preseal_locks = {
        "stage2_temporal_runner_sha256": temporal_code_sha,
        "temporal_config_sha256": temporal_config_sha,
        "development_report_sha256": development_report_sha,
        "development_config_sha256": development_config_sha,
        "development_code_sha256": development_code_sha,
        "feature_contract_code_sha256": feature_code_sha,
        "feature_manifest_sha256": features.FEATURE_MANIFEST_SHA256,
        "strict_stage1_config_sha256": strict_config_sha,
        "nested_config_file_sha256": nested_file_sha,
        "nested_config_sha256": nested_sha,
        **stage1_source_hashes,
    }
    preseal_snapshots = (
        (Path(__file__).resolve(), temporal_code_sha),
        (config_path, temporal_config_sha),
        (settings.development_report_path, development_report_sha),
        (settings.development_config_path, development_config_sha),
        (Path(development.__file__).resolve(), development_code_sha),
        (Path(features.__file__).resolve(), feature_code_sha),
        (settings.strict_config_path, strict_config_sha),
        (settings.nested_fold_config_path, nested_file_sha),
        (
            Path(strict.__file__).resolve(),
            stage1_source_hashes["logistic_strict_code_sha256"],
        ),
        (
            Path(calibration.__file__).resolve(),
            stage1_source_hashes["calibration_code_sha256"],
        ),
        (
            Path(stage1_temporal.__file__).resolve(),
            stage1_source_hashes["stage1_temporal_code_sha256"],
        ),
    )

    print(
        "[p3.stage2.temporal.progress] stage=ADJUDICATED_ATTEMPT_SEAL",
        file=stream,
        flush=True,
    )
    _reserve_attempt(
        settings,
        config_sha256,
        preseal_locks=preseal_locks,
        runtime_lock=runtime_lock,
    )

    print(
        "[p3.stage2.temporal.progress] stage=CANONICAL_AND_FOLD_LOAD",
        file=stream,
        flush=True,
    )
    canonical_frame, canonical_manifest, canonical_sha, canonical_manifest_sha = (
        strict.nested.load_verified_canonical_bundle(
            settings.canonical_artifact_path,
            settings.canonical_manifest_path,
            expected_counts=strict.canonical.PRODUCTION_COUNTS,
            expected_outcome_version=OUTCOME_VERSION,
        )
    )
    strict._precheck_fold_config_binding(strict_settings, nested_sha)
    fold_frame, _, fold_sha, fold_manifest_sha = (
        calibration._load_verified_fold_bundle_with_manifest_digest(
            strict_settings,
            nested_settings=nested_settings,
            canonical_frame=canonical_frame,
            canonical_manifest=canonical_manifest,
            canonical_artifact_sha=canonical_sha,
            canonical_sidecar_sha=canonical_manifest_sha,
        )
    )
    observed_lineage = {
        "canonical_artifact_sha256": canonical_sha,
        "canonical_manifest_sha256": canonical_manifest_sha,
        "fold_artifact_sha256": fold_sha,
        "fold_manifest_sha256": fold_manifest_sha,
        "nested_config_sha256": nested_sha,
    }
    if any(
        development_integrity.get(name) != value
        for name, value in observed_lineage.items()
    ):
        raise Stage2TemporalBlocked("LINEAGE", "FOLD_LINEAGE_MISMATCH")
    observed_accounting = _validate_observed_cohort_accounting(
        canonical_frame, fold_frame, strict=strict
    )

    print(
        "[p3.stage2.temporal.progress] stage=STAGE12_FEATURE_LOAD",
        file=stream,
        flush=True,
    )
    stage12_frame, stage12_sha, semantic_manifest_sha = development._load_stage12(
        settings, strict
    )
    if (
        development_integrity.get("stage12_sha256") != stage12_sha
        or development_integrity.get("semantic_manifest_sha256")
        != semantic_manifest_sha
    ):
        raise Stage2TemporalBlocked("LINEAGE", "STAGE12_LINEAGE_MISMATCH")

    (
        selected_train,
        x_train,
        y_train,
        selected_temporal,
        x_temporal,
        y_temporal,
    ) = _prepare_partitions(
        canonical_frame,
        fold_frame,
        stage12_frame,
        strict_settings=strict_settings,
        strict=strict,
    )
    try:
        train_intra = features.parse_intraoperative(selected_train)
        temporal_intra = features.parse_intraoperative(selected_temporal)
        train_raw = features.build_dynamic_raw(selected_train)
        temporal_raw = features.build_dynamic_raw(selected_temporal)
    except Exception as exc:
        raise Stage2TemporalBlocked(
            "FEATURE_PREPARE", "FEATURE_DOMAIN_INVALID"
        ) from exc
    train_groups = selected_train["surgery_group"].astype(str).to_numpy()
    temporal_groups = selected_temporal["surgery_group"].astype(str).to_numpy()
    train_index = np.arange(len(selected_train), dtype=int)
    static_state = development.fit_static_state(
        x_train,
        train_intra,
        train_groups,
        train_index,
        strict=strict,
    )
    train_static = development.transform_static(
        x_train, train_intra, train_groups, static_state
    )
    temporal_static = development.transform_static(
        x_temporal, temporal_intra, temporal_groups, static_state
    )
    try:
        dynamic_state = features.fit_dynamic_scaler(
            train_raw, train_index, train_groups
        )
        train_events = features.transform_dynamic_events(
            train_raw, dynamic_state, train_groups
        )
        temporal_events = features.transform_dynamic_events(
            temporal_raw, dynamic_state, temporal_groups
        )
    except Exception as exc:
        raise Stage2TemporalBlocked(
            "DYNAMIC_PREPROCESS", "FEATURE_DOMAIN_INVALID"
        ) from exc
    _assert_nonzero_update_event_estimand(train_events, temporal_events)

    print(
        "[p3.stage2.temporal.progress] stage=FULL_DEVELOPMENT_FIXED_21_EPOCH_REFIT",
        file=stream,
        flush=True,
    )
    event_probability = _fit_fixed_epochs(
        train_static,
        train_events,
        y_train,
        temporal_static,
        temporal_events,
        settings=settings,
        stream=stream,
    )
    dense_probability = development._carry_event_predictions_to_pods(
        event_probability,
        temporal_events.pod_indices,
        temporal_events.lengths,
        temporal_groups,
    )
    full_probability, probability_estimands = _extract_probability_estimands(
        dense_probability, temporal_groups
    )
    _validate_descriptive_patient_support(
        selected_temporal,
        y_temporal,
        temporal_groups,
        patient_key=strict.canonical.PROTECTED_PATIENT_KEY,
        minimum=settings.min_cell_count,
    )

    print(
        "[p3.stage2.temporal.progress] stage=PATIENT_CLUSTER_BOOTSTRAP, completed=0, total=2000",
        file=stream,
        flush=True,
    )
    bootstrap_results = patient_cluster_bootstrap_suite(
        y_temporal,
        selected_temporal[strict.canonical.PROTECTED_PATIENT_KEY].to_numpy(),
        probability_estimands,
        temporal=stage1_temporal,
        replicates=settings.bootstrap_replicates,
        seed=settings.bootstrap_seed,
        minimum_valid=settings.minimum_valid_replicates,
        stream=stream,
    )

    hashes = {
        "development_report_sha256": development_report_sha,
        "development_config_sha256": development_config_sha,
        "development_code_sha256": development_code_sha,
        "feature_contract_code_sha256": feature_code_sha,
        "feature_manifest_sha256": features.FEATURE_MANIFEST_SHA256,
        **observed_lineage,
        "stage12_sha256": stage12_sha,
        "semantic_manifest_sha256": semantic_manifest_sha,
        "nested_config_file_sha256": nested_file_sha,
        "stage2_temporal_runner_sha256": temporal_code_sha,
        "temporal_config_sha256": temporal_config_sha,
        "strict_stage1_config_sha256": strict_config_sha,
        **stage1_source_hashes,
    }
    report = _build_report(
        settings=settings,
        selected_train=selected_train,
        selected_temporal=selected_temporal,
        y_train=y_train,
        y_temporal=y_temporal,
        dense_probability=dense_probability,
        bootstrap_results=bootstrap_results,
        hashes=hashes,
        observed_accounting=observed_accounting,
        runtime_lock=runtime_lock,
        static_dimension=int(train_static.shape[1]),
        dynamic_dimension=int(train_events.values.shape[2]),
        strict=strict,
    )
    protected_snapshots = (
        (settings.canonical_artifact_path, canonical_sha),
        (settings.canonical_manifest_path, canonical_manifest_sha),
        (settings.fold_artifact_path, fold_sha),
        (settings.fold_manifest_path, fold_manifest_sha),
        (settings.stage12_path, stage12_sha),
        (settings.semantic_manifest_path, semantic_manifest_sha),
    )
    _assert_snapshots_unchanged((*preseal_snapshots, *protected_snapshots))
    print(
        "[p3.stage2.temporal.progress] stage=IMMUTABLE_REPORT_WRITE",
        file=stream,
        flush=True,
    )
    try:
        written = development._write_report(report, settings.report_path)
    except Exception as exc:
        raise Stage2TemporalBlocked("REPORT_WRITE", "REPORT_WRITE_FAILED") from exc
    overall = report["overall_temporal_performance"]
    print(
        "[p3.stage2.temporal] status=PASS, report_written=1, "
        "temporal_evaluation_count=1, fixed_epochs=21, retuning=0, "
        "predictions_saved=0, models_saved=0",
        file=stream,
    )
    for name, display in (
        ("failure_auroc", "AUROC"),
        ("failure_average_precision", "AUPRC"),
        ("brier_score", "BRIER"),
        ("calibration_intercept_in_large", "CALIBRATION_INTERCEPT"),
        ("calibration_slope", "CALIBRATION_SLOPE"),
    ):
        item = overall[name]
        print(
            f"[p3.stage2.temporal.result] metric={display}, "
            f"estimate={float(item['point_estimate']):.6f}, "
            f"lower95={float(item['lower_95']):.6f}, "
            f"upper95={float(item['upper_95']):.6f}, "
            f"valid_bootstrap={int(item['valid_replicates'])}",
            file=stream,
        )
    print(f"[p3.stage2.temporal.output] report={written}", file=stream)
    return written, report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the one-time sealed Stage 2 temporal validation"
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--validate-config-only", action="store_true")
    return parser


def _print_blocked(exc: Stage2TemporalBlocked, stream: TextIO | None = None) -> None:
    print(
        "[p3.stage2.temporal] status=BLOCKED, "
        f"failure_stage={exc.stage}, blocker_code={exc.code}, "
        f"evaluation_started={int(_EVALUATION_STARTED)}, "
        "evaluation_completed=0, report_written=0, predictions_saved=0, "
        "models_saved=0, row_level_output=0, identifiers_rendered=0",
        file=stream,
    )


def main(argv: list[str] | None = None) -> int:
    global _EVALUATION_STARTED
    _EVALUATION_STARTED = False
    args = build_parser().parse_args(argv)
    try:
        config_path = Path(args.config).absolute()
        config, config_sha = _read_toml_snapshot(config_path)
        settings = validate_config(config)
        if args.validate_config_only:
            if not hmac.compare_digest(
                _sha256_file(Path(__file__).resolve()),
                settings.temporal_code_sha256,
            ):
                raise Stage2TemporalBlocked(
                    "CODE_LOCK", "TEMPORAL_CODE_LOCK_MISMATCH"
                )
            print(
                "[p3.stage2.temporal.config] status=READY, fixed_epochs=21, "
                "early_stopping=0, retuning=0, bootstrap_replicates=2000, "
                "dg_ppg_full_horizon_pod=4, tg_pg_full_horizon_pod=6, "
                "dg_ppg_clinical_landmark_pod=2, tg_pg_clinical_landmark_pod=3, "
                "runner_code_lock=PASS, loader_calls=0, files_written=0, "
                "training_run=0, temporal_evaluation_run=0"
            )
            return 0
        run_temporal(
            config,
            config_path=config_path,
            config_sha256=config_sha,
            stream=sys.stdout,
        )
        return 0
    except Stage2TemporalBlocked as exc:
        _print_blocked(exc)
        return 2
    except Exception:
        _print_blocked(Stage2TemporalBlocked("INTERNAL", "TRAINING_FAILED"))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
