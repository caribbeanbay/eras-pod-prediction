"""Finalize protected nested development-validation fold assignments.

This command never recomputes outcomes and never mutates the canonical bundle.
It verifies the canonical sidecar SHA before restricted unpickling, applies the
shared P1 patient-pure temporal outer split, and reuses the P1 patient-grouped
SGKF builder for inner model-selection folds.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import io
import json
import os
import pickle
import stat
import warnings
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

import p1_preflight as p1
import p1_preflight_audit as p1_audit
import p2_finalize_canonical as canonical
import p2_v3_reconciliation_audit as p2_audit
from p1_preflight import (
    PreflightBlocked,
    build_development_fold_lock,
    build_patient_pure_temporal_outer_split,
    validate_development_fold_lock,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = (
    PROJECT_ROOT / "configs" / "p2_nested_development_validation.toml"
)
SPLIT_POLICY_VERSION = "p2_nested_temporal_sgkf_v1"
FOLD_MANIFEST_VERSION = "p2_nested_fold_manifest_v1"
OUTER_STRATEGY = "patient_pure_temporal_holdout"
INNER_STRATEGY = "stratified_group_kfold"

DEFAULT_CANONICAL_ARTIFACT = (
    Path(p2_audit.P2_OUTPUT_ROOT)
    / "p2_canonical_episodes_v3_2512.pkl"
).absolute()
DEFAULT_CANONICAL_MANIFEST = (
    Path(p2_audit.P2_OUTPUT_ROOT)
    / "p2_canonical_episodes_v3_2512.manifest.json"
).absolute()
DERIVED_CANONICAL_ARTIFACT = (
    Path(p2_audit.P2_OUTPUT_ROOT)
    / "p2_canonical_episodes_v3_1_derived_readmission_2512.pkl"
).absolute()
DERIVED_CANONICAL_MANIFEST = (
    Path(p2_audit.P2_OUTPUT_ROOT)
    / "p2_canonical_episodes_v3_1_derived_readmission_2512.manifest.json"
).absolute()
DEFAULT_FOLD_ARTIFACT = (
    Path(p2_audit.P2_OUTPUT_ROOT)
    / "p2_nested_development_folds_v1_2512.pkl"
).absolute()
DEFAULT_FOLD_MANIFEST = (
    Path(p2_audit.P2_OUTPUT_ROOT)
    / "p2_nested_development_folds_v1_2512.manifest.json"
).absolute()
DERIVED_FOLD_ARTIFACT = (
    Path(p2_audit.P2_OUTPUT_ROOT)
    / "p2_nested_development_folds_v3_1_derived_readmission_2512.pkl"
).absolute()
DERIVED_FOLD_MANIFEST = (
    Path(p2_audit.P2_OUTPUT_ROOT)
    / "p2_nested_development_folds_v3_1_derived_readmission_2512.manifest.json"
).absolute()

CANONICAL_PATH_CONTRACTS = {
    canonical.p2.OUTCOME_VERSION: (
        DEFAULT_CANONICAL_ARTIFACT,
        DEFAULT_CANONICAL_MANIFEST,
    ),
    canonical.p2.DERIVED_READMISSION_OUTCOME_VERSION: (
        DERIVED_CANONICAL_ARTIFACT,
        DERIVED_CANONICAL_MANIFEST,
    ),
}
FOLD_PATH_CONTRACTS = {
    canonical.p2.OUTCOME_VERSION: (
        DEFAULT_FOLD_ARTIFACT,
        DEFAULT_FOLD_MANIFEST,
    ),
    canonical.p2.DERIVED_READMISSION_OUTCOME_VERSION: (
        DERIVED_FOLD_ARTIFACT,
        DERIVED_FOLD_MANIFEST,
    ),
}

FOLD_COLUMNS = (
    canonical.PROTECTED_EPISODE_KEY,
    canonical.PROTECTED_PATIENT_KEY,
    "outer_role",
    "inner_fold",
    "split_policy_version",
)

INVARIANT_FAILURE_SUBSTAGE_BY_CODE = {
    "OUTER_ACCOUNTING_INVALID": "OUTER_ACCOUNTING",
    "OUTER_PATIENT_OVERLAP": "OUTER_PATIENT_ISOLATION",
    "OUTER_DATE_RANGE_INVALID": "OUTER_DATE_RANGE",
    "TEMPORAL_CARRYOVER_INVALID": "TEMPORAL_CARRYOVER",
    "OUT_OF_WINDOW_PRESENT": "OUT_OF_WINDOW",
    "INNER_COVERAGE_INVALID": "INNER_COVERAGE",
    "INNER_PATIENT_OVERLAP": "INNER_PATIENT_ISOLATION",
    "OUTER_TRAIN_SINGLE_CLASS": "OUTER_TRAIN_CLASS_SUPPORT",
    "OUTER_TRAIN_LABEL_DOMAIN_INVALID": "OUTER_TRAIN_LABEL_DOMAIN",
    "INSUFFICIENT_PATIENT_GROUPS_PER_CLASS": "OUTER_TRAIN_GROUP_SUPPORT",
    "INNER_VALIDATION_SINGLE_CLASS": "INNER_VALIDATION_CLASS_SUPPORT",
    "INNER_TRAIN_SINGLE_CLASS": "INNER_TRAIN_CLASS_SUPPORT",
    "SGKF_ASSIGNMENT_INVALID": "SGKF_ASSIGNMENT",
    "LABEL_DOMAIN_INVALID": "LABEL_DOMAIN",
    "INDEX_ALIGNMENT_INVALID": "INDEX_ALIGNMENT",
}
FINALIZATION_FAILURE_SUBSTAGE_BY_CODE = {
    **INVARIANT_FAILURE_SUBSTAGE_BY_CODE,
    "NESTED_FOLD_CONTRACT_INVALID": "CONFIG_AND_PATH_VALIDATE",
    "CANONICAL_BUNDLE_INVALID": "CANONICAL_VERIFY",
    "NESTED_SPLIT_INTERNAL_ERROR": "NESTED_SPLIT_INTERNAL",
    "FOLD_BUNDLE_WRITE_FAILED": "FOLD_BUNDLE_WRITE",
    "NESTED_FOLD_CONFIG_READ_FAILED": "CONFIG_READ",
}

P1_INNER_FAILURE_CODE_BY_MESSAGE = {
    "invalid development fold configuration": "SGKF_ASSIGNMENT_INVALID",
    "StratifiedGroupKFold is required": "SGKF_ASSIGNMENT_INVALID",
    "development fold contract missing": "SGKF_ASSIGNMENT_INVALID",
    "development fold outcome invalid": "OUTER_TRAIN_LABEL_DOMAIN_INVALID",
    "development fold identity invalid": "INDEX_ALIGNMENT_INVALID",
    "development fold cohort invalid": "OUTER_DATE_RANGE_INVALID",
    "insufficient development patient groups": (
        "INSUFFICIENT_PATIENT_GROUPS_PER_CLASS"
    ),
    "insufficient stratification support": (
        "INSUFFICIENT_PATIENT_GROUPS_PER_CLASS"
    ),
    "development fold diagnostics blocked": "SGKF_ASSIGNMENT_INVALID",
    "development fold outcome support invalid": "SGKF_ASSIGNMENT_INVALID",
    "incomplete development fold assignment": "SGKF_ASSIGNMENT_INVALID",
    "development fold lock invalid": "SGKF_ASSIGNMENT_INVALID",
    "development fold lock mismatch": "SGKF_ASSIGNMENT_INVALID",
    "patient crosses development folds": "SGKF_ASSIGNMENT_INVALID",
}

CLASS_SUPPORT_BLOCKER_CODES = frozenset(
    {
        "OUTER_TRAIN_SINGLE_CLASS",
        "OUTER_TRAIN_LABEL_DOMAIN_INVALID",
        "INSUFFICIENT_PATIENT_GROUPS_PER_CLASS",
        "INNER_VALIDATION_SINGLE_CLASS",
        "INNER_TRAIN_SINGLE_CLASS",
        "SGKF_ASSIGNMENT_INVALID",
    }
)
CLASS_SUPPORT_MIN_CELL_COUNT = 10
REQUIRED_INNER_SPLITS = 5
DEFICIENT_OUTCOME_CLASSES = frozenset({"SUCCESS", "FAILURE", "BOTH"})
READMISSION_EXPLANATIONS = frozenset(
    {
        "CURRENT_CANONICAL_ALL_OR_NEAR_ALL_UNRESOLVED",
        "SUCCESS_EXCLUDED_BY_READMISSION_UNRESOLVED",
        "NOT_EXPLAINED_BY_READMISSION",
        "INDETERMINATE",
    }
)
DERIVED_READMISSION_LINEAGES = frozenset(
    {
        "MATCHES_APPROVED_DEFINITION",
        "DOES_NOT_MATCH",
        "NOT_FOUND",
    }
)


@dataclass(frozen=True)
class ClassSupportDiagnostics:
    canonical_total: int
    unresolved_excluded: int
    outer_train: int
    outer_validation: int
    temporal_carryover_excluded: int
    outer_class_episode_counts: tuple[int, int]
    outer_class_patient_counts: tuple[int, int]
    outer_readmission_counts: tuple[int, int, int]
    canonical_readmission_counts: tuple[int, int, int]
    readmission_success_excluded_candidate_count: int
    problem_inner_fold: int | None = None
    inner_train_class_counts: tuple[int, int] | None = None
    inner_validation_class_counts: tuple[int, int] | None = None
    outcome_version: str = canonical.p2.OUTCOME_VERSION

    def __post_init__(self) -> None:
        scalar_counts = (
            self.canonical_total,
            self.unresolved_excluded,
            self.outer_train,
            self.outer_validation,
            self.temporal_carryover_excluded,
            self.readmission_success_excluded_candidate_count,
        )
        count_groups = (
            self.outer_class_episode_counts,
            self.outer_class_patient_counts,
            self.outer_readmission_counts,
            self.canonical_readmission_counts,
        )
        optional_groups = (
            self.inner_train_class_counts,
            self.inner_validation_class_counts,
        )
        all_counts = [*scalar_counts]
        for group, expected_length in zip(count_groups, (2, 2, 3, 3)):
            if not isinstance(group, tuple) or len(group) != expected_length:
                raise ValueError("class support diagnostics invalid")
            all_counts.extend(group)
        if (optional_groups[0] is None) != (optional_groups[1] is None):
            raise ValueError("class support diagnostics invalid")
        for group in optional_groups:
            if group is not None:
                if not isinstance(group, tuple) or len(group) != 2:
                    raise ValueError("class support diagnostics invalid")
                all_counts.extend(group)
        if any(
            isinstance(value, bool)
            or not isinstance(value, int)
            or value < 0
            for value in all_counts
        ):
            raise ValueError("class support diagnostics invalid")
        if (
            sum(self.outer_readmission_counts) != self.outer_train
            or sum(self.canonical_readmission_counts)
            != self.canonical_total
            or self.readmission_success_excluded_candidate_count
            > self.canonical_readmission_counts[2]
            or any(
                patient_count > episode_count
                for patient_count, episode_count in zip(
                    self.outer_class_patient_counts,
                    self.outer_class_episode_counts,
                )
            )
        ):
            raise ValueError("class support diagnostics invalid")
        if (
            self.problem_inner_fold is not None
            and (
                isinstance(self.problem_inner_fold, bool)
                or not isinstance(self.problem_inner_fold, int)
                or not 0 <= self.problem_inner_fold < REQUIRED_INNER_SPLITS
            )
        ):
            raise ValueError("class support diagnostics invalid")
        if (self.problem_inner_fold is None) != (optional_groups[0] is None):
            raise ValueError("class support diagnostics invalid")
        if self.outcome_version not in canonical.p2.SUPPORTED_OUTCOME_VERSIONS:
            raise ValueError("class support diagnostics invalid")


@dataclass(frozen=True)
class InsufficientGroupStatus:
    deficient_outcome_class: str
    success_meets_5fold_group_requirement: bool
    failure_meets_5fold_group_requirement: bool
    readmission_explanation: str
    derived_readmission_lineage: str

    def __post_init__(self) -> None:
        if (
            self.deficient_outcome_class not in DEFICIENT_OUTCOME_CLASSES
            or self.readmission_explanation not in READMISSION_EXPLANATIONS
            or self.derived_readmission_lineage
            not in DERIVED_READMISSION_LINEAGES
            or not isinstance(
                self.success_meets_5fold_group_requirement, bool
            )
            or not isinstance(
                self.failure_meets_5fold_group_requirement, bool
            )
        ):
            raise ValueError("insufficient group status invalid")


def _insufficient_group_status(
    diagnostics: ClassSupportDiagnostics,
) -> InsufficientGroupStatus:
    """Return only allowlisted, non-numeric group-support diagnostics."""

    # Canonical V3 uses 0=failure and 1=success; no label is recomputed here.
    failure_meets = (
        diagnostics.outer_class_patient_counts[0] >= REQUIRED_INNER_SPLITS
    )
    success_meets = (
        diagnostics.outer_class_patient_counts[1] >= REQUIRED_INNER_SPLITS
    )
    if (
        0 in diagnostics.outer_class_episode_counts
        or (failure_meets and success_meets)
    ):
        raise ValueError("insufficient group status invalid")
    if not success_meets and not failure_meets:
        deficient = "BOTH"
    elif not success_meets:
        deficient = "SUCCESS"
    else:
        deficient = "FAILURE"

    canonical_pass, canonical_failure, canonical_unresolved = (
        diagnostics.canonical_readmission_counts
    )
    canonical_known = canonical_pass + canonical_failure
    # "Near all" is tied to the existing disclosure threshold: the known
    # complement is below 10 while unresolved itself is not a small cell.
    if (
        canonical_known < CLASS_SUPPORT_MIN_CELL_COUNT
        and canonical_unresolved >= CLASS_SUPPORT_MIN_CELL_COUNT
    ):
        explanation = "CURRENT_CANONICAL_ALL_OR_NEAR_ALL_UNRESOLVED"
    elif (
        deficient in {"SUCCESS", "BOTH"}
        and diagnostics.readmission_success_excluded_candidate_count
        >= CLASS_SUPPORT_MIN_CELL_COUNT
    ):
        explanation = "SUCCESS_EXCLUDED_BY_READMISSION_UNRESOLVED"
    elif canonical_unresolved == 0:
        explanation = "NOT_EXPLAINED_BY_READMISSION"
    else:
        explanation = "INDETERMINATE"

    lineage = (
        "MATCHES_APPROVED_DEFINITION"
        if diagnostics.outcome_version
        == canonical.p2.DERIVED_READMISSION_OUTCOME_VERSION
        else "NOT_FOUND"
    )
    return InsufficientGroupStatus(
        deficient_outcome_class=deficient,
        success_meets_5fold_group_requirement=success_meets,
        failure_meets_5fold_group_requirement=failure_meets,
        readmission_explanation=explanation,
        derived_readmission_lineage=lineage,
    )


class NestedFoldFinalizationBlocked(PreflightBlocked):
    """PHI-free nested-fold production failure."""

    def __init__(
        self,
        blocker_code: str,
        *,
        class_support_diagnostics: ClassSupportDiagnostics | None = None,
    ) -> None:
        if blocker_code not in FINALIZATION_FAILURE_SUBSTAGE_BY_CODE:
            blocker_code = "NESTED_SPLIT_INTERNAL_ERROR"
        super().__init__(blocker_code)
        self.blocker_code = blocker_code
        self.failure_substage = FINALIZATION_FAILURE_SUBSTAGE_BY_CODE[
            blocker_code
        ]
        self.class_support_diagnostics = (
            class_support_diagnostics
            if blocker_code in CLASS_SUPPORT_BLOCKER_CODES
            and isinstance(class_support_diagnostics, ClassSupportDiagnostics)
            else None
        )
        self.insufficient_group_status = (
            _insufficient_group_status(self.class_support_diagnostics)
            if blocker_code == "INSUFFICIENT_PATIENT_GROUPS_PER_CLASS"
            and self.class_support_diagnostics is not None
            else None
        )


@dataclass(frozen=True)
class NestedFoldSettings:
    canonical_artifact_path: Path
    canonical_manifest_path: Path
    expected_episode_count: int
    expected_patient_count: int
    policy_version: str
    policy_confirmed: bool
    hospital_timezone: str
    outer_strategy: str
    training_start: str
    training_end: str
    validation_start: str
    validation_end: str
    forbidden_start: str
    inner_strategy: str
    group: str
    n_splits: int
    seed: int
    hyperparameter_selection_scope: str
    preprocessing_fit_scope: str
    calibration_selection_scope: str
    outer_validation_used_for_model_selection: bool
    fold_artifact_path: Path
    fold_manifest_path: Path
    outcome_version: str = canonical.p2.OUTCOME_VERSION


@dataclass(frozen=True)
class NestedFoldMetadata:
    p1_outer_manifest_sha256: str
    p1_inner_manifest_sha256: str
    included_episode_count: int
    training_episode_count: int
    validation_episode_count: int
    included_patient_count: int
    excluded_cross_period_episode_count: int


@dataclass(frozen=True)
class NestedFoldResult:
    fold_artifact_path: Path
    fold_manifest_path: Path


def _mapping(value: object, message: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise PreflightBlocked(message)
    return value


def _strict_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _nonempty(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def validate_nested_fold_config(config: Mapping[str, Any]) -> NestedFoldSettings:
    """Validate the exact approved nested policy without touching data files."""

    if set(config) != {"canonical", "split", "output"}:
        raise PreflightBlocked("P2 nested fold configuration invalid")
    source = _mapping(config.get("canonical"), "canonical input contract missing")
    split = _mapping(config.get("split"), "nested split contract missing")
    output = _mapping(config.get("output"), "nested output contract missing")
    source_keys = {
        "artifact_path",
        "manifest_path",
        "expected_episode_count",
        "expected_patient_count",
    }
    if frozenset(source) not in {
        frozenset(source_keys),
        frozenset({*source_keys, "outcome_version"}),
    }:
        raise PreflightBlocked("canonical input contract invalid")
    if set(split) != {
        "policy_version",
        "policy_confirmed",
        "hospital_timezone",
        "outer_strategy",
        "training_start",
        "training_end",
        "validation_start",
        "validation_end",
        "forbidden_start",
        "inner_strategy",
        "group",
        "n_splits",
        "seed",
        "hyperparameter_selection_scope",
        "preprocessing_fit_scope",
        "calibration_selection_scope",
        "outer_validation_used_for_model_selection",
    }:
        raise PreflightBlocked("nested split contract invalid")
    if set(output) != {"fold_artifact_path", "manifest_path"}:
        raise PreflightBlocked("nested output contract invalid")

    canonical_artifact_path = p2_audit._resolve_path(str(source.get("artifact_path", "")))
    canonical_manifest_path = p2_audit._resolve_path(str(source.get("manifest_path", "")))
    fold_artifact_path = p2_audit._resolve_path(str(output.get("fold_artifact_path", "")))
    fold_manifest_path = p2_audit._resolve_path(str(output.get("manifest_path", "")))
    outcome_version = str(
        source.get("outcome_version", canonical.p2.OUTCOME_VERSION)
    )
    canonical_contract = CANONICAL_PATH_CONTRACTS.get(outcome_version)
    fold_contract = FOLD_PATH_CONTRACTS.get(outcome_version)
    if (
        not _nonempty(source.get("artifact_path"))
        or not _nonempty(source.get("manifest_path"))
        or not _strict_int(source.get("expected_episode_count"))
        or not _strict_int(source.get("expected_patient_count"))
        or int(source.get("expected_episode_count", -1)) != 6857
        or int(source.get("expected_patient_count", -1)) != 6802
        or canonical_contract is None
        or (
            canonical_artifact_path,
            canonical_manifest_path,
        )
        != canonical_contract
    ):
        raise PreflightBlocked("canonical input contract invalid")
    if (
        split.get("policy_version") != SPLIT_POLICY_VERSION
        or split.get("policy_confirmed") is not True
        or split.get("hospital_timezone") != p1.DEFAULT_HOSPITAL_TIMEZONE
        or split.get("outer_strategy") != OUTER_STRATEGY
        or split.get("training_start") != "2016-01-01"
        or split.get("training_end") != "2023-12-31"
        or split.get("validation_start") != "2024-01-01"
        or split.get("validation_end") != "2025-12-31"
        or split.get("forbidden_start") != "2026-01-01"
        or split.get("inner_strategy") != INNER_STRATEGY
        or split.get("group") != "patient"
        or not _strict_int(split.get("n_splits"))
        or split.get("n_splits") != 5
        or not _strict_int(split.get("seed"))
        or split.get("seed") != 42
        or split.get("hyperparameter_selection_scope") != "inner_folds_only"
        or split.get("preprocessing_fit_scope") != "inner_training_only"
        or split.get("calibration_selection_scope") != "inner_folds_only"
        or split.get("outer_validation_used_for_model_selection") is not False
    ):
        raise PreflightBlocked("nested split policy invalid")
    if (
        not _nonempty(output.get("fold_artifact_path"))
        or not _nonempty(output.get("manifest_path"))
        or fold_contract is None
        or (fold_artifact_path, fold_manifest_path) != fold_contract
        or fold_artifact_path == canonical_artifact_path
        or fold_manifest_path == canonical_manifest_path
    ):
        raise PreflightBlocked("nested output contract invalid")
    return NestedFoldSettings(
        canonical_artifact_path=canonical_artifact_path,
        canonical_manifest_path=canonical_manifest_path,
        expected_episode_count=6857,
        expected_patient_count=6802,
        policy_version=SPLIT_POLICY_VERSION,
        policy_confirmed=True,
        hospital_timezone=p1.DEFAULT_HOSPITAL_TIMEZONE,
        outer_strategy=OUTER_STRATEGY,
        training_start="2016-01-01",
        training_end="2023-12-31",
        validation_start="2024-01-01",
        validation_end="2025-12-31",
        forbidden_start="2026-01-01",
        inner_strategy=INNER_STRATEGY,
        group="patient",
        n_splits=5,
        seed=42,
        hyperparameter_selection_scope="inner_folds_only",
        preprocessing_fit_scope="inner_training_only",
        calibration_selection_scope="inner_folds_only",
        outer_validation_used_for_model_selection=False,
        fold_artifact_path=fold_artifact_path,
        fold_manifest_path=fold_manifest_path,
        outcome_version=outcome_version,
    )


def _validate_private_input_paths(settings: NestedFoldSettings) -> None:
    root = Path(p2_audit.P2_OUTPUT_ROOT).resolve(strict=True)
    paths = (
        settings.canonical_artifact_path,
        settings.canonical_manifest_path,
    )
    if settings.canonical_artifact_path.parent != settings.canonical_manifest_path.parent:
        raise PreflightBlocked("canonical input bundle path invalid")
    parent = settings.canonical_artifact_path.parent
    try:
        if parent.resolve(strict=True) != root:
            raise PreflightBlocked("canonical input bundle path invalid")
        parent_metadata = parent.lstat()
    except OSError as exc:
        raise PreflightBlocked("canonical input bundle unavailable") from exc
    if (
        parent.is_symlink()
        or not stat.S_ISDIR(parent_metadata.st_mode)
        or stat.S_IMODE(parent_metadata.st_mode) != 0o700
    ):
        raise PreflightBlocked("canonical input directory permissions invalid")
    for path in paths:
        try:
            metadata = path.lstat()
        except OSError as exc:
            raise PreflightBlocked("canonical input bundle unavailable") from exc
        if (
            path.is_symlink()
            or not stat.S_ISREG(metadata.st_mode)
            or stat.S_IMODE(metadata.st_mode) != 0o600
        ):
            raise PreflightBlocked("canonical input file permissions invalid")


def _open_existing_private_parent(parent: Path) -> int:
    try:
        trusted_root = Path(p1_audit.TRUSTED_INPUT_ROOT).resolve(strict=True)
        resolved_parent = Path(parent).resolve(strict=True)
        relative = resolved_parent.relative_to(trusted_root)
    except (OSError, ValueError) as exc:
        raise PreflightBlocked("canonical input directory could not be opened") from exc
    flags = os.O_RDONLY
    if hasattr(os, "O_DIRECTORY"):
        flags |= os.O_DIRECTORY
    if hasattr(os, "O_CLOEXEC"):
        flags |= os.O_CLOEXEC
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = -1
    try:
        descriptor = os.open(trusted_root, flags)
        for part in relative.parts:
            next_descriptor = os.open(part, flags, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = next_descriptor
        metadata = os.fstat(descriptor)
        if (
            not stat.S_ISDIR(metadata.st_mode)
            or stat.S_IMODE(metadata.st_mode) != 0o700
        ):
            raise PreflightBlocked(
                "canonical input directory permissions invalid"
            )
        result = descriptor
        descriptor = -1
        return result
    except PreflightBlocked:
        raise
    except OSError as exc:
        raise PreflightBlocked(
            "canonical input directory could not be opened"
        ) from exc
    finally:
        if descriptor >= 0:
            os.close(descriptor)


def load_verified_canonical_bundle(
    artifact_path: Path,
    manifest_path: Path,
    *,
    expected_counts: Mapping[str, int],
    expected_outcome_version: str = canonical.p2.OUTCOME_VERSION,
) -> tuple[pd.DataFrame, dict[str, Any], str, str]:
    """Verify sidecar and artifact bytes before restricted unpickling."""

    artifact_target = Path(artifact_path).absolute()
    manifest_target = Path(manifest_path).absolute()
    if artifact_target.parent != manifest_target.parent:
        raise PreflightBlocked("canonical input bundle path invalid")
    parent_descriptor = _open_existing_private_parent(artifact_target.parent)
    try:
        manifest_payload = canonical._read_private_payload(
            parent_descriptor, manifest_target.name
        )
        try:
            manifest = json.loads(manifest_payload.decode("utf-8"))
        except (UnicodeError, json.JSONDecodeError) as exc:
            raise PreflightBlocked("canonical sidecar invalid") from exc
        canonical._validate_sidecar_manifest(
            manifest,
            expected_outcome_version=expected_outcome_version,
        )
        if (
            manifest.get("episode_count") != expected_counts.get("episode_count")
            or manifest.get("patient_count") != expected_counts.get("patient_count")
            or manifest.get("surgery_group_counts")
            != {
                "DG_PPG": expected_counts.get("DG_PPG_episodes"),
                "TG_PG": expected_counts.get("TG_PG_episodes"),
            }
            or _mapping(manifest.get("fold"), "canonical fold metadata invalid").get(
                "generated"
            )
            is not False
        ):
            raise PreflightBlocked("canonical sidecar count contract invalid")
        artifact_payload = canonical._read_private_payload(
            parent_descriptor, artifact_target.name
        )
    finally:
        os.close(parent_descriptor)
    artifact_sha = hashlib.sha256(artifact_payload).hexdigest()
    expected_sha = manifest.get("canonical_artifact_sha256")
    if not isinstance(expected_sha, str) or not hmac.compare_digest(
        artifact_sha, expected_sha.lower()
    ):
        raise PreflightBlocked("canonical artifact SHA mismatch")
    captured_stdout = io.StringIO()
    captured_stderr = io.StringIO()
    with warnings.catch_warnings(record=True) as captured_warnings, redirect_stdout(
        captured_stdout
    ), redirect_stderr(captured_stderr):
        warnings.simplefilter("always")
        frame = p1_audit._load_restricted_dataframe_pickle(artifact_payload)
    if (
        captured_warnings
        or captured_stdout.getvalue()
        or captured_stderr.getvalue()
    ):
        raise PreflightBlocked("canonical input emitted unsafe diagnostics")
    canonical.validate_canonical_invariants(
        frame,
        expected_counts=expected_counts,
        fold_generated=False,
    )
    if not frame["outcome_version"].eq(manifest.get("outcome_version")).all():
        raise PreflightBlocked("canonical outcome version mismatch")
    sidecar_sha = hashlib.sha256(manifest_payload).hexdigest()
    return frame, manifest, artifact_sha, sidecar_sha


def _outer_source(frame: pd.DataFrame) -> pd.DataFrame:
    required = {
        canonical.PROTECTED_PATIENT_KEY,
        canonical.PROTECTED_EPISODE_KEY,
        "index_surgery_date",
        canonical.CANONICAL_LABEL,
        canonical.MODELING_ELIGIBLE,
    }
    if not required.issubset(frame.columns):
        raise PreflightBlocked("INDEX_ALIGNMENT_INVALID")
    return frame[
        [
            canonical.PROTECTED_PATIENT_KEY,
            canonical.PROTECTED_EPISODE_KEY,
            "index_surgery_date",
            canonical.CANONICAL_LABEL,
            canonical.MODELING_ELIGIBLE,
        ]
    ].rename(
        columns={
            canonical.PROTECTED_PATIENT_KEY: "patient_id",
            canonical.PROTECTED_EPISODE_KEY: "episode_key",
        }
    )


def _validated_outer_accounting(outer: pd.DataFrame) -> dict[str, int]:
    attr_names = {
        "canonical_total": "canonical_episode_count",
        "unresolved_excluded": "unresolved_excluded_episode_count",
        "resolved_candidates": "resolved_modeling_candidate_episode_count",
        "outer_train": "outer_training_episode_count",
        "outer_validation": "outer_validation_episode_count",
        "temporal_carryover": (
            "temporal_carryover_historical_excluded_episode_count"
        ),
        "out_of_window": "out_of_window_excluded_episode_count",
    }
    accounting = {
        name: outer.attrs.get(attr_name)
        for name, attr_name in attr_names.items()
    }
    if any(
        not _strict_int(value) or int(value) < 0
        for value in accounting.values()
    ):
        raise PreflightBlocked("OUTER_ACCOUNTING_INVALID")
    normalized = {name: int(value) for name, value in accounting.items()}
    if normalized["resolved_candidates"] != (
        normalized["outer_train"]
        + normalized["outer_validation"]
        + normalized["temporal_carryover"]
        + normalized["out_of_window"]
    ):
        raise PreflightBlocked("OUTER_ACCOUNTING_INVALID")
    if normalized["out_of_window"] != 0:
        raise PreflightBlocked("OUT_OF_WINDOW_PRESENT")
    if normalized["temporal_carryover"] != outer.attrs.get(
        "excluded_cross_period_episode_count"
    ):
        raise PreflightBlocked("TEMPORAL_CARRYOVER_INVALID")
    role_counts = outer["outer_role"].value_counts(dropna=False)
    if (
        normalized["outer_train"] != int(role_counts.get("training", 0))
        or normalized["outer_validation"]
        != int(role_counts.get("temporal_validation", 0))
        or len(outer)
        != normalized["outer_train"] + normalized["outer_validation"]
        or normalized["canonical_total"] < normalized["resolved_candidates"]
        or normalized["unresolved_excluded"] > normalized["canonical_total"]
    ):
        raise PreflightBlocked("OUTER_ACCOUNTING_INVALID")
    return normalized


def _build_class_support_diagnostics(
    canonical_frame: pd.DataFrame,
    outer: pd.DataFrame,
    *,
    problem_inner_fold: int | None = None,
    inner_train_class_counts: tuple[int, int] | None = None,
    inner_validation_class_counts: tuple[int, int] | None = None,
) -> ClassSupportDiagnostics:
    accounting = _validated_outer_accounting(outer)
    outer_training = outer.loc[outer["outer_role"].eq("training")]
    labels = pd.to_numeric(outer_training["outcome"], errors="coerce")
    outer_class_episode_counts = tuple(
        int(labels.eq(outcome).sum()) for outcome in (0, 1)
    )
    outer_class_patient_counts = tuple(
        int(
            outer_training.loc[
                labels.eq(outcome), "patient_id"
            ].nunique()
        )
        for outcome in (0, 1)
    )
    required = {
        canonical.PROTECTED_EPISODE_KEY,
        canonical.CANONICAL_LABEL,
        canonical.MODELING_ELIGIBLE,
        "complication_status",
        "discharge_status",
        "readmission_status",
        "composite_outcome_status",
    }
    if (
        not required.issubset(canonical_frame.columns)
        or canonical_frame[canonical.PROTECTED_EPISODE_KEY].duplicated().any()
    ):
        raise PreflightBlocked("INDEX_ALIGNMENT_INVALID")
    canonical_readmission = canonical_frame["readmission_status"]
    modeling_eligible = canonical_frame[canonical.MODELING_ELIGIBLE]
    if (
        canonical_readmission.isna().any()
        or not canonical_readmission.isin(
            ["pass", "failure", "unresolved"]
        ).all()
        or not canonical_frame["complication_status"].isin(
            ["pass", "failure", "unresolved"]
        ).all()
        or not canonical_frame["discharge_status"].isin(
            ["pass", "failure", "unresolved"]
        ).all()
        or not canonical_frame["composite_outcome_status"].isin(
            ["success", "failure", "outcome_unresolved"]
        ).all()
        or modeling_eligible.isna().any()
        or not modeling_eligible.map(
            lambda value: isinstance(value, bool)
        ).all()
    ):
        raise PreflightBlocked("INDEX_ALIGNMENT_INVALID")
    canonical_readmission_counts = tuple(
        int(canonical_readmission.eq(status).sum())
        for status in ("pass", "failure", "unresolved")
    )
    readmission_success_excluded_candidate = (
        canonical_frame["complication_status"].eq("pass")
        & canonical_frame["discharge_status"].eq("pass")
        & canonical_readmission.eq("unresolved")
        & canonical_frame["composite_outcome_status"].eq(
            "outcome_unresolved"
        )
        & ~modeling_eligible.astype(bool)
        & canonical_frame[canonical.CANONICAL_LABEL].isna()
    )
    readmission = outer_training[["episode_key"]].merge(
        canonical_frame[
            [canonical.PROTECTED_EPISODE_KEY, "readmission_status"]
        ],
        left_on="episode_key",
        right_on=canonical.PROTECTED_EPISODE_KEY,
        how="left",
        validate="one_to_one",
    )["readmission_status"]
    if readmission.isna().any() or not readmission.isin(
        ["pass", "failure", "unresolved"]
    ).all():
        raise PreflightBlocked("INDEX_ALIGNMENT_INVALID")
    outer_readmission_counts = tuple(
        int(readmission.eq(status).sum())
        for status in ("pass", "failure", "unresolved")
    )
    outcome_versions = canonical_frame["outcome_version"].dropna().unique()
    if (
        len(outcome_versions) != 1
        or str(outcome_versions[0])
        not in canonical.p2.SUPPORTED_OUTCOME_VERSIONS
    ):
        raise PreflightBlocked("INDEX_ALIGNMENT_INVALID")
    return ClassSupportDiagnostics(
        canonical_total=accounting["canonical_total"],
        unresolved_excluded=accounting["unresolved_excluded"],
        outer_train=accounting["outer_train"],
        outer_validation=accounting["outer_validation"],
        temporal_carryover_excluded=accounting["temporal_carryover"],
        outer_class_episode_counts=outer_class_episode_counts,
        outer_class_patient_counts=outer_class_patient_counts,
        outer_readmission_counts=outer_readmission_counts,
        canonical_readmission_counts=canonical_readmission_counts,
        readmission_success_excluded_candidate_count=int(
            readmission_success_excluded_candidate.sum()
        ),
        problem_inner_fold=problem_inner_fold,
        inner_train_class_counts=inner_train_class_counts,
        inner_validation_class_counts=inner_validation_class_counts,
        outcome_version=str(outcome_versions[0]),
    )


def _validate_outer_training_class_support(
    canonical_frame: pd.DataFrame,
    outer: pd.DataFrame,
    *,
    n_splits: int,
) -> ClassSupportDiagnostics:
    diagnostics = _build_class_support_diagnostics(canonical_frame, outer)
    outer_training = outer.loc[outer["outer_role"].eq("training")]
    raw_labels = outer_training["outcome"]
    labels = pd.to_numeric(raw_labels, errors="coerce")
    if (
        (raw_labels.notna() & labels.isna()).any()
        or labels.isna().any()
        or not labels.isin([0, 1]).all()
    ):
        raise NestedFoldFinalizationBlocked(
            "OUTER_TRAIN_LABEL_DOMAIN_INVALID",
            class_support_diagnostics=diagnostics,
        )
    if 0 in diagnostics.outer_class_episode_counts:
        raise NestedFoldFinalizationBlocked(
            "OUTER_TRAIN_SINGLE_CLASS",
            class_support_diagnostics=diagnostics,
        )
    if any(
        count < n_splits
        for count in diagnostics.outer_class_patient_counts
    ):
        raise NestedFoldFinalizationBlocked(
            "INSUFFICIENT_PATIENT_GROUPS_PER_CLASS",
            class_support_diagnostics=diagnostics,
        )
    return diagnostics


def _raise_mapped_inner_failure(
    exc: PreflightBlocked,
    *,
    diagnostics: ClassSupportDiagnostics,
) -> None:
    blocker_code = P1_INNER_FAILURE_CODE_BY_MESSAGE.get(str(exc))
    if blocker_code is None:
        raise exc
    if blocker_code in CLASS_SUPPORT_BLOCKER_CODES:
        raise NestedFoldFinalizationBlocked(
            blocker_code,
            class_support_diagnostics=diagnostics,
        ) from exc
    raise PreflightBlocked(blocker_code) from exc


def build_nested_fold_artifact(
    frame: pd.DataFrame,
    *,
    settings: NestedFoldSettings,
) -> tuple[pd.DataFrame, NestedFoldMetadata, pd.DataFrame]:
    """Build temporal outer roles and inner folds through shared P1 utilities."""

    outer_source = _outer_source(frame)
    outer = build_patient_pure_temporal_outer_split(
        outer_source,
        eligibility_col=canonical.MODELING_ELIGIBLE,
        label_col=canonical.CANONICAL_LABEL,
        hospital_timezone=settings.hospital_timezone,
    )
    accounting = _validated_outer_accounting(outer)
    outer_hash = outer.attrs.get("manifest_hash")
    if (
        not isinstance(outer_hash, str)
        or p2_audit.SHA256_PATTERN.fullmatch(outer_hash) is None
    ):
        raise PreflightBlocked("INDEX_ALIGNMENT_INVALID")
    class_support_diagnostics = _validate_outer_training_class_support(
        frame,
        outer,
        n_splits=settings.n_splits,
    )
    outer_training = outer.loc[outer["outer_role"].eq("training")].copy()
    try:
        inner_map = build_development_fold_lock(
            outer_training,
            label_col="outcome",
            n_splits=settings.n_splits,
            seed=settings.seed,
            validation_fold=0,
            hospital_timezone=settings.hospital_timezone,
        )
        validate_development_fold_lock(
            outer_training,
            inner_map,
            label_col="outcome",
            n_splits=settings.n_splits,
            seed=settings.seed,
            validation_fold=0,
            hospital_timezone=settings.hospital_timezone,
        )
    except p1.InnerFoldClassSupportBlocked as exc:
        fold_diagnostics = _build_class_support_diagnostics(
            frame,
            outer,
            problem_inner_fold=exc.fold,
            inner_train_class_counts=exc.train_class_counts,
            inner_validation_class_counts=exc.validation_class_counts,
        )
        raise NestedFoldFinalizationBlocked(
            exc.blocker_code,
            class_support_diagnostics=fold_diagnostics,
        ) from exc
    except PreflightBlocked as exc:
        _raise_mapped_inner_failure(
            exc,
            diagnostics=class_support_diagnostics,
        )
    inner_hash = inner_map.attrs.get("manifest_hash")
    if not isinstance(inner_hash, str) or p2_audit.SHA256_PATTERN.fullmatch(
        inner_hash
    ) is None:
        raise NestedFoldFinalizationBlocked(
            "SGKF_ASSIGNMENT_INVALID",
            class_support_diagnostics=class_support_diagnostics,
        )

    assignment = outer[
        ["patient_id", "episode_key", "outer_role"]
    ].copy()
    assignment["inner_fold"] = pd.Series(
        pd.NA, index=assignment.index, dtype="Int64"
    )
    training_mask = assignment["outer_role"].eq("training")
    training_assignment = assignment.loc[
        training_mask, ["patient_id", "episode_key"]
    ].merge(
        inner_map[["patient_id", "fold"]],
        on="patient_id",
        how="left",
        validate="many_to_one",
    )
    if training_assignment["fold"].isna().any():
        raise NestedFoldFinalizationBlocked(
            "SGKF_ASSIGNMENT_INVALID",
            class_support_diagnostics=class_support_diagnostics,
        )
    fold_by_episode = training_assignment.set_index("episode_key")["fold"]
    assigned_inner = assignment.loc[training_mask, "episode_key"].map(
        fold_by_episode
    )
    if assigned_inner.isna().any():
        raise NestedFoldFinalizationBlocked(
            "SGKF_ASSIGNMENT_INVALID",
            class_support_diagnostics=class_support_diagnostics,
        )
    assignment.loc[training_mask, "inner_fold"] = pd.array(
        assigned_inner, dtype="Int64"
    )
    assignment["inner_fold"] = assignment["inner_fold"].astype("Int64")
    artifact = assignment.rename(
        columns={
            "patient_id": canonical.PROTECTED_PATIENT_KEY,
            "episode_key": canonical.PROTECTED_EPISODE_KEY,
        }
    )
    artifact["split_policy_version"] = pd.Series(
        settings.policy_version, index=artifact.index, dtype="string"
    )
    artifact = artifact.loc[:, list(FOLD_COLUMNS)]
    artifact.attrs.clear()
    counts = validate_nested_fold_invariants(
        frame, artifact, settings=settings, expected_outer=outer
    )
    return artifact, NestedFoldMetadata(
        p1_outer_manifest_sha256=outer_hash,
        p1_inner_manifest_sha256=inner_hash,
        included_episode_count=counts["included_episode_count"],
        training_episode_count=counts["training_episode_count"],
        validation_episode_count=counts["validation_episode_count"],
        included_patient_count=counts["included_patient_count"],
        excluded_cross_period_episode_count=accounting[
            "temporal_carryover"
        ],
    ), outer


def validate_nested_fold_invariants(
    canonical_frame: pd.DataFrame,
    fold_artifact: pd.DataFrame,
    *,
    settings: NestedFoldSettings,
    expected_outer: pd.DataFrame | None = None,
) -> dict[str, int]:
    """Hard-fail temporal purity, eligibility, and patient disjointness."""

    if (
        list(fold_artifact.columns) != list(FOLD_COLUMNS)
        or not fold_artifact.index.is_unique
    ):
        raise PreflightBlocked("INDEX_ALIGNMENT_INVALID")
    key = fold_artifact[canonical.PROTECTED_EPISODE_KEY].astype("string")
    patient = fold_artifact[canonical.PROTECTED_PATIENT_KEY].astype("string")
    if (
        key.isna().any()
        or key.str.strip().fillna("").eq("").any()
        or key.duplicated().any()
        or patient.isna().any()
        or patient.str.strip().fillna("").eq("").any()
    ):
        raise PreflightBlocked("INDEX_ALIGNMENT_INVALID")
    if (
        not fold_artifact["outer_role"].isin(
            ["training", "temporal_validation"]
        ).all()
        or not fold_artifact["split_policy_version"].eq(
            settings.policy_version
        ).all()
    ):
        raise PreflightBlocked("OUTER_ACCOUNTING_INVALID")

    outer = expected_outer
    if outer is None:
        outer = build_patient_pure_temporal_outer_split(
            _outer_source(canonical_frame),
            eligibility_col=canonical.MODELING_ELIGIBLE,
            label_col=canonical.CANONICAL_LABEL,
            hospital_timezone=settings.hospital_timezone,
        )
    _validated_outer_accounting(outer)
    expected = outer[["patient_id", "episode_key", "outer_role"]].rename(
        columns={
            "patient_id": canonical.PROTECTED_PATIENT_KEY,
            "episode_key": canonical.PROTECTED_EPISODE_KEY,
        }
    )
    actual = fold_artifact[
        [
            canonical.PROTECTED_PATIENT_KEY,
            canonical.PROTECTED_EPISODE_KEY,
            "outer_role",
        ]
    ]
    expected_sorted = expected.sort_values(
        canonical.PROTECTED_EPISODE_KEY, kind="stable"
    ).reset_index(drop=True)
    actual_sorted = actual.sort_values(
        canonical.PROTECTED_EPISODE_KEY, kind="stable"
    ).reset_index(drop=True)
    if not actual_sorted.equals(expected_sorted):
        raise PreflightBlocked("OUTER_ACCOUNTING_INVALID")
    if not actual.index.equals(expected.index) or not actual.equals(expected):
        raise PreflightBlocked("INDEX_ALIGNMENT_INVALID")

    _validate_outer_training_class_support(
        canonical_frame,
        outer,
        n_splits=settings.n_splits,
    )

    canonical_join = fold_artifact[
        [canonical.PROTECTED_EPISODE_KEY]
    ].merge(
        canonical_frame[
            [
                canonical.PROTECTED_EPISODE_KEY,
                canonical.MODELING_ELIGIBLE,
                "composite_outcome_status",
                canonical.CANONICAL_LABEL,
            ]
        ],
        on=canonical.PROTECTED_EPISODE_KEY,
        how="left",
        validate="one_to_one",
    )
    if (
        canonical_join[canonical.MODELING_ELIGIBLE].isna().any()
        or not canonical_join[canonical.MODELING_ELIGIBLE].map(
            lambda value: isinstance(value, bool)
        ).all()
        or not canonical_join[canonical.MODELING_ELIGIBLE].all()
        or not canonical_join["composite_outcome_status"].isin(
            ["success", "failure"]
        ).all()
        or canonical_join[canonical.CANONICAL_LABEL].isna().any()
        or not canonical_join[canonical.CANONICAL_LABEL].isin([0, 1]).all()
    ):
        raise PreflightBlocked("LABEL_DOMAIN_INVALID")

    outer_training = fold_artifact["outer_role"].eq("training")
    outer_validation = fold_artifact["outer_role"].eq("temporal_validation")
    training_patients = set(
        fold_artifact.loc[
            outer_training, canonical.PROTECTED_PATIENT_KEY
        ]
    )
    validation_patients = set(
        fold_artifact.loc[
            outer_validation, canonical.PROTECTED_PATIENT_KEY
        ]
    )
    if training_patients & validation_patients:
        raise PreflightBlocked("OUTER_PATIENT_OVERLAP")
    inner = fold_artifact["inner_fold"]
    inner_assigned = inner.notna()
    if (
        not inner_assigned.equals(outer_training.astype(bool))
        or not inner.loc[outer_training].between(
            0, settings.n_splits - 1
        ).all()
        or set(inner.loc[outer_training].astype(int))
        != set(range(settings.n_splits))
    ):
        raise PreflightBlocked("INNER_COVERAGE_INVALID")
    if (
        fold_artifact.loc[outer_training]
        .groupby(
            canonical.PROTECTED_PATIENT_KEY, sort=False
        )["inner_fold"]
        .nunique(dropna=False)
        .gt(1)
        .any()
    ):
        raise PreflightBlocked("INNER_PATIENT_OVERLAP")
    inner_patient_sets = [
        set(
            fold_artifact.loc[
                outer_training & inner.eq(fold),
                canonical.PROTECTED_PATIENT_KEY,
            ]
        )
        for fold in range(settings.n_splits)
    ]
    for left in range(settings.n_splits):
        for right in range(left + 1, settings.n_splits):
            if inner_patient_sets[left] & inner_patient_sets[right]:
                raise PreflightBlocked("INNER_PATIENT_OVERLAP")
    if set().union(*inner_patient_sets) != training_patients:
        raise PreflightBlocked("INNER_COVERAGE_INVALID")
    training_support = fold_artifact.loc[
        outer_training,
        [canonical.PROTECTED_EPISODE_KEY, "inner_fold"],
    ].merge(
        canonical_frame[
            [canonical.PROTECTED_EPISODE_KEY, canonical.CANONICAL_LABEL]
        ],
        on=canonical.PROTECTED_EPISODE_KEY,
        how="left",
        validate="one_to_one",
    )
    labels = pd.to_numeric(
        training_support[canonical.CANONICAL_LABEL], errors="coerce"
    )
    for fold in range(settings.n_splits):
        validation_mask = training_support["inner_fold"].eq(fold)
        train_class_counts = tuple(
            int((labels.loc[~validation_mask] == outcome).sum())
            for outcome in (0, 1)
        )
        validation_class_counts = tuple(
            int((labels.loc[validation_mask] == outcome).sum())
            for outcome in (0, 1)
        )
        if 0 in validation_class_counts:
            diagnostics = _build_class_support_diagnostics(
                canonical_frame,
                outer,
                problem_inner_fold=fold,
                inner_train_class_counts=train_class_counts,
                inner_validation_class_counts=validation_class_counts,
            )
            raise NestedFoldFinalizationBlocked(
                "INNER_VALIDATION_SINGLE_CLASS",
                class_support_diagnostics=diagnostics,
            )
        if 0 in train_class_counts:
            diagnostics = _build_class_support_diagnostics(
                canonical_frame,
                outer,
                problem_inner_fold=fold,
                inner_train_class_counts=train_class_counts,
                inner_validation_class_counts=validation_class_counts,
            )
            raise NestedFoldFinalizationBlocked(
                "INNER_TRAIN_SINGLE_CLASS",
                class_support_diagnostics=diagnostics,
            )
    return {
        "included_episode_count": int(len(fold_artifact)),
        "training_episode_count": int(outer_training.sum()),
        "validation_episode_count": int(outer_validation.sum()),
        "inner_assigned_episode_count": int(inner_assigned.sum()),
        "included_patient_count": int(
            fold_artifact[canonical.PROTECTED_PATIENT_KEY].nunique()
        ),
    }


def _config_sha256(config: Mapping[str, Any]) -> str:
    payload = json.dumps(
        config,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _code_sha256() -> str:
    return canonical.code_sha256(
        paths=(
            Path(__file__),
            Path(canonical.__file__),
            Path(canonical.p2.__file__),
            Path(p1.__file__),
            Path(p1_audit.__file__),
            Path(p2_audit.__file__),
        )
    )


def build_fold_manifest(
    *,
    canonical_artifact_sha256: str,
    canonical_sidecar_sha256: str,
    config_sha256: str,
    code_sha256: str,
    generated_at_utc: str,
    settings: NestedFoldSettings,
    metadata: NestedFoldMetadata,
) -> dict[str, Any]:
    return {
        "manifest_version": FOLD_MANIFEST_VERSION,
        "canonical_artifact_sha256": canonical_artifact_sha256,
        "canonical_sidecar_sha256": canonical_sidecar_sha256,
        "canonical_outcome_version": settings.outcome_version,
        "config_sha256": config_sha256,
        "code_sha256": code_sha256,
        "split_policy_version": settings.policy_version,
        "generated_at_utc": generated_at_utc,
        "outer": {
            "strategy": settings.outer_strategy,
            "training_start": settings.training_start,
            "training_end": settings.training_end,
            "validation_start": settings.validation_start,
            "validation_end": settings.validation_end,
            "forbidden_start": settings.forbidden_start,
            "patient_pure": True,
            "validation_used_for_model_selection": False,
        },
        "inner": {
            "strategy": settings.inner_strategy,
            "group": settings.group,
            "n_splits": settings.n_splits,
            "seed": settings.seed,
            "hyperparameter_selection_scope": settings.hyperparameter_selection_scope,
            "preprocessing_fit_scope": settings.preprocessing_fit_scope,
            "calibration_selection_scope": settings.calibration_selection_scope,
        },
        "p1_outer_manifest_sha256": metadata.p1_outer_manifest_sha256,
        "p1_inner_manifest_sha256": metadata.p1_inner_manifest_sha256,
        "counts": {
            "included_episodes": metadata.included_episode_count,
            "training_episodes": metadata.training_episode_count,
            "temporal_validation_episodes": metadata.validation_episode_count,
            "included_patients": metadata.included_patient_count,
            "excluded_cross_period_history_episodes": (
                metadata.excluded_cross_period_episode_count
            ),
        },
    }


def _validate_fold_manifest(manifest: Mapping[str, Any]) -> None:
    if set(manifest) != {
        "manifest_version",
        "fold_artifact_sha256",
        "canonical_artifact_sha256",
        "canonical_sidecar_sha256",
        "canonical_outcome_version",
        "config_sha256",
        "code_sha256",
        "split_policy_version",
        "generated_at_utc",
        "outer",
        "inner",
        "p1_outer_manifest_sha256",
        "p1_inner_manifest_sha256",
        "counts",
    }:
        raise PreflightBlocked("nested fold manifest invalid")
    hash_fields = (
        "fold_artifact_sha256",
        "canonical_artifact_sha256",
        "canonical_sidecar_sha256",
        "config_sha256",
        "code_sha256",
        "p1_outer_manifest_sha256",
        "p1_inner_manifest_sha256",
    )
    generated_at = manifest.get("generated_at_utc")
    try:
        parsed_generated_at = datetime.strptime(
            str(generated_at), "%Y-%m-%dT%H:%M:%SZ"
        )
    except (TypeError, ValueError) as exc:
        raise PreflightBlocked("nested fold manifest invalid") from exc
    if (
        manifest.get("manifest_version") != FOLD_MANIFEST_VERSION
        or manifest.get("split_policy_version") != SPLIT_POLICY_VERSION
        or manifest.get("canonical_outcome_version")
        not in canonical.p2.SUPPORTED_OUTCOME_VERSIONS
        or not isinstance(generated_at, str)
        or parsed_generated_at.tzinfo is not None
        or any(
            not isinstance(manifest.get(field), str)
            or p2_audit.SHA256_PATTERN.fullmatch(str(manifest[field])) is None
            for field in hash_fields
        )
    ):
        raise PreflightBlocked("nested fold manifest invalid")
    outer = _mapping(manifest.get("outer"), "nested fold manifest invalid")
    inner = _mapping(manifest.get("inner"), "nested fold manifest invalid")
    counts = _mapping(manifest.get("counts"), "nested fold manifest invalid")
    if (
        not isinstance(outer.get("patient_pure"), bool)
        or not isinstance(
            outer.get("validation_used_for_model_selection"), bool
        )
        or not _strict_int(inner.get("n_splits"))
        or not _strict_int(inner.get("seed"))
    ):
        raise PreflightBlocked("nested fold manifest invalid")
    if outer != {
        "strategy": OUTER_STRATEGY,
        "training_start": "2016-01-01",
        "training_end": "2023-12-31",
        "validation_start": "2024-01-01",
        "validation_end": "2025-12-31",
        "forbidden_start": "2026-01-01",
        "patient_pure": True,
        "validation_used_for_model_selection": False,
    }:
        raise PreflightBlocked("nested fold manifest invalid")
    if inner != {
        "strategy": INNER_STRATEGY,
        "group": "patient",
        "n_splits": 5,
        "seed": 42,
        "hyperparameter_selection_scope": "inner_folds_only",
        "preprocessing_fit_scope": "inner_training_only",
        "calibration_selection_scope": "inner_folds_only",
    }:
        raise PreflightBlocked("nested fold manifest invalid")
    if set(counts) != {
        "included_episodes",
        "training_episodes",
        "temporal_validation_episodes",
        "included_patients",
        "excluded_cross_period_history_episodes",
    } or any(not _strict_int(value) or int(value) < 0 for value in counts.values()):
        raise PreflightBlocked("nested fold manifest invalid")
    if (
        counts["included_episodes"]
        != counts["training_episodes"]
        + counts["temporal_validation_episodes"]
        or counts["training_episodes"] <= 0
        or counts["temporal_validation_episodes"] <= 0
        or counts["included_patients"] <= 0
        or counts["included_patients"] > counts["included_episodes"]
    ):
        raise PreflightBlocked("nested fold manifest invalid")


def write_nested_fold_bundle(
    artifact: pd.DataFrame,
    manifest: Mapping[str, Any],
    *,
    artifact_path: Path,
    manifest_path: Path,
) -> tuple[Path, Path, dict[str, Any]]:
    if list(artifact.columns) != list(FOLD_COLUMNS):
        raise PreflightBlocked("nested fold artifact schema invalid")
    artifact_payload = pickle.dumps(artifact, protocol=pickle.HIGHEST_PROTOCOL)
    finalized_manifest = dict(manifest)
    finalized_manifest["fold_artifact_sha256"] = hashlib.sha256(
        artifact_payload
    ).hexdigest()
    _validate_fold_manifest(finalized_manifest)
    roles = artifact["outer_role"]
    observed_counts = {
        "included_episodes": int(len(artifact)),
        "training_episodes": int(roles.eq("training").sum()),
        "temporal_validation_episodes": int(
            roles.eq("temporal_validation").sum()
        ),
        "included_patients": int(
            artifact[canonical.PROTECTED_PATIENT_KEY].nunique(dropna=True)
        ),
    }
    declared_counts = _mapping(
        finalized_manifest.get("counts"), "nested fold manifest invalid"
    )
    if any(
        declared_counts.get(field) != value
        for field, value in observed_counts.items()
    ):
        raise PreflightBlocked("nested fold manifest count mismatch")
    manifest_payload = (
        json.dumps(
            finalized_manifest,
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
        )
        + "\n"
    ).encode("utf-8")
    artifact_written, manifest_written = (
        canonical.publish_private_pickle_json_bundle(
            artifact_payload,
            manifest_payload,
            artifact_path=artifact_path,
            manifest_path=manifest_path,
            artifact_temp_prefix="p2-nested-fold",
            manifest_temp_prefix="p2-nested-manifest",
        )
    )
    return artifact_written, manifest_written, finalized_manifest


def _validate_runtime_paths(
    settings: NestedFoldSettings,
) -> tuple[Path, Path]:
    inputs = (
        settings.canonical_artifact_path,
        settings.canonical_manifest_path,
    )
    manifest_target = p2_audit._validate_output_path(
        settings.fold_manifest_path, inputs
    )
    artifact_target = canonical._validate_artifact_output_path(
        settings.fold_artifact_path, input_paths=inputs
    )
    if artifact_target.parent != manifest_target.parent:
        raise PreflightBlocked("nested fold output bundle path invalid")
    _validate_private_input_paths(settings)
    return artifact_target, manifest_target


def _block(code: str, exc: Exception) -> NestedFoldFinalizationBlocked:
    if isinstance(exc, NestedFoldFinalizationBlocked):
        return exc
    if code == "NESTED_SPLIT_INTERNAL_ERROR":
        candidate = getattr(exc, "blocker_code", str(exc))
        if candidate in INVARIANT_FAILURE_SUBSTAGE_BY_CODE:
            return NestedFoldFinalizationBlocked(str(candidate))
    return NestedFoldFinalizationBlocked(code)


def run_nested_fold_finalization(
    config: Mapping[str, Any],
) -> NestedFoldResult:
    """Generate only the protected fold bundle; never train or refit outcomes."""

    try:
        settings = validate_nested_fold_config(config)
        artifact_target, manifest_target = _validate_runtime_paths(settings)
    except Exception as exc:
        raise _block("NESTED_FOLD_CONTRACT_INVALID", exc) from exc
    try:
        frame, _, canonical_sha, sidecar_sha = load_verified_canonical_bundle(
            settings.canonical_artifact_path,
            settings.canonical_manifest_path,
            expected_counts=canonical.PRODUCTION_COUNTS,
            expected_outcome_version=settings.outcome_version,
        )
    except Exception as exc:
        raise _block("CANONICAL_BUNDLE_INVALID", exc) from exc
    try:
        fold_artifact, metadata, _ = build_nested_fold_artifact(
            frame, settings=settings
        )
    except Exception as exc:
        raise _block("NESTED_SPLIT_INTERNAL_ERROR", exc) from exc
    try:
        manifest = build_fold_manifest(
            canonical_artifact_sha256=canonical_sha,
            canonical_sidecar_sha256=sidecar_sha,
            config_sha256=_config_sha256(config),
            code_sha256=_code_sha256(),
            generated_at_utc=datetime.now(timezone.utc).isoformat(
                timespec="seconds"
            ).replace("+00:00", "Z"),
            settings=settings,
            metadata=metadata,
        )
        fold_written, manifest_written, _ = write_nested_fold_bundle(
            fold_artifact,
            manifest,
            artifact_path=artifact_target,
            manifest_path=manifest_target,
        )
    except Exception as exc:
        raise _block("FOLD_BUNDLE_WRITE_FAILED", exc) from exc
    return NestedFoldResult(fold_written, manifest_written)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Protected nested temporal/SGKF fold finalization"
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--validate-config-only", action="store_true")
    return parser


def _print_blocked(exc: NestedFoldFinalizationBlocked) -> None:
    diagnostics = exc.class_support_diagnostics
    problem_part = ""
    if diagnostics is not None:
        problem_inner_fold = "NA"
        if diagnostics.problem_inner_fold is not None:
            problem_inner_fold = str(diagnostics.problem_inner_fold)
        problem_part = f"problem_inner_fold={problem_inner_fold}, "
    print(
        "[p2.nested_fold] status=BLOCKED, "
        f"failure_substage={exc.failure_substage}, "
        f"blocker_code={exc.blocker_code}, "
        f"{problem_part}"
        "row_level_output=0, identifiers_rendered=0"
    )
    if diagnostics is None:
        return

    counts = {
        "canonical_total": diagnostics.canonical_total,
        "unresolved_excluded": diagnostics.unresolved_excluded,
        "outer_train": diagnostics.outer_train,
        "outer_validation": diagnostics.outer_validation,
        "temporal_carryover_excluded": (
            diagnostics.temporal_carryover_excluded
        ),
        "outer_train_class_0_episodes": (
            diagnostics.outer_class_episode_counts[0]
        ),
        "outer_train_class_1_episodes": (
            diagnostics.outer_class_episode_counts[1]
        ),
        "outer_train_class_0_patient_groups": (
            diagnostics.outer_class_patient_counts[0]
        ),
        "outer_train_class_1_patient_groups": (
            diagnostics.outer_class_patient_counts[1]
        ),
        "outer_train_readmission_pass": (
            diagnostics.outer_readmission_counts[0]
        ),
        "outer_train_readmission_failure": (
            diagnostics.outer_readmission_counts[1]
        ),
        "outer_train_readmission_unresolved": (
            diagnostics.outer_readmission_counts[2]
        ),
    }
    suppress_counts: set[str] = set()
    if exc.blocker_code == "OUTER_TRAIN_LABEL_DOMAIN_INVALID":
        suppress_counts.update(
            {
                "outer_train_class_0_episodes",
                "outer_train_class_1_episodes",
                "outer_train_class_0_patient_groups",
                "outer_train_class_1_patient_groups",
            }
        )
    flags: dict[str, bool] = {
        "complementary_suppression": True,
    }
    if (
        diagnostics.inner_train_class_counts is not None
        and diagnostics.inner_validation_class_counts is not None
    ):
        counts.update(
            {
                "inner_train_class_0_episodes": (
                    diagnostics.inner_train_class_counts[0]
                ),
                "inner_train_class_1_episodes": (
                    diagnostics.inner_train_class_counts[1]
                ),
                "inner_validation_class_0_episodes": (
                    diagnostics.inner_validation_class_counts[0]
                ),
                "inner_validation_class_1_episodes": (
                    diagnostics.inner_validation_class_counts[1]
                ),
            }
        )
        flags.update(
            {
                "inner_train_class_0_present": (
                    diagnostics.inner_train_class_counts[0] > 0
                ),
                "inner_train_class_1_present": (
                    diagnostics.inner_train_class_counts[1] > 0
                ),
                "inner_validation_class_0_present": (
                    diagnostics.inner_validation_class_counts[0] > 0
                ),
                "inner_validation_class_1_present": (
                    diagnostics.inner_validation_class_counts[1] > 0
                ),
            }
        )
    reporter = p1.AggregateReporter(
        min_cell_count=CLASS_SUPPORT_MIN_CELL_COUNT
    )
    reporter.emit(
        "p2.nested_fold.class_support",
        status="BLOCKED",
        counts=counts,
        flags=flags,
        suppress_counts=suppress_counts,
    )
    group_status = exc.insufficient_group_status
    if group_status is not None:
        print(
            "[p2.nested_fold.group_support_state] status=BLOCKED, "
            "deficient_outcome_class="
            f"{group_status.deficient_outcome_class}, "
            "success_meets_5fold_group_requirement="
            f"{int(group_status.success_meets_5fold_group_requirement)}, "
            "failure_meets_5fold_group_requirement="
            f"{int(group_status.failure_meets_5fold_group_requirement)}, "
            "readmission_explanation="
            f"{group_status.readmission_explanation}, "
            "derived_readmission_lineage="
            f"{group_status.derived_readmission_lineage}, "
            "row_level_output=0, identifiers_rendered=0"
        )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config = p2_audit.read_config(args.config)
        settings = validate_nested_fold_config(config)
        if args.validate_config_only:
            print(
                "[p2.nested_fold.config] status=READY, "
                f"policy_version={settings.policy_version}, "
                f"outcome_version={settings.outcome_version}, "
                f"policy_confirmed={int(settings.policy_confirmed)}, "
                f"inner_n_splits={settings.n_splits}, seed={settings.seed}, "
                "outer_validation_model_selection=0, loader_calls=0, "
                "files_written=0, training_run=0, row_level_output=0, "
                "identifiers_rendered=0"
            )
            return 0
        run_nested_fold_finalization(config)
    except NestedFoldFinalizationBlocked as exc:
        _print_blocked(exc)
        return 2
    except Exception:
        _print_blocked(
            NestedFoldFinalizationBlocked("NESTED_FOLD_CONFIG_READ_FAILED")
        )
        return 2
    print(
        "[p2.nested_fold] status=PASS, fold_written=1, manifest_written=1, "
        "outer_patient_overlap=0, inner_patient_overlap=0, "
        "forbidden_2026_episodes=0, training_run=0, row_level_output=0, "
        "identifiers_rendered=0"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
