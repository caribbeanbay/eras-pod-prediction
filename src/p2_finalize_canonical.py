"""Production finalization of the protected P2 canonical episode artifact.

The command reads only the approved stage12 source through the existing P2
SHA and restricted-loader path.  It reuses the P2 reconciliation computation
and never derives a second clinical label.  Patient-level values are written
only to the private canonical pickle; stdout and the sidecar contain fixed
status fields and non-identifying aggregates/digests only.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import io
import json
import os
import pickle
import secrets
import stat
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd

import p1_preflight as p1
import p1_preflight_audit as p1_audit
import p2_v3_reconciliation as p2
import p2_v3_reconciliation_audit as p2_audit
from p1_preflight import (
    AggregateReporter,
    PreflightBlocked,
    PreflightGate,
    build_development_fold_lock,
    development_train_validation_split,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RECONCILIATION_CONFIG = (
    PROJECT_ROOT / "configs" / "p2_v3_reconciliation.toml"
)
DEFAULT_FINALIZATION_CONFIG = (
    PROJECT_ROOT / "configs" / "p2_canonical_finalization.toml"
)
MANIFEST_VERSION = "p2_canonical_finalization_v1"
FOLD_STRATEGY = "stratified_group_kfold"

PROTECTED_EPISODE_KEY = "protected_episode_key"
PROTECTED_PATIENT_KEY = "protected_patient_group_key"
CANONICAL_LABEL = "canonical_v3_label"
MODELING_ELIGIBLE = "modeling_eligible"
MODELING_FOLD = "modeling_fold"

CANONICAL_COLUMNS = (
    PROTECTED_EPISODE_KEY,
    PROTECTED_PATIENT_KEY,
    "index_surgery_date",
    "surgery_group",
    "complication_status",
    "discharge_status",
    "readmission_status",
    "composite_outcome_status",
    CANONICAL_LABEL,
    MODELING_ELIGIBLE,
    "outcome_version",
    MODELING_FOLD,
)

PRODUCTION_COUNTS = {
    "episode_count": 6857,
    "patient_count": 6802,
    "DG_PPG_episodes": 5213,
    "TG_PG_episodes": 1644,
}


class CanonicalFinalizationBlocked(PreflightBlocked):
    """PHI-free production finalization failure."""

    def __init__(
        self,
        stage: str,
        blocker_code: str,
        *,
        exception_type: str = "PreflightBlocked",
    ) -> None:
        super().__init__(blocker_code)
        self.stage = stage
        self.blocker_code = blocker_code
        self.exception_type = exception_type


@dataclass(frozen=True)
class FinalizationSettings:
    artifact_path: Path
    manifest_path: Path
    outcome_version: str
    expected_episode_count: int
    expected_patient_count: int
    expected_dg_ppg_episodes: int
    expected_tg_pg_episodes: int
    fold_generate: bool
    fold_policy_confirmed: bool
    fold_strategy: str
    fold_seed: int
    fold_n_splits: int
    fold_validation_fold: int
    fold_candidate_source: str

    @property
    def expected_counts(self) -> dict[str, int]:
        return {
            "episode_count": self.expected_episode_count,
            "patient_count": self.expected_patient_count,
            "DG_PPG_episodes": self.expected_dg_ppg_episodes,
            "TG_PG_episodes": self.expected_tg_pg_episodes,
        }


@dataclass(frozen=True)
class FoldMetadata:
    generated: bool
    policy_confirmed: bool
    strategy: str
    seed: int
    n_splits: int
    validation_fold: int
    p1_manifest_sha256: str | None


@dataclass(frozen=True)
class FinalizationResult:
    artifact_path: Path
    manifest_path: Path
    episode_count: int
    patient_count: int
    fold_metadata: FoldMetadata


def _mapping(value: object, message: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise PreflightBlocked(message)
    return value


def _strict_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _nonempty(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def validate_finalization_config(
    config: Mapping[str, Any],
) -> FinalizationSettings:
    """Validate the non-clinical persistence and optional fold contract."""

    if set(config) != {"canonical", "fold"}:
        raise PreflightBlocked("P2 finalization configuration invalid")
    canonical = _mapping(
        config.get("canonical"), "P2 canonical persistence contract missing"
    )
    fold = _mapping(config.get("fold"), "P2 fold policy contract missing")
    if set(canonical) != {
        "outcome_version",
        "artifact_path",
        "manifest_path",
        "expected_episode_count",
        "expected_patient_count",
        "expected_dg_ppg_episodes",
        "expected_tg_pg_episodes",
    }:
        raise PreflightBlocked("P2 canonical persistence contract invalid")
    if set(fold) != {
        "generate",
        "policy_confirmed",
        "strategy",
        "seed",
        "n_splits",
        "validation_fold",
        "candidate_source",
    }:
        raise PreflightBlocked("P2 fold policy contract invalid")

    expected = {
        "episode_count": canonical.get("expected_episode_count"),
        "patient_count": canonical.get("expected_patient_count"),
        "DG_PPG_episodes": canonical.get("expected_dg_ppg_episodes"),
        "TG_PG_episodes": canonical.get("expected_tg_pg_episodes"),
    }
    artifact_value = canonical.get("artifact_path")
    manifest_value = canonical.get("manifest_path")
    if (
        canonical.get("outcome_version") not in p2.SUPPORTED_OUTCOME_VERSIONS
        or not _nonempty(artifact_value)
        or not _nonempty(manifest_value)
        or Path(str(artifact_value)).suffix.lower() != ".pkl"
        or not Path(str(manifest_value)).name.lower().endswith(".manifest.json")
        or Path(str(artifact_value)) == Path(str(manifest_value))
        or any(not _strict_int(value) for value in expected.values())
        or expected != PRODUCTION_COUNTS
    ):
        raise PreflightBlocked("P2 canonical persistence contract invalid")

    generate = fold.get("generate")
    confirmed = fold.get("policy_confirmed")
    n_splits = fold.get("n_splits")
    seed = fold.get("seed")
    validation_fold = fold.get("validation_fold")
    if (
        not isinstance(generate, bool)
        or not isinstance(confirmed, bool)
        or fold.get("strategy") != FOLD_STRATEGY
        or not _strict_int(seed)
        or not _strict_int(n_splits)
        or int(n_splits) < 2
        or not _strict_int(validation_fold)
        or not 0 <= int(validation_fold) < int(n_splits)
        or fold.get("candidate_source") != "p1_preflight.fold_lock"
        or (generate and not confirmed)
    ):
        raise PreflightBlocked("P2 fold policy contract invalid")

    return FinalizationSettings(
        artifact_path=p2_audit._resolve_path(str(canonical["artifact_path"])),
        manifest_path=p2_audit._resolve_path(str(canonical["manifest_path"])),
        outcome_version=str(canonical["outcome_version"]),
        expected_episode_count=int(canonical["expected_episode_count"]),
        expected_patient_count=int(canonical["expected_patient_count"]),
        expected_dg_ppg_episodes=int(canonical["expected_dg_ppg_episodes"]),
        expected_tg_pg_episodes=int(canonical["expected_tg_pg_episodes"]),
        fold_generate=generate,
        fold_policy_confirmed=confirmed,
        fold_strategy=str(fold["strategy"]),
        fold_seed=int(seed),
        fold_n_splits=int(n_splits),
        fold_validation_fold=int(validation_fold),
        fold_candidate_source=str(fold["candidate_source"]),
    )


def _validate_artifact_output_path(
    output_path: Path, *, input_paths: Sequence[Path]
) -> Path:
    """Allow one non-followed pickle directly under the existing P2 root."""

    raw = p2_audit._resolve_path(output_path)
    trusted_root = Path(p1_audit.TRUSTED_INPUT_ROOT).absolute()
    output_root = Path(p2_audit.P2_OUTPUT_ROOT).absolute()
    if raw.is_symlink() or raw.suffix.lower() != ".pkl":
        raise PreflightBlocked("P2 canonical artifact path invalid")
    for candidate in (output_root, raw.parent, raw):
        try:
            relative = candidate.relative_to(trusted_root)
        except ValueError as exc:
            raise PreflightBlocked("P2 canonical artifact path invalid") from exc
        current = trusted_root
        if current.is_symlink():
            raise PreflightBlocked("P2 canonical artifact path invalid")
        for part in relative.parts:
            current = current / part
            if current.is_symlink():
                raise PreflightBlocked("P2 canonical artifact path invalid")
    resolved = raw.resolve(strict=False)
    root = output_root.resolve(strict=False)
    if resolved.parent != root:
        raise PreflightBlocked("P2 canonical artifact path invalid")
    if resolved in {path.resolve(strict=False) for path in input_paths}:
        raise PreflightBlocked("P2 canonical artifact path invalid")
    if resolved.exists() or resolved.is_symlink():
        raise PreflightBlocked("P2 canonical artifact already exists")
    if resolved.parent.exists() and (
        resolved.parent.is_symlink() or not resolved.parent.is_dir()
    ):
        raise PreflightBlocked("P2 canonical artifact path invalid")
    return resolved


def _required_stage12_columns(
    config: Mapping[str, Any], stage12_spec: Mapping[str, Any]
) -> tuple[str, ...]:
    cohort = _mapping(config.get("cohort"), "P2 cohort contract missing")
    version3 = _mapping(config.get("version3"), "P2 Version 3 contract missing")
    complication = _mapping(
        version3.get("complication"), "P2 complication contract missing"
    )
    surgery = _mapping(version3.get("surgery"), "P2 surgery contract missing")
    discharge = _mapping(
        version3.get("discharge"), "P2 discharge contract missing"
    )
    readmission = _mapping(
        version3.get("readmission"), "P2 readmission contract missing"
    )
    columns = (
        str(cohort.get("patient_col", "")),
        str(cohort.get("surgery_date_col", "")),
        str(complication.get("column", "")),
        str(complication.get("early_cx_column", "")),
        str(surgery.get("column", "")),
        str(discharge.get("column", "")),
        str(readmission.get("indicator_column", "")),
        str(readmission.get("readmission_date_column", "")),
        str(stage12_spec.get("label_col", "")),
    )
    if any(not column for column in columns) or len(columns) != len(set(columns)):
        raise PreflightBlocked("P2 selected stage12 columns invalid")
    return columns


def _component_status(
    *,
    passed: pd.Series,
    failed: pd.Series,
    unresolved: pd.Series,
    index: pd.Index,
) -> pd.Series:
    masks = [mask.reindex(index).fillna(False).astype(bool) for mask in (passed, failed, unresolved)]
    membership = sum(mask.astype("int8") for mask in masks)
    if not membership.eq(1).all():
        raise PreflightBlocked("P2 component status partition invalid")
    status = pd.Series(pd.NA, index=index, dtype="string")
    status.loc[masks[0]] = "pass"
    status.loc[masks[1]] = "failure"
    status.loc[masks[2]] = "unresolved"
    return status


def materialize_canonical_artifact(
    reconciled: pd.DataFrame, *, outcome_version: str
) -> pd.DataFrame:
    """Select the protected allowlist without recomputing the V3 label."""

    required = {
        "episode_key",
        "patient_id",
        "index_surgery_date",
        "_v3_surgery_group",
        "_v3_complication_known",
        "_v3_complication_unresolved",
        "_v3_failure_complication",
        "_v3_discharge_known",
        "_v3_failure_delayed_discharge",
        "_v3_readmission_known",
        "_v3_readmission_unresolved",
        "_v3_failure_readmission",
        p2.OUTCOME_STATE,
        p2.OUTPUT_LABEL,
        "_v3_modeling_eligible",
    }
    if not required.issubset(reconciled.columns):
        raise PreflightBlocked("P2 canonical materialization contract missing")
    index = reconciled.index
    complication_failed = reconciled["_v3_failure_complication"].astype(bool)
    complication_known = reconciled["_v3_complication_known"].astype(bool)
    discharge_failed = reconciled["_v3_failure_delayed_discharge"].astype(bool)
    discharge_known = reconciled["_v3_discharge_known"].astype(bool)
    readmission_failed = reconciled["_v3_failure_readmission"].astype(bool)
    readmission_known = reconciled["_v3_readmission_known"].astype(bool)

    artifact = pd.DataFrame(index=index)
    artifact[PROTECTED_EPISODE_KEY] = reconciled["episode_key"].astype("string")
    artifact[PROTECTED_PATIENT_KEY] = reconciled["patient_id"].astype("string")
    artifact["index_surgery_date"] = reconciled["index_surgery_date"]
    artifact["surgery_group"] = reconciled["_v3_surgery_group"].astype("string")
    artifact["complication_status"] = _component_status(
        passed=complication_known & ~complication_failed,
        failed=complication_failed,
        unresolved=reconciled["_v3_complication_unresolved"],
        index=index,
    )
    artifact["discharge_status"] = _component_status(
        passed=discharge_known & ~discharge_failed,
        failed=discharge_failed,
        unresolved=~discharge_known,
        index=index,
    )
    artifact["readmission_status"] = _component_status(
        passed=readmission_known & ~readmission_failed,
        failed=readmission_failed,
        unresolved=reconciled["_v3_readmission_unresolved"],
        index=index,
    )
    artifact["composite_outcome_status"] = reconciled[p2.OUTCOME_STATE].astype("string")
    artifact[CANONICAL_LABEL] = reconciled[p2.OUTPUT_LABEL].astype("Int64")
    artifact[MODELING_ELIGIBLE] = reconciled["_v3_modeling_eligible"].astype(bool)
    artifact["outcome_version"] = pd.Series(
        outcome_version, index=index, dtype="string"
    )
    artifact[MODELING_FOLD] = pd.Series(pd.NA, index=index, dtype="Int64")
    artifact = artifact.loc[:, list(CANONICAL_COLUMNS)].reset_index(drop=True)
    artifact.attrs.clear()
    return artifact


def attach_modeling_folds(
    artifact: pd.DataFrame,
    *,
    settings: FinalizationSettings,
    hospital_timezone: str,
) -> tuple[pd.DataFrame, FoldMetadata]:
    """Optionally attach P1 patient-grouped folds to resolved episodes only."""

    out = artifact.copy()
    if MODELING_FOLD not in out.columns:
        out[MODELING_FOLD] = pd.Series(pd.NA, index=out.index, dtype="Int64")
    out[MODELING_FOLD] = pd.Series(pd.NA, index=out.index, dtype="Int64")
    metadata = FoldMetadata(
        generated=False,
        policy_confirmed=settings.fold_policy_confirmed,
        strategy=settings.fold_strategy,
        seed=settings.fold_seed,
        n_splits=settings.fold_n_splits,
        validation_fold=settings.fold_validation_fold,
        p1_manifest_sha256=None,
    )
    if not settings.fold_generate:
        return out, metadata
    if not settings.fold_policy_confirmed:
        raise PreflightBlocked("P2 fold policy is not confirmed")
    if settings.fold_strategy != FOLD_STRATEGY:
        raise PreflightBlocked("P2 fold strategy invalid")

    modeling = out[MODELING_ELIGIBLE].fillna(False).astype(bool)
    fold_source = out.loc[
        modeling,
        [
            PROTECTED_PATIENT_KEY,
            PROTECTED_EPISODE_KEY,
            "index_surgery_date",
            CANONICAL_LABEL,
        ],
    ].rename(
        columns={
            PROTECTED_PATIENT_KEY: "patient_id",
            PROTECTED_EPISODE_KEY: "episode_key",
        }
    ).reset_index(drop=True)
    if fold_source.empty or fold_source[CANONICAL_LABEL].isna().any():
        raise PreflightBlocked("P2 modeling fold source invalid")

    fold_map = build_development_fold_lock(
        fold_source,
        label_col=CANONICAL_LABEL,
        n_splits=settings.fold_n_splits,
        seed=settings.fold_seed,
        validation_fold=settings.fold_validation_fold,
        hospital_timezone=hospital_timezone,
    )
    gate = PreflightGate(
        AggregateReporter(min_cell_count=p2.MIN_P2_CELL_COUNT, stream=io.StringIO())
    )
    roles = development_train_validation_split(
        fold_source,
        fold_map,
        validation_fold=settings.fold_validation_fold,
        label_col=CANONICAL_LABEL,
        gate=gate,
        hospital_timezone=hospital_timezone,
    )
    if not gate.ready:
        raise PreflightBlocked("P2 development fold validation failed")
    if len(roles["train"]) + len(roles["validation"]) != len(fold_source):
        raise PreflightBlocked("P2 development fold validation failed")

    episode_assignment = fold_source[["patient_id", "episode_key"]].merge(
        fold_map[["patient_id", "fold"]],
        on="patient_id",
        how="left",
        validate="many_to_one",
    )
    p2.validate_episode_fold_assignment(episode_assignment)
    if episode_assignment["fold"].isna().any():
        raise PreflightBlocked("P2 development fold assignment incomplete")
    fold_by_episode = episode_assignment.set_index("episode_key")["fold"]
    assigned = out.loc[modeling, PROTECTED_EPISODE_KEY].map(fold_by_episode)
    if assigned.isna().any():
        raise PreflightBlocked("P2 development fold assignment incomplete")
    out.loc[modeling, MODELING_FOLD] = pd.array(assigned, dtype="Int64")
    out[MODELING_FOLD] = out[MODELING_FOLD].astype("Int64")

    manifest_hash = fold_map.attrs.get("manifest_hash")
    if (
        not isinstance(manifest_hash, str)
        or p2_audit.SHA256_PATTERN.fullmatch(manifest_hash) is None
    ):
        raise PreflightBlocked("P2 fold manifest hash invalid")
    return out, FoldMetadata(
        generated=True,
        policy_confirmed=True,
        strategy=settings.fold_strategy,
        seed=settings.fold_seed,
        n_splits=settings.fold_n_splits,
        validation_fold=settings.fold_validation_fold,
        p1_manifest_sha256=manifest_hash,
    )


def validate_canonical_invariants(
    artifact: pd.DataFrame,
    *,
    expected_counts: Mapping[str, int],
    fold_generated: bool,
) -> dict[str, int]:
    """Hard-fail every final canonical identity, partition, and fold invariant."""

    if list(artifact.columns) != list(CANONICAL_COLUMNS):
        raise PreflightBlocked("P2 canonical artifact schema invalid")
    if set(expected_counts) != set(PRODUCTION_COUNTS) or any(
        not _strict_int(value) or int(value) < 0 for value in expected_counts.values()
    ):
        raise PreflightBlocked("P2 canonical count contract invalid")
    episode_count = int(len(artifact))
    patient_count = int(artifact[PROTECTED_PATIENT_KEY].nunique(dropna=True))
    group_counts = artifact["surgery_group"].value_counts(dropna=False)
    observed = {
        "episode_count": episode_count,
        "patient_count": patient_count,
        "DG_PPG_episodes": int(group_counts.get("DG_PPG", 0)),
        "TG_PG_episodes": int(group_counts.get("TG_PG", 0)),
    }
    if observed != dict(expected_counts):
        raise PreflightBlocked("P2 canonical count invariant failed")
    if observed["DG_PPG_episodes"] + observed["TG_PG_episodes"] != episode_count:
        raise PreflightBlocked("P2 surgery group partition invariant failed")

    episode_key = artifact[PROTECTED_EPISODE_KEY].astype("string")
    patient_key = artifact[PROTECTED_PATIENT_KEY].astype("string")
    if (
        episode_key.isna().any()
        or episode_key.str.strip().fillna("").eq("").any()
        or episode_key.duplicated().any()
        or patient_key.isna().any()
        or patient_key.str.strip().fillna("").eq("").any()
        or artifact["index_surgery_date"].isna().any()
    ):
        raise PreflightBlocked("P2 canonical protected key invariant failed")
    if artifact.duplicated(
        [PROTECTED_PATIENT_KEY, "index_surgery_date"], keep=False
    ).any():
        raise PreflightBlocked("P2 canonical same-day episode duplicate")

    component_values = {"pass", "failure", "unresolved"}
    for column in (
        "complication_status",
        "discharge_status",
        "readmission_status",
    ):
        counts = artifact[column].value_counts(dropna=False)
        if (
            not artifact[column].isin(component_values).all()
            or int(sum(int(counts.get(value, 0)) for value in component_values))
            != episode_count
        ):
            raise PreflightBlocked("P2 component status partition invariant failed")
    outcome_values = {"success", "failure", "outcome_unresolved"}
    composite_counts = artifact["composite_outcome_status"].value_counts(dropna=False)
    if (
        not artifact["composite_outcome_status"].isin(outcome_values).all()
        or int(sum(int(composite_counts.get(value, 0)) for value in outcome_values))
        != episode_count
    ):
        raise PreflightBlocked("P2 composite status partition invariant failed")

    labels = artifact[CANONICAL_LABEL].astype("Int64")
    composite = artifact["composite_outcome_status"]
    if (
        not labels.dropna().isin([0, 1]).all()
        or not labels.loc[composite.eq("success")].eq(1).all()
        or not labels.loc[composite.eq("failure")].eq(0).all()
        or labels.loc[composite.eq("outcome_unresolved")].notna().any()
    ):
        raise PreflightBlocked("P2 canonical label invariant failed")
    modeling = artifact[MODELING_ELIGIBLE]
    if modeling.isna().any() or not modeling.isin([True, False]).all():
        raise PreflightBlocked("P2 modeling eligibility invariant failed")
    modeling = modeling.astype(bool)
    unresolved = composite.eq("outcome_unresolved")
    assigned = artifact[MODELING_FOLD].notna()
    if (
        (unresolved & modeling).any()
        or (unresolved & assigned).any()
        or (modeling & labels.isna()).any()
        or (modeling & unresolved).any()
    ):
        raise PreflightBlocked("P2 unresolved modeling exclusion invariant failed")
    if fold_generated:
        if not assigned.equals(modeling):
            raise PreflightBlocked("P2 modeling fold membership invariant failed")
    elif assigned.any():
        raise PreflightBlocked("P2 unapproved fold assignment detected")
    if assigned.any() and artifact.loc[assigned].groupby(
        PROTECTED_PATIENT_KEY, sort=False
    )[MODELING_FOLD].nunique(dropna=False).gt(1).any():
        raise PreflightBlocked("P2 patient crosses modeling folds")
    if artifact["outcome_version"].isna().any() or artifact[
        "outcome_version"
    ].nunique(dropna=False) != 1:
        raise PreflightBlocked("P2 outcome version invariant failed")
    return observed


def _canonical_json_sha256(value: object) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def configuration_sha256(
    reconciliation_config: Mapping[str, Any],
    finalization_config: Mapping[str, Any],
) -> str:
    return _canonical_json_sha256(
        {
            "reconciliation": reconciliation_config,
            "finalization": finalization_config,
        }
    )


def code_sha256(paths: Sequence[Path] | None = None) -> str:
    """Hash the exact code files that compute, split, load, and persist."""

    selected = tuple(paths) if paths is not None else (
        Path(__file__),
        Path(p2.__file__),
        Path(p2_audit.__file__),
        Path(p1.__file__),
    )
    source_root = (PROJECT_ROOT / "src").resolve(strict=True)
    digest = hashlib.sha256()
    for path in sorted((Path(item).absolute() for item in selected), key=str):
        try:
            resolved = path.resolve(strict=True)
            relative = resolved.relative_to(source_root)
            metadata = path.lstat()
        except (OSError, ValueError) as exc:
            raise PreflightBlocked("P2 code hash input invalid") from exc
        if path.is_symlink() or not stat.S_ISREG(metadata.st_mode):
            raise PreflightBlocked("P2 code hash input invalid")
        digest.update(str(relative).encode("utf-8"))
        digest.update(b"\0")
        try:
            with resolved.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
        except OSError as exc:
            raise PreflightBlocked("P2 code hash input invalid") from exc
        digest.update(b"\0")
    return digest.hexdigest()


def build_sidecar_manifest(
    *,
    counts: Mapping[str, int],
    source_sha256: str,
    config_sha256_value: str,
    code_sha256_value: str,
    outcome_version: str,
    generated_at_utc: str,
    fold_metadata: FoldMetadata,
) -> dict[str, Any]:
    return {
        "manifest_version": MANIFEST_VERSION,
        "source_role": "stage12",
        "source_sha256": source_sha256.lower(),
        "config_sha256": config_sha256_value.lower(),
        "code_sha256": code_sha256_value.lower(),
        "outcome_version": outcome_version,
        "generated_at_utc": generated_at_utc,
        "episode_count": int(counts["episode_count"]),
        "patient_count": int(counts["patient_count"]),
        "surgery_group_counts": {
            "DG_PPG": int(counts["DG_PPG_episodes"]),
            "TG_PG": int(counts["TG_PG_episodes"]),
        },
        "fold": {
            "generated": fold_metadata.generated,
            "policy_confirmed": fold_metadata.policy_confirmed,
            "strategy": fold_metadata.strategy,
            "seed": fold_metadata.seed,
            "n_splits": fold_metadata.n_splits,
            "validation_fold": fold_metadata.validation_fold,
            "p1_manifest_sha256": fold_metadata.p1_manifest_sha256,
        },
    }


def _validate_sidecar_manifest(
    manifest: Mapping[str, Any],
    *,
    expected_outcome_version: str | None = None,
) -> None:
    if set(manifest) != {
        "manifest_version",
        "source_role",
        "source_sha256",
        "config_sha256",
        "code_sha256",
        "canonical_artifact_sha256",
        "outcome_version",
        "generated_at_utc",
        "episode_count",
        "patient_count",
        "surgery_group_counts",
        "fold",
    }:
        raise PreflightBlocked("P2 canonical sidecar manifest invalid")
    if (
        manifest.get("manifest_version") != MANIFEST_VERSION
        or manifest.get("source_role") != "stage12"
        or manifest.get("outcome_version") not in p2.SUPPORTED_OUTCOME_VERSIONS
        or any(
            not isinstance(manifest.get(name), str)
            or p2_audit.SHA256_PATTERN.fullmatch(str(manifest[name])) is None
            for name in (
                "source_sha256",
                "config_sha256",
                "code_sha256",
                "canonical_artifact_sha256",
            )
        )
        or not _nonempty(manifest.get("generated_at_utc"))
        or not _strict_int(manifest.get("episode_count"))
        or not _strict_int(manifest.get("patient_count"))
    ):
        raise PreflightBlocked("P2 canonical sidecar manifest invalid")
    if (
        expected_outcome_version is not None
        and manifest.get("outcome_version") != expected_outcome_version
    ):
        raise PreflightBlocked("P2 canonical sidecar outcome version mismatch")
    groups = _mapping(
        manifest.get("surgery_group_counts"),
        "P2 canonical sidecar manifest invalid",
    )
    fold = _mapping(manifest.get("fold"), "P2 canonical sidecar manifest invalid")
    if set(groups) != {"DG_PPG", "TG_PG"} or any(
        not _strict_int(value) for value in groups.values()
    ):
        raise PreflightBlocked("P2 canonical sidecar manifest invalid")
    if set(fold) != {
        "generated",
        "policy_confirmed",
        "strategy",
        "seed",
        "n_splits",
        "validation_fold",
        "p1_manifest_sha256",
    }:
        raise PreflightBlocked("P2 canonical sidecar manifest invalid")
    fold_hash = fold.get("p1_manifest_sha256")
    if (
        not isinstance(fold.get("generated"), bool)
        or not isinstance(fold.get("policy_confirmed"), bool)
        or fold.get("strategy") != FOLD_STRATEGY
        or not all(
            _strict_int(fold.get(name))
            for name in ("seed", "n_splits", "validation_fold")
        )
        or (
            fold_hash is not None
            and (
                not isinstance(fold_hash, str)
                or p2_audit.SHA256_PATTERN.fullmatch(fold_hash) is None
            )
        )
        or (bool(fold.get("generated")) != (fold_hash is not None))
    ):
        raise PreflightBlocked("P2 canonical sidecar manifest invalid")


def _target_absent(parent_descriptor: int, name: str) -> None:
    try:
        os.stat(name, dir_fd=parent_descriptor, follow_symlinks=False)
    except FileNotFoundError:
        return
    except OSError as exc:
        raise PreflightBlocked("P2 canonical output path changed") from exc
    raise PreflightBlocked("P2 canonical output already exists")


def _write_private_temp(
    parent_descriptor: int, *, prefix: str, payload: bytes
) -> str:
    name = f".{prefix}-{secrets.token_hex(16)}.tmp"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_CLOEXEC"):
        flags |= os.O_CLOEXEC
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = -1
    try:
        descriptor = os.open(name, flags, 0o600, dir_fd=parent_descriptor)
        os.fchmod(descriptor, 0o600)
        p2_audit._write_all(descriptor, payload)
        os.fsync(descriptor)
    except Exception:
        if descriptor >= 0:
            os.close(descriptor)
            descriptor = -1
        try:
            os.unlink(name, dir_fd=parent_descriptor)
        except OSError:
            pass
        raise
    finally:
        if descriptor >= 0:
            os.close(descriptor)
    return name


def _read_private_payload(parent_descriptor: int, name: str) -> bytes:
    flags = os.O_RDONLY
    if hasattr(os, "O_CLOEXEC"):
        flags |= os.O_CLOEXEC
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = -1
    try:
        descriptor = os.open(name, flags, dir_fd=parent_descriptor)
        before = os.fstat(descriptor)
        if (
            not stat.S_ISREG(before.st_mode)
            or stat.S_IMODE(before.st_mode) != 0o600
        ):
            raise PreflightBlocked("P2 canonical output permissions invalid")
        chunks: list[bytes] = []
        while True:
            chunk = os.read(descriptor, 1024 * 1024)
            if not chunk:
                break
            chunks.append(chunk)
        after = os.fstat(descriptor)
        payload = b"".join(chunks)
        if (
            before.st_dev != after.st_dev
            or before.st_ino != after.st_ino
            or before.st_size != after.st_size
            or before.st_mtime_ns != after.st_mtime_ns
            or before.st_ctime_ns != after.st_ctime_ns
            or len(payload) != after.st_size
        ):
            raise PreflightBlocked("P2 canonical output changed during verification")
        return payload
    except PreflightBlocked:
        raise
    except OSError as exc:
        raise PreflightBlocked("P2 canonical output verification failed") from exc
    finally:
        if descriptor >= 0:
            os.close(descriptor)


def publish_private_pickle_json_bundle(
    artifact_payload: bytes,
    manifest_payload: bytes,
    *,
    artifact_path: Path,
    manifest_path: Path,
    artifact_temp_prefix: str,
    manifest_temp_prefix: str,
) -> tuple[Path, Path]:
    """Publish exact pickle/JSON bytes with the shared private bundle writer."""

    artifact_target = Path(artifact_path).absolute()
    manifest_target = Path(manifest_path).absolute()
    safe_prefixes = (artifact_temp_prefix, manifest_temp_prefix)
    if (
        artifact_target.parent != manifest_target.parent
        or artifact_target.suffix.lower() != ".pkl"
        or not manifest_target.name.lower().endswith(".manifest.json")
        or artifact_target.name == manifest_target.name
        or not isinstance(artifact_payload, bytes)
        or not isinstance(manifest_payload, bytes)
        or not artifact_payload
        or not manifest_payload
        or any(
            not isinstance(prefix, str)
            or not 1 <= len(prefix) <= 64
            or any(
                not (character.isascii() and (character.isalnum() or character in "._-"))
                for character in prefix
            )
            for prefix in safe_prefixes
        )
    ):
        raise PreflightBlocked("P2 protected bundle path or payload invalid")

    artifact_hash = hashlib.sha256(artifact_payload).digest()
    manifest_hash = hashlib.sha256(manifest_payload).digest()
    parent_descriptor = -1
    temp_names: list[str] = []
    artifact_linked = False
    manifest_linked = False
    committed = False
    try:
        parent_descriptor = p2_audit._open_private_parent_directory(artifact_target)
        _target_absent(parent_descriptor, artifact_target.name)
        _target_absent(parent_descriptor, manifest_target.name)
        artifact_temp = _write_private_temp(
            parent_descriptor,
            prefix=artifact_temp_prefix,
            payload=artifact_payload,
        )
        temp_names.append(artifact_temp)
        manifest_temp = _write_private_temp(
            parent_descriptor,
            prefix=manifest_temp_prefix,
            payload=manifest_payload,
        )
        temp_names.append(manifest_temp)
        os.link(
            artifact_temp,
            artifact_target.name,
            src_dir_fd=parent_descriptor,
            dst_dir_fd=parent_descriptor,
            follow_symlinks=False,
        )
        artifact_linked = True
        os.link(
            manifest_temp,
            manifest_target.name,
            src_dir_fd=parent_descriptor,
            dst_dir_fd=parent_descriptor,
            follow_symlinks=False,
        )
        manifest_linked = True
        os.fsync(parent_descriptor)

        persisted_artifact = _read_private_payload(
            parent_descriptor, artifact_target.name
        )
        persisted_manifest = _read_private_payload(
            parent_descriptor, manifest_target.name
        )
        if not hmac.compare_digest(
            hashlib.sha256(persisted_artifact).digest(), artifact_hash
        ) or not hmac.compare_digest(
            hashlib.sha256(persisted_manifest).digest(), manifest_hash
        ):
            raise PreflightBlocked("P2 protected bundle persisted hash mismatch")
        committed = True
    except PreflightBlocked:
        raise
    except OSError as exc:
        raise PreflightBlocked("P2 protected bundle persistence failed") from exc
    finally:
        if parent_descriptor >= 0:
            if not committed:
                if manifest_linked:
                    try:
                        temp_stat = os.stat(
                            manifest_temp,
                            dir_fd=parent_descriptor,
                            follow_symlinks=False,
                        )
                        target_stat = os.stat(
                            manifest_target.name,
                            dir_fd=parent_descriptor,
                            follow_symlinks=False,
                        )
                        if (
                            temp_stat.st_dev == target_stat.st_dev
                            and temp_stat.st_ino == target_stat.st_ino
                        ):
                            os.unlink(
                                manifest_target.name, dir_fd=parent_descriptor
                            )
                    except OSError:
                        pass
                if artifact_linked:
                    try:
                        temp_stat = os.stat(
                            artifact_temp,
                            dir_fd=parent_descriptor,
                            follow_symlinks=False,
                        )
                        target_stat = os.stat(
                            artifact_target.name,
                            dir_fd=parent_descriptor,
                            follow_symlinks=False,
                        )
                        if (
                            temp_stat.st_dev == target_stat.st_dev
                            and temp_stat.st_ino == target_stat.st_ino
                        ):
                            os.unlink(
                                artifact_target.name, dir_fd=parent_descriptor
                            )
                    except OSError:
                        pass
            for name in temp_names:
                try:
                    os.unlink(name, dir_fd=parent_descriptor)
                except OSError:
                    pass
            try:
                os.fsync(parent_descriptor)
            except OSError:
                pass
            os.close(parent_descriptor)
    return artifact_target, manifest_target


def write_canonical_bundle(
    artifact: pd.DataFrame,
    manifest: Mapping[str, Any],
    *,
    artifact_path: Path,
    manifest_path: Path,
) -> tuple[Path, Path, dict[str, Any]]:
    """Atomically publish a 0600 artifact/sidecar bundle without overwrite."""

    artifact_target = Path(artifact_path).absolute()
    manifest_target = Path(manifest_path).absolute()
    if (
        artifact_target.parent != manifest_target.parent
        or artifact_target.suffix.lower() != ".pkl"
        or not manifest_target.name.lower().endswith(".manifest.json")
        or artifact_target.name == manifest_target.name
    ):
        raise PreflightBlocked("P2 canonical bundle path invalid")
    if list(artifact.columns) != list(CANONICAL_COLUMNS):
        raise PreflightBlocked("P2 canonical artifact schema invalid")

    artifact_payload = pickle.dumps(artifact, protocol=pickle.HIGHEST_PROTOCOL)
    artifact_hash = hashlib.sha256(artifact_payload).hexdigest()
    finalized_manifest = dict(manifest)
    finalized_manifest["canonical_artifact_sha256"] = artifact_hash
    _validate_sidecar_manifest(finalized_manifest)
    manifest_payload = (
        json.dumps(
            finalized_manifest,
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
        )
        + "\n"
    ).encode("utf-8")

    artifact_written, manifest_written = publish_private_pickle_json_bundle(
        artifact_payload,
        manifest_payload,
        artifact_path=artifact_target,
        manifest_path=manifest_target,
        artifact_temp_prefix="p2-canonical",
        manifest_temp_prefix="p2-manifest",
    )
    return artifact_written, manifest_written, finalized_manifest


def _block(stage: str, code: str, exc: Exception) -> CanonicalFinalizationBlocked:
    if isinstance(exc, CanonicalFinalizationBlocked):
        return exc
    return CanonicalFinalizationBlocked(
        stage, code, exception_type=exc.__class__.__name__
    )


def run_finalization(
    reconciliation_config: Mapping[str, Any],
    finalization_config: Mapping[str, Any],
) -> FinalizationResult:
    """Execute researcher-authorized production finalization; never train."""

    try:
        settings = validate_finalization_config(finalization_config)
        if settings.outcome_version != p2.outcome_version_for_config(
            reconciliation_config
        ):
            raise PreflightBlocked("P2 outcome version/config mismatch")
        silent_reporter = AggregateReporter(
            min_cell_count=p2.MIN_P2_CELL_COUNT, stream=io.StringIO()
        )
        specs, manifest_target = p2_audit.validate_config_contract(
            reconciliation_config,
            output_path=settings.manifest_path,
            reporter=silent_reporter,
        )
        component_role = str(
            _mapping(
                reconciliation_config.get("cohort"), "P2 cohort contract missing"
            ).get("component_source_role", "")
        )
        if component_role != "stage12":
            raise PreflightBlocked("P2 finalization source role invalid")
        stage12_spec = specs[component_role]
        source_path = p2_audit._resolve_path(str(stage12_spec["path"]))
        artifact_target = _validate_artifact_output_path(
            settings.artifact_path, input_paths=(source_path,)
        )
        if artifact_target.parent != manifest_target.parent:
            raise PreflightBlocked("P2 canonical bundle path invalid")
    except Exception as exc:
        raise _block("CONFIG_AND_PATH_VALIDATE", "FINALIZATION_CONTRACT_INVALID", exc) from exc

    try:
        expected_source_sha = p2_audit._required_artifact_sha256(
            component_role, source_path
        )
    except Exception as exc:
        raise _block("SHA_VERIFY", "SOURCE_SHA256_INVALID", exc) from exc
    try:
        selected_columns = _required_stage12_columns(
            reconciliation_config, stage12_spec
        )
        patient_col = str(
            _mapping(
                reconciliation_config.get("cohort"), "P2 cohort contract missing"
            ).get("patient_col", "")
        )
        source = p1_audit.load_table(
            source_path,
            patient_columns=(patient_col,),
            expected_sha256=expected_source_sha,
            columns=selected_columns,
        )
        verified_after_load = p2_audit._required_artifact_sha256(
            component_role, source_path
        )
        if not secrets.compare_digest(
            expected_source_sha.lower(), verified_after_load.lower()
        ):
            raise PreflightBlocked("P2 stage12 integrity changed during load")
    except Exception as exc:
        raise _block("SOURCE_LOAD", "RESTRICTED_STAGE12_LOAD_FAILED", exc) from exc

    try:
        report = p2.build_reconciliation_report(
            {component_role: source}, config=reconciliation_config
        )
        if (
            report.get("reconciliation_status") != "PASS"
            or report.get("mode") != "aggregate_only"
            or report.get("fold_generated") is not False
            or report.get("training_ready") is not False
        ):
            raise PreflightBlocked("P2 aggregate reconciliation is not final PASS")
        reconciled, cohort_summary = p2.build_canonical_episode_frame(
            source, config=reconciliation_config
        )
    except Exception as exc:
        raise _block("P2_RECONCILIATION", "RECONCILIATION_REUSE_FAILED", exc) from exc

    try:
        artifact = materialize_canonical_artifact(
            reconciled, outcome_version=settings.outcome_version
        )
        hospital_timezone = str(
            _mapping(
                reconciliation_config.get("version3"),
                "P2 Version 3 contract missing",
            ).get("hospital_timezone", "")
        )
        artifact, fold_metadata = attach_modeling_folds(
            artifact,
            settings=settings,
            hospital_timezone=hospital_timezone,
        )
    except Exception as exc:
        raise _block("CANONICAL_MATERIALIZE", "CANONICAL_FRAME_INVALID", exc) from exc

    try:
        counts = validate_canonical_invariants(
            artifact,
            expected_counts=settings.expected_counts,
            fold_generated=fold_metadata.generated,
        )
        cohort_checks = {
            "episode_count": int(cohort_summary.get("eligible_episodes", -1)),
            "patient_count": int(cohort_summary.get("eligible_patients", -1)),
            "DG_PPG_episodes": int(cohort_summary.get("DG_PPG_episodes", -1)),
            "TG_PG_episodes": int(cohort_summary.get("TG_PG_episodes", -1)),
        }
        if (
            cohort_checks != settings.expected_counts
            or int(cohort_summary.get("same_day_duplicate_rows", -1)) != 0
        ):
            raise PreflightBlocked("P2 cohort summary invariant failed")
    except Exception as exc:
        raise _block("INVARIANT_VALIDATE", "CANONICAL_INVARIANT_FAILED", exc) from exc

    try:
        config_hash = configuration_sha256(
            reconciliation_config, finalization_config
        )
        implementation_hash = code_sha256()
        generated_at = datetime.now(timezone.utc).isoformat(
            timespec="seconds"
        ).replace("+00:00", "Z")
        manifest = build_sidecar_manifest(
            counts=counts,
            source_sha256=expected_source_sha,
            config_sha256_value=config_hash,
            code_sha256_value=implementation_hash,
            outcome_version=settings.outcome_version,
            generated_at_utc=generated_at,
            fold_metadata=fold_metadata,
        )
        artifact_written, manifest_written, _ = write_canonical_bundle(
            artifact,
            manifest,
            artifact_path=artifact_target,
            manifest_path=manifest_target,
        )
    except Exception as exc:
        raise _block("BUNDLE_WRITE", "CANONICAL_BUNDLE_WRITE_FAILED", exc) from exc
    return FinalizationResult(
        artifact_path=artifact_written,
        manifest_path=manifest_written,
        episode_count=counts["episode_count"],
        patient_count=counts["patient_count"],
        fold_metadata=fold_metadata,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Protected P2 canonical episode artifact finalization"
    )
    parser.add_argument(
        "--config", type=Path, default=DEFAULT_RECONCILIATION_CONFIG
    )
    parser.add_argument(
        "--finalization-config", type=Path, default=DEFAULT_FINALIZATION_CONFIG
    )
    parser.add_argument("--validate-config-only", action="store_true")
    return parser


def _print_blocked(exc: CanonicalFinalizationBlocked) -> None:
    print(
        "[p2.finalize] status=BLOCKED, "
        f"stage={exc.stage}, blocker_code={exc.blocker_code}, "
        f"exception_type={exc.exception_type}, canonical_written=0, "
        "manifest_written=0, fold_generated=0, training_run=0"
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        reconciliation_config = p2_audit.read_config(args.config)
        finalization_config = p2_audit.read_config(args.finalization_config)
        settings = validate_finalization_config(finalization_config)
        p2_audit.validate_semantics(reconciliation_config)
        if args.validate_config_only:
            print(
                "[p2.finalize.config] status=READY_CANONICAL_ONLY, "
                f"fold_policy_confirmed={int(settings.fold_policy_confirmed)}, "
                f"fold_generate={int(settings.fold_generate)}, "
                f"candidate_strategy={settings.fold_strategy}, "
                f"candidate_seed={settings.fold_seed}, "
                f"candidate_n_splits={settings.fold_n_splits}, "
                f"candidate_validation_fold={settings.fold_validation_fold}, "
                "loader_calls=0, files_written=0, training_run=0"
            )
            return 0
        result = run_finalization(reconciliation_config, finalization_config)
    except CanonicalFinalizationBlocked as exc:
        _print_blocked(exc)
        return 2
    except Exception as exc:
        blocked = CanonicalFinalizationBlocked(
            "CONFIG_READ",
            "FINALIZATION_CONFIG_READ_FAILED",
            exception_type=exc.__class__.__name__,
        )
        _print_blocked(blocked)
        return 2
    print(
        "[p2.finalize] status=PASS, canonical_written=1, manifest_written=1, "
        f"episode_count={result.episode_count}, patient_count={result.patient_count}, "
        f"fold_policy_confirmed={int(result.fold_metadata.policy_confirmed)}, "
        f"fold_generated={int(result.fold_metadata.generated)}, training_run=0"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
