"""Create a disclosure-controlled P1.5 schema manifest.

This researcher-invoked command is intentionally separate from the full P1
preflight.  It never creates folds, approves an episode anchor, or changes the
P1 configuration.  Patient-level values are used only in memory to calculate
the explicitly allowed aggregate counts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import numbers
import os
import re
import secrets
import stat
import sys
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd
from pandas.api.types import is_datetime64_any_dtype

import p1_preflight_audit as p1_audit
from p1_preflight import (
    DEFAULT_HOSPITAL_TIMEZONE,
    MIN_PRIVACY_CELL_COUNT,
    PreflightBlocked,
    _parse_datetime,
    validate_development_input,
    validate_hospital_timezone,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCHEMA_MANIFEST_ROOT = (
    PROJECT_ROOT / "data" / "processed" / ".p1_schema_manifest"
)
MANIFEST_VERSION = "p1.5-schema-manifest-v1"
MIN_SCHEMA_CELL_COUNT = 10
EXPECTED_MODALITIES = ("stage12", "stage2_db", "static_text", "pod_text")
EXPECTED_EVENT_ROLES = ("lab", "vital", "static_text", "pod_text")
EXPECTED_DISAMBIGUATORS = ("surgery_datetime", "or_case_id", "admission_id")
FIXED_LABEL_BUCKETS = ("label_0", "label_1", "missing", "other")
FIXED_SURGERY_BUCKETS = ("DG_PPG", "TG_PG", "missing", "other")
PICKLE_SUFFIXES = frozenset({".pkl", ".pickle"})
SCHEMA_STATUS_VALUES = frozenset(
    {"UNCONFIGURED", "MISSING", "LOADED", "LOAD_BLOCKED"}
)


@dataclass(frozen=True)
class ArtifactSpec:
    artifact_id: str
    config_key: str
    raw_path: str
    classification: str
    episode_level: bool
    episode_key_col: str


@dataclass
class _LoadedArtifact:
    artifact_id: str
    patient_date_keys: set[tuple[str, str]] | None
    episode_keys: set[str] | None
    episode_key_patients: dict[str, str] | None


def _mapping(value: object) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _nonempty_string(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _column_positions(frame: pd.DataFrame, name: str) -> list[int]:
    return [
        position
        for position, column in enumerate(frame.columns)
        if isinstance(column, str) and column == name
    ]


def _unique_series(frame: pd.DataFrame, name: str) -> pd.Series | None:
    positions = _column_positions(frame, name)
    return frame.iloc[:, positions[0]] if len(positions) == 1 else None


def _render_related_counts(
    counts: Mapping[str, int], min_cell_count: int
) -> dict[str, int | str]:
    """Apply secondary suppression to a related group of aggregate counts."""

    if any(0 < int(value) < min_cell_count for value in counts.values()):
        return {key: "SUPPRESSED" for key in counts}
    return {key: int(value) for key, value in counts.items()}


def _render_patient_derived_row_count(
    mask: pd.Series,
    *,
    patient: pd.Series | None,
    min_cell_count: int,
) -> int | str:
    rows = int(mask.sum())
    if rows == 0:
        return 0
    if patient is None:
        return "SUPPRESSED"
    affected_patients = int(patient.loc[mask].dropna().nunique())
    if affected_patients < min_cell_count:
        return "SUPPRESSED"
    return rows


def _render_related_patient_counts(
    counts: Mapping[str, int],
    patient_sets: Mapping[str, set[str] | None],
    *,
    min_cell_count: int,
) -> dict[str, int | str]:
    if any(
        int(value) > 0
        and (
            patient_sets.get(key) is None
            or len(patient_sets.get(key) or set()) < min_cell_count
        )
        for key, value in counts.items()
    ):
        return {key: "SUPPRESSED" for key in counts}
    return _render_related_counts(counts, min_cell_count)


def _valid_identifier_values(values: pd.Series) -> pd.Series:
    """Keep identifiers only when their original string representation is valid."""

    is_string = values.map(lambda value: isinstance(value, str))
    rendered = values.astype("string")
    stripped = rendered.str.strip()
    invalid = (
        values.isna()
        | ~is_string
        | stripped.fillna("").eq("")
        | rendered.ne(stripped).fillna(True)
    )
    return rendered.mask(invalid)


def _resolve_input_path(raw: str) -> Path:
    path = Path(raw)
    return path.absolute() if path.is_absolute() else (PROJECT_ROOT / path).absolute()


def _validate_artifact_path(spec: ArtifactSpec) -> Path:
    # Do not reject the token "2026" by itself: an approved 2025 development
    # episode may have 2026 follow-up in any modality.  The shared validator
    # still rejects explicit test/locked-test/model/result/prediction paths.
    return p1_audit.validate_trusted_input_path(_resolve_input_path(spec.raw_path))


def _artifact_specs(config: Mapping[str, Any]) -> list[ArtifactSpec]:
    cohort = _mapping(config.get("cohort"))
    modalities = _mapping(config.get("modalities"))
    event_specs = config.get("events", [])
    if not isinstance(event_specs, list):
        raise PreflightBlocked("schema manifest event configuration invalid")

    unknown_modalities = set(modalities) - set(EXPECTED_MODALITIES)
    if unknown_modalities:
        raise PreflightBlocked("schema manifest modality configuration invalid")
    event_by_role: dict[str, Mapping[str, Any]] = {}
    for raw_spec in event_specs:
        if not isinstance(raw_spec, Mapping):
            raise PreflightBlocked("schema manifest event configuration invalid")
        role = raw_spec.get("role")
        if role not in EXPECTED_EVENT_ROLES or role in event_by_role:
            raise PreflightBlocked("schema manifest event configuration invalid")
        event_by_role[str(role)] = raw_spec

    specs = [
        ArtifactSpec(
            "cohort_labels",
            "cohort.labels",
            str(cohort.get("labels", "") or ""),
            "legacy_comparison",
            True,
            "episode_key",
        )
    ]
    specs.extend(
        ArtifactSpec(
            f"modality_{role}",
            f"modalities.{role}",
            str(modalities.get(role, "") or ""),
            "modality",
            role != "pod_text",
            "episode_key",
        )
        for role in EXPECTED_MODALITIES
    )
    specs.extend(
        ArtifactSpec(
            f"event_{role}",
            f"events[{role}].path",
            str(event_by_role.get(role, {}).get("path", "") or ""),
            "event",
            False,
            str(
                event_by_role.get(role, {}).get("episode_key_col", "episode_key")
                or "episode_key"
            ),
        )
        for role in EXPECTED_EVENT_ROLES
    )
    for section in ("sequence", "proxies"):
        section_config = _mapping(config.get(section))
        specs.append(
            ArtifactSpec(
                section,
                f"{section}.path",
                str(section_config.get("path", "") or ""),
                section,
                section == "proxies",
                str(section_config.get("episode_key_col", "episode_key") or "episode_key"),
            )
        )
    return specs


def validate_schema_manifest_contract(
    config: Mapping[str, Any], output_path: Path
) -> tuple[list[ArtifactSpec], int, str, dict[str, str]]:
    """Validate only the contract needed for disclosure-controlled discovery."""

    if not isinstance(config, Mapping):
        raise PreflightBlocked("schema manifest configuration invalid")
    cohort = _mapping(config.get("cohort"))
    validate_development_input(cohort.get("role", ""), cohort.get("labels", ""))
    required_cohort_fields = (
        "labels",
        "patient_col",
        "surgery_date_col",
        "label_col",
        "surgery_type_col",
    )
    if not all(_nonempty_string(cohort.get(key)) for key in required_cohort_fields):
        raise PreflightBlocked("schema manifest cohort configuration invalid")
    if cohort.get("authoritative_pre_filter_anchor_confirmed") is True:
        raise PreflightBlocked("legacy comparison artifact cannot be authoritative")

    follow_up = _mapping(config.get("follow_up"))
    hospital_timezone = validate_hospital_timezone(
        follow_up.get("hospital_timezone", DEFAULT_HOSPITAL_TIMEZONE)
    )
    privacy = _mapping(config.get("privacy"))
    configured_threshold = privacy.get("min_cell_count", MIN_SCHEMA_CELL_COUNT)
    if (
        isinstance(configured_threshold, bool)
        or not isinstance(configured_threshold, int)
        or configured_threshold < MIN_PRIVACY_CELL_COUNT
    ):
        raise PreflightBlocked("schema manifest privacy configuration invalid")
    effective_threshold = max(MIN_SCHEMA_CELL_COUNT, int(configured_threshold))

    episode = _mapping(config.get("episode"))
    disambiguators = _mapping(episode.get("disambiguators"))
    if set(disambiguators) != set(EXPECTED_DISAMBIGUATORS) or not all(
        _nonempty_string(disambiguators.get(role)) for role in EXPECTED_DISAMBIGUATORS
    ):
        raise PreflightBlocked("schema manifest disambiguator configuration invalid")
    if len(set(disambiguators.values())) != len(disambiguators):
        raise PreflightBlocked("schema manifest disambiguator configuration invalid")

    specs = _artifact_specs(config)
    resolved_inputs: list[Path] = []
    for spec in specs:
        if not spec.raw_path:
            continue
        resolved_inputs.append(_validate_artifact_path(spec))
    if len(resolved_inputs) != len(set(resolved_inputs)):
        raise PreflightBlocked("duplicate schema manifest source prohibited")
    # Reuse the inode/hard-link guard used by the full preflight.
    p1_audit.validate_runtime_source_identities(config)

    _validate_output_path(output_path, resolved_inputs)
    return specs, effective_threshold, hospital_timezone, {
        role: str(disambiguators[role]) for role in EXPECTED_DISAMBIGUATORS
    }


def _validate_output_path(output_path: Path, input_paths: Sequence[Path]) -> Path:
    raw = (
        output_path.absolute()
        if output_path.is_absolute()
        else (PROJECT_ROOT / output_path).absolute()
    )
    if raw.is_symlink() or raw.suffix.lower() != ".json":
        raise PreflightBlocked("schema manifest output path invalid")
    trusted_root = Path(p1_audit.TRUSTED_INPUT_ROOT).absolute()
    manifest_root_raw = Path(SCHEMA_MANIFEST_ROOT).absolute()
    for candidate in (manifest_root_raw, raw.parent, raw):
        try:
            relative = candidate.relative_to(trusted_root)
        except ValueError as exc:
            raise PreflightBlocked("schema manifest output path invalid") from exc
        current = trusted_root
        if current.is_symlink():
            raise PreflightBlocked("schema manifest output path invalid")
        for part in relative.parts:
            current = current / part
            if current.is_symlink():
                raise PreflightBlocked("schema manifest output path invalid")
    resolved = raw.resolve(strict=False)
    root = manifest_root_raw.resolve(strict=False)
    trusted_resolved = trusted_root.resolve(strict=False)
    try:
        root.relative_to(trusted_resolved)
    except ValueError as exc:
        raise PreflightBlocked("schema manifest output path invalid") from exc
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise PreflightBlocked("schema manifest output path invalid") from exc
    if resolved == root or resolved in {path.resolve(strict=False) for path in input_paths}:
        raise PreflightBlocked("schema manifest output path invalid")
    if resolved.exists():
        raise PreflightBlocked("schema manifest output already exists")
    parent = resolved.parent
    if parent.exists() and (parent.is_symlink() or not parent.is_dir()):
        raise PreflightBlocked("schema manifest output path invalid")
    return resolved


def _sha256_regular_file(path: Path) -> str | None:
    """Hash a no-follow regular file; return None only when it does not exist."""

    path = p1_audit.validate_trusted_input_path(path)
    flags = os.O_RDONLY
    if hasattr(os, "O_CLOEXEC"):
        flags |= os.O_CLOEXEC
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = -1
    try:
        descriptor = os.open(path, flags)
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode):
            raise PreflightBlocked("schema manifest source is not a regular file")
        digest = hashlib.sha256()
        while True:
            chunk = os.read(descriptor, 1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
        return digest.hexdigest()
    except FileNotFoundError:
        return None
    except PreflightBlocked:
        raise
    except OSError as exc:
        raise PreflightBlocked("schema manifest source could not be inspected") from exc
    finally:
        if descriptor >= 0:
            os.close(descriptor)


def _empty_artifact_manifest(spec: ArtifactSpec) -> dict[str, Any]:
    manifest: dict[str, Any] = {
        "config_key": spec.config_key,
        "classification": spec.classification,
        "episode_level_assumption": spec.episode_level,
        "episode_level_confirmed": False,
        "configured": bool(spec.raw_path),
        "exists": False,
        "sha256": None,
        "schema_status": "UNCONFIGURED" if not spec.raw_path else "MISSING",
        "row_count": None,
        "duplicate_column_name_count": None,
        "columns": [],
        "episode_key_audit": {
            "available": False,
            "patient_column": None,
            "patient_column_present": False,
            "patient_column_unambiguous": False,
            "surgery_date_column": None,
            "surgery_date_column_present": False,
            "surgery_date_column_unambiguous": False,
            "configured_episode_key_column": spec.episode_key_col,
            "episode_key_column": None,
            "episode_key_column_present": False,
            "episode_key_column_unambiguous": False,
            "legacy_key_alias_used": False,
            "episode_key_comparison_eligible": False,
            "missing_or_invalid_episode_key_rows": None,
            "missing_or_invalid_key_rows": None,
            "duplicate_key_rows": None,
            "duplicate_key_groups": None,
            "same_patient_same_surgery_day_multiple_episode_rows": None,
            "same_patient_same_surgery_day_multiple_episode_groups": None,
            "same_day_multiple_episode_applicable": spec.episode_level,
            "same_day_multiple_episode_interpretation": (
                "candidate_base_key_duplicates"
                if spec.episode_level
                else "not_applicable"
            ),
        },
        "disambiguators": {},
        "date_ranges": {},
        "aggregates": {
            "count_semantics": (
                "candidate_episode_rows_not_authoritative_episode_count"
                if spec.episode_level
                else "not_applicable_to_non_episode_level_artifact"
            ),
            "label": None,
            "surgery_group": None,
        },
    }
    if spec.artifact_id == "cohort_labels":
        manifest["authoritative_anchor"] = False
        manifest["eligible_for_automatic_approval"] = False
    return manifest


def _candidate_patient_date_columns(
    frame: pd.DataFrame, cohort: Mapping[str, Any]
) -> tuple[str | None, int, str | None, int]:
    configured_patient = str(cohort.get("patient_col", ""))
    configured_date = str(cohort.get("surgery_date_col", ""))
    patient_candidates = tuple(
        dict.fromkeys(
            name
            for name in (configured_patient, "patient_id", "환자번호")
            if name
        )
    )
    date_candidates = tuple(
        dict.fromkeys(
            name
            for name in (configured_date, "index_surgery_date", "수술일")
            if name
        )
    )

    def first_present(candidates: Sequence[str]) -> tuple[str | None, int]:
        for name in candidates:
            count = len(_column_positions(frame, name))
            if count:
                return name, count
        return None, 0

    patient_col, patient_count = first_present(patient_candidates)
    surgery_col, surgery_count = first_present(date_candidates)
    return patient_col, patient_count, surgery_col, surgery_count


def _episode_key_values(
    frame: pd.DataFrame, configured_column: str
) -> tuple[set[str] | None, str | None, int, int | None, pd.Series | None]:
    candidates = tuple(
        dict.fromkeys(
            column
            for column in (configured_column, "episode_key", "_key")
            if _nonempty_string(column)
        )
    )
    selected: str | None = None
    occurrences = 0
    for column in candidates:
        occurrences = len(_column_positions(frame, column))
        if occurrences:
            selected = column
            break
    if selected is None or occurrences != 1:
        return None, selected, occurrences, None, None
    normalized = _valid_identifier_values(frame.iloc[:, _column_positions(frame, selected)[0]])
    invalid_rows = int(normalized.isna().sum())
    keys = (
        set(normalized.astype(str).tolist())
        if invalid_rows == 0
        else None
    )
    return keys, selected, occurrences, invalid_rows, normalized


def _candidate_values(
    values: pd.Series, *, role: str, hospital_timezone: str
) -> pd.Series:
    if role == "surgery_datetime":
        parsed, _, _, _ = _parse_datetime(
            values, hospital_timezone=hospital_timezone
        )
        return parsed
    normalized: list[object] = []
    for value in values.tolist():
        try:
            missing = bool(pd.isna(value))
        except (TypeError, ValueError):
            missing = False
        if missing or isinstance(value, bool):
            normalized.append(pd.NA)
        elif isinstance(value, str):
            if value and value == value.strip():
                normalized.append(("string", value))
            else:
                normalized.append(pd.NA)
        elif isinstance(value, numbers.Number):
            # Preserve the observed scalar type/representation in memory only;
            # never stringify it into the manifest or a canonical identifier.
            normalized.append(("numeric", type(value).__name__, repr(value)))
        else:
            normalized.append(pd.NA)
    return pd.Series(normalized, index=values.index, dtype="object")


def _key_audit(
    frame: pd.DataFrame,
    *,
    cohort: Mapping[str, Any],
    disambiguators: Mapping[str, str],
    hospital_timezone: str,
    episode_level: bool,
    min_cell_count: int,
    episode_key_col: str,
) -> tuple[
    dict[str, Any],
    dict[str, Any],
    set[tuple[str, str]] | None,
    set[str] | None,
    dict[str, str] | None,
    pd.Series | None,
]:
    patient_col, patient_occurrences, surgery_col, surgery_occurrences = (
        _candidate_patient_date_columns(frame, cohort)
    )
    (
        episode_keys,
        selected_episode_key_col,
        episode_key_occurrences,
        invalid_episode_key_rows,
        normalized_episode_key,
    ) = _episode_key_values(frame, episode_key_col)
    base = {
        "available": bool(
            patient_col
            and surgery_col
            and patient_occurrences == 1
            and surgery_occurrences == 1
        ),
        "patient_column": patient_col,
        "patient_column_present": patient_occurrences > 0,
        "patient_column_unambiguous": patient_occurrences == 1,
        "surgery_date_column": surgery_col,
        "surgery_date_column_present": surgery_occurrences > 0,
        "surgery_date_column_unambiguous": surgery_occurrences == 1,
        "configured_episode_key_column": episode_key_col,
        "episode_key_column": selected_episode_key_col,
        "episode_key_column_present": episode_key_occurrences > 0,
        "episode_key_column_unambiguous": episode_key_occurrences == 1,
        "legacy_key_alias_used": selected_episode_key_col == "_key",
        "episode_key_comparison_eligible": episode_keys is not None,
        "missing_or_invalid_episode_key_rows": None,
        "missing_or_invalid_key_rows": None,
        "duplicate_key_rows": None,
        "duplicate_key_groups": None,
        "same_patient_same_surgery_day_multiple_episode_rows": None,
        "same_patient_same_surgery_day_multiple_episode_groups": None,
        "same_day_multiple_episode_applicable": episode_level,
        "same_day_multiple_episode_interpretation": (
            "candidate_base_key_duplicates" if episode_level else "not_applicable"
        ),
    }
    candidate_manifest: dict[str, Any] = {}
    patient_for_counts = (
        _valid_identifier_values(_unique_series(frame, patient_col))
        if patient_col and patient_occurrences == 1
        else None
    )

    if normalized_episode_key is not None and invalid_episode_key_rows is not None:
        base["missing_or_invalid_episode_key_rows"] = _render_patient_derived_row_count(
            normalized_episode_key.isna(),
            patient=patient_for_counts,
            min_cell_count=min_cell_count,
        )

    episode_key_patients: dict[str, str] | None = None
    if (
        episode_keys is not None
        and normalized_episode_key is not None
        and patient_for_counts is not None
        and patient_for_counts.notna().all()
    ):
        episode_patient_pairs = pd.DataFrame(
            {
                "__episode_key": normalized_episode_key.astype(str),
                "__patient": patient_for_counts.astype(str),
            }
        )
        if (
            episode_patient_pairs.groupby("__episode_key", dropna=False)["__patient"]
            .nunique(dropna=False)
            .le(1)
            .all()
        ):
            episode_key_patients = dict(
                episode_patient_pairs.drop_duplicates("__episode_key")[[
                    "__episode_key",
                    "__patient",
                ]].itertuples(index=False, name=None)
            )
    if not base["available"]:
        for role, column in disambiguators.items():
            occurrences = len(_column_positions(frame, column))
            candidate_manifest[role] = {
                "configured_column": column,
                "column_present": occurrences > 0,
                "column_unambiguous": occurrences == 1,
                "evaluation_policy": (
                    "valid_hospital_local_datetime"
                    if role == "surgery_datetime"
                    else "exact_observed_string_or_numeric_scalar"
                ),
                "duplicate_groups_resolvable": None,
                "duplicate_rows_resolvable": None,
                "duplicate_groups_unresolved": None,
            }
        return (
            base,
            candidate_manifest,
            None,
            episode_keys,
            episode_key_patients,
            patient_for_counts,
        )

    raw_patient = _unique_series(frame, patient_col)
    raw_surgery = _unique_series(frame, surgery_col)
    if raw_patient is None or raw_surgery is None:  # guarded by base["available"]
        raise PreflightBlocked("schema manifest key columns ambiguous")
    patient = _valid_identifier_values(raw_patient)
    invalid_patient = patient.isna()
    parsed_date, missing_date, invalid_date, numeric_date = _parse_datetime(
        raw_surgery, hospital_timezone=hospital_timezone
    )
    day = parsed_date.dt.normalize().dt.strftime("%Y-%m-%d")
    invalid_key = invalid_patient | day.isna()
    work = pd.DataFrame(
        {"__patient": patient.mask(invalid_patient), "__day": day.mask(invalid_key)},
        index=frame.index,
    )
    valid = work.loc[~invalid_key].copy()
    duplicate_mask = valid.duplicated(["__patient", "__day"], keep=False)
    duplicate_rows = int(duplicate_mask.sum())
    duplicate_groups = int(
        valid.loc[duplicate_mask, ["__patient", "__day"]].drop_duplicates().shape[0]
    )
    duplicate_work = valid.loc[duplicate_mask].copy()
    group_indices = [
        group.index
        for _, group in duplicate_work.groupby(
            ["__patient", "__day"], sort=False, dropna=False
        )
    ]

    for role, column in disambiguators.items():
        occurrences = len(_column_positions(frame, column))
        present = occurrences > 0
        unambiguous = occurrences == 1
        resolved_groups = 0
        resolved_rows = 0
        resolved_patients: set[str] = set()
        unresolved_patients: set[str] = set()
        if unambiguous and episode_level:
            values = _unique_series(frame, column)
            if values is None:
                raise PreflightBlocked("schema manifest disambiguator ambiguous")
            normalized = _candidate_values(
                values, role=role, hospital_timezone=hospital_timezone
            )
            for indices in group_indices:
                values = normalized.loc[indices]
                group_patient = str(valid.loc[indices, "__patient"].iloc[0])
                if values.notna().all() and values.nunique(dropna=True) == len(values):
                    resolved_groups += 1
                    resolved_rows += len(values)
                    resolved_patients.add(group_patient)
                else:
                    unresolved_patients.add(group_patient)
        raw_candidate_counts = {
            "duplicate_groups_resolvable": resolved_groups,
            "duplicate_rows_resolvable": resolved_rows,
            "duplicate_groups_unresolved": duplicate_groups - resolved_groups,
        }
        rendered_candidate_counts = (
            _render_related_patient_counts(
                raw_candidate_counts,
                {
                    "duplicate_groups_resolvable": resolved_patients,
                    "duplicate_rows_resolvable": resolved_patients,
                    "duplicate_groups_unresolved": unresolved_patients,
                },
                min_cell_count=min_cell_count,
            )
            if unambiguous and episode_level
            else {key: None for key in raw_candidate_counts}
        )
        candidate_manifest[role] = {
            "configured_column": column,
            "column_present": present,
            "column_unambiguous": unambiguous,
            "evaluation_policy": (
                "valid_hospital_local_datetime"
                if role == "surgery_datetime"
                else "exact_observed_string_or_numeric_scalar"
            ),
            **rendered_candidate_counts,
        }

    raw_key_counts = {
            "missing_or_invalid_key_rows": int(invalid_key.sum()),
            "duplicate_key_rows": duplicate_rows,
            "duplicate_key_groups": duplicate_groups,
            "same_patient_same_surgery_day_multiple_episode_rows": duplicate_rows,
            "same_patient_same_surgery_day_multiple_episode_groups": duplicate_groups,
    }
    invalid_key_patients = set(patient.loc[invalid_key].dropna().astype(str).tolist())
    duplicate_patients = set(
        valid.loc[duplicate_mask, "__patient"].dropna().astype(str).tolist()
    )
    rendered_key_counts = _render_related_patient_counts(
        raw_key_counts,
        {
            "missing_or_invalid_key_rows": invalid_key_patients,
            "duplicate_key_rows": duplicate_patients,
            "duplicate_key_groups": duplicate_patients,
            "same_patient_same_surgery_day_multiple_episode_rows": duplicate_patients,
            "same_patient_same_surgery_day_multiple_episode_groups": duplicate_patients,
        },
        min_cell_count=min_cell_count,
    )
    base.update(
        {
            "missing_or_invalid_key_rows": rendered_key_counts[
                "missing_or_invalid_key_rows"
            ],
            "duplicate_key_rows": rendered_key_counts["duplicate_key_rows"],
            "duplicate_key_groups": rendered_key_counts["duplicate_key_groups"],
            "same_patient_same_surgery_day_multiple_episode_rows": (
                rendered_key_counts[
                    "same_patient_same_surgery_day_multiple_episode_rows"
                ]
                if episode_level
                else None
            ),
            "same_patient_same_surgery_day_multiple_episode_groups": (
                rendered_key_counts[
                    "same_patient_same_surgery_day_multiple_episode_groups"
                ]
                if episode_level
                else None
            ),
        }
    )

    patient_date_keys = set(
        zip(valid["__patient"].astype(str), valid["__day"].astype(str))
    )
    # This series is retained only in memory for disclosure-controlled category
    # counts.  It is never placed in the manifest.
    patient_for_counts = patient
    _ = (missing_date, invalid_date, numeric_date)  # accounted for in invalid_key
    return (
        base,
        candidate_manifest,
        patient_date_keys,
        episode_keys,
        episode_key_patients,
        patient_for_counts,
    )


def _looks_like_date_column(name: str, dtype: object, configured: set[str]) -> bool:
    if name in configured or is_datetime64_any_dtype(dtype):
        return True
    lowered = name.strip().lower()
    return bool(
        re.search(r"(?:^|_)(?:date|datetime|timestamp|time|at)$", lowered)
        or lowered.endswith(("일", "일자", "날짜", "일시", "시간", "시각"))
    )


def _configured_date_columns(config: Mapping[str, Any]) -> set[str]:
    cohort = _mapping(config.get("cohort"))
    follow_up = _mapping(config.get("follow_up"))
    lab = _mapping(config.get("lab"))
    candidates = _mapping(lab.get("candidates"))
    episode = _mapping(config.get("episode"))
    disambiguators = _mapping(episode.get("disambiguators"))
    values: set[str] = set()
    for value in (
        cohort.get("surgery_date_col"),
        follow_up.get("discharge_date_col"),
        follow_up.get("readmission_date_col"),
        lab.get("reference_time_col"),
        lab.get("cutoff_col"),
        disambiguators.get("surgery_datetime"),
        *candidates.values(),
    ):
        if _nonempty_string(value):
            values.add(str(value))
    for spec in config.get("events", []):
        if isinstance(spec, Mapping) and _nonempty_string(spec.get("event_time_col")):
            values.add(str(spec["event_time_col"]))
    return values


def _date_ranges(
    frame: pd.DataFrame,
    *,
    configured_date_columns: set[str],
    hospital_timezone: str,
    min_cell_count: int,
    patient: pd.Series | None,
) -> dict[str, Any]:
    ranges: dict[str, Any] = {}
    seen: set[str] = set()
    for position, column in enumerate(frame.columns):
        name = str(column)
        if name in seen or not _looks_like_date_column(
            name, frame.iloc[:, position].dtype, configured_date_columns
        ):
            continue
        seen.add(name)
        if len(_column_positions(frame, name)) != 1:
            ranges[name] = {
                "available": False,
                "min_date": None,
                "max_date": None,
            }
            continue
        parsed, missing, invalid, numeric = _parse_datetime(
            frame.iloc[:, position], hospital_timezone=hospital_timezone
        )
        valid_mask = parsed.notna()
        valid = parsed.loc[valid_mask]
        if valid.empty:
            minimum: str | None = None
            maximum: str | None = None
            available = True
        elif patient is None or int(patient.loc[valid_mask].dropna().nunique()) < min_cell_count:
            minimum = "SUPPRESSED"
            maximum = "SUPPRESSED"
            available = False
        else:
            minimum = valid.min().strftime("%Y-%m-%d")
            maximum = valid.max().strftime("%Y-%m-%d")
            available = True
        ranges[name] = {
            "available": available,
            "min_date": minimum,
            "max_date": maximum,
        }
        _ = (missing, invalid, numeric)  # column missingness is reported in schema
    return ranges


def _partition_counts(
    masks: Mapping[str, pd.Series],
    *,
    patient: pd.Series | None,
    min_cell_count: int,
) -> dict[str, Any]:
    raw: dict[str, tuple[int, int | None]] = {}
    for bucket, mask in masks.items():
        rows = int(mask.sum())
        patients = (
            int(patient.loc[mask].dropna().nunique()) if patient is not None else None
        )
        raw[bucket] = (rows, patients)
    secondary_suppress = any(
        rows > 0 and (patients is None or patients < min_cell_count)
        for rows, patients in raw.values()
    )
    rendered: dict[str, Any] = {}
    for bucket, (rows, patients) in raw.items():
        if secondary_suppress:
            rendered[bucket] = {
                "episode_count": "SUPPRESSED",
                "patient_count": "SUPPRESSED",
            }
        elif rows == 0:
            rendered[bucket] = {"episode_count": 0, "patient_count": 0}
        else:
            rendered[bucket] = {
                "episode_count": rows,
                "patient_count": patients,
            }
    return rendered


def _fixed_aggregates(
    frame: pd.DataFrame,
    *,
    cohort: Mapping[str, Any],
    patient: pd.Series | None,
    min_cell_count: int,
    episode_level: bool,
) -> dict[str, Any]:
    if not episode_level:
        return {
            "count_semantics": "not_applicable_to_non_episode_level_artifact",
            "label": None,
            "surgery_group": None,
        }
    label_col = str(cohort.get("label_col", ""))
    surgery_col = str(cohort.get("surgery_type_col", ""))
    label_counts: dict[str, Any] | None = None
    surgery_counts: dict[str, Any] | None = None
    label_values = _unique_series(frame, label_col) if label_col else None
    if label_values is not None:
        rendered_label = label_values.astype("string")
        raw_missing = label_values.isna() | rendered_label.str.strip().fillna("").eq("")
        numeric = pd.to_numeric(rendered_label.mask(raw_missing), errors="coerce")
        masks = {
            "label_0": numeric.eq(0) & ~raw_missing,
            "label_1": numeric.eq(1) & ~raw_missing,
            "missing": raw_missing,
            "other": ~raw_missing & ~numeric.isin([0, 1]),
        }
        label_counts = _partition_counts(
            {bucket: masks[bucket] for bucket in FIXED_LABEL_BUCKETS},
            patient=patient,
            min_cell_count=min_cell_count,
        )
    surgery_values = _unique_series(frame, surgery_col) if surgery_col else None
    if surgery_values is not None:
        rendered = surgery_values.astype("string")
        missing = surgery_values.isna() | rendered.str.strip().fillna("").eq("")
        numeric_surgery = pd.to_numeric(rendered.mask(missing), errors="coerce")
        mapped_surgery = numeric_surgery.map(p1_audit.SURGERY_TYPE_MAP)
        dg_ppg = (
            rendered.eq("DG_PPG").fillna(False)
            | mapped_surgery.eq("DG_PPG").fillna(False)
        )
        tg_pg = (
            rendered.eq("TG_PG").fillna(False)
            | mapped_surgery.eq("TG_PG").fillna(False)
        )
        masks = {
            "DG_PPG": dg_ppg,
            "TG_PG": tg_pg,
            "missing": missing,
            "other": ~missing & ~dg_ppg & ~tg_pg,
        }
        surgery_counts = _partition_counts(
            {bucket: masks[bucket] for bucket in FIXED_SURGERY_BUCKETS},
            patient=patient,
            min_cell_count=min_cell_count,
        )
    return {
        "count_semantics": "candidate_episode_rows_not_authoritative_episode_count",
        "label": label_counts,
        "surgery_group": surgery_counts,
    }


def _frame_manifest(
    frame: pd.DataFrame,
    *,
    spec: ArtifactSpec,
    digest: str,
    config: Mapping[str, Any],
    disambiguators: Mapping[str, str],
    hospital_timezone: str,
    min_cell_count: int,
) -> tuple[dict[str, Any], _LoadedArtifact]:
    frame = frame.reset_index(drop=True)
    cohort = _mapping(config.get("cohort"))
    (
        key_audit,
        candidate_audit,
        patient_date_keys,
        episode_keys,
        episode_key_patients,
        patient,
    ) = _key_audit(
        frame,
        cohort=cohort,
        disambiguators=disambiguators,
        hospital_timezone=hospital_timezone,
        episode_level=spec.episode_level,
        min_cell_count=min_cell_count,
        episode_key_col=spec.episode_key_col,
    )
    rendered_column_names = [str(column) for column in frame.columns]
    manifest = _empty_artifact_manifest(spec)
    manifest.update(
        {
            "exists": True,
            "sha256": digest,
            "schema_status": "LOADED",
            "row_count": int(len(frame)),
            "duplicate_column_name_count": len(rendered_column_names)
            - len(set(rendered_column_names)),
            "columns": [
                {
                    "name": str(column),
                    "dtype": str(frame.iloc[:, position].dtype),
                    "missing_count": _render_patient_derived_row_count(
                        frame.iloc[:, position].isna(),
                        patient=patient,
                        min_cell_count=min_cell_count,
                    ),
                }
                for position, column in enumerate(frame.columns)
            ],
            "episode_key_audit": key_audit,
            "disambiguators": candidate_audit,
            "date_ranges": _date_ranges(
                frame,
                configured_date_columns=_configured_date_columns(config),
                hospital_timezone=hospital_timezone,
                min_cell_count=min_cell_count,
                patient=patient,
            ),
            "aggregates": _fixed_aggregates(
                frame,
                cohort=cohort,
                patient=patient,
                min_cell_count=min_cell_count,
                episode_level=spec.episode_level,
            ),
        }
    )
    if spec.artifact_id == "cohort_labels":
        manifest["authoritative_anchor"] = False
        manifest["eligible_for_automatic_approval"] = False
    return manifest, _LoadedArtifact(
        spec.artifact_id,
        patient_date_keys,
        episode_keys,
        episode_key_patients,
    )


def _patient_columns(config: Mapping[str, Any]) -> tuple[str, ...]:
    cohort = _mapping(config.get("cohort"))
    values = [cohort.get("patient_col"), "patient_id", "환자번호"]
    return tuple(dict.fromkeys(str(value) for value in values if _nonempty_string(value)))


def _load_artifact_manifest(
    spec: ArtifactSpec,
    *,
    config: Mapping[str, Any],
    disambiguators: Mapping[str, str],
    hospital_timezone: str,
    min_cell_count: int,
) -> tuple[dict[str, Any], _LoadedArtifact]:
    empty = _empty_artifact_manifest(spec)
    if not spec.raw_path:
        return empty, _LoadedArtifact(spec.artifact_id, None, None, None)
    path = _validate_artifact_path(spec)
    digest = _sha256_regular_file(path)
    if digest is None:
        return empty, _LoadedArtifact(spec.artifact_id, None, None, None)
    empty.update({"exists": True, "sha256": digest})
    try:
        # For pickle inputs the observed digest pins the exact bytes for this
        # restricted discovery read.  It is not written back to config and is
        # not an integrity approval for the full P1 preflight.
        frame = p1_audit.load_table(
            path,
            patient_columns=_patient_columns(config),
            expected_sha256=digest if path.suffix.lower() in PICKLE_SUFFIXES else None,
        )
        if path.suffix.lower() not in PICKLE_SUFFIXES:
            digest_after_load = _sha256_regular_file(path)
            if digest_after_load != digest:
                raise PreflightBlocked("schema manifest source changed during inspection")
    except PreflightBlocked:
        empty["schema_status"] = "LOAD_BLOCKED"
        return empty, _LoadedArtifact(spec.artifact_id, None, None, None)
    return _frame_manifest(
        frame,
        spec=spec,
        digest=digest,
        config=config,
        disambiguators=disambiguators,
        hospital_timezone=hospital_timezone,
        min_cell_count=min_cell_count,
    )


def _key_comparisons(
    loaded: Sequence[_LoadedArtifact], *, min_cell_count: int
) -> list[dict[str, Any]]:
    comparisons: list[dict[str, Any]] = []
    for left, right in combinations(loaded, 2):
        if left.episode_keys is not None and right.episode_keys is not None:
            basis = "episode_key"
            left_keys: set[object] = set(left.episode_keys)
            right_keys: set[object] = set(right.episode_keys)
        elif (
            left.patient_date_keys is not None
            and right.patient_date_keys is not None
        ):
            basis = "patient_id+index_surgery_date"
            left_keys = set(left.patient_date_keys)
            right_keys = set(right.patient_date_keys)
        else:
            basis = None
            left_keys = set()
            right_keys = set()
        available = basis is not None
        if available:
            matched_keys = left_keys & right_keys
            left_only_keys = left_keys - right_keys
            right_only_keys = right_keys - left_keys
            raw_counts = {
                "matched_unique_keys": len(matched_keys),
                "left_only_unique_keys": len(left_only_keys),
                "right_only_unique_keys": len(right_only_keys),
            }
            if basis == "patient_id+index_surgery_date":
                patient_sets: dict[str, set[str] | None] = {
                    "matched_unique_keys": {str(key[0]) for key in matched_keys},
                    "left_only_unique_keys": {
                        str(key[0]) for key in left_only_keys
                    },
                    "right_only_unique_keys": {
                        str(key[0]) for key in right_only_keys
                    },
                }
            elif (
                left.episode_key_patients is not None
                and right.episode_key_patients is not None
            ):
                patient_sets = {
                    "matched_unique_keys": {
                        patient
                        for key in matched_keys
                        for patient in (
                            left.episode_key_patients.get(str(key)),
                            right.episode_key_patients.get(str(key)),
                        )
                        if patient is not None
                    },
                    "left_only_unique_keys": {
                        left.episode_key_patients[str(key)]
                        for key in left_only_keys
                        if str(key) in left.episode_key_patients
                    },
                    "right_only_unique_keys": {
                        right.episode_key_patients[str(key)]
                        for key in right_only_keys
                        if str(key) in right.episode_key_patients
                    },
                }
            else:
                patient_sets = {key: None for key in raw_counts}
            rendered = _render_related_patient_counts(
                raw_counts,
                patient_sets,
                min_cell_count=min_cell_count,
            )
            matched = rendered["matched_unique_keys"]
            left_only = rendered["left_only_unique_keys"]
            right_only = rendered["right_only_unique_keys"]
        else:
            matched = left_only = right_only = None
        comparisons.append(
            {
                "left_artifact": left.artifact_id,
                "right_artifact": right.artifact_id,
                "available": available,
                "comparison_basis": basis,
                "matched_unique_keys": matched,
                "left_only_unique_keys": left_only,
                "right_only_unique_keys": right_only,
            }
        )
    return comparisons


def build_schema_manifest(
    config: Mapping[str, Any], *, output_path: Path
) -> dict[str, Any]:
    specs, threshold, hospital_timezone, disambiguators = (
        validate_schema_manifest_contract(config, output_path)
    )
    artifact_manifests: dict[str, Any] = {}
    loaded: list[_LoadedArtifact] = []
    for spec in specs:
        artifact_manifest, loaded_artifact = _load_artifact_manifest(
            spec,
            config=config,
            disambiguators=disambiguators,
            hospital_timezone=hospital_timezone,
            min_cell_count=threshold,
        )
        if artifact_manifest["schema_status"] not in SCHEMA_STATUS_VALUES:
            raise PreflightBlocked("schema manifest status invalid")
        artifact_manifests[spec.artifact_id] = artifact_manifest
        loaded.append(loaded_artifact)
    return {
        "manifest_version": MANIFEST_VERSION,
        "mode": "schema_manifest_only",
        "privacy": {
            "small_cell_threshold": threshold,
            "small_cells_rendered_as": "SUPPRESSED",
        },
        "pickle_policy": {
            "restricted_dataframe_loader_only": True,
            "observed_sha_is_config_approval": False,
        },
        "preflight_run": False,
        "fold_generated": False,
        "training_run": False,
        "training_ready": False,
        "artifacts": artifact_manifests,
        "artifact_key_comparisons": _key_comparisons(
            loaded, min_cell_count=threshold
        ),
    }


def _open_private_parent_directory(target: Path) -> int:
    """Open/create the output directory through no-follow directory descriptors."""

    trusted_root = Path(p1_audit.TRUSTED_INPUT_ROOT).absolute()
    trusted_resolved = trusted_root.resolve(strict=True)
    target_parent = target.parent.resolve(strict=False)
    try:
        relative = target_parent.relative_to(trusted_resolved)
    except ValueError as exc:
        raise PreflightBlocked("schema manifest output path invalid") from exc

    directory_flags = os.O_RDONLY
    if hasattr(os, "O_DIRECTORY"):
        directory_flags |= os.O_DIRECTORY
    if hasattr(os, "O_CLOEXEC"):
        directory_flags |= os.O_CLOEXEC
    if hasattr(os, "O_NOFOLLOW"):
        directory_flags |= os.O_NOFOLLOW

    descriptor = -1
    try:
        descriptor = os.open(trusted_resolved, directory_flags)
        for part in relative.parts:
            try:
                os.mkdir(part, mode=0o700, dir_fd=descriptor)
            except FileExistsError:
                pass
            next_descriptor = os.open(part, directory_flags, dir_fd=descriptor)
            metadata = os.fstat(next_descriptor)
            if not stat.S_ISDIR(metadata.st_mode) or stat.S_IMODE(metadata.st_mode) & 0o077:
                os.close(next_descriptor)
                raise PreflightBlocked("schema manifest output directory is not private")
            os.close(descriptor)
            descriptor = next_descriptor
        return descriptor
    except PreflightBlocked:
        raise
    except OSError as exc:
        raise PreflightBlocked("schema manifest output path invalid") from exc
    finally:
        if descriptor >= 0 and sys.exc_info()[0] is not None:
            os.close(descriptor)


def _write_all(descriptor: int, payload: bytes) -> None:
    view = memoryview(payload)
    while view:
        written = os.write(descriptor, view)
        if written <= 0:
            raise OSError("short write")
        view = view[written:]


def write_schema_manifest(manifest: Mapping[str, Any], output_path: Path) -> Path:
    target = _validate_output_path(output_path, ())
    payload = (
        json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    ).encode("utf-8")
    parent_descriptor = -1
    temp_descriptor = -1
    temp_name: str | None = None
    try:
        parent_descriptor = _open_private_parent_directory(target)
        # Recheck the canonical contract after creating directories.  The
        # subsequent create/link operations are anchored to parent_descriptor.
        target = _validate_output_path(output_path, ())
        temp_name = f".p1-schema-{secrets.token_hex(16)}.tmp"
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        if hasattr(os, "O_CLOEXEC"):
            flags |= os.O_CLOEXEC
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        temp_descriptor = os.open(
            temp_name,
            flags,
            0o600,
            dir_fd=parent_descriptor,
        )
        os.fchmod(temp_descriptor, 0o600)
        _write_all(temp_descriptor, payload)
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
            # The final name already points to a fully written and file-fsynced
            # inode.  Some filesystems do not support directory fsync; this is
            # a durability limitation, not a partial-manifest condition.
            pass
    except FileExistsError as exc:
        raise PreflightBlocked("schema manifest output already exists") from exc
    except PreflightBlocked:
        raise
    except OSError as exc:
        raise PreflightBlocked("schema manifest could not be written") from exc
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


def run_schema_manifest(config: Mapping[str, Any], *, output_path: Path) -> Path:
    manifest = build_schema_manifest(config, output_path=output_path)
    return write_schema_manifest(manifest, output_path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="P1.5 sanitized schema and aggregate manifest"
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config_path = args.config.resolve(strict=False)
        validate_development_input("development", config_path)
        config = p1_audit.read_config(config_path)
        run_schema_manifest(config, output_path=args.output)
    except PreflightBlocked:
        print(
            "[schema_manifest] status=BLOCKED, manifest_written=0, "
            "preflight_run=0, fold_generated=0, training_run=0, "
            "training_ready=0, patient_values_rendered=0"
        )
        return 2
    except Exception:
        print(
            "[schema_manifest] status=BLOCKED, manifest_written=0, "
            "internal_error=1, preflight_run=0, fold_generated=0, "
            "training_run=0, training_ready=0, patient_values_rendered=0"
        )
        return 2
    print(
        "[schema_manifest] status=CREATED, manifest_written=1, "
        "preflight_run=0, fold_generated=0, training_run=0, "
        "training_ready=0, patient_values_rendered=0"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
