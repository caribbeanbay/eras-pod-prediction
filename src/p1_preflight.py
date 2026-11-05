"""P1 development-only preflight and patient fold-lock safeguards.

The functions in this module operate on in-memory frames supplied by the
researcher-facing audit command.  They never render identifiers, dates, text,
rows, or predictions.  Patient-level fold assignments may only be persisted
under an explicitly approved protected root.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import pickle
import re
import stat
import tempfile
import warnings
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Iterable, Mapping, Sequence, TextIO
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import numpy as np
import pandas as pd


DEVELOPMENT_START = pd.Timestamp("2016-01-01")
DEVELOPMENT_END = pd.Timestamp("2025-12-31")
DEVELOPMENT_END_EXCLUSIVE = DEVELOPMENT_END + pd.Timedelta(days=1)
LOCKED_TEST_START = DEVELOPMENT_END_EXCLUSIVE
DEFAULT_HOSPITAL_TIMEZONE = "Asia/Seoul"
MIN_PRIVACY_CELL_COUNT = 5
FOLD_LOCK_VERSION = "p1-development-train-validation-v2"
TEMPORAL_OUTER_SPLIT_VERSION = "p1-patient-pure-temporal-outer-v2"
TEMPORAL_TRAIN_END = pd.Timestamp("2023-12-31")
TEMPORAL_VALIDATION_START = pd.Timestamp("2024-01-01")
PROTECTED_FOLD_DIRECTORY_NAME = ".p1_fold_lock"
ALLOWED_AVAILABILITY_ROLES = frozenset({"result_at", "verified_at", "available_at"})
REQUIRED_DISAMBIGUATOR_ROLES = (
    "surgery_datetime",
    "or_case_id",
    "admission_id",
)
ALLOWED_EVENT_ROLES = frozenset({"lab", "vital", "static_text", "pod_text"})
REQUIRED_PERSISTENCE_CHECKS = frozenset(
    {
        "analysis_anchor",
        "development_period",
        "development_split",
        "fold_development_cohort",
        "disambiguator_manifest",
        "episode_key",
        "episode_pod",
        "feature_contract",
        "final_episode_key",
        "label_anchor_join",
        "lab_availability_manifest",
        "lab_availability_quality",
        "lab_availability_unconfirmed",
        "lab_linkage",
        "observation_window",
        "outcome_proxy",
        "followup_observability",
        "patient_id",
        "sequence_leakage",
        "sequence_orphan_episode",
        *{f"event_{role}" for role in ALLOWED_EVENT_ROLES},
        *{f"modality_{role}" for role in ("stage12", "stage2_db", "static_text", "pod_text")},
        *{
            f"modality_{role}_orphan"
            for role in ("stage12", "stage2_db", "static_text", "pod_text")
        },
    }
)
FORBIDDEN_FOLD_STORAGE_PARTS = frozenset(
    {
        ".claude",
        ".codex",
        ".git",
        "chat",
        "export",
        "exports",
        "migration_baseline",
        "notebooks",
        "output",
        "outputs",
        "result",
        "results",
        "src",
        "tests",
        "configs",
    }
)
IDENTIFIER_FEATURE_ALIASES = frozenset(
    {
        "patient_id",
        "patientid",
        "episode_key",
        "episodekey",
        "event_row_id",
        "eventrowid",
        "admission_id",
        "admissionid",
        "or_case_id",
        "orcaseid",
        "surgery_datetime",
        "surgerydatetime",
        "index_surgery_date",
        "indexsurgerydate",
        "surgery_date",
        "surgerydate",
        "_key",
        "key",
        "환자번호",
    }
)
PROXY_FEATURE_ALIASES = frozenset(
    {
        "measurement_count",
        "measurementcount",
        "last_observed_pod",
        "lastobservedpod",
        "note_count",
        "notecount",
        "document_count",
        "documentcount",
        "sequence_length",
        "sequencelength",
        "valid_sequence_length",
        "validsequencelength",
    }
)


class PreflightBlocked(RuntimeError):
    """Raised with a sanitized message when development preflight cannot pass."""


class InnerFoldClassSupportBlocked(PreflightBlocked):
    """PHI-free class-support failure from one SGKF inner fold."""

    ALLOWED_CODES = frozenset(
        {"INNER_VALIDATION_SINGLE_CLASS", "INNER_TRAIN_SINGLE_CLASS"}
    )

    def __init__(
        self,
        blocker_code: str,
        *,
        fold: int,
        train_class_counts: tuple[int, int],
        validation_class_counts: tuple[int, int],
    ) -> None:
        if (
            blocker_code not in self.ALLOWED_CODES
            or isinstance(fold, bool)
            or not isinstance(fold, (int, np.integer))
            or int(fold) < 0
            or any(
                isinstance(value, bool)
                or not isinstance(value, (int, np.integer))
                or int(value) < 0
                for value in (*train_class_counts, *validation_class_counts)
            )
        ):
            raise PreflightBlocked("SGKF_ASSIGNMENT_INVALID")
        super().__init__(blocker_code)
        self.blocker_code = blocker_code
        self.fold = int(fold)
        self.train_class_counts = tuple(
            int(value) for value in train_class_counts
        )
        self.validation_class_counts = tuple(
            int(value) for value in validation_class_counts
        )


def _safe_name(value: str, *, kind: str) -> str:
    rendered = str(value)
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", rendered):
        raise PreflightBlocked(f"invalid aggregate {kind}")
    return rendered


@dataclass
class AggregateReporter:
    """Render only status and disclosure-controlled aggregate metrics."""

    min_cell_count: int = 5
    stream: TextIO | None = None

    def __post_init__(self) -> None:
        if (
            isinstance(self.min_cell_count, bool)
            or not isinstance(self.min_cell_count, (int, np.integer))
            or int(self.min_cell_count) < MIN_PRIVACY_CELL_COUNT
        ):
            raise ValueError("min_cell_count is below the privacy minimum")
        self.min_cell_count = int(self.min_cell_count)

    def _render_count(self, value: int, *, force_suppress: bool = False) -> str:
        count = int(value)
        if count < 0:
            raise ValueError("aggregate counts cannot be negative")
        if force_suppress:
            return "SUPPRESSED"
        if 0 < count < self.min_cell_count:
            return "SUPPRESSED"
        return str(count)

    def _render_rate(self, numerator: int, denominator: int) -> str:
        numerator = int(numerator)
        denominator = int(denominator)
        if numerator < 0 or denominator < 0 or numerator > denominator:
            raise ValueError("invalid aggregate rate")
        complement = denominator - numerator
        if (
            denominator < self.min_cell_count
            or 0 < numerator < self.min_cell_count
            or 0 < complement < self.min_cell_count
        ):
            return "SUPPRESSED"
        return f"{(numerator / denominator if denominator else 0.0):.6f}"

    def emit(
        self,
        context: str,
        *,
        status: str,
        counts: Mapping[str, int] | None = None,
        rates: Mapping[str, tuple[int, int]] | None = None,
        flags: Mapping[str, bool] | None = None,
        suppress_counts: Iterable[str] = (),
    ) -> None:
        context = _safe_name(context, kind="context")
        status = str(status).upper()
        if status not in {"PASS", "FAIL", "BLOCKED"}:
            raise ValueError("invalid aggregate status")
        raw_counts = dict(counts or {})
        suppressed = {_safe_name(name, kind="metric") for name in suppress_counts}
        # If one component of a displayed partition is a small positive cell,
        # suppress every count in that record so totals cannot reveal the small
        # cell by subtraction.  The PASS/FAIL state remains visible.
        if any(0 < int(value) < self.min_cell_count for value in raw_counts.values()):
            suppressed.update(_safe_name(name, kind="metric") for name in raw_counts)
        parts = [f"status={status}"]
        for name, value in raw_counts.items():
            safe_name = _safe_name(name, kind="metric")
            parts.append(
                f"{safe_name}={self._render_count(value, force_suppress=safe_name in suppressed)}"
            )
        for name, pair in (rates or {}).items():
            parts.append(
                f"{_safe_name(name, kind='metric')}={self._render_rate(pair[0], pair[1])}"
            )
        for name, value in (flags or {}).items():
            parts.append(f"{_safe_name(name, kind='metric')}={int(bool(value))}")
        try:
            print(f"[{context}] " + ", ".join(parts), file=self.stream)
        except OSError:
            # A closed output channel must not turn an already validated atomic
            # persistence into a contradictory BLOCKED state.
            pass


@dataclass
class PreflightGate:
    reporter: AggregateReporter
    blocker_codes: set[str] = field(default_factory=set)
    checked_codes: set[str] = field(default_factory=set)
    persistence_manifest_hash: str | None = None

    def block(self, code: str, condition: bool = True) -> None:
        safe_code = _safe_name(code, kind="blocker")
        self.checked_codes.add(safe_code)
        if condition:
            self.blocker_codes.add(safe_code)

    @property
    def ready(self) -> bool:
        return not self.blocker_codes

    def finalize(self) -> None:
        self.reporter.emit(
            "preflight.summary",
            status="PASS" if self.ready else "BLOCKED",
            counts={"blocker_categories": len(self.blocker_codes)},
            flags={"training_ready": self.ready},
        )
        if not self.ready:
            raise PreflightBlocked("P1 development preflight blocked")

    def authorize_fold_persistence(self, manifest_hash: str) -> None:
        if (
            not self.ready
            or not REQUIRED_PERSISTENCE_CHECKS.issubset(self.checked_codes)
            or not re.fullmatch(r"[0-9a-f]{64}", str(manifest_hash))
        ):
            raise PreflightBlocked("fold lock persistence is not authorized")
        self.persistence_manifest_hash = str(manifest_hash)


@dataclass(frozen=True)
class EpisodeAuditSummary:
    rows: int
    patients: int
    repeated_surgery_patients: int
    duplicate_episode_rows: int
    duplicate_episode_groups: int
    final_key_confirmed: bool


@dataclass(frozen=True)
class LabAvailabilitySummary:
    rows: int
    candidate_roles: int
    multi_episode_events: int
    selected_role_confirmed: bool


@dataclass(frozen=True)
class FollowUpAuditSummary:
    rows: int
    complete_followup: int
    outcome_unobservable: int
    incomplete_followup_successes: int


def _forbidden_input_token(value: str) -> bool:
    normalized = str(value).lower().replace("\\", "/")
    tokens = {token for token in re.split(r"[^a-z0-9]+", normalized) if token}
    return (
        "test" in tokens
        or "lockedtest" in tokens
        or ({"locked", "test"} <= tokens)
    )


def validate_development_input(role: str, path: str | Path) -> None:
    """Reject prohibited cohort roles/paths before a loader or writer is called."""
    role_text = str(role).strip().lower()
    if role_text != "development" or _forbidden_input_token(role_text):
        raise PreflightBlocked("prohibited cohort role")
    if _forbidden_input_token(str(path)):
        raise PreflightBlocked("prohibited cohort path")


def validate_development_paths(paths: Iterable[str | Path]) -> None:
    for path in paths:
        validate_development_input("development", path)


def validate_hospital_timezone(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise PreflightBlocked("hospital timezone configuration invalid")
    rendered = value.strip()
    try:
        ZoneInfo(rendered)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise PreflightBlocked("hospital timezone configuration invalid") from exc
    return rendered


def _parse_datetime(
    values: pd.Series,
    *,
    hospital_timezone: str = DEFAULT_HOSPITAL_TIMEZONE,
) -> tuple[pd.Series, int, int, int]:
    """Parse timestamps into timezone-naive hospital-local wall time."""

    timezone_name = validate_hospital_timezone(hospital_timezone)
    timezone = ZoneInfo(timezone_name)
    missing = int(values.isna().sum())
    numeric_mask = values.notna() & values.map(
        lambda value: isinstance(value, (int, float, np.number))
        and not isinstance(value, (bool, np.bool_))
    )
    numeric = int(numeric_mask.sum())
    parsed_values: list[object] = []
    invalid = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for value, is_numeric in zip(values.tolist(), numeric_mask.tolist()):
            if pd.isna(value) or is_numeric:
                parsed_values.append(pd.NaT)
                continue
            try:
                timestamp = pd.Timestamp(value)
                if pd.isna(timestamp):
                    raise ValueError
                if timestamp.tzinfo is None:
                    timestamp = timestamp.tz_localize(
                        timezone,
                        ambiguous="raise",
                        nonexistent="raise",
                    )
                else:
                    timestamp = timestamp.tz_convert(timezone)
                parsed_values.append(timestamp.tz_localize(None))
            except (TypeError, ValueError, OverflowError):
                parsed_values.append(pd.NaT)
                invalid += 1
    parsed = pd.Series(parsed_values, index=values.index, dtype="datetime64[ns]")
    return parsed, missing, invalid, numeric


def data_as_of_end_exclusive(
    value: object,
    *,
    hospital_timezone: str = DEFAULT_HOSPITAL_TIMEZONE,
) -> pd.Timestamp:
    """Return the exclusive end of an approved hospital-local extraction day."""

    if not isinstance(value, str) or re.fullmatch(r"\d{4}-\d{2}-\d{2}", value) is None:
        raise PreflightBlocked("data as-of configuration invalid")
    parsed, missing, invalid, numeric = _parse_datetime(
        pd.Series([value]), hospital_timezone=hospital_timezone
    )
    if missing or invalid or numeric or parsed.isna().any():
        raise PreflightBlocked("data as-of configuration invalid")
    if parsed.iloc[0].strftime("%Y-%m-%d") != value:
        raise PreflightBlocked("data as-of configuration invalid")
    return parsed.iloc[0].normalize() + pd.Timedelta(days=1)


def audit_development_period(
    values: pd.Series,
    *,
    gate: PreflightGate,
    context: str = "cohort.development_period",
    hospital_timezone: str = DEFAULT_HOSPITAL_TIMEZONE,
) -> pd.Series:
    parsed, missing, invalid, numeric = _parse_datetime(
        values, hospital_timezone=hospital_timezone
    )
    normalized = parsed.dt.normalize()
    locked_test = int(
        (normalized.notna() & normalized.ge(LOCKED_TEST_START)).sum()
    )
    outside = int(
        (
            normalized.notna()
            & ~normalized.between(DEVELOPMENT_START, DEVELOPMENT_END)
        ).sum()
    )
    failed = bool(missing or invalid or numeric or outside)
    gate.reporter.emit(
        context,
        status="FAIL" if failed else "PASS",
        counts={
            "episodes": len(values),
            "missing_dates": missing,
            "invalid_dates": invalid,
            "numeric_dates": numeric,
            "outside_development": outside,
            "locked_test_index_surgeries": locked_test,
        },
    )
    gate.block("development_period", failed)
    if failed:
        raise PreflightBlocked("development period validation failed")
    return normalized


def _validated_patient_ids(values: pd.Series) -> tuple[pd.Series, dict[str, int]]:
    missing = int(values.isna().sum())
    non_string = int(
        (values.notna() & ~values.map(lambda value: isinstance(value, str))).sum()
    )
    patient = values.astype("string")
    stripped = patient.str.strip()
    blank = int(stripped.fillna("").eq("").sum())
    whitespace = int((patient.notna() & patient.ne(stripped)).fillna(False).sum())
    return patient, {
        "missing_patient_ids": missing,
        "non_string_patient_ids": non_string,
        "blank_patient_ids": blank,
        "whitespace_patient_ids": whitespace,
    }


def _candidate_is_resolved(group: pd.Series) -> bool:
    return bool(group.notna().all() and group.nunique(dropna=True) == len(group))


def audit_episode_keys(
    frame: pd.DataFrame,
    *,
    patient_col: str,
    surgery_date_col: str,
    candidate_columns: Mapping[str, str],
    gate: PreflightGate,
    hospital_timezone: str = DEFAULT_HOSPITAL_TIMEZONE,
) -> tuple[pd.DataFrame, EpisodeAuditSummary]:
    missing_component_columns = int(patient_col not in frame.columns) + int(
        surgery_date_col not in frame.columns
    )
    if missing_component_columns:
        gate.reporter.emit(
            "episode.identity",
            status="FAIL",
            counts={"missing_component_columns": missing_component_columns},
        )
        gate.block("episode_components")
        raise PreflightBlocked("episode identity validation failed")

    out = frame.copy()
    patient, patient_metrics = _validated_patient_ids(out[patient_col])
    invalid_patient = sum(patient_metrics.values())
    gate.reporter.emit(
        "episode.patient_id",
        status="FAIL" if invalid_patient else "PASS",
        counts={"rows": len(out), **patient_metrics},
    )
    gate.block("patient_id", bool(invalid_patient))
    if invalid_patient:
        raise PreflightBlocked("episode identity validation failed")

    surgery_date = audit_development_period(
        out[surgery_date_col],
        gate=gate,
        context="episode.index_surgery_date",
        hospital_timezone=hospital_timezone,
    )
    out["patient_id"] = patient
    out["index_surgery_date"] = surgery_date
    generated = patient + "|" + surgery_date.dt.strftime("%Y-%m-%d")
    existing_key_mismatch = 0
    existing_alias_mismatch = 0
    if "episode_key" in out.columns:
        existing_key_mismatch = int(
            out["episode_key"].astype("string").ne(generated).fillna(True).sum()
        )
    if "_key" in out.columns:
        existing_alias_mismatch = int(
            out["_key"].astype("string").ne(generated).fillna(True).sum()
        )
    out["episode_key"] = generated
    out["_key"] = generated

    duplicate_mask = generated.duplicated(keep=False)
    duplicate_rows = int(duplicate_mask.sum())
    duplicate_groups = int(generated.loc[duplicate_mask].nunique())
    per_patient_episodes = out.groupby("patient_id", sort=False)["episode_key"].nunique()
    repeated_patients = int(per_patient_episodes.gt(1).sum())
    identity_failed = bool(existing_key_mismatch or existing_alias_mismatch or duplicate_rows)
    gate.reporter.emit(
        "episode.identity",
        status="FAIL" if identity_failed else "PASS",
        counts={
            "rows": len(out),
            "patients": out["patient_id"].nunique(),
            "repeated_surgery_patients": repeated_patients,
            "duplicate_episode_rows": duplicate_rows,
            "same_day_multiple_surgery_groups": duplicate_groups,
            "existing_key_mismatches": existing_key_mismatch,
            "legacy_alias_mismatches": existing_alias_mismatch,
        },
        flags={"provisional_base_unique": not identity_failed},
        suppress_counts=(
            {
                "rows",
                "patients",
                "repeated_surgery_patients",
                "duplicate_episode_rows",
                "same_day_multiple_surgery_groups",
            }
            if any(
                0 < value < gate.reporter.min_cell_count
                for value in (repeated_patients, duplicate_rows, duplicate_groups)
            )
            else ()
        ),
    )
    gate.block("episode_key", identity_failed)

    supplied_roles = set(candidate_columns)
    missing_candidate_roles = len(set(REQUIRED_DISAMBIGUATOR_ROLES) - supplied_roles)
    unexpected_candidate_roles = len(supplied_roles - set(REQUIRED_DISAMBIGUATOR_ROLES))
    duplicate_targets = len(candidate_columns.values()) - len(set(candidate_columns.values()))
    manifest_failed = bool(
        missing_candidate_roles or unexpected_candidate_roles or duplicate_targets
    )
    gate.reporter.emit(
        "episode.disambiguator_manifest",
        status="FAIL" if manifest_failed else "PASS",
        counts={
            "required_roles": len(REQUIRED_DISAMBIGUATOR_ROLES),
            "missing_roles": missing_candidate_roles,
            "unexpected_roles": unexpected_candidate_roles,
            "duplicate_targets": duplicate_targets,
        },
    )
    gate.block("disambiguator_manifest", manifest_failed)

    duplicate_frame = out.loc[duplicate_mask].copy()
    available_candidate_columns: list[str] = []
    normalized_candidates: dict[str, pd.Series] = {}
    for role in REQUIRED_DISAMBIGUATOR_ROLES:
        column = candidate_columns.get(role)
        column_exists = bool(column and column in out.columns)
        missing_candidate_values = len(duplicate_frame)
        resolved_groups = 0
        unresolved_groups = duplicate_groups
        if column_exists:
            available_candidate_columns.append(str(column))
            raw_candidate = duplicate_frame[str(column)]
            if role == "surgery_datetime":
                parsed, missing, invalid, numeric = _parse_datetime(
                    raw_candidate, hospital_timezone=hospital_timezone
                )
                candidate = parsed
                missing_candidate_values = missing + invalid + numeric
            else:
                candidate = raw_candidate.astype("string")
                stripped_candidate = candidate.str.strip()
                invalid_identifier = candidate.notna() & (
                    stripped_candidate.eq("") | candidate.ne(stripped_candidate)
                )
                candidate = candidate.mask(invalid_identifier)
                missing_candidate_values = int(candidate.isna().sum())
            normalized_candidates[role] = candidate
            if duplicate_groups:
                resolved_groups = sum(
                    int(_candidate_is_resolved(group))
                    for _, group in candidate.groupby(
                        duplicate_frame["episode_key"], sort=False
                    )
                )
            unresolved_groups = duplicate_groups - resolved_groups
        candidate_failed = bool(duplicate_groups and (not column_exists or unresolved_groups))
        gate.reporter.emit(
            f"episode.disambiguator.{role}",
            status="FAIL" if candidate_failed else "PASS",
            counts={
                "duplicate_groups": duplicate_groups,
                "missing_candidate_values": missing_candidate_values,
                "resolved_groups": resolved_groups,
                "unresolved_groups": unresolved_groups,
            },
            flags={"column_exists": column_exists},
            suppress_counts=(
                {
                    "duplicate_groups",
                    "resolved_groups",
                    "unresolved_groups",
                }
                if any(
                    0 < value < gate.reporter.min_cell_count
                    for value in (duplicate_groups, resolved_groups, unresolved_groups)
                )
                else ()
            ),
        )

    combined_resolved_groups = 0
    if duplicate_groups and len(available_candidate_columns) == len(
        REQUIRED_DISAMBIGUATOR_ROLES
    ):
        combined_candidates = pd.DataFrame(
            normalized_candidates,
            index=duplicate_frame.index,
        )
        complete = combined_candidates.notna().all(axis=1)
        combined = pd.concat(
            [duplicate_frame[["episode_key"]], combined_candidates], axis=1
        ).loc[complete]
        combined_duplicate = combined.duplicated(
            ["episode_key", *REQUIRED_DISAMBIGUATOR_ROLES], keep=False
        )
        unresolved_keys = set(combined.loc[combined_duplicate, "episode_key"])
        incomplete_keys = set(duplicate_frame.loc[~complete, "episode_key"])
        combined_resolved_groups = duplicate_groups - len(unresolved_keys | incomplete_keys)
    combined_unresolved_groups = duplicate_groups - combined_resolved_groups
    gate.reporter.emit(
        "episode.disambiguator.combined",
        status="FAIL" if combined_unresolved_groups else "PASS",
        counts={
            "duplicate_groups": duplicate_groups,
            "resolved_groups": combined_resolved_groups,
            "unresolved_groups": combined_unresolved_groups,
        },
        flags={"auto_selected": False},
        suppress_counts=(
            {"duplicate_groups", "resolved_groups", "unresolved_groups"}
            if any(
                0 < value < gate.reporter.min_cell_count
                for value in (
                    duplicate_groups,
                    combined_resolved_groups,
                    combined_unresolved_groups,
                )
            )
            else ()
        ),
    )

    final_key_confirmed = bool(not identity_failed and not manifest_failed)
    gate.reporter.emit(
        "episode.final_key",
        status="PASS" if final_key_confirmed else "BLOCKED",
        flags={"final_key_confirmed": final_key_confirmed},
    )
    gate.block("final_episode_key", not final_key_confirmed)
    summary = EpisodeAuditSummary(
        rows=len(out),
        patients=int(out["patient_id"].nunique()),
        repeated_surgery_patients=repeated_patients,
        duplicate_episode_rows=duplicate_rows,
        duplicate_episode_groups=duplicate_groups,
        final_key_confirmed=final_key_confirmed,
    )
    return out, summary


def _validate_unique_episode_cutoffs(
    cutoffs: pd.DataFrame,
    *,
    episode_key_col: str,
    cutoff_col: str,
    hospital_timezone: str = DEFAULT_HOSPITAL_TIMEZONE,
) -> pd.DataFrame:
    if not {episode_key_col, cutoff_col, "index_surgery_date"}.issubset(
        cutoffs.columns
    ):
        raise PreflightBlocked("prediction cutoff contract missing")
    if cutoffs[episode_key_col].isna().any() or cutoffs[episode_key_col].duplicated().any():
        raise PreflightBlocked("prediction cutoff contract invalid")
    parsed, missing, invalid, numeric = _parse_datetime(
        cutoffs[cutoff_col], hospital_timezone=hospital_timezone
    )
    surgery_dates, surgery_missing, surgery_invalid, surgery_numeric = _parse_datetime(
        cutoffs["index_surgery_date"], hospital_timezone=hospital_timezone
    )
    surgery_dates = surgery_dates.dt.normalize()
    surgery_outside = (
        surgery_dates.notna()
        & ~surgery_dates.between(DEVELOPMENT_START, DEVELOPMENT_END)
    )
    if (
        missing
        or invalid
        or numeric
        or surgery_missing
        or surgery_invalid
        or surgery_numeric
        or surgery_outside.any()
    ):
        raise PreflightBlocked("prediction cutoff contract invalid")
    out = cutoffs[[episode_key_col]].copy()
    out["__prediction_cutoff"] = parsed
    out["__index_surgery_date"] = surgery_dates
    return out


def _event_episode_multiplicity(
    events: pd.DataFrame,
    *,
    event_id_col: str,
    episode_key_col: str,
) -> tuple[int, int, int]:
    if event_id_col not in events.columns or episode_key_col not in events.columns:
        raise PreflightBlocked("event linkage contract missing")
    relation = events[[event_id_col, episode_key_col]].drop_duplicates()
    duplicate_event_ids = int(events[event_id_col].duplicated(keep=False).sum())
    null_links = int(relation[[event_id_col, episode_key_col]].isna().any(axis=1).sum())
    multi = int(
        relation.dropna()
        .groupby(event_id_col, sort=False)[episode_key_col]
        .nunique()
        .gt(1)
        .sum()
    )
    return null_links, duplicate_event_ids, multi


def _cross_year_linkage_counts(
    work: pd.DataFrame,
    *,
    event_id_col: str,
    episode_key_col: str,
    timestamp_col: str,
) -> tuple[int, int]:
    """Count 2026+ events and those lacking one pre-2026 episode link."""

    cross_year = work.loc[
        work[timestamp_col].notna() & work[timestamp_col].ge(LOCKED_TEST_START)
    ]
    missing_event_ids = int(cross_year[event_id_col].isna().sum())
    nonmissing = cross_year.loc[cross_year[event_id_col].notna()]
    bad_groups = 0
    for _, group in nonmissing.groupby(event_id_col, sort=False):
        unique_links = int(group[episode_key_col].nunique(dropna=True))
        valid_development_link = bool(
            unique_links == 1
            and group[episode_key_col].notna().all()
            and group["__index_surgery_date"].notna().all()
            and group["__index_surgery_date"].lt(LOCKED_TEST_START).all()
        )
        bad_groups += int(not valid_development_link)
    event_count = missing_event_ids + int(nonmissing[event_id_col].nunique())
    return event_count, missing_event_ids + bad_groups


def audit_lab_availability(
    events: pd.DataFrame,
    cutoffs: pd.DataFrame,
    *,
    candidate_columns: Mapping[str, str],
    selected_role: str | None,
    confirmed: bool,
    time_precision_confirmed: bool,
    event_id_col: str,
    episode_key_col: str,
    reference_time_col: str,
    cutoff_col: str,
    data_as_of: object,
    gate: PreflightGate,
    hospital_timezone: str = DEFAULT_HOSPITAL_TIMEZONE,
) -> LabAvailabilitySummary:
    as_of_end = data_as_of_end_exclusive(
        data_as_of, hospital_timezone=hospital_timezone
    )
    roles = set(candidate_columns)
    unexpected_roles = roles - ALLOWED_AVAILABILITY_ROLES
    duplicate_targets = len(candidate_columns.values()) - len(set(candidate_columns.values()))
    unsafe_targets = sum(
        int("performed" in str(column).lower() or "received" in str(column).lower())
        for column in candidate_columns.values()
    )
    invalid_confirmation_types = int(not isinstance(confirmed, bool)) + int(
        not isinstance(time_precision_confirmed, bool)
    )
    semantic_failure = bool(
        unexpected_roles or duplicate_targets or unsafe_targets or invalid_confirmation_types
    )
    gate.reporter.emit(
        "lab.availability_manifest",
        status="FAIL" if semantic_failure else "PASS",
        counts={
            "candidate_roles": len(roles),
            "unexpected_roles": len(unexpected_roles),
            "duplicate_targets": duplicate_targets,
            "unsafe_time_targets": unsafe_targets,
            "invalid_confirmation_types": invalid_confirmation_types,
        },
    )
    gate.block("lab_availability_manifest", semantic_failure)
    if semantic_failure:
        raise PreflightBlocked("lab availability configuration rejected")

    null_links, duplicate_event_ids, multi_episode_events = _event_episode_multiplicity(
        events,
        event_id_col=event_id_col,
        episode_key_col=episode_key_col,
    )
    cutoff_frame = _validate_unique_episode_cutoffs(
        cutoffs,
        episode_key_col=episode_key_col,
        cutoff_col=cutoff_col,
        hospital_timezone=hospital_timezone,
    )
    joined = events.merge(
        cutoff_frame,
        on=episode_key_col,
        how="left",
        validate="many_to_one",
    )
    missing_cutoff_links = int(joined["__prediction_cutoff"].isna().sum())
    reference_missing_column = int(reference_time_col not in joined.columns)
    if reference_missing_column:
        reference = pd.Series(pd.NaT, index=joined.index, dtype="datetime64[ns]")
        reference_missing = len(joined)
        reference_invalid = 0
        reference_numeric = 0
    else:
        reference, reference_missing, reference_invalid, reference_numeric = _parse_datetime(
            joined[reference_time_col], hospital_timezone=hospital_timezone
        )
    after_data_as_of_reference = int(
        (reference.notna() & reference.ge(as_of_end)).sum()
    )
    linkage_failure = bool(
        null_links
        or duplicate_event_ids
        or multi_episode_events
        or missing_cutoff_links
        or reference_missing_column
        or reference_missing
        or reference_invalid
        or reference_numeric
        or after_data_as_of_reference
    )
    gate.reporter.emit(
        "lab.linkage",
        status="FAIL" if linkage_failure else "PASS",
        counts={
            "events": len(events),
            "null_event_links": null_links,
            "duplicate_event_id_rows": duplicate_event_ids,
            "multi_episode_events": multi_episode_events,
            "missing_cutoff_links": missing_cutoff_links,
            "missing_reference_times": reference_missing,
            "invalid_reference_times": reference_invalid + reference_numeric,
            "reference_times_after_data_as_of": after_data_as_of_reference,
        },
    )
    gate.block("lab_linkage", linkage_failure)

    parsed_candidates: dict[str, pd.Series] = {}
    any_candidate_failure = False
    for role in sorted(candidate_columns):
        column = candidate_columns[role]
        exists = bool(column and column in joined.columns)
        if exists:
            raw_candidate = joined[str(column)]
            parsed, missing, invalid, numeric = _parse_datetime(
                raw_candidate, hospital_timezone=hospital_timezone
            )
            date_only_values = int(
                raw_candidate.map(
                    lambda value: (
                        isinstance(value, date)
                        and not isinstance(value, datetime)
                    )
                    or (
                        isinstance(value, str)
                        and bool(
                            re.fullmatch(
                                r"\s*\d{4}(?:[-/.]\d{1,2}){2}\s*|\s*\d{8}\s*",
                                value,
                            )
                        )
                    )
                ).sum()
            )
            order_violations = int((parsed.notna() & reference.notna() & parsed.lt(reference)).sum())
            post_cutoff = int(
                (
                    parsed.notna()
                    & joined["__prediction_cutoff"].notna()
                    & parsed.gt(joined["__prediction_cutoff"])
                ).sum()
            )
            after_data_as_of = int(
                (parsed.notna() & parsed.ge(as_of_end)).sum()
            )
            candidate_work = joined[
                [event_id_col, episode_key_col, "__index_surgery_date"]
            ].copy()
            candidate_work["__candidate_time"] = parsed
            cross_year_events, cross_year_bad_links = _cross_year_linkage_counts(
                candidate_work,
                event_id_col=event_id_col,
                episode_key_col=episode_key_col,
                timestamp_col="__candidate_time",
            )
            parsed_candidates[role] = parsed
        else:
            parsed = pd.Series(pd.NaT, index=joined.index, dtype="datetime64[ns]")
            missing = len(joined)
            invalid = 0
            numeric = 0
            date_only_values = 0
            order_violations = 0
            post_cutoff = 0
            after_data_as_of = 0
            cross_year_events = 0
            cross_year_bad_links = 0
        candidate_failure = bool(
            role in roles
            and (
                not exists
                or missing
                or invalid
                or numeric
                or date_only_values
                or order_violations
                or post_cutoff
                or after_data_as_of
                or cross_year_bad_links
            )
        )
        any_candidate_failure |= candidate_failure
        gate.reporter.emit(
            f"lab.availability.{role}",
            status="FAIL" if candidate_failure else "PASS",
            counts={
                "events": len(events),
                "missing_times": missing,
                "invalid_times": invalid + numeric,
                "date_only_times": date_only_values,
                "order_violations": order_violations,
                "post_cutoff_events": post_cutoff,
                "events_after_data_as_of": after_data_as_of,
                "cross_year_events": cross_year_events,
                "cross_year_unlinked_or_ambiguous_events": cross_year_bad_links,
            },
            rates={"missing_rate": (missing, len(events))},
            flags={"column_exists": exists},
        )

    cross_order_violations = 0
    for earlier, later in (("result_at", "verified_at"), ("verified_at", "available_at"), ("result_at", "available_at")):
        if earlier in parsed_candidates and later in parsed_candidates:
            cross_order_violations += int(
                (
                    parsed_candidates[earlier].notna()
                    & parsed_candidates[later].notna()
                    & parsed_candidates[later].lt(parsed_candidates[earlier])
                ).sum()
            )
    gate.reporter.emit(
        "lab.availability_order",
        status="FAIL" if cross_order_violations else "PASS",
        counts={"cross_candidate_order_violations": cross_order_violations},
    )
    gate.block("lab_availability_quality", any_candidate_failure or bool(cross_order_violations))

    selection_confirmed = bool(
        confirmed is True
        and time_precision_confirmed is True
        and selected_role in ALLOWED_AVAILABILITY_ROLES
        and selected_role in roles
    )
    gate.reporter.emit(
        "lab.availability_selection",
        status="PASS" if selection_confirmed else "BLOCKED",
        flags={
            "availability_semantics_confirmed": confirmed is True,
            "time_precision_confirmed": time_precision_confirmed is True,
            "selection_confirmed": selection_confirmed,
        },
    )
    gate.block("lab_availability_unconfirmed", not selection_confirmed)
    return LabAvailabilitySummary(
        rows=len(events),
        candidate_roles=len(roles),
        multi_episode_events=multi_episode_events,
        selected_role_confirmed=selection_confirmed,
    )


def audit_event_cutoff_leakage(
    events: pd.DataFrame,
    cutoffs: pd.DataFrame,
    *,
    role: str,
    event_id_col: str,
    episode_key_col: str,
    event_time_col: str,
    cutoff_col: str,
    data_as_of: object,
    gate: PreflightGate,
    hospital_timezone: str = DEFAULT_HOSPITAL_TIMEZONE,
) -> None:
    if role not in ALLOWED_EVENT_ROLES:
        raise PreflightBlocked("unexpected event audit role")
    null_links, duplicate_event_ids, multi_episode_events = _event_episode_multiplicity(
        events,
        event_id_col=event_id_col,
        episode_key_col=episode_key_col,
    )
    if event_time_col not in events.columns:
        raise PreflightBlocked("event timestamp contract missing")
    event_time, missing_time, invalid_time, numeric_time = _parse_datetime(
        events[event_time_col], hospital_timezone=hospital_timezone
    )
    work = events[[event_id_col, episode_key_col]].copy()
    work["__event_time"] = event_time
    cutoff_frame = _validate_unique_episode_cutoffs(
        cutoffs,
        episode_key_col=episode_key_col,
        cutoff_col=cutoff_col,
        hospital_timezone=hospital_timezone,
    )
    work = work.merge(cutoff_frame, on=episode_key_col, how="left", validate="many_to_one")
    missing_cutoff = int(work["__prediction_cutoff"].isna().sum())
    as_of_end = data_as_of_end_exclusive(
        data_as_of, hospital_timezone=hospital_timezone
    )
    after_data_as_of = int(
        (
            work["__event_time"].notna()
            & work["__event_time"].ge(as_of_end)
        ).sum()
    )
    cross_year_events, cross_year_bad_links = _cross_year_linkage_counts(
        work,
        event_id_col=event_id_col,
        episode_key_col=episode_key_col,
        timestamp_col="__event_time",
    )
    post_cutoff = int(
        (
            work["__event_time"].notna()
            & work["__prediction_cutoff"].notna()
            & work["__event_time"].gt(work["__prediction_cutoff"])
        ).sum()
    )
    failed = bool(
        null_links
        or duplicate_event_ids
        or multi_episode_events
        or missing_time
        or invalid_time
        or numeric_time
        or missing_cutoff
        or post_cutoff
        or after_data_as_of
        or cross_year_bad_links
    )
    gate.reporter.emit(
        f"leakage.event.{role}",
        status="FAIL" if failed else "PASS",
        counts={
            "events": len(events),
            "null_event_links": null_links,
            "duplicate_event_id_rows": duplicate_event_ids,
            "multi_episode_events": multi_episode_events,
            "missing_event_times": missing_time,
            "invalid_event_times": invalid_time + numeric_time,
            "missing_cutoffs": missing_cutoff,
            "post_cutoff_events": post_cutoff,
            "events_after_data_as_of": after_data_as_of,
            "cross_year_events": cross_year_events,
            "cross_year_unlinked_or_ambiguous_events": cross_year_bad_links,
        },
    )
    gate.block(f"event_{role}", failed)


def audit_followup_observability(
    frame: pd.DataFrame,
    *,
    discharge_date_col: str,
    readmission_date_col: str,
    outcome_col: str,
    data_as_of: object,
    readmission_window_days: int,
    gate: PreflightGate,
    hospital_timezone: str = DEFAULT_HOSPITAL_TIMEZONE,
) -> FollowUpAuditSummary:
    """Block labels whose discharge-based 30-day outcome is not observable."""

    if (
        isinstance(readmission_window_days, bool)
        or not isinstance(readmission_window_days, (int, np.integer))
        or int(readmission_window_days) != 30
    ):
        raise PreflightBlocked("follow-up observation contract invalid")
    required = {discharge_date_col, readmission_date_col, outcome_col}
    missing_columns = len(required - set(frame.columns))
    if missing_columns:
        gate.reporter.emit(
            "outcome.followup_observability",
            status="FAIL",
            counts={"episodes": len(frame), "missing_columns": missing_columns},
        )
        gate.block("followup_observability")
        raise PreflightBlocked("follow-up observation contract missing")

    as_of_end = data_as_of_end_exclusive(
        data_as_of, hospital_timezone=hospital_timezone
    )
    as_of_date = as_of_end - pd.Timedelta(days=1)
    discharge, discharge_missing, discharge_invalid, discharge_numeric = _parse_datetime(
        frame[discharge_date_col], hospital_timezone=hospital_timezone
    )
    readmission, _, readmission_invalid, readmission_numeric = _parse_datetime(
        frame[readmission_date_col], hospital_timezone=hospital_timezone
    )
    outcome = pd.to_numeric(frame[outcome_col], errors="coerce")
    invalid_outcomes = int((outcome.isna() | ~outcome.isin([0, 1])).sum())

    followup_end = discharge.dt.normalize() + pd.Timedelta(
        days=int(readmission_window_days)
    )
    calendar_complete = discharge.notna() & followup_end.le(as_of_date)
    discharge_after_data_as_of = discharge.notna() & discharge.ge(as_of_end)
    readmission_after_data_as_of = readmission.notna() & readmission.ge(as_of_end)
    readmission_before_discharge = (
        readmission.notna() & discharge.notna() & readmission.lt(discharge)
    )
    readmission_after_window = (
        readmission.notna()
        & followup_end.notna()
        & readmission.dt.normalize().gt(followup_end)
    )
    invalid_discharge = discharge.isna()
    invalid_readmission = frame[readmission_date_col].notna() & readmission.isna()
    outcome_unobservable_mask = (
        ~calendar_complete
        | invalid_discharge
        | invalid_readmission
        | discharge_after_data_as_of
        | readmission_after_data_as_of
        | readmission_before_discharge
        | readmission_after_window
    )
    outcome_unobservable = int(outcome_unobservable_mask.sum())
    incomplete_successes = int(
        (outcome_unobservable_mask & outcome.eq(1)).sum()
    )
    records_after_data_as_of = int(
        (discharge_after_data_as_of | readmission_after_data_as_of).sum()
    )
    failed = bool(
        discharge_missing
        or discharge_invalid
        or discharge_numeric
        or readmission_invalid
        or readmission_numeric
        or invalid_outcomes
        or readmission_before_discharge.any()
        or readmission_after_window.any()
        or records_after_data_as_of
        or outcome_unobservable
    )
    complete_followup = int((~outcome_unobservable_mask).sum())
    gate.reporter.emit(
        "outcome.followup_observability",
        status="FAIL" if failed else "PASS",
        counts={
            "episodes": len(frame),
            "complete_followup": complete_followup,
            "outcome_unobservable": outcome_unobservable,
            "incomplete_followup_successes": incomplete_successes,
            "missing_discharge_dates": discharge_missing,
            "invalid_discharge_dates": discharge_invalid + discharge_numeric,
            "invalid_readmission_dates": readmission_invalid + readmission_numeric,
            "readmission_before_discharge": int(readmission_before_discharge.sum()),
            "readmission_after_window": int(readmission_after_window.sum()),
            "records_after_data_as_of": records_after_data_as_of,
            "invalid_outcomes": invalid_outcomes,
        },
        flags={"labels_rewritten": False},
    )
    gate.block("followup_observability", failed)
    return FollowUpAuditSummary(
        rows=len(frame),
        complete_followup=complete_followup,
        outcome_unobservable=outcome_unobservable,
        incomplete_followup_successes=incomplete_successes,
    )


def audit_cross_cohort_patient_overlap(
    development: pd.DataFrame,
    locked_test: pd.DataFrame,
    *,
    patient_col: str,
    surgery_date_col: str,
    gate: PreflightGate,
    fold_map: pd.DataFrame | None = None,
    hospital_timezone: str = DEFAULT_HOSPITAL_TIMEZONE,
) -> None:
    """Prepare an aggregate-only guard for future dev/locked-test separation."""

    required = {patient_col, surgery_date_col}
    if not required.issubset(development.columns) or not required.issubset(
        locked_test.columns
    ):
        raise PreflightBlocked("cross-cohort contract missing")
    development_patients, development_patient_metrics = _validated_patient_ids(
        development[patient_col]
    )
    locked_patients, locked_patient_metrics = _validated_patient_ids(
        locked_test[patient_col]
    )
    development_dates, dm, di, dn = _parse_datetime(
        development[surgery_date_col], hospital_timezone=hospital_timezone
    )
    locked_dates, lm, li, ln = _parse_datetime(
        locked_test[surgery_date_col], hospital_timezone=hospital_timezone
    )
    development_dates = development_dates.dt.normalize()
    locked_dates = locked_dates.dt.normalize()
    invalid_development_dates = int(
        (
            development_dates.notna()
            & ~development_dates.between(DEVELOPMENT_START, DEVELOPMENT_END)
        ).sum()
    )
    invalid_locked_dates = int(
        (locked_dates.notna() & locked_dates.lt(LOCKED_TEST_START)).sum()
    )
    development_patient_set = set(development_patients.dropna())
    locked_patient_set = set(locked_patients.dropna())
    patient_overlap = len(development_patient_set & locked_patient_set)
    development_2025_patients = set(
        development_patients.loc[development_dates.dt.year.eq(2025)].dropna()
    )
    locked_2026_patients = set(
        locked_patients.loc[locked_dates.dt.year.eq(2026)].dropna()
    )
    same_patient_2025_2026 = len(
        development_2025_patients & locked_2026_patients
    )
    locked_patients_in_fold = 0
    invalid_fold_contract = 0
    if fold_map is not None:
        if "patient_id" not in fold_map.columns:
            invalid_fold_contract = 1
        else:
            locked_patients_in_fold = len(
                locked_patient_set & set(fold_map["patient_id"].dropna().astype("string"))
            )
    invalid_patient_ids = sum(development_patient_metrics.values()) + sum(
        locked_patient_metrics.values()
    )
    failed = bool(
        invalid_patient_ids
        or dm
        or di
        or dn
        or lm
        or li
        or ln
        or invalid_development_dates
        or invalid_locked_dates
        or patient_overlap
        or locked_patients_in_fold
        or invalid_fold_contract
    )
    gate.reporter.emit(
        "cohort.cross_year_patient_overlap",
        status="FAIL" if failed else "PASS",
        counts={
            "development_episodes": len(development),
            "locked_test_episodes": len(locked_test),
            "development_locked_patient_overlap": patient_overlap,
            "patients_with_2025_and_2026_surgery": same_patient_2025_2026,
            "locked_test_patients_in_fold": locked_patients_in_fold,
            "invalid_development_surgery_dates": invalid_development_dates + dm + di + dn,
            "invalid_locked_test_surgery_dates": invalid_locked_dates + lm + li + ln,
            "invalid_patient_ids": invalid_patient_ids,
            "invalid_fold_contract": invalid_fold_contract,
        },
    )
    gate.block("cross_cohort_patient_overlap", failed)


def audit_label_join_conservation(
    anchor: pd.DataFrame,
    joined: pd.DataFrame,
    *,
    episode_key_col: str,
    gate: PreflightGate,
    context: str = "leakage.label_anchor_join",
) -> bool:
    missing_columns = int(episode_key_col not in anchor.columns) + int(
        episode_key_col not in joined.columns
    )
    if missing_columns:
        raise PreflightBlocked("label join contract missing")
    anchor_null_keys = int(anchor[episode_key_col].isna().sum())
    joined_null_keys = int(joined[episode_key_col].isna().sum())
    anchor_duplicates = int(anchor[episode_key_col].duplicated().sum())
    joined_duplicates = int(joined[episode_key_col].duplicated().sum())
    before = int(anchor[episode_key_col].nunique(dropna=True))
    after = int(joined[episode_key_col].nunique(dropna=True))
    anchor_keys = set(anchor[episode_key_col].dropna().astype("string"))
    joined_keys = set(joined[episode_key_col].dropna().astype("string"))
    key_set_difference = len(anchor_keys.symmetric_difference(joined_keys))
    changed = int(before != after or len(anchor) != len(joined) or key_set_difference)
    failed = bool(
        anchor_null_keys
        or joined_null_keys
        or anchor_duplicates
        or joined_duplicates
        or changed
        or key_set_difference
    )
    gate.reporter.emit(
        context,
        status="FAIL" if failed else "PASS",
        counts={
            "episodes_before": before,
            "episodes_after": after,
            "anchor_null_keys": anchor_null_keys,
            "joined_null_keys": joined_null_keys,
            "anchor_duplicate_rows": anchor_duplicates,
            "joined_duplicate_rows": joined_duplicates,
            "key_set_difference": key_set_difference,
        },
        flags={"episode_count_changed": bool(changed)},
        suppress_counts=(
            {
                "episodes_before",
                "episodes_after",
                "anchor_null_keys",
                "joined_null_keys",
                "anchor_duplicate_rows",
                "joined_duplicate_rows",
                "key_set_difference",
            }
            if any(
                0 < value < gate.reporter.min_cell_count
                for value in (
                    abs(before - after),
                    anchor_null_keys,
                    joined_null_keys,
                    anchor_duplicates,
                    joined_duplicates,
                    key_set_difference,
                )
            )
            else ()
        ),
    )
    gate.block("label_anchor_join", failed)
    return not failed


def audit_episode_pod_uniqueness(
    frame: pd.DataFrame,
    *,
    episode_key_col: str,
    pod_col: str,
    gate: PreflightGate,
    context: str = "leakage.episode_pod",
) -> None:
    if episode_key_col not in frame.columns or pod_col not in frame.columns:
        raise PreflightBlocked("episode POD contract missing")
    null_rows = int(frame[[episode_key_col, pod_col]].isna().any(axis=1).sum())
    duplicate_rows = int(frame.duplicated([episode_key_col, pod_col], keep=False).sum())
    failed = bool(null_rows or duplicate_rows)
    gate.reporter.emit(
        context,
        status="FAIL" if failed else "PASS",
        counts={
            "rows": len(frame),
            "null_key_rows": null_rows,
            "duplicate_key_rows": duplicate_rows,
        },
    )
    gate.block("episode_pod", failed)


def _normalized_feature_name(name: str) -> str:
    text = str(name).strip().lower()
    compact = re.sub(r"[^0-9a-z가-힣]+", "_", text).strip("_")
    return compact


def _matches_feature_stem(name: str, stems: Iterable[str]) -> bool:
    compact_name = name.replace("_", "")
    for stem in stems:
        compact_stem = str(stem).replace("_", "")
        if (
            name == stem
            or name.startswith(f"{stem}_")
            or name.endswith(f"_{stem}")
            or f"_{stem}_" in f"_{name}_"
            or (
                compact_stem != "key"
                and len(compact_stem) >= 3
                and compact_stem in compact_name
            )
        ):
            return True
    return False


def _is_identifier_feature(name: str) -> bool:
    stems = (
        "patient_id",
        "patientid",
        "episode_key",
        "episodekey",
        "event_row_id",
        "eventrowid",
        "key",
        "admission_id",
        "admissionid",
        "or_case_id",
        "orcaseid",
        "surgery_datetime",
        "surgerydatetime",
        "index_surgery_date",
        "indexsurgerydate",
        "surgery_date",
        "surgerydate",
        "환자번호",
    )
    return name in IDENTIFIER_FEATURE_ALIASES or _matches_feature_stem(name, stems)


def _is_proxy_feature(name: str) -> bool:
    return name in PROXY_FEATURE_ALIASES or _matches_feature_stem(
        name, PROXY_FEATURE_ALIASES
    )


def audit_feature_contract(
    feature_names: Iterable[str],
    *,
    gate: PreflightGate,
    context: str = "leakage.feature_contract",
    additional_identifier_names: Iterable[str] = (),
    additional_proxy_names: Iterable[str] = (),
    additional_outcome_only_names: Iterable[str] = (),
) -> None:
    normalized = {_normalized_feature_name(name) for name in feature_names}
    dynamic_identifiers = {
        _normalized_feature_name(name) for name in additional_identifier_names
    }
    dynamic_proxies = {
        _normalized_feature_name(name) for name in additional_proxy_names
    }
    outcome_only = {
        _normalized_feature_name(name) for name in additional_outcome_only_names
    }

    identifier_count = sum(
        int(
            _is_identifier_feature(name)
            or _matches_feature_stem(name, dynamic_identifiers)
        )
        for name in normalized
    )
    proxy_count = sum(
        int(_is_proxy_feature(name) or _matches_feature_stem(name, dynamic_proxies))
        for name in normalized
    )
    outcome_only_count = sum(
        int(_matches_feature_stem(name, outcome_only)) for name in normalized
    )
    failed = bool(identifier_count or proxy_count or outcome_only_count)
    gate.reporter.emit(
        context,
        status="FAIL" if failed else "PASS",
        counts={
            "feature_columns": len(normalized),
            "identifier_features": identifier_count,
            "proxy_features": proxy_count,
            "outcome_only_features": outcome_only_count,
        },
    )
    gate.block("feature_contract", failed)


def audit_sequence_leakage(
    frame: pd.DataFrame,
    *,
    cutoffs: pd.DataFrame,
    episode_key_col: str,
    pod_col: str,
    los_col: str,
    cutoff_pod_col: str,
    feature_columns: Sequence[str],
    los_association_threshold: float = 0.8,
    gate: PreflightGate,
) -> None:
    if not 0 < float(los_association_threshold) <= 1:
        raise PreflightBlocked("sequence association threshold invalid")
    required = {episode_key_col, pod_col, los_col, *feature_columns}
    cutoff_required = {episode_key_col, cutoff_pod_col}
    if (
        not feature_columns
        or not required.issubset(frame.columns)
        or not cutoff_required.issubset(cutoffs.columns)
    ):
        raise PreflightBlocked("sequence audit contract missing")
    pod = pd.to_numeric(frame[pod_col], errors="coerce")
    los = pd.to_numeric(frame[los_col], errors="coerce")
    cutoff_pod = pd.to_numeric(cutoffs[cutoff_pod_col], errors="coerce")
    invalid_cutoff_rows = int(
        (
            cutoffs[episode_key_col].isna()
            | cutoff_pod.isna()
            | ~np.isfinite(cutoff_pod)
            | cutoff_pod.lt(0)
            | cutoff_pod.mod(1).ne(0)
        ).sum()
    )
    duplicate_cutoff_episodes = int(
        cutoffs[episode_key_col].duplicated(keep=False).sum()
    )
    cutoff_frame = cutoffs[[episode_key_col]].copy()
    cutoff_frame["__cutoff_pod"] = cutoff_pod
    sequence_timing = frame[[episode_key_col]].copy()
    sequence_timing["__pod"] = pod
    if duplicate_cutoff_episodes:
        sequence_timing["__cutoff_pod"] = np.nan
    else:
        sequence_timing = sequence_timing.merge(
            cutoff_frame,
            on=episode_key_col,
            how="left",
            validate="many_to_one",
        )
    missing_cutoff_rows = int(sequence_timing["__cutoff_pod"].isna().sum())
    post_cutoff_sequence_rows = int(
        (
            sequence_timing["__pod"].notna()
            & sequence_timing["__cutoff_pod"].notna()
            & sequence_timing["__pod"].gt(sequence_timing["__cutoff_pod"])
        ).sum()
    )
    features = frame[list(feature_columns)].apply(pd.to_numeric, errors="coerce")
    invalid_timing_rows = int(
        (
            pod.isna()
            | los.isna()
            | ~np.isfinite(pod)
            | ~np.isfinite(los)
            | pod.lt(0)
            | los.lt(0)
            | pod.mod(1).ne(0)
            | los.mod(1).ne(0)
        ).sum()
    )
    invalid_feature_values = int(
        sum(
            (
                frame[column].notna()
                & (features[column].isna() | ~np.isfinite(features[column]))
            ).sum()
            for column in feature_columns
        )
    )
    null_episode_keys = int(frame[episode_key_col].isna().sum())
    duplicate_episode_pod_rows = int(
        frame.duplicated([episode_key_col, pod_col], keep=False).sum()
    )
    all_zero_or_missing = features.fillna(0).eq(0).all(axis=1)
    post_discharge = pod.gt(los)
    post_discharge_padding_rows = int((post_discharge & all_zero_or_missing).sum())
    nonzero = ~all_zero_or_missing
    timing = pd.DataFrame(
        {
            "episode_key": frame[episode_key_col],
            "pod": pod,
            "nonzero_pod": pod.where(nonzero),
            "los": los,
        }
    )
    per_episode = timing.groupby("episode_key", sort=False).agg(
        rows=("pod", "size"),
        min_pod=("pod", "min"),
        max_pod=("pod", "max"),
        last_nonzero_pod=("nonzero_pod", "max"),
        min_los=("los", "min"),
        max_los=("los", "max"),
    )
    inconsistent_los_episodes = int(per_episode["min_los"].ne(per_episode["max_los"]).sum())
    last_pod_matches_los = int(
        (
            per_episode["last_nonzero_pod"].notna()
            & per_episode["last_nonzero_pod"].eq(per_episode["max_los"])
        ).sum()
    )
    sequence_length_matches_los = int(
        (
            per_episode["min_pod"].eq(0)
            & per_episode["max_pod"].eq(per_episode["max_los"])
            & per_episode["rows"].eq(per_episode["max_los"] + 1)
        ).sum()
    )
    high_los_association_metrics = 0
    nonlinear_los_association_metrics = 0
    insufficient_los_proxy_support = 0
    for metric in ("rows", "max_pod", "last_nonzero_pod"):
        valid = per_episode[[metric, "max_los"]].replace(
            [np.inf, -np.inf], np.nan
        ).dropna()
        if valid[metric].nunique() > 1 and valid["max_los"].nunique() > 1:
            association = valid[metric].rank().corr(valid["max_los"].rank())
            monotonic_high = bool(
                pd.notna(association)
                and abs(float(association)) >= float(los_association_threshold)
            )
            value_support = valid[metric].value_counts(dropna=False)
            insufficient_los_proxy_support += int(
                bool(value_support.lt(gate.reporter.min_cell_count).any())
            )
            supported_values = value_support.loc[
                value_support.ge(gate.reporter.min_cell_count)
            ].index
            supported = valid.loc[valid[metric].isin(supported_values)]
            nonlinear_high = False
            if supported[metric].nunique() >= 2:
                overall_mean = float(supported["max_los"].mean())
                total_variation = float(
                    ((supported["max_los"] - overall_mean) ** 2).sum()
                )
                group_means = supported.groupby(metric, sort=False)["max_los"].transform(
                    "mean"
                )
                explained_variation = float(
                    ((group_means - overall_mean) ** 2).sum()
                )
                nonlinear_high = bool(
                    total_variation > 0
                    and explained_variation / total_variation
                    >= float(los_association_threshold)
                )
            high_los_association_metrics += int(monotonic_high or nonlinear_high)
            nonlinear_los_association_metrics += int(nonlinear_high)
    normalized_features = {_normalized_feature_name(name) for name in feature_columns}
    timing_stems = {
        _normalized_feature_name(pod_col),
        _normalized_feature_name(los_col),
        "pod",
        "los",
        "length_of_stay",
        "lengthofstay",
        "hospital_length_of_stay",
    }
    forbidden_sequence_features = sum(
        int(
            _is_identifier_feature(name)
            or _is_proxy_feature(name)
            or _matches_feature_stem(name, timing_stems)
        )
        for name in normalized_features
    )
    failed = bool(
        invalid_timing_rows
        or invalid_cutoff_rows
        or duplicate_cutoff_episodes
        or missing_cutoff_rows
        or post_cutoff_sequence_rows
        or invalid_feature_values
        or null_episode_keys
        or duplicate_episode_pod_rows
        or inconsistent_los_episodes
        or post_discharge_padding_rows
        or last_pod_matches_los
        or sequence_length_matches_los
        or high_los_association_metrics
        or insufficient_los_proxy_support
        or forbidden_sequence_features
    )
    gate.reporter.emit(
        "leakage.sequence",
        status="FAIL" if failed else "PASS",
        counts={
            "sequence_rows": len(frame),
            "episodes": frame[episode_key_col].nunique(dropna=True),
            "invalid_timing_rows": invalid_timing_rows,
            "invalid_cutoff_rows": invalid_cutoff_rows,
            "duplicate_cutoff_episodes": duplicate_cutoff_episodes,
            "missing_cutoff_rows": missing_cutoff_rows,
            "post_cutoff_sequence_rows": post_cutoff_sequence_rows,
            "invalid_feature_values": invalid_feature_values,
            "null_episode_keys": null_episode_keys,
            "duplicate_episode_pod_rows": duplicate_episode_pod_rows,
            "inconsistent_los_episodes": inconsistent_los_episodes,
            "post_discharge_padding_rows": post_discharge_padding_rows,
            "last_pod_matches_los_episodes": last_pod_matches_los,
            "sequence_length_matches_los_episodes": sequence_length_matches_los,
            "high_los_association_metrics": high_los_association_metrics,
            "nonlinear_los_association_metrics": nonlinear_los_association_metrics,
            "insufficient_los_proxy_support": insufficient_los_proxy_support,
            "forbidden_sequence_features": forbidden_sequence_features,
        },
    )
    gate.block("sequence_leakage", failed)


def audit_outcome_proxy_association(
    frame: pd.DataFrame,
    *,
    outcome_col: str,
    proxy_columns: Mapping[str, str],
    correlation_threshold: float,
    gate: PreflightGate,
) -> None:
    required_roles = {"measurement_count", "last_observed_pod", "note_count"}
    unexpected_roles = set(proxy_columns) - required_roles
    missing_roles = required_roles - set(proxy_columns)
    duplicate_targets = len(proxy_columns.values()) - len(set(proxy_columns.values()))
    if not 0 < float(correlation_threshold) <= 1:
        raise ValueError("correlation_threshold must be in (0, 1]")
    missing_columns = int(outcome_col not in frame.columns) + sum(
        int(column not in frame.columns) for column in proxy_columns.values()
    )
    outcome = pd.to_numeric(
        frame[outcome_col] if outcome_col in frame.columns else pd.Series(index=frame.index),
        errors="coerce",
    )
    invalid_outcomes = int((outcome.isna() | ~outcome.isin([0, 1])).sum())
    class_counts = outcome.value_counts()
    insufficient_private_support = int(
        any(int(class_counts.get(value, 0)) < gate.reporter.min_cell_count for value in (0, 1))
    )
    high_association_columns = 0
    nonlinear_association_columns = 0
    missing_proxy_values = 0
    invalid_proxy_values = 0
    insufficient_proxy_support = 0
    parsed_proxies: dict[str, pd.Series] = {}
    for column in proxy_columns.values():
        if column not in frame.columns:
            continue
        proxy = pd.to_numeric(frame[column], errors="coerce")
        parsed_proxies[column] = proxy
        missing_proxy_values += int(frame[column].isna().sum())
        invalid_proxy_values += int(
            (frame[column].notna() & (proxy.isna() | ~np.isfinite(proxy))).sum()
        )
        valid = proxy.notna() & np.isfinite(proxy) & outcome.notna()
        valid_class_counts = outcome.loc[valid].value_counts()
        insufficient_proxy_support += int(
            any(
                int(valid_class_counts.get(value, 0)) < gate.reporter.min_cell_count
                for value in (0, 1)
            )
        )
        monotonic_high = False
        nonlinear_high = False
        unique_proxy_values = int(proxy.loc[valid].nunique())
        if unique_proxy_values > 1:
            value_support = proxy.loc[valid].value_counts(dropna=False)
            insufficient_proxy_support += int(
                bool(value_support.lt(gate.reporter.min_cell_count).any())
            )
        if unique_proxy_values > 1 and outcome.loc[valid].nunique() > 1:
            association = proxy.loc[valid].rank().corr(outcome.loc[valid].rank())
            monotonic_high = bool(
                pd.notna(association)
                and abs(float(association)) >= correlation_threshold
            )
            exact_strata = pd.DataFrame(
                {"stratum": proxy.loc[valid], "outcome": outcome.loc[valid]}
            ).groupby("stratum", sort=False)["outcome"].agg(["size", "mean"])
            exact_supported = exact_strata.loc[
                exact_strata["size"].ge(gate.reporter.min_cell_count), "mean"
            ]
            nonlinear_high = bool(
                len(exact_supported) >= 2
                and float(exact_supported.max() - exact_supported.min())
                >= correlation_threshold
            )
            if not nonlinear_high and unique_proxy_values > 5:
                quantiles = min(
                    10,
                    unique_proxy_values,
                    max(2, int(valid.sum()) // gate.reporter.min_cell_count),
                )
                strata = pd.qcut(
                    proxy.loc[valid].rank(method="first"),
                    q=quantiles,
                    labels=False,
                    duplicates="drop",
                )
                stratified = pd.DataFrame(
                    {"stratum": strata, "outcome": outcome.loc[valid]}
                ).groupby("stratum", sort=False)["outcome"].agg(["size", "mean"])
                supported = stratified.loc[
                    stratified["size"].ge(gate.reporter.min_cell_count), "mean"
                ]
                nonlinear_high = bool(
                    len(supported) >= 2
                    and float(supported.max() - supported.min())
                    >= correlation_threshold
                )
        else:
            association = np.nan
        high_association_columns += int(monotonic_high or nonlinear_high)
        nonlinear_association_columns += int(nonlinear_high)
    joint_high_association = 0
    insufficient_joint_proxy_support = 0
    if (
        not missing_columns
        and not duplicate_targets
        and len(parsed_proxies) == len(proxy_columns)
    ):
        joint = pd.DataFrame({"__outcome": outcome})
        joint_columns: list[str] = []
        for index, column in enumerate(proxy_columns.values()):
            joint_name = f"__proxy_{index}"
            joint[joint_name] = parsed_proxies[column]
            joint_columns.append(joint_name)
        valid_joint = (
            joint[joint_columns].notna().all(axis=1)
            & np.isfinite(joint[joint_columns]).all(axis=1)
            & joint["__outcome"].notna()
        )
        grouped_joint = joint.loc[valid_joint].groupby(
            joint_columns, sort=False, dropna=False
        )["__outcome"].agg(["size", "mean"])
        if len(grouped_joint) > 1:
            insufficient_joint_proxy_support = int(
                bool(grouped_joint["size"].lt(gate.reporter.min_cell_count).any())
            )
            supported_joint = grouped_joint.loc[
                grouped_joint["size"].ge(gate.reporter.min_cell_count), "mean"
            ]
            joint_high_association = int(
                len(supported_joint) >= 2
                and float(supported_joint.max() - supported_joint.min())
                >= correlation_threshold
            )
    failed = bool(
        unexpected_roles
        or missing_roles
        or duplicate_targets
        or missing_columns
        or invalid_outcomes
        or insufficient_private_support
        or missing_proxy_values
        or invalid_proxy_values
        or insufficient_proxy_support
        or high_association_columns
        or insufficient_joint_proxy_support
        or joint_high_association
    )
    gate.reporter.emit(
        "leakage.outcome_proxies",
        status="FAIL" if failed else "PASS",
        counts={
            "rows": len(frame),
            "proxy_roles": len(proxy_columns),
            "missing_roles": len(missing_roles),
            "unexpected_roles": len(unexpected_roles),
            "duplicate_targets": duplicate_targets,
            "missing_columns": missing_columns,
            "invalid_outcomes": invalid_outcomes,
            "missing_proxy_values": missing_proxy_values,
            "invalid_proxy_values": invalid_proxy_values,
            "insufficient_proxy_support": insufficient_proxy_support,
            "high_association_columns": high_association_columns,
            "nonlinear_association_columns": nonlinear_association_columns,
            "insufficient_joint_proxy_support": insufficient_joint_proxy_support,
            "joint_high_association": joint_high_association,
            "insufficient_private_support": insufficient_private_support,
        },
    )
    gate.block("outcome_proxy", failed)


def _canonical_hash(value: object) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_patient_pure_temporal_outer_split(
    frame: pd.DataFrame,
    *,
    eligibility_col: str,
    label_col: str,
    hospital_timezone: str = DEFAULT_HOSPITAL_TIMEZONE,
) -> pd.DataFrame:
    """Assign the fixed development temporal holdout without patient leakage.

    All canonical episodes participate in detecting temporal-validation
    patients.  Only modeling-eligible episodes with a resolved binary outcome
    are returned.  If a patient has any 2024--2025 episode, all of that
    patient's 2016--2023 episodes are excluded and only their eligible
    2024--2025 episodes receive the ``temporal_validation`` role.
    """

    required = {
        "patient_id",
        "episode_key",
        "index_surgery_date",
        eligibility_col,
        label_col,
    }
    if (
        any(not isinstance(column, str) or not column for column in required)
        or not required.issubset(frame.columns)
        or frame.columns.duplicated().any()
        or not frame.index.is_unique
    ):
        raise PreflightBlocked("INDEX_ALIGNMENT_INVALID")
    episode_key = frame["episode_key"].astype("string")
    if (
        episode_key.isna().any()
        or episode_key.str.strip().fillna("").eq("").any()
        or episode_key.duplicated().any()
    ):
        raise PreflightBlocked("INDEX_ALIGNMENT_INVALID")
    patient, patient_metrics = _validated_patient_ids(frame["patient_id"])
    if sum(patient_metrics.values()):
        raise PreflightBlocked("INDEX_ALIGNMENT_INVALID")

    eligibility = frame[eligibility_col]
    valid_boolean = eligibility.map(
        lambda value: isinstance(value, (bool, np.bool_))
    )
    if eligibility.isna().any() or not valid_boolean.all():
        raise PreflightBlocked("LABEL_DOMAIN_INVALID")
    modeling_eligible = eligibility.astype(bool)
    raw_outcome = frame[label_col]
    outcome = pd.to_numeric(raw_outcome, errors="coerce")
    if (
        (raw_outcome.notna() & outcome.isna()).any()
        or not outcome.dropna().isin([0, 1]).all()
        or outcome.loc[modeling_eligible].isna().any()
    ):
        raise PreflightBlocked("LABEL_DOMAIN_INVALID")

    surgery_dates, missing, invalid, numeric = _parse_datetime(
        frame["index_surgery_date"], hospital_timezone=hospital_timezone
    )
    surgery_dates = surgery_dates.dt.normalize()
    if missing or invalid or numeric:
        raise PreflightBlocked("OUTER_DATE_RANGE_INVALID")
    outside_development = ~surgery_dates.between(
        DEVELOPMENT_START, DEVELOPMENT_END
    )

    work = pd.DataFrame(index=frame.index)
    work["patient_id"] = patient
    work["episode_key"] = episode_key
    work["index_surgery_date"] = surgery_dates
    work["outcome"] = outcome.astype("Int64")
    work["modeling_eligible"] = modeling_eligible
    if not work.index.equals(frame.index):
        raise PreflightBlocked("INDEX_ALIGNMENT_INVALID")

    resolved_modeling_candidate = work["modeling_eligible"]
    training_period = work["index_surgery_date"].between(
        DEVELOPMENT_START, TEMPORAL_TRAIN_END
    )
    temporal_episode = work["index_surgery_date"].between(
        TEMPORAL_VALIDATION_START, DEVELOPMENT_END
    )
    temporal_patient = temporal_episode.groupby(work["patient_id"], sort=False).transform(
        "any"
    )
    out_of_window = resolved_modeling_candidate & outside_development
    training = resolved_modeling_candidate & training_period & ~temporal_patient
    validation = resolved_modeling_candidate & temporal_episode
    temporal_carryover_historical_excluded = (
        resolved_modeling_candidate & training_period & temporal_patient
    )
    partition_membership = (
        training.astype("int8")
        + validation.astype("int8")
        + temporal_carryover_historical_excluded.astype("int8")
        + out_of_window.astype("int8")
    )
    if not partition_membership.eq(
        resolved_modeling_candidate.astype("int8")
    ).all():
        raise PreflightBlocked("OUTER_ACCOUNTING_INVALID")
    expected_carryover = (
        resolved_modeling_candidate & training_period & temporal_patient
    )
    if (
        not temporal_carryover_historical_excluded.equals(expected_carryover)
        or (training & temporal_patient).any()
        or (
            temporal_carryover_historical_excluded
            & (training | validation | out_of_window)
        ).any()
    ):
        raise PreflightBlocked("TEMPORAL_CARRYOVER_INVALID")
    if outside_development.any() or int(out_of_window.sum()) != 0:
        raise PreflightBlocked("OUT_OF_WINDOW_PRESENT")

    assigned = work.loc[training | validation].copy()
    assigned["outer_role"] = pd.Series(pd.NA, index=assigned.index, dtype="string")
    assigned.loc[training.loc[assigned.index], "outer_role"] = "training"
    assigned.loc[validation.loc[assigned.index], "outer_role"] = (
        "temporal_validation"
    )
    expected_assigned_index = frame.index[(training | validation).to_numpy()]
    if not assigned.index.equals(expected_assigned_index):
        raise PreflightBlocked("INDEX_ALIGNMENT_INVALID")
    if assigned.empty or not set(assigned["outer_role"]) == {
        "training",
        "temporal_validation",
    }:
        raise PreflightBlocked("OUTER_ACCOUNTING_INVALID")
    training_patients = set(
        assigned.loc[assigned["outer_role"].eq("training"), "patient_id"]
    )
    validation_patients = set(
        assigned.loc[
            assigned["outer_role"].eq("temporal_validation"), "patient_id"
        ]
    )
    if training_patients & validation_patients:
        raise PreflightBlocked("OUTER_PATIENT_OVERLAP")
    if (
        not assigned.loc[
            assigned["outer_role"].eq("training"), "index_surgery_date"
        ].between(DEVELOPMENT_START, TEMPORAL_TRAIN_END).all()
        or not assigned.loc[
            assigned["outer_role"].eq("temporal_validation"),
            "index_surgery_date",
        ].between(TEMPORAL_VALIDATION_START, DEVELOPMENT_END).all()
    ):
        raise PreflightBlocked("OUTER_DATE_RANGE_INVALID")

    assigned = assigned[
        [
            "patient_id",
            "episode_key",
            "index_surgery_date",
            "outcome",
            "outer_role",
        ]
    ]
    source_payload = work[
        [
            "patient_id",
            "episode_key",
            "index_surgery_date",
            "outcome",
            "modeling_eligible",
        ]
    ].astype("string").sort_values(
        ["patient_id", "index_surgery_date", "episode_key"], kind="stable"
    ).to_dict(orient="records")
    accounting = {
        "resolved_modeling_candidates": int(resolved_modeling_candidate.sum()),
        "outer_train": int(training.sum()),
        "outer_validation": int(validation.sum()),
        "temporal_carryover_historical_excluded": int(
            temporal_carryover_historical_excluded.sum()
        ),
        "out_of_window_excluded": int(out_of_window.sum()),
    }
    if accounting["resolved_modeling_candidates"] != (
        accounting["outer_train"]
        + accounting["outer_validation"]
        + accounting["temporal_carryover_historical_excluded"]
        + accounting["out_of_window_excluded"]
    ):
        raise PreflightBlocked("OUTER_ACCOUNTING_INVALID")
    assignment_payload = assigned.sort_values(
        ["patient_id", "index_surgery_date", "episode_key"], kind="stable"
    ).astype("string").to_dict(orient="records")
    manifest_hash = _canonical_hash(
        {
            "version": TEMPORAL_OUTER_SPLIT_VERSION,
            "training_start": DEVELOPMENT_START.strftime("%Y-%m-%d"),
            "training_end": TEMPORAL_TRAIN_END.strftime("%Y-%m-%d"),
            "validation_start": TEMPORAL_VALIDATION_START.strftime("%Y-%m-%d"),
            "validation_end": DEVELOPMENT_END.strftime("%Y-%m-%d"),
            "accounting": accounting,
            "source": source_payload,
            "assignment": assignment_payload,
        }
    )
    assigned.attrs.update(
        {
            "version": TEMPORAL_OUTER_SPLIT_VERSION,
            "training_start": DEVELOPMENT_START.strftime("%Y-%m-%d"),
            "training_end": TEMPORAL_TRAIN_END.strftime("%Y-%m-%d"),
            "validation_start": TEMPORAL_VALIDATION_START.strftime("%Y-%m-%d"),
            "validation_end": DEVELOPMENT_END.strftime("%Y-%m-%d"),
            "source_episode_count": int(len(work)),
            "source_patient_count": int(work["patient_id"].nunique()),
            "canonical_episode_count": int(len(work)),
            "unresolved_excluded_episode_count": int(outcome.isna().sum()),
            "resolved_modeling_candidate_episode_count": accounting[
                "resolved_modeling_candidates"
            ],
            "outer_training_episode_count": accounting["outer_train"],
            "outer_validation_episode_count": accounting["outer_validation"],
            "temporal_carryover_historical_excluded_episode_count": accounting[
                "temporal_carryover_historical_excluded"
            ],
            "out_of_window_excluded_episode_count": accounting[
                "out_of_window_excluded"
            ],
            "eligible_episode_count": accounting["resolved_modeling_candidates"],
            "assigned_episode_count": int(len(assigned)),
            "excluded_cross_period_episode_count": accounting[
                "temporal_carryover_historical_excluded"
            ],
            "manifest_hash": manifest_hash,
        }
    )
    return assigned


def _fold_source(
    frame: pd.DataFrame,
    *,
    label_col: str,
    hospital_timezone: str = DEFAULT_HOSPITAL_TIMEZONE,
) -> pd.DataFrame:
    required = {"patient_id", "episode_key", "index_surgery_date", label_col}
    if not required.issubset(frame.columns):
        raise PreflightBlocked("development fold contract missing")
    if frame["episode_key"].isna().any() or frame["episode_key"].duplicated().any():
        raise PreflightBlocked("development fold identity invalid")
    patient, metrics = _validated_patient_ids(frame["patient_id"])
    if sum(metrics.values()):
        raise PreflightBlocked("development fold identity invalid")
    outcome = pd.to_numeric(frame[label_col], errors="coerce")
    if outcome.isna().any() or (~outcome.isin([0, 1])).any():
        raise PreflightBlocked("development fold outcome invalid")
    surgery_dates, missing, invalid, numeric = _parse_datetime(
        frame["index_surgery_date"], hospital_timezone=hospital_timezone
    )
    surgery_dates = surgery_dates.dt.normalize()
    outside = surgery_dates.notna() & ~surgery_dates.between(
        DEVELOPMENT_START, DEVELOPMENT_END
    )
    if missing or invalid or numeric or outside.any():
        raise PreflightBlocked("development fold cohort invalid")
    work = frame[["episode_key"]].copy()
    work["patient_id"] = patient
    work["index_surgery_date"] = surgery_dates
    work["outcome"] = outcome.astype(int)
    return work.sort_values(
        ["patient_id", "index_surgery_date", "episode_key"], kind="stable"
    ).reset_index(drop=True)


def build_development_fold_lock(
    frame: pd.DataFrame,
    *,
    label_col: str,
    n_splits: int = 5,
    seed: int = 42,
    validation_fold: int = 0,
    hospital_timezone: str = DEFAULT_HOSPITAL_TIMEZONE,
) -> pd.DataFrame:
    """Create a deterministic patient->fold lock with train/validation semantics only."""
    if (
        isinstance(n_splits, bool)
        or not isinstance(n_splits, (int, np.integer))
        or int(n_splits) < 2
        or isinstance(seed, bool)
        or not isinstance(seed, (int, np.integer))
    ):
        raise PreflightBlocked("invalid development fold configuration")
    if (
        isinstance(validation_fold, bool)
        or not isinstance(validation_fold, (int, np.integer))
        or not 0 <= int(validation_fold) < int(n_splits)
    ):
        raise PreflightBlocked("invalid development fold configuration")
    try:
        from sklearn.model_selection import StratifiedGroupKFold
    except (ImportError, AttributeError) as exc:
        raise PreflightBlocked("StratifiedGroupKFold is required") from exc
    work = _fold_source(
        frame, label_col=label_col, hospital_timezone=hospital_timezone
    )
    patient_count = int(work["patient_id"].nunique())
    if patient_count < int(n_splits):
        raise PreflightBlocked("insufficient development patient groups")
    outcome_counts = work["outcome"].value_counts()
    outcome_patient_counts = work.groupby("outcome")["patient_id"].nunique()
    if any(
        int(outcome_counts.get(value, 0)) < int(n_splits)
        or int(outcome_patient_counts.get(value, 0)) < int(n_splits)
        for value in (0, 1)
    ):
        raise PreflightBlocked("insufficient stratification support")
    splitter = StratifiedGroupKFold(
        n_splits=int(n_splits),
        shuffle=True,
        random_state=int(seed),
    )
    assignments = np.full(len(work), -1, dtype=int)
    with warnings.catch_warnings(record=True) as captured_warnings:
        warnings.simplefilter("always")
        for fold, (_, validation_index) in enumerate(
            splitter.split(
                np.zeros(len(work)),
                work["outcome"],
                groups=work["patient_id"],
            )
        ):
            assignments[validation_index] = fold
    if captured_warnings:
        raise PreflightBlocked("development fold diagnostics blocked")
    if np.any(assignments < 0):
        raise PreflightBlocked("incomplete development fold assignment")
    work["fold"] = assignments
    if int(work.groupby("patient_id")["fold"].nunique().max()) != 1:
        raise PreflightBlocked("patient crosses development folds")
    for fold in range(int(n_splits)):
        validation_mask = work["fold"].eq(fold)
        train_counts = work.loc[~validation_mask, "outcome"].value_counts()
        validation_counts = work.loc[
            validation_mask, "outcome"
        ].value_counts()
        train_class_counts = tuple(
            int(train_counts.get(outcome, 0)) for outcome in (0, 1)
        )
        validation_class_counts = tuple(
            int(validation_counts.get(outcome, 0)) for outcome in (0, 1)
        )
        if 0 in validation_class_counts:
            raise InnerFoldClassSupportBlocked(
                "INNER_VALIDATION_SINGLE_CLASS",
                fold=fold,
                train_class_counts=train_class_counts,
                validation_class_counts=validation_class_counts,
            )
        if 0 in train_class_counts:
            raise InnerFoldClassSupportBlocked(
                "INNER_TRAIN_SINGLE_CLASS",
                fold=fold,
                train_class_counts=train_class_counts,
                validation_class_counts=validation_class_counts,
            )
    patient_map = (
        work.groupby("patient_id", as_index=False, sort=True)["fold"]
        .first()
        .sort_values("patient_id", kind="stable")
        .reset_index(drop=True)
    )
    cohort_payload = work[
        ["patient_id", "episode_key", "index_surgery_date", "outcome"]
    ].astype("string").to_dict(orient="records")
    mapping_payload = patient_map.astype({"patient_id": "string", "fold": "int64"}).to_dict(
        orient="records"
    )
    cohort_hash = _canonical_hash(cohort_payload)
    manifest_hash = _canonical_hash(
        {
            "version": FOLD_LOCK_VERSION,
            "seed": int(seed),
            "n_splits": int(n_splits),
            "validation_fold": int(validation_fold),
            "label_col": str(label_col),
            "cohort_hash": cohort_hash,
            "mapping": mapping_payload,
        }
    )
    patient_map.attrs.update(
        {
            "version": FOLD_LOCK_VERSION,
            "role": "development_train_validation",
            "seed": int(seed),
            "n_splits": int(n_splits),
            "validation_fold": int(validation_fold),
            "label_col": str(label_col),
            "episode_count": int(len(work)),
            "patient_count": patient_count,
            "cohort_hash": cohort_hash,
            "manifest_hash": manifest_hash,
        }
    )
    return patient_map


def validate_development_fold_lock(
    frame: pd.DataFrame,
    fold_map: pd.DataFrame,
    *,
    label_col: str,
    n_splits: int,
    seed: int,
    validation_fold: int = 0,
    hospital_timezone: str = DEFAULT_HOSPITAL_TIMEZONE,
) -> bool:
    expected = build_development_fold_lock(
        frame,
        label_col=label_col,
        n_splits=n_splits,
        seed=seed,
        validation_fold=validation_fold,
        hospital_timezone=hospital_timezone,
    )
    required_columns = ["patient_id", "fold"]
    if list(fold_map.columns) != required_columns:
        raise PreflightBlocked("development fold lock invalid")
    actual = fold_map[required_columns].sort_values("patient_id", kind="stable").reset_index(
        drop=True
    )
    expected_values = expected[required_columns].reset_index(drop=True)
    attrs_match = all(
        fold_map.attrs.get(key) == expected.attrs.get(key)
        for key in (
            "version",
            "role",
            "seed",
            "n_splits",
            "validation_fold",
            "label_col",
            "episode_count",
            "patient_count",
            "cohort_hash",
            "manifest_hash",
        )
    )
    values_match = actual.equals(expected_values)
    if not attrs_match or not values_match:
        raise PreflightBlocked("development fold lock mismatch")
    return True


def validate_protected_fold_path(
    path: str | Path,
    *,
    protected_root: str | Path,
    trusted_root: str | Path,
) -> Path:
    raw_target = Path(path)
    raw_root = Path(protected_root)
    if raw_target.is_symlink() or raw_root.is_symlink():
        raise PreflightBlocked("fold lock path is not protected")
    target = raw_target.resolve(strict=False)
    root = raw_root.resolve(strict=False)
    trusted = Path(trusted_root).resolve(strict=False)
    validate_development_paths([target, root, trusted])
    expected_root = trusted / PROTECTED_FOLD_DIRECTORY_NAME
    root_is_trusted = root == expected_root
    target_is_protected = target.parent == root
    try:
        relative_parts = {part.lower() for part in target.relative_to(trusted).parts}
    except ValueError:
        relative_parts = set()
    forbidden_storage = any(
        part.startswith(forbidden)
        for part in relative_parts
        for forbidden in FORBIDDEN_FOLD_STORAGE_PARTS
    )
    if (
        not root_is_trusted
        or not target_is_protected
        or target.suffix.lower() != ".pkl"
        or forbidden_storage
    ):
        raise PreflightBlocked("fold lock path is not protected")
    return target


def _prepare_private_fold_directory(
    protected_root: str | Path,
    *,
    trusted_root: str | Path,
) -> Path:
    raw_root = Path(protected_root)
    trusted = Path(trusted_root).resolve(strict=False)
    if not trusted.is_dir() or raw_root.is_symlink():
        raise PreflightBlocked("protected fold directory unavailable")
    if not raw_root.exists():
        if raw_root.parent.resolve(strict=False) != trusted:
            raise PreflightBlocked("protected fold directory unavailable")
        raw_root.mkdir(mode=0o700, parents=False, exist_ok=False)
    metadata = raw_root.lstat()
    if not stat.S_ISDIR(metadata.st_mode) or stat.S_IMODE(metadata.st_mode) & 0o077:
        raise PreflightBlocked("protected fold directory permissions invalid")
    return raw_root.resolve(strict=True)


def _atomic_private_pickle_write(frame: pd.DataFrame, target: Path) -> None:
    if target.exists() or target.is_symlink():
        raise PreflightBlocked("fold lock target changed during persistence")
    payload = pickle.dumps(frame, protocol=pickle.HIGHEST_PROTOCOL)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=".p1_fold_",
        suffix=".tmp",
        dir=target.parent,
    )
    temporary = Path(temporary_name)
    linked_by_us = False
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "wb") as handle:
            descriptor = -1
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, target)
        linked_by_us = True
        temporary.unlink()
        directory_descriptor = os.open(target.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_descriptor)
        finally:
            os.close(directory_descriptor)
    except Exception as exc:
        if descriptor >= 0:
            os.close(descriptor)
        temporary.unlink(missing_ok=True)
        if linked_by_us and target.exists():
            target.unlink(missing_ok=True)
        if isinstance(exc, PreflightBlocked):
            raise
        raise PreflightBlocked("fold lock persistence failed") from exc


def _read_exact_private_fold_payload(target: Path) -> bytes:
    """Read a protected lock without following a raced symlink."""

    flags = os.O_RDONLY
    if hasattr(os, "O_CLOEXEC"):
        flags |= os.O_CLOEXEC
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = -1
    try:
        descriptor = os.open(target, flags)
        before = os.fstat(descriptor)
        if (
            not stat.S_ISREG(before.st_mode)
            or stat.S_IMODE(before.st_mode) & 0o077
        ):
            raise PreflightBlocked("fold lock permissions invalid")
        with os.fdopen(descriptor, "rb") as handle:
            descriptor = -1
            payload = handle.read()
            after = os.fstat(handle.fileno())
        if (
            before.st_dev != after.st_dev
            or before.st_ino != after.st_ino
            or before.st_size != after.st_size
            or len(payload) != after.st_size
        ):
            raise PreflightBlocked("fold lock changed during validation")
        return payload
    except PreflightBlocked:
        raise
    except OSError as exc:
        raise PreflightBlocked("fold lock could not be read safely") from exc
    finally:
        if descriptor >= 0:
            os.close(descriptor)


def load_or_create_development_fold_lock(
    frame: pd.DataFrame,
    path: str | Path,
    *,
    protected_root: str | Path,
    trusted_root: str | Path,
    label_col: str,
    n_splits: int,
    seed: int,
    validation_fold: int,
    gate: PreflightGate,
    hospital_timezone: str = DEFAULT_HOSPITAL_TIMEZONE,
) -> pd.DataFrame:
    if not gate.ready:
        raise PreflightBlocked("fold lock persistence blocked")
    target = validate_protected_fold_path(
        path,
        protected_root=protected_root,
        trusted_root=trusted_root,
    )
    expected = build_development_fold_lock(
        frame,
        label_col=label_col,
        n_splits=n_splits,
        seed=seed,
        validation_fold=validation_fold,
        hospital_timezone=hospital_timezone,
    )
    if gate.persistence_manifest_hash != expected.attrs.get("manifest_hash"):
        raise PreflightBlocked("fold lock persistence is not authorized")
    private_root = _prepare_private_fold_directory(
        protected_root,
        trusted_root=trusted_root,
    )
    if target.parent != private_root:
        raise PreflightBlocked("fold lock path is not protected")
    if target.exists():
        actual_payload = _read_exact_private_fold_payload(target)
        expected_payload = pickle.dumps(expected, protocol=pickle.HIGHEST_PROTOCOL)
        if not hmac.compare_digest(
            hashlib.sha256(actual_payload).digest(),
            hashlib.sha256(expected_payload).digest(),
        ):
            raise PreflightBlocked("development fold lock mismatch")
        # Return the newly constructed, already validated map.  Never unpickle
        # an existing patient-level artifact.
        fold_map = expected
        reused = True
    else:
        fold_map = expected
        _atomic_private_pickle_write(fold_map, target)
        reused = False
    gate.reporter.emit(
        "fold_lock.persistence",
        status="PASS",
        counts={
            "patients": len(fold_map),
            "folds": int(fold_map.attrs["n_splits"]),
        },
        flags={"manifest_hash_match": True, "reused": reused},
    )
    return fold_map


def development_train_validation_split(
    frame: pd.DataFrame,
    fold_map: pd.DataFrame,
    *,
    validation_fold: int,
    label_col: str,
    gate: PreflightGate,
    hospital_timezone: str = DEFAULT_HOSPITAL_TIMEZONE,
) -> dict[str, np.ndarray]:
    if isinstance(validation_fold, bool) or not isinstance(
        validation_fold, (int, np.integer)
    ):
        raise PreflightBlocked("invalid validation fold")
    n_splits = fold_map.attrs.get("n_splits")
    seed = fold_map.attrs.get("seed")
    if (
        not isinstance(n_splits, int)
        or isinstance(seed, bool)
        or not isinstance(seed, int)
        or not 0 <= int(validation_fold) < n_splits
    ):
        raise PreflightBlocked("invalid validation fold")
    if "index_surgery_date" not in frame.columns:
        raise PreflightBlocked("development fold contract missing")
    audit_development_period(
        frame["index_surgery_date"],
        gate=gate,
        context="fold_lock.index_surgery_date",
        hospital_timezone=hospital_timezone,
    )
    gate.block("fold_development_cohort", False)
    validate_development_fold_lock(
        frame,
        fold_map,
        label_col=label_col,
        n_splits=n_splits,
        seed=seed,
        validation_fold=int(validation_fold),
        hospital_timezone=hospital_timezone,
    )
    work = frame.reset_index(drop=True)[["patient_id", "episode_key"]].copy()
    work["__row_index"] = np.arange(len(work), dtype=int)
    work = work.merge(fold_map[["patient_id", "fold"]], on="patient_id", how="left", validate="many_to_one")
    if len(work) != len(frame) or work["fold"].isna().any():
        raise PreflightBlocked("development fold merge invalid")
    is_validation = work["fold"].eq(int(validation_fold))
    roles = {
        "train": work.loc[~is_validation, "__row_index"].to_numpy(dtype=int),
        "validation": work.loc[is_validation, "__row_index"].to_numpy(dtype=int),
    }
    if any(len(index) == 0 for index in roles.values()):
        raise PreflightBlocked("empty development split")
    train_patients = set(work.loc[~is_validation, "patient_id"])
    validation_patients = set(work.loc[is_validation, "patient_id"])
    overlap = len(train_patients & validation_patients)
    conserved = len(roles["train"]) + len(roles["validation"]) == len(frame)
    failed = bool(overlap or not conserved)
    gate.reporter.emit(
        "fold_lock.split",
        status="FAIL" if failed else "PASS",
        counts={
            "train_episodes": len(roles["train"]),
            "validation_episodes": len(roles["validation"]),
            "patient_overlap": overlap,
        },
        flags={"episode_count_conserved": conserved},
        suppress_counts=(
            {"train_episodes", "validation_episodes"}
            if any(
                0 < len(index) < gate.reporter.min_cell_count
                for index in roles.values()
            )
            else ()
        ),
    )
    gate.block("development_split", failed)
    return roles


def emit_fold_summary(
    frame: pd.DataFrame,
    fold_map: pd.DataFrame,
    *,
    label_col: str,
    reporter: AggregateReporter,
    hospital_timezone: str = DEFAULT_HOSPITAL_TIMEZONE,
) -> None:
    n_splits = fold_map.attrs.get("n_splits")
    seed = fold_map.attrs.get("seed")
    validation_fold = fold_map.attrs.get("validation_fold")
    if not all(
        isinstance(value, int) and not isinstance(value, bool)
        for value in (n_splits, seed, validation_fold)
    ):
        raise PreflightBlocked("fold summary contract invalid")
    validate_development_fold_lock(
        frame,
        fold_map,
        label_col=label_col,
        n_splits=n_splits,
        seed=seed,
        validation_fold=validation_fold,
        hospital_timezone=hospital_timezone,
    )
    work = frame[["patient_id", label_col]].merge(
        fold_map[["patient_id", "fold"]],
        on="patient_id",
        how="left",
        validate="many_to_one",
    )
    if work["fold"].isna().any():
        raise PreflightBlocked("fold summary contract invalid")
    grouped = list(work.groupby("fold", sort=True))
    suppress_patient_counts = any(
        0 < group["patient_id"].nunique() < reporter.min_cell_count
        for _, group in grouped
    )
    suppress_episode_counts = any(
        0 < len(group) < reporter.min_cell_count for _, group in grouped
    )
    for fold, group in grouped:
        outcomes = pd.to_numeric(group[label_col], errors="coerce")
        positives = int(outcomes.eq(1).sum())
        reporter.emit(
            f"fold_lock.fold_{int(fold)}",
            status="PASS",
            counts={
                "patients": group["patient_id"].nunique(),
                "episodes": len(group),
            },
            rates={"event_rate": (positives, len(group))},
            suppress_counts={
                *({"patients"} if suppress_patient_counts else set()),
                *({"episodes"} if suppress_episode_counts else set()),
            },
        )
