"""P0 episode identity, event linkage, and patient-group split safeguards.

This module is intentionally data-agnostic.  It never prints identifiers,
episode keys, dates, or example rows; diagnostics are aggregate counts/rates.
The canonical key remains provisional until the real-data aggregate audit passes.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Mapping, Sequence

import numpy as np
import pandas as pd


PROVISIONAL_KEY_VERSION = "patient_id|index_surgery_date:%Y-%m-%d"
IDENTIFIER_COLUMNS = {
    "patient_id",
    "episode_key",
    "event_row_id",
    "_key",
    "환자번호",
}


class EpisodeIdentityError(ValueError):
    """Raised when a provisional episode identity is missing or ambiguous."""


class EpisodeLinkageError(ValueError):
    """Raised when an event cannot be linked without an arbitrary choice."""


class CohortIntegrityError(ValueError):
    """Raised when a join changes the label-anchored episode cohort."""


class SplitIntegrityError(ValueError):
    """Raised when patient groups overlap or split mappings are inconsistent."""


@dataclass(frozen=True)
class LinkAudit:
    total_events: int
    matched_events: int
    unmatched_events: int
    ambiguous_events: int

    @property
    def unmatched_rate(self) -> float:
        return self.unmatched_events / self.total_events if self.total_events else 0.0


def _safe_context(context: str) -> str:
    context = str(context).strip()
    if not context or any(ch in context for ch in ("|", "\n", "\r", "\t")):
        raise ValueError("context must be a non-empty aggregate label")
    return context


def _print_counts(context: str, **metrics: int | float) -> None:
    safe = _safe_context(context)
    rendered = []
    for name, value in metrics.items():
        if isinstance(value, (float, np.floating)):
            rendered.append(f"{name}={float(value):.6f}")
        else:
            rendered.append(f"{name}={int(value)}")
    print(f"[{safe}] " + ", ".join(rendered))


def normalize_patient_id(values: pd.Series, *, context: str) -> pd.Series:
    """Validate a string identifier without changing its original representation."""
    missing = int(values.isna().sum())
    non_string = int(
        (values.notna() & ~values.map(lambda value: isinstance(value, str))).sum()
    )
    normalized = values.astype("string")
    stripped = normalized.str.strip()
    blank = int(stripped.fillna("").eq("").sum())
    outer_whitespace = int(
        (normalized.notna() & normalized.ne(stripped)).fillna(False).sum()
    )
    if missing or blank or non_string or outer_whitespace:
        _print_counts(
            context,
            rows=len(values),
            missing_patient_id=missing,
            blank_patient_id=blank,
            non_string_patient_id=non_string,
            outer_whitespace_patient_id=outer_whitespace,
        )
        raise EpisodeIdentityError(
            f"{_safe_context(context)}: invalid patient_id components "
            f"(missing={missing}, blank={blank}, non_string={non_string}, "
            f"outer_whitespace={outer_whitespace})"
        )
    return normalized


def normalize_index_surgery_date(values: pd.Series, *, context: str) -> pd.Series:
    """Parse and normalize surgery dates to naive day-level timestamps."""
    missing = int(values.isna().sum())
    numeric_components = int(
        (
            values.notna()
            & values.map(
                lambda value: isinstance(value, (int, float, np.number))
                and not isinstance(value, (bool, np.bool_))
            )
        ).sum()
    )
    if numeric_components:
        _print_counts(
            context,
            rows=len(values),
            numeric_date_components=numeric_components,
        )
        raise EpisodeIdentityError(
            f"{_safe_context(context)}: numeric surgery-date components are forbidden "
            f"(count={numeric_components})"
        )
    parsed = pd.to_datetime(values, errors="coerce")
    invalid = int((values.notna() & parsed.isna()).sum())
    if missing or invalid:
        _print_counts(
            context,
            rows=len(values),
            missing_index_surgery_date=missing,
            invalid_index_surgery_date=invalid,
        )
        raise EpisodeIdentityError(
            f"{_safe_context(context)}: invalid index_surgery_date components "
            f"(missing={missing}, invalid={invalid})"
        )
    try:
        if parsed.dt.tz is not None:
            parsed = parsed.dt.tz_localize(None)
    except AttributeError as exc:
        raise EpisodeIdentityError(f"{_safe_context(context)}: mixed timezone surgery dates") from exc
    return parsed.dt.normalize()


def assert_unique_columns(df: pd.DataFrame, columns: Sequence[str], *, context: str) -> None:
    missing_columns = [col for col in columns if col not in df.columns]
    if missing_columns:
        raise EpisodeIdentityError(
            f"{_safe_context(context)}: required key columns missing (count={len(missing_columns)})"
        )
    null_rows = int(df[list(columns)].isna().any(axis=1).sum())
    duplicate_mask = df.duplicated(list(columns), keep=False)
    duplicate_rows = int(duplicate_mask.sum())
    duplicate_groups = int(df.loc[duplicate_mask, list(columns)].value_counts(dropna=False).shape[0])
    max_multiplicity = (
        int(df.groupby(list(columns), dropna=False).size().max()) if len(df) else 0
    )
    _print_counts(
        context,
        rows=len(df),
        null_key_rows=null_rows,
        duplicate_rows=duplicate_rows,
        duplicate_groups=duplicate_groups,
        max_multiplicity=max_multiplicity,
    )
    if null_rows or duplicate_rows:
        raise EpisodeIdentityError(
            f"{_safe_context(context)}: key uniqueness failure "
            f"(null_rows={null_rows}, duplicate_rows={duplicate_rows}, "
            f"duplicate_groups={duplicate_groups})"
        )


def add_episode_identity(
    df: pd.DataFrame,
    *,
    patient_col: str,
    surgery_date_col: str,
    context: str,
    keep_legacy_alias: bool = True,
    require_unique: bool = True,
) -> pd.DataFrame:
    """Create the existing provisional ``patient|YYYY-MM-DD`` key once."""
    if require_unique is not True:
        _print_counts(context, uniqueness_bypass_requested=1)
        raise EpisodeIdentityError(
            f"{_safe_context(context)}: episode-key uniqueness cannot be disabled"
        )
    if patient_col not in df.columns or surgery_date_col not in df.columns:
        raise EpisodeIdentityError(f"{_safe_context(context)}: episode component column missing")

    out = df.copy()
    out["patient_id"] = normalize_patient_id(out[patient_col], context=f"{context}.patient_id")
    out["index_surgery_date"] = normalize_index_surgery_date(
        out[surgery_date_col], context=f"{context}.index_surgery_date"
    )
    generated = out["patient_id"] + "|" + out["index_surgery_date"].dt.strftime("%Y-%m-%d")

    if "episode_key" in out.columns:
        existing = out["episode_key"].astype("string")
        mismatch = int(existing.ne(generated).fillna(True).sum())
        if mismatch:
            _print_counts(context, rows=len(out), episode_key_mismatch=mismatch)
            raise EpisodeIdentityError(
                f"{_safe_context(context)}: existing episode_key disagrees with provisional key "
                f"(mismatch={mismatch})"
            )
    out["episode_key"] = generated

    if keep_legacy_alias:
        if "_key" in out.columns:
            existing_alias = out["_key"].astype("string")
            mismatch = int(existing_alias.ne(out["episode_key"]).fillna(True).sum())
            if mismatch:
                _print_counts(context, rows=len(out), legacy_alias_mismatch=mismatch)
                raise EpisodeIdentityError(
                    f"{_safe_context(context)}: legacy _key disagrees with episode_key "
                    f"(mismatch={mismatch})"
                )
        out["_key"] = out["episode_key"]
        if not out["episode_key"].equals(out["_key"]):
            raise EpisodeIdentityError(f"{_safe_context(context)}: _key alias assertion failed")

    assert_unique_columns(out, ["episode_key"], context=f"{context}.episode_key")
    return out


def _normalized_event_time(values: pd.Series, *, context: str) -> pd.Series:
    missing = int(values.isna().sum())
    numeric_components = int(
        (
            values.notna()
            & values.map(
                lambda value: isinstance(value, (int, float, np.number))
                and not isinstance(value, (bool, np.bool_))
            )
        ).sum()
    )
    if numeric_components:
        _print_counts(context, rows=len(values), numeric_event_time=numeric_components)
        raise EpisodeLinkageError(
            f"{_safe_context(context)}: numeric event times are forbidden "
            f"(count={numeric_components})"
        )
    parsed = pd.to_datetime(values, errors="coerce")
    invalid = int((values.notna() & parsed.isna()).sum())
    if missing or invalid:
        _print_counts(context, rows=len(values), missing_event_time=missing, invalid_event_time=invalid)
        raise EpisodeLinkageError(
            f"{_safe_context(context)}: invalid event time "
            f"(missing={missing}, invalid={invalid})"
        )
    try:
        if parsed.dt.tz is not None:
            parsed = parsed.dt.tz_localize(None)
    except AttributeError as exc:
        raise EpisodeLinkageError(f"{_safe_context(context)}: mixed timezone event times") from exc
    return parsed


def link_events_to_episodes(
    events: pd.DataFrame,
    episodes: pd.DataFrame,
    *,
    event_time_col: str,
    context: str,
    event_patient_col: str = "patient_id",
    episode_patient_col: str = "patient_id",
    window_start_col: str | None = None,
    window_end_col: str | None = None,
    allowed_pods: Iterable[int] | None = None,
    include_preop: bool = False,
    min_pod: int | None = None,
    max_pod: int | None = None,
    max_pod_col: str | None = None,
    episode_columns: Sequence[str] = (),
    unmatched_policy: str = "drop",
) -> tuple[pd.DataFrame, LinkAudit]:
    """Assign an event only when temporal filtering leaves exactly one episode.

    The initial patient-only candidate expansion is deliberately not given a
    pandas cardinality validation because repeat surgery makes it many-to-many.
    Ambiguity is checked after all temporal/cutoff rules are applied.
    """
    if unmatched_policy not in {"drop", "keep", "error"}:
        raise ValueError("unmatched_policy must be drop, keep, or error")
    core_linkage_columns = {
        "event_row_id",
        "patient_id",
        "episode_key",
        "_key",
        "index_surgery_date",
        "POD",
    }
    invalid_episode_columns = len(episode_columns) - len(set(episode_columns))
    invalid_episode_columns += len(set(episode_columns) & core_linkage_columns)
    if invalid_episode_columns:
        _print_counts(context, invalid_episode_columns=invalid_episode_columns)
        raise EpisodeLinkageError(
            f"{_safe_context(context)}: episode_columns collide with linkage contract "
            f"(count={invalid_episode_columns})"
        )
    if event_patient_col != "patient_id" and "patient_id" in events.columns:
        _print_counts(context, canonical_patient_column_collisions=1)
        raise EpisodeLinkageError(
            f"{_safe_context(context)}: canonical patient_id already exists beside event key"
        )
    pod_parameters = {
        "min_pod": min_pod,
        "max_pod": max_pod,
    }
    invalid_pod_parameters = sum(
        int(value is not None and (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))))
        for value in pod_parameters.values()
    )
    allowed_pod_values = tuple(allowed_pods) if allowed_pods is not None else None
    if allowed_pod_values is not None:
        invalid_pod_parameters += sum(
            int(isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)))
            for value in allowed_pod_values
        )
    if (
        min_pod is not None
        and max_pod is not None
        and isinstance(min_pod, (int, np.integer))
        and not isinstance(min_pod, (bool, np.bool_))
        and isinstance(max_pod, (int, np.integer))
        and not isinstance(max_pod, (bool, np.bool_))
        and int(min_pod) > int(max_pod)
    ):
        invalid_pod_parameters += 1
    if invalid_pod_parameters:
        _print_counts(context, invalid_pod_parameters=invalid_pod_parameters)
        raise EpisodeLinkageError(
            f"{_safe_context(context)}: POD rules must use ordered integers "
            f"(invalid={invalid_pod_parameters})"
        )
    assigned_columns = {
        "event_row_id",
        "episode_key",
        "_key",
        "index_surgery_date",
        "POD",
        *episode_columns,
        *[c for c in (window_start_col, window_end_col, max_pod_col) if c],
    }
    reserved_collisions = assigned_columns & set(events.columns)
    if reserved_collisions:
        _print_counts(context, reserved_event_column_collisions=len(reserved_collisions))
        raise EpisodeLinkageError(
            f"{_safe_context(context)}: reserved linkage columns already exist "
            f"(count={len(reserved_collisions)})"
        )
    required_episode = {episode_patient_col, "episode_key", "index_surgery_date"}
    optional_episode = {c for c in (window_start_col, window_end_col, max_pod_col) if c}
    required_episode.update(optional_episode)
    required_episode.update(episode_columns)
    if event_patient_col not in events.columns or event_time_col not in events.columns:
        raise EpisodeLinkageError(f"{_safe_context(context)}: required event column missing")
    if not required_episode.issubset(episodes.columns):
        raise EpisodeLinkageError(f"{_safe_context(context)}: required episode column missing")

    assert_unique_columns(episodes, ["episode_key"], context=f"{context}.episode_anchor")

    event_frame = events.copy().reset_index(drop=True)
    event_frame["event_row_id"] = np.arange(len(event_frame), dtype=np.int64)
    event_frame["patient_id"] = normalize_patient_id(
        event_frame[event_patient_col], context=f"{context}.event_patient_id"
    )
    event_frame[event_time_col] = _normalized_event_time(
        event_frame[event_time_col], context=f"{context}.event_time"
    )

    episode_frame = episodes[list(required_episode)].copy()
    episode_frame = episode_frame.rename(columns={episode_patient_col: "patient_id"})
    episode_frame["patient_id"] = normalize_patient_id(
        episode_frame["patient_id"], context=f"{context}.episode_patient_id"
    )
    episode_frame["index_surgery_date"] = normalize_index_surgery_date(
        episode_frame["index_surgery_date"], context=f"{context}.episode_date"
    )
    if window_start_col:
        episode_frame[window_start_col] = normalize_index_surgery_date(
            episode_frame[window_start_col], context=f"{context}.window_start"
        )
    if window_end_col:
        episode_frame[window_end_col] = normalize_index_surgery_date(
            episode_frame[window_end_col], context=f"{context}.window_end"
        )
    if window_start_col and window_end_col:
        reversed_windows = int(
            episode_frame[window_start_col].gt(episode_frame[window_end_col]).sum()
        )
        ordered_windows = episode_frame.sort_values(
            ["patient_id", window_start_col, window_end_col], kind="stable"
        ).copy()
        ordered_windows["__running_window_end"] = ordered_windows.groupby(
            "patient_id", sort=False
        )[window_end_col].cummax()
        ordered_windows["__previous_window_end"] = ordered_windows.groupby(
            "patient_id", sort=False
        )["__running_window_end"].shift()
        overlapping_windows = int(
            ordered_windows[window_start_col]
            .le(ordered_windows["__previous_window_end"])
            .fillna(False)
            .sum()
        )
        surgery_outside_window = int(
            (
                episode_frame["index_surgery_date"].lt(episode_frame[window_start_col])
                | episode_frame["index_surgery_date"].gt(episode_frame[window_end_col])
            ).sum()
        )
        _print_counts(
            f"{context}.episode_windows",
            episodes=len(episode_frame),
            reversed_windows=reversed_windows,
            overlapping_windows=overlapping_windows,
            surgery_outside_window=surgery_outside_window,
        )
        if reversed_windows or overlapping_windows or surgery_outside_window:
            raise EpisodeLinkageError(
                f"{_safe_context(context)}: invalid or overlapping episode windows "
                f"(reversed={reversed_windows}, overlapping={overlapping_windows}, "
                f"surgery_outside={surgery_outside_window})"
            )
    if max_pod_col:
        episode_frame[max_pod_col] = pd.to_numeric(episode_frame[max_pod_col], errors="coerce")
        missing_cutoff = int(episode_frame[max_pod_col].isna().sum())
        finite_cutoff = np.isfinite(episode_frame[max_pod_col].fillna(np.nan))
        invalid_cutoff = int(
            (
                episode_frame[max_pod_col].notna()
                & (
                    ~finite_cutoff
                    | episode_frame[max_pod_col].lt(0)
                    | episode_frame[max_pod_col].mod(1).ne(0)
                )
            ).sum()
        )
        if missing_cutoff or invalid_cutoff:
            _print_counts(
                context,
                episodes=len(episode_frame),
                missing_cutoff=missing_cutoff,
                invalid_cutoff=invalid_cutoff,
            )
            raise EpisodeLinkageError(
                f"{_safe_context(context)}: invalid episode cutoff "
                f"(missing={missing_cutoff}, invalid={invalid_cutoff})"
            )

    # Intentional candidate expansion: no validate= here.
    candidates = event_frame[["event_row_id", "patient_id", event_time_col]].merge(
        episode_frame,
        on="patient_id",
        how="left",
        suffixes=("", "__episode"),
    )
    event_day = candidates[event_time_col].dt.normalize()
    candidates["POD"] = (event_day - candidates["index_surgery_date"]).dt.days

    eligible = candidates["episode_key"].notna()
    if window_start_col:
        eligible &= event_day.ge(candidates[window_start_col])
    if window_end_col:
        eligible &= event_day.le(candidates[window_end_col])

    pod_rule_requested = any(
        value is not None for value in (allowed_pods, min_pod, max_pod, max_pod_col)
    ) or include_preop
    if pod_rule_requested:
        pod_ok = pd.Series(False, index=candidates.index)
        if allowed_pods is not None:
            pod_ok |= candidates["POD"].isin(allowed_pod_values)
        if include_preop:
            pod_ok |= candidates["POD"].lt(0)
        bounded = pd.Series(True, index=candidates.index)
        if min_pod is not None:
            bounded &= candidates["POD"].ge(int(min_pod))
        if max_pod is not None:
            bounded &= candidates["POD"].le(int(max_pod))
        if max_pod_col is not None:
            bounded &= candidates["POD"].le(candidates[max_pod_col])
        if allowed_pods is None and not include_preop:
            pod_ok = bounded
        else:
            pod_ok &= bounded
        eligible &= pod_ok

    eligible_candidates = candidates.loc[eligible].copy()
    counts = (
        eligible_candidates.groupby("event_row_id", sort=False).size()
        .reindex(event_frame["event_row_id"], fill_value=0)
        .astype(int)
    )
    unmatched = int(counts.eq(0).sum())
    ambiguous = int(counts.gt(1).sum())
    matched = int(counts.eq(1).sum())
    total = len(event_frame)
    audit = LinkAudit(total, matched, unmatched, ambiguous)
    _print_counts(
        context,
        total_events=total,
        matched_events=matched,
        unmatched_events=unmatched,
        unmatched_rate=audit.unmatched_rate,
        ambiguous_events=ambiguous,
    )
    if ambiguous:
        raise EpisodeLinkageError(
            f"{_safe_context(context)}: multiple eligible episodes remain "
            f"(ambiguous_events={ambiguous})"
        )
    if unmatched and unmatched_policy == "error":
        raise EpisodeLinkageError(
            f"{_safe_context(context)}: unmatched events remain (unmatched_events={unmatched})"
        )

    if eligible_candidates["event_row_id"].duplicated().any():
        raise EpisodeLinkageError(f"{_safe_context(context)}: candidate uniqueness assertion failed")
    assignment_columns = [
        "event_row_id",
        "episode_key",
        "index_surgery_date",
        "POD",
        *episode_columns,
    ]
    for extra in (window_start_col, window_end_col, max_pod_col):
        if extra and extra not in assignment_columns:
            assignment_columns.append(extra)
    assignments = eligible_candidates[assignment_columns].copy()

    # Final relation must be event -> episode many-to-one.
    probe = assignments[["episode_key"]].merge(
        episode_frame[["episode_key"]],
        on="episode_key",
        how="left",
        validate="many_to_one",
        indicator=True,
    )
    if not probe["_merge"].eq("both").all():
        raise EpisodeLinkageError(f"{_safe_context(context)}: final episode reference failure")

    result = event_frame.merge(
        assignments,
        on="event_row_id",
        how="left",
        validate="one_to_one",
    )
    result["_key"] = result["episode_key"]
    alias_mismatch = int(
        result.loc[result["episode_key"].notna(), "episode_key"]
        .ne(result.loc[result["episode_key"].notna(), "_key"])
        .sum()
    )
    if alias_mismatch:
        raise EpisodeLinkageError(f"{_safe_context(context)}: legacy alias assertion failed")
    if unmatched_policy == "drop":
        result = result.loc[result["episode_key"].notna()].copy()
    return result, audit


def left_join_preserve_anchor(
    anchor: pd.DataFrame,
    modality: pd.DataFrame,
    *,
    on: Sequence[str],
    context: str,
    require_no_orphans: bool = True,
) -> pd.DataFrame:
    """One-to-one left join that preserves every label-anchored row."""
    keys = list(on)
    assert_unique_columns(anchor, keys, context=f"{context}.anchor")
    assert_unique_columns(modality, keys, context=f"{context}.modality")
    key_probe = anchor[keys].merge(
        modality[keys], on=keys, how="outer", validate="one_to_one", indicator=True
    )
    anchor_unmatched = int(key_probe["_merge"].eq("left_only").sum())
    modality_orphans = int(key_probe["_merge"].eq("right_only").sum())
    matched = int(key_probe["_merge"].eq("both").sum())
    _print_counts(
        context,
        anchor_episodes=len(anchor),
        matched_episodes=matched,
        unmatched_anchor_episodes=anchor_unmatched,
        modality_orphans=modality_orphans,
        match_rate=matched / len(anchor) if len(anchor) else 0.0,
    )
    if modality_orphans and require_no_orphans:
        raise CohortIntegrityError(
            f"{_safe_context(context)}: modality contains orphan keys "
            f"(orphan_count={modality_orphans})"
        )
    before = len(anchor)
    joined = anchor.merge(modality, on=keys, how="left", validate="one_to_one")
    assert_label_episode_count_preserved(before, len(joined), context=context)
    return joined


def assert_label_episode_count_preserved(before: int, after: int, *, context: str) -> None:
    _print_counts(context, label_episodes_before=before, label_episodes_after=after)
    if int(before) != int(after):
        raise CohortIntegrityError(
            f"{_safe_context(context)}: label episode count changed "
            f"(before={int(before)}, after={int(after)})"
        )


def assert_no_identifier_features(feature_names: Iterable[str], *, context: str) -> None:
    names = {str(name) for name in feature_names}
    forbidden = sorted(names & IDENTIFIER_COLUMNS)
    _print_counts(context, feature_count=len(names), forbidden_identifier_count=len(forbidden))
    if forbidden:
        raise CohortIntegrityError(
            f"{_safe_context(context)}: identifier columns included as model features "
            f"(count={len(forbidden)})"
        )


def _strata(df: pd.DataFrame, columns: Sequence[str], *, context: str) -> pd.Series:
    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise SplitIntegrityError(
            f"{_safe_context(context)}: stratification columns missing (count={len(missing)})"
        )
    return df[list(columns)].astype("string").fillna("<MISSING>").agg("__".join, axis=1)


def _require_stratified_group_kfold():
    try:
        from sklearn.model_selection import StratifiedGroupKFold
    except (ImportError, AttributeError) as exc:
        raise SplitIntegrityError(
            "StratifiedGroupKFold is required; row-level fallback is forbidden"
        ) from exc
    return StratifiedGroupKFold


def _frame_fingerprint(df: pd.DataFrame, columns: Sequence[str]) -> str:
    """Stable local-only fingerprint; never renders identifier values."""
    ordered_columns = list(columns)
    normalized = df[ordered_columns].astype("string").fillna("<NULL>")
    normalized = normalized.sort_values(ordered_columns, kind="stable").reset_index(drop=True)
    payload = json.dumps(
        normalized.to_dict(orient="split"),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_nested_patient_fold_map(
    df: pd.DataFrame,
    *,
    stratify_columns: Sequence[str],
    n_outer_splits: int = 5,
    n_inner_splits: int = 5,
    seed: int = 42,
    context: str = "nested_patient_folds",
) -> pd.DataFrame:
    """Build one deterministic patient -> outer/inner fold mapping."""
    if n_outer_splits < 2 or n_inner_splits < 2:
        raise SplitIntegrityError(
            f"{_safe_context(context)}: outer and inner split counts must be at least two"
        )
    if "patient_id" not in df.columns or "episode_key" not in df.columns:
        raise SplitIntegrityError(f"{_safe_context(context)}: canonical identity columns missing")
    assert_unique_columns(df, ["episode_key"], context=f"{context}.episodes")
    work = df.copy().reset_index(drop=True)
    work["patient_id"] = normalize_patient_id(work["patient_id"], context=f"{context}.patient_id")
    unique_patients = int(work["patient_id"].nunique())
    if unique_patients < n_outer_splits:
        raise SplitIntegrityError(
            f"{_safe_context(context)}: insufficient patient groups for outer split "
            f"(groups={unique_patients}, splits={n_outer_splits})"
        )

    SGKF = _require_stratified_group_kfold()
    strata = _strata(work, stratify_columns, context=f"{context}.outer_strata")
    outer = SGKF(n_splits=n_outer_splits, shuffle=True, random_state=seed)
    outer_assignment = np.full(len(work), -1, dtype=int)
    for fold, (_, holdout_index) in enumerate(
        outer.split(np.zeros(len(work)), strata, groups=work["patient_id"])
    ):
        outer_assignment[holdout_index] = fold
    if np.any(outer_assignment < 0):
        raise SplitIntegrityError(f"{_safe_context(context)}: incomplete outer fold assignment")
    work["outer_fold"] = outer_assignment
    outer_per_patient = work.groupby("patient_id")["outer_fold"].nunique()
    if int(outer_per_patient.max()) != 1:
        raise SplitIntegrityError(f"{_safe_context(context)}: patient crosses outer folds")

    patient_map = work.groupby("patient_id", as_index=False)["outer_fold"].min()
    for outer_fold in range(n_outer_splits):
        inner_column = f"inner_fold_outer_{outer_fold}"
        development = work.loc[work["outer_fold"].ne(outer_fold)].copy()
        development_groups = int(development["patient_id"].nunique())
        if development_groups < n_inner_splits:
            raise SplitIntegrityError(
                f"{_safe_context(context)}: insufficient patient groups for inner split "
                f"(outer_fold={outer_fold}, groups={development_groups}, splits={n_inner_splits})"
            )
        inner_strata = _strata(
            development, stratify_columns, context=f"{context}.inner_strata_{outer_fold}"
        )
        inner = SGKF(
            n_splits=n_inner_splits,
            shuffle=True,
            random_state=seed + outer_fold + 1,
        )
        development[inner_column] = -1
        for inner_fold, (_, validation_index) in enumerate(
            inner.split(
                np.zeros(len(development)),
                inner_strata,
                groups=development["patient_id"],
            )
        ):
            development.iloc[validation_index, development.columns.get_loc(inner_column)] = inner_fold
        if int(development[inner_column].min()) < 0:
            raise SplitIntegrityError(
                f"{_safe_context(context)}: incomplete inner fold assignment "
                f"(outer_fold={outer_fold})"
            )
        inner_per_patient = development.groupby("patient_id")[inner_column].nunique()
        if int(inner_per_patient.max()) != 1:
            raise SplitIntegrityError(
                f"{_safe_context(context)}: patient crosses inner folds "
                f"(outer_fold={outer_fold})"
            )
        inner_patient_map = development.groupby("patient_id", as_index=False)[inner_column].min()
        patient_map = patient_map.merge(
            inner_patient_map,
            on="patient_id",
            how="left",
            validate="one_to_one",
        )

    patient_map.attrs.update(
        {
            "seed": int(seed),
            "n_outer_splits": int(n_outer_splits),
            "n_inner_splits": int(n_inner_splits),
            "stratify_columns": list(stratify_columns),
            "provisional_key_version": PROVISIONAL_KEY_VERSION,
            "episode_count": int(len(work)),
            "patient_count": int(unique_patients),
            "cohort_fingerprint": _frame_fingerprint(
                work,
                ["patient_id", "episode_key", *stratify_columns],
            ),
            "mapping_fingerprint": _frame_fingerprint(
                patient_map,
                ["patient_id", "outer_fold"]
                + [f"inner_fold_outer_{fold}" for fold in range(n_outer_splits)],
            ),
            "role": "development_internal_validation",
        }
    )
    _print_counts(
        context,
        episodes=len(work),
        patients=unique_patients,
        outer_folds=n_outer_splits,
        inner_folds=n_inner_splits,
    )
    return patient_map


def validate_patient_fold_map(
    df: pd.DataFrame,
    fold_map: pd.DataFrame,
    *,
    n_outer_splits: int,
    n_inner_splits: int,
    seed: int,
    stratify_columns: Sequence[str] | None = None,
    context: str,
) -> None:
    if n_outer_splits < 2 or n_inner_splits < 2:
        raise SplitIntegrityError(
            f"{_safe_context(context)}: outer and inner split counts must be at least two"
        )
    if "patient_id" not in df.columns or "episode_key" not in df.columns:
        raise SplitIntegrityError(f"{_safe_context(context)}: canonical identity columns missing")
    assert_unique_columns(df, ["episode_key"], context=f"{context}.episodes")
    if "patient_id" not in fold_map.columns:
        raise SplitIntegrityError(f"{_safe_context(context)}: patient_id missing from fold map")
    if stratify_columns is None:
        stored_strata = fold_map.attrs.get("stratify_columns")
        if not isinstance(stored_strata, list) or not stored_strata:
            raise SplitIntegrityError(
                f"{_safe_context(context)}: fold-map stratification metadata missing"
            )
        stratify_columns = stored_strata
    if fold_map["patient_id"].duplicated().any():
        raise SplitIntegrityError(f"{_safe_context(context)}: duplicate patients in fold map")
    data_patients = set(normalize_patient_id(df["patient_id"], context=f"{context}.data_patient_id"))
    map_patients = set(
        normalize_patient_id(fold_map["patient_id"], context=f"{context}.map_patient_id")
    )
    missing = len(data_patients - map_patients)
    extra = len(map_patients - data_patients)
    expected_columns = {"outer_fold"} | {
        f"inner_fold_outer_{fold}" for fold in range(n_outer_splits)
    }
    missing_columns = len(expected_columns - set(fold_map.columns))
    expected_cohort_fingerprint = _frame_fingerprint(
        df,
        ["patient_id", "episode_key", *stratify_columns],
    )
    mapping_columns = ["patient_id", "outer_fold"] + [
        f"inner_fold_outer_{fold}" for fold in range(n_outer_splits)
    ]
    actual_mapping_fingerprint = (
        _frame_fingerprint(fold_map, mapping_columns) if not missing_columns else ""
    )
    attrs_ok = (
        fold_map.attrs.get("seed") == int(seed)
        and fold_map.attrs.get("n_outer_splits") == int(n_outer_splits)
        and fold_map.attrs.get("n_inner_splits") == int(n_inner_splits)
        and fold_map.attrs.get("stratify_columns") == list(stratify_columns)
        and fold_map.attrs.get("provisional_key_version") == PROVISIONAL_KEY_VERSION
        and fold_map.attrs.get("episode_count") == int(len(df))
        and fold_map.attrs.get("patient_count") == int(len(data_patients))
        and fold_map.attrs.get("cohort_fingerprint") == expected_cohort_fingerprint
        and fold_map.attrs.get("mapping_fingerprint") == actual_mapping_fingerprint
        and fold_map.attrs.get("role") == "development_internal_validation"
    )
    invalid_outer_values = 0
    empty_outer_folds = n_outer_splits
    invalid_inner_values = 0
    invalid_inner_nulls = 0
    empty_inner_folds = n_outer_splits * n_inner_splits
    if not missing_columns:
        outer_numeric = pd.to_numeric(fold_map["outer_fold"], errors="coerce")
        outer_integer = outer_numeric.notna() & outer_numeric.eq(np.floor(outer_numeric))
        outer_in_range = outer_numeric.between(0, n_outer_splits - 1)
        invalid_outer_values = int((~(outer_integer & outer_in_range)).sum())
        valid_outer_values = set(outer_numeric.loc[outer_integer & outer_in_range].astype(int))
        empty_outer_folds = len(set(range(n_outer_splits)) - valid_outer_values)
        if invalid_outer_values == 0:
            for outer_fold in range(n_outer_splits):
                inner_column = f"inner_fold_outer_{outer_fold}"
                inner_numeric = pd.to_numeric(fold_map[inner_column], errors="coerce")
                held_out = outer_numeric.eq(outer_fold)
                development = ~held_out
                invalid_inner_nulls += int(inner_numeric.loc[held_out].notna().sum())
                invalid_inner_nulls += int(inner_numeric.loc[development].isna().sum())
                dev_values = inner_numeric.loc[development]
                dev_integer = dev_values.notna() & dev_values.eq(np.floor(dev_values))
                dev_in_range = dev_values.between(0, n_inner_splits - 1)
                invalid_inner_values += int((~(dev_integer & dev_in_range)).sum())
                valid_inner_values = set(
                    dev_values.loc[dev_integer & dev_in_range].astype(int)
                )
                empty_inner_folds -= len(valid_inner_values)
    _print_counts(
        context,
        data_patients=len(data_patients),
        map_patients=len(map_patients),
        missing_patients=missing,
        extra_patients=extra,
        missing_columns=missing_columns,
        metadata_match=int(attrs_ok),
        invalid_outer_values=invalid_outer_values,
        empty_outer_folds=empty_outer_folds,
        invalid_inner_values=invalid_inner_values,
        invalid_inner_nulls=invalid_inner_nulls,
        empty_inner_folds=empty_inner_folds,
    )
    if (
        missing
        or extra
        or missing_columns
        or not attrs_ok
        or invalid_outer_values
        or empty_outer_folds
        or invalid_inner_values
        or invalid_inner_nulls
        or empty_inner_folds
    ):
        raise SplitIntegrityError(
            f"{_safe_context(context)}: incompatible patient fold map "
            f"(missing={missing}, extra={extra}, missing_columns={missing_columns}, "
            f"metadata_match={int(attrs_ok)}, invalid_outer={invalid_outer_values}, "
            f"empty_outer={empty_outer_folds}, invalid_inner={invalid_inner_values}, "
            f"invalid_inner_nulls={invalid_inner_nulls}, empty_inner={empty_inner_folds})"
        )


def load_or_create_nested_patient_fold_map(
    df: pd.DataFrame,
    path: str | Path,
    *,
    stratify_columns: Sequence[str],
    n_outer_splits: int = 5,
    n_inner_splits: int = 5,
    seed: int = 42,
    context: str = "nested_patient_folds",
) -> pd.DataFrame:
    """Persist the common patient mapping once and validate every reuse."""
    target = Path(path)
    if target.exists():
        fold_map = pd.read_pickle(target)
        validate_patient_fold_map(
            df,
            fold_map,
            n_outer_splits=n_outer_splits,
            n_inner_splits=n_inner_splits,
            seed=seed,
            stratify_columns=stratify_columns,
            context=f"{context}.reuse",
        )
        return fold_map

    fold_map = build_nested_patient_fold_map(
        df,
        stratify_columns=stratify_columns,
        n_outer_splits=n_outer_splits,
        n_inner_splits=n_inner_splits,
        seed=seed,
        context=f"{context}.create",
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    fold_map.to_pickle(target)
    return fold_map


def assert_disjoint_patient_groups(
    splits: Mapping[str, pd.DataFrame], *, patient_col: str = "patient_id", context: str
) -> None:
    patient_sets: dict[str, set[str]] = {}
    for name, frame in splits.items():
        patient_sets[name] = set(
            normalize_patient_id(frame[patient_col], context=f"{context}.{name}.patient_id")
        )
    overlap_count = 0
    names = list(patient_sets)
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            overlap_count += len(patient_sets[left] & patient_sets[right])
    _print_counts(context, split_count=len(splits), patient_overlap_count=overlap_count)
    if overlap_count:
        raise SplitIntegrityError(
            f"{_safe_context(context)}: patients overlap across splits "
            f"(overlap_count={overlap_count})"
        )


def nested_split_indices(
    df: pd.DataFrame,
    fold_map: pd.DataFrame,
    *,
    outer_fold: int,
    inner_fold: int = 0,
    context: str = "nested_split",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return train, validation, internal-validation indices."""
    n_outer_splits = fold_map.attrs.get("n_outer_splits")
    n_inner_splits = fold_map.attrs.get("n_inner_splits")
    if not isinstance(n_outer_splits, int) or not 0 <= int(outer_fold) < n_outer_splits:
        raise SplitIntegrityError(f"{_safe_context(context)}: requested outer fold is out of range")
    if not isinstance(n_inner_splits, int) or not 0 <= int(inner_fold) < n_inner_splits:
        raise SplitIntegrityError(f"{_safe_context(context)}: requested inner fold is out of range")
    before = len(df)
    source = df.reset_index(drop=True).copy()
    source["__source_index"] = np.arange(len(source), dtype=int)
    work = source.merge(
        fold_map,
        on="patient_id",
        how="left",
        validate="many_to_one",
    )
    if len(work) != before:
        raise SplitIntegrityError(f"{_safe_context(context)}: fold-map merge changed episode count")
    inner_column = f"inner_fold_outer_{int(outer_fold)}"
    if inner_column not in work.columns:
        raise SplitIntegrityError(f"{_safe_context(context)}: requested inner fold column missing")
    missing_outer = int(work["outer_fold"].isna().sum())
    if missing_outer:
        raise SplitIntegrityError(
            f"{_safe_context(context)}: patients missing outer fold assignment "
            f"(count={missing_outer})"
        )
    is_internal = work["outer_fold"].eq(int(outer_fold))
    missing_inner = int(work.loc[~is_internal, inner_column].isna().sum())
    if missing_inner:
        raise SplitIntegrityError(
            f"{_safe_context(context)}: development patients missing inner fold assignment "
            f"(count={missing_inner})"
        )
    is_validation = ~is_internal & work[inner_column].eq(int(inner_fold))
    is_train = ~is_internal & ~is_validation

    split_frames = {
        "train": work.loc[is_train],
        "validation": work.loc[is_validation],
        "internal_validation": work.loc[is_internal],
    }
    empty_splits = sum(int(frame.empty) for frame in split_frames.values())
    if empty_splits:
        _print_counts(context, empty_splits=empty_splits)
        raise SplitIntegrityError(
            f"{_safe_context(context)}: nested split contains an empty role "
            f"(count={empty_splits})"
        )
    assert_disjoint_patient_groups(split_frames, context=f"{context}.patient_disjointness")
    after = sum(len(frame) for frame in split_frames.values())
    assert_label_episode_count_preserved(before, after, context=f"{context}.episode_conservation")
    _print_counts(
        context,
        train_episodes=len(split_frames["train"]),
        validation_episodes=len(split_frames["validation"]),
        internal_validation_episodes=len(split_frames["internal_validation"]),
    )
    return tuple(
        frame["__source_index"].to_numpy(dtype=int)
        for frame in (
            split_frames["train"],
            split_frames["validation"],
            split_frames["internal_validation"],
        )
    )


def print_fold_outcome_summary(
    df: pd.DataFrame,
    *,
    label_col: str,
    fold_col: str,
    context: str,
) -> None:
    """Print fold-level episode counts and outcome rates only."""
    for fold, group in df.groupby(fold_col, sort=True):
        _print_counts(
            f"{context}.fold_{int(fold)}",
            episodes=len(group),
            outcome_rate=pd.to_numeric(group[label_col], errors="coerce").mean(),
        )
