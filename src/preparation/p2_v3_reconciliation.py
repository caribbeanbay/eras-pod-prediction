"""Pure P2 Version 3 outcome recomputation and aggregate-only reconciliation.

This module performs no file I/O.  Existing ``ERAS_success`` columns are used
only after the Version 3 outcome has been recomputed from independently
configured components.  Returned reports contain disclosure-controlled counts
only; patient-level frames are kept in memory and are never serialized here.
"""

from __future__ import annotations

import io
from typing import Any, Mapping

import pandas as pd

from p1_preflight import (
    AggregateReporter,
    PreflightBlocked,
    PreflightGate,
    _parse_datetime,
    audit_episode_keys,
    data_as_of_end_exclusive,
)
from p1_schema_manifest import _partition_counts, _render_related_counts


REPORT_VERSION = "p2_v3_reconciliation_v1"
OUTCOME_VERSION = "eras_canonical_outcome_v3"
DERIVED_READMISSION_MODE = "derived_billing_30d"
DERIVED_READMISSION_OUTCOME_VERSION = (
    "eras_canonical_outcome_v3_1_derived_readmission"
)
SUPPORTED_OUTCOME_VERSIONS = frozenset(
    {OUTCOME_VERSION, DERIVED_READMISSION_OUTCOME_VERSION}
)
OUTPUT_LABEL = "ERAS_success_v3_recomputed"
OUTCOME_STATE = "ERAS_success_v3_state"
MIN_P2_CELL_COUNT = 10
EXPECTED_P2_EPISODES = 7491
PRE_FILTER_EXPLORATORY_QUARANTINE = 642
ARTIFACT_ROLES = frozenset({"cohort_labels", "stage12", "static_text"})
DISAMBIGUATOR_COLUMNS = {
    "surgery_datetime": "surgery_datetime",
    "or_case_id": "OR_case_id",
    "admission_id": "admission_id",
}
DISCHARGE_POD_LIMITS = {"DG_PPG": 5, "TG_PG": 7}


def outcome_version_for_config(config: Mapping[str, Any]) -> str:
    """Return the immutable outcome version implied by the readmission mode."""

    version3 = _mapping(
        config.get("version3"), message="P2 Version 3 contract missing"
    )
    readmission = _mapping(
        version3.get("readmission"), message="P2 readmission contract missing"
    )
    if readmission.get("mode") == DERIVED_READMISSION_MODE:
        return DERIVED_READMISSION_OUTCOME_VERSION
    return OUTCOME_VERSION
ELIGIBLE_SURGERY_CODES = {"1": "DG_PPG", "4": "DG_PPG", "2": "TG_PG", "3": "TG_PG"}
KNOWN_EXCLUDED_SURGERY_CODES = ("5", "6", "7", "8", "9", "99")
SURGERY_ENCODINGS = frozenset({"raw_integer_code", "canonical_group_label"})
FAILURE_COMBINATIONS = (
    "complication_only",
    "delayed_discharge_only",
    "readmission_only",
    "complication_and_delayed_discharge",
    "complication_and_readmission",
    "delayed_discharge_and_readmission",
    "all_three",
)


class ComponentReconciliationBlocked(PreflightBlocked):
    """Expected, PHI-free component reconciliation failure."""

    def __init__(self, blocker_code: str, substage: str) -> None:
        super().__init__(blocker_code)
        self.blocker_code = blocker_code
        self.substage = substage


def _component_block(code: str, substage: str) -> ComponentReconciliationBlocked:
    return ComponentReconciliationBlocked(code, substage)


def _mapping(value: object, *, message: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise PreflightBlocked(message)
    return value


def _unique_required_columns(frame: pd.DataFrame, columns: set[str]) -> None:
    if any(not isinstance(column, str) or not column for column in columns):
        raise _component_block("COMPONENT_REQUIRED_FIELD_MISSING", "REQUIRED_FIELDS")
    positions = {
        name: sum(isinstance(column, str) and column == name for column in frame.columns)
        for name in columns
    }
    if any(count != 1 for count in positions.values()):
        raise _component_block("COMPONENT_REQUIRED_FIELD_MISSING", "REQUIRED_FIELDS")


def _normalized_category(values: pd.Series) -> tuple[pd.Series, pd.Series]:
    rendered = values.astype("string")
    stripped = rendered.str.strip()
    missing = values.isna() | stripped.fillna("").eq("")
    canonical = stripped.mask(missing)
    numeric = pd.to_numeric(canonical, errors="coerce")
    integer_like = numeric.notna() & numeric.mod(1).eq(0)
    canonical.loc[integer_like] = numeric.loc[integer_like].map(
        lambda value: pd.NA if pd.isna(value) else str(int(value))
    )
    _assert_component_index(values.index, canonical.index, "VALUE_NORMALIZATION")
    _assert_component_index(values.index, missing.index, "MISSING_MASK")
    return canonical, missing.astype(bool)


def _assert_component_index(
    expected: pd.Index, observed: pd.Index, substage: str
) -> None:
    if not observed.equals(expected):
        raise _component_block("UNMAPPED_COMPONENT_VALUE_ERROR", substage)


def _complete_membership(mask: pd.Series, index: pd.Index, substage: str) -> pd.Series:
    _assert_component_index(index, mask.index, substage)
    return mask.fillna(False).astype(bool)


def _configured_values(section: Mapping[str, Any], key: str) -> set[str]:
    values = section.get(key)
    if not isinstance(values, list):
        raise PreflightBlocked("P2 category mapping invalid")
    return {str(value) for value in values}


def _prepare_episode_frame(
    frame: pd.DataFrame,
    *,
    patient_col: str,
    surgery_date_col: str,
    hospital_timezone: str,
    reporter: AggregateReporter,
) -> pd.DataFrame:
    if frame.columns.duplicated().any():
        raise _component_block("COMPONENT_REQUIRED_FIELD_MISSING", "REQUIRED_FIELDS")
    gate = PreflightGate(reporter)
    try:
        prepared, summary = audit_episode_keys(
            frame,
            patient_col=patient_col,
            surgery_date_col=surgery_date_col,
            candidate_columns=DISAMBIGUATOR_COLUMNS,
            gate=gate,
            hospital_timezone=hospital_timezone,
        )
    except (ValueError, TypeError) as exc:
        raise _component_block("EPISODE_KEY_MISSING_OR_INVALID", "EPISODE_IDENTITY") from exc
    if not gate.ready or not summary.final_key_confirmed:
        raise _component_block("EPISODE_KEY_MISSING_OR_INVALID", "EPISODE_IDENTITY")
    if prepared["episode_key"].duplicated().any():
        raise _component_block("EPISODE_KEY_DUPLICATE", "EPISODE_IDENTITY")
    _assert_component_index(frame.index, prepared.index, "EPISODE_IDENTITY")
    return prepared


def prepare_canonical_cohort(
    frame: pd.DataFrame, *, config: Mapping[str, Any]
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Define episodes first, hard-fail same-day duplicates, then filter surgery codes."""
    cohort = _mapping(config.get("cohort"), message="P2 cohort contract missing")
    version3 = _mapping(config.get("version3"), message="P2 Version 3 contract missing")
    surgery = _mapping(version3.get("surgery"), message="P2 surgery contract missing")
    patient_col = str(cohort.get("patient_col", ""))
    surgery_date_col = str(cohort.get("surgery_date_col", ""))
    code_col = str(surgery.get("column", ""))
    encoding = str(surgery.get("encoding", ""))
    if encoding not in SURGERY_ENCODINGS:
        raise PreflightBlocked("P2 surgery encoding contract invalid")
    _unique_required_columns(frame, {patient_col, surgery_date_col, code_col})
    patient = frame[patient_col].astype("string").str.strip()
    patient_valid = frame[patient_col].notna() & patient.fillna("").ne("")
    try:
        surgery_date, _, _, _ = _parse_datetime(
            frame[surgery_date_col], hospital_timezone=str(version3.get("hospital_timezone", ""))
        )
    except (ValueError, TypeError) as exc:
        raise _component_block("SURGERY_DATE_PARSE_FAILED", "CANONICAL_COHORT") from exc
    surgery_date = surgery_date.dt.normalize()
    identity_valid = patient_valid & surgery_date.notna()
    identity = pd.DataFrame({"patient_id": patient, "index_surgery_date": surgery_date})
    duplicate = identity_valid & identity.duplicated(["patient_id", "index_surgery_date"], keep=False)
    duplicate_rows = int(duplicate.sum())
    if duplicate_rows:
        raise _component_block("EPISODE_KEY_DUPLICATE", "CANONICAL_COHORT")
    rendered = frame[code_col].astype("string").str.strip()
    if encoding == "raw_integer_code":
        numeric = pd.to_numeric(rendered, errors="coerce")
        code = numeric.map(
            lambda value: str(int(value))
            if pd.notna(value) and float(value).is_integer() else pd.NA
        ).astype("string")
        group = code.map(ELIGIBLE_SURGERY_CODES).astype("string")
        excluded = {
            f"excluded_surgery_code_{value}": int(code.eq(value).sum())
            for value in KNOWN_EXCLUDED_SURGERY_CODES
        }
        excluded["excluded_surgery_code_other_invalid_missing"] = int(
            (~code.isin(set(ELIGIBLE_SURGERY_CODES) | set(KNOWN_EXCLUDED_SURGERY_CODES))).sum()
        )
    else:
        code = pd.Series(pd.NA, index=frame.index, dtype="string")
        group = rendered.where(rendered.isin(["DG_PPG", "TG_PG"])).astype("string")
        excluded = {
            "excluded_surgery_code_other_invalid_missing": int(group.isna().sum())
        }
    eligible = identity_valid & group.notna()
    out = frame.loc[eligible].copy()
    out["patient_id"] = patient.loc[eligible]
    out["index_surgery_date"] = surgery_date.loc[eligible]
    out["_v3_surgery_group_from_code"] = group.loc[eligible]
    out["episode_key"] = out["patient_id"] + "|" + out["index_surgery_date"].dt.strftime("%Y-%m-%d")
    _assert_component_index(frame.index[eligible], out.index, "CANONICAL_COHORT")
    source_identity = identity.loc[identity_valid].drop_duplicates()
    source_repeated = int(
        source_identity.groupby("patient_id", sort=False)["index_surgery_date"]
        .nunique().gt(1).sum()
    )
    repeated = int(out.groupby("patient_id", sort=False)["episode_key"].nunique().gt(1).sum())
    summary = {
        "source_candidate_rows": int(len(frame)),
        "unique_patients": int(patient.loc[patient_valid].nunique()),
        "unique_episodes": int(identity.loc[identity_valid].drop_duplicates().shape[0]),
        "eligible_patients": int(out["patient_id"].nunique()),
        "eligible_episodes": int(len(out)),
        "source_repeated_surgery_patients": source_repeated,
        "eligible_repeated_surgery_patients": repeated,
        "DG_PPG_episodes": int(group.eq("DG_PPG").sum()),
        "TG_PG_episodes": int(group.eq("TG_PG").sum()),
        "excluded_episodes": int(sum(excluded.values())),
        "same_day_duplicate_rows": duplicate_rows,
        **excluded,
    }
    if summary["DG_PPG_episodes"] + summary["TG_PG_episodes"] + sum(excluded.values()) != len(frame):
        raise _component_block("SURGERY_GROUP_COUNT_INVARIANT_FAILED", "CANONICAL_COHORT")
    expectations = cohort.get("audit_expectations")
    if expectations is not None:
        expected_mapping = _mapping(expectations, message="P2 cohort audit expectations invalid")
        for name, expected_value in expected_mapping.items():
            if name not in summary or isinstance(expected_value, bool) or not isinstance(expected_value, int):
                raise PreflightBlocked("P2 cohort audit expectations invalid")
            if summary[name] != expected_value:
                raise _component_block("COMPONENT_ROW_COUNT_MISMATCH", "CANONICAL_COHORT")
    return out, summary


def validate_episode_fold_assignment(episodes: pd.DataFrame, *, fold_col: str = "fold") -> None:
    if not {"patient_id", "episode_key", fold_col}.issubset(episodes.columns):
        raise PreflightBlocked("P2 fold episode contract missing")
    if episodes["episode_key"].duplicated().any() or episodes.groupby("patient_id")[fold_col].nunique(dropna=False).gt(1).any():
        raise PreflightBlocked("P2 patient episodes cross folds")


def render_cohort_audit(
    summary: Mapping[str, int], *, min_cell_count: int = MIN_P2_CELL_COUNT
) -> dict[str, Any]:
    """Disclosure-control the aggregate cohort-first audit."""
    headline_names = (
        "source_candidate_rows", "unique_patients", "unique_episodes",
        "eligible_patients", "eligible_episodes", "source_repeated_surgery_patients",
        "eligible_repeated_surgery_patients",
        "excluded_episodes",
        "same_day_duplicate_rows",
    )
    headline = {
        name: (value if value == 0 or value >= min_cell_count else "SUPPRESSED")
        for name in headline_names
        for value in (int(summary[name]),)
    }
    groups = _render_related_counts(
        {
            "DG_PPG": int(summary["DG_PPG_episodes"]),
            "TG_PG": int(summary["TG_PG_episodes"]),
        },
        min_cell_count,
    )
    exclusions = _render_related_counts(
        {
            name.removeprefix("excluded_surgery_code_"): int(value)
            for name, value in summary.items()
            if name.startswith("excluded_surgery_code_")
        },
        min_cell_count,
    )
    return {
        "status": "COHORT_FIRST",
        "episode_definition": "patient_plus_normalized_surgery_date",
        "same_day_duplicate_policy": "HARD_FAIL",
        "counts": headline,
        "eligible_surgery_groups": groups,
        "excluded_surgery_codes": exclusions,
    }


def _parse_existing_label(values: pd.Series) -> tuple[pd.Series, pd.Series]:
    numeric = pd.to_numeric(values, errors="coerce")
    valid = numeric.isin([0, 1])
    return numeric.where(valid).astype("Int64"), valid


def _episode_partition(
    masks: Mapping[str, pd.Series],
    *,
    patient: pd.Series,
    min_cell_count: int,
) -> dict[str, dict[str, int | str]]:
    """Apply patient-based suppression without disclosing patient totals."""

    rendered = _partition_counts(
        masks, patient=patient, min_cell_count=min_cell_count
    )
    return {
        bucket: {"episode_count": values["episode_count"]}
        for bucket, values in rendered.items()
    }


def _compute_v3_episode_frame(
    frame: pd.DataFrame,
    *,
    config: Mapping[str, Any],
    reporter: AggregateReporter | None = None,
) -> pd.DataFrame:
    """Return an in-memory episode frame with component states and V3 label.

    The function never consults an existing outcome column while deriving the
    recomputed label.
    """

    privacy = _mapping(config.get("privacy"), message="P2 privacy contract missing")
    threshold = int(privacy.get("min_cell_count", 0))
    if threshold < MIN_P2_CELL_COUNT:
        raise PreflightBlocked("P2 privacy threshold invalid")
    if reporter is None:
        reporter = AggregateReporter(min_cell_count=threshold, stream=io.StringIO())

    cohort = _mapping(config.get("cohort"), message="P2 cohort contract missing")
    version3 = _mapping(config.get("version3"), message="P2 Version 3 contract missing")
    complication = _mapping(
        version3.get("complication"), message="P2 complication contract missing"
    )
    surgery = _mapping(version3.get("surgery"), message="P2 surgery contract missing")
    discharge = _mapping(
        version3.get("discharge"), message="P2 discharge contract missing"
    )
    readmission = _mapping(
        version3.get("readmission"), message="P2 readmission contract missing"
    )

    patient_col = str(cohort.get("patient_col", ""))
    surgery_date_col = str(cohort.get("surgery_date_col", ""))
    hospital_timezone = str(version3.get("hospital_timezone", ""))
    complication_col = str(complication.get("column", ""))
    early_cx_col = str(complication.get("early_cx_column", ""))
    surgery_col = str(surgery.get("column", ""))
    discharge_col = str(discharge.get("column", ""))
    readmission_mode = str(readmission.get("mode", ""))
    readmission_indicator_col = str(readmission.get("indicator_column", ""))
    readmission_date_col = str(readmission.get("readmission_date_column", ""))
    _unique_required_columns(
        frame,
        {
            patient_col,
            surgery_date_col,
            complication_col,
            early_cx_col,
            surgery_col,
            discharge_col,
            readmission_indicator_col,
            readmission_date_col,
        },
    )
    out = _prepare_episode_frame(
        frame,
        patient_col=patient_col,
        surgery_date_col=surgery_date_col,
        hospital_timezone=hospital_timezone,
        reporter=reporter,
    )

    try:
        low_grade = _configured_values(complication, "grade_below_ii_values")
        high_grade = _configured_values(complication, "grade_ii_or_higher_values")
        grade, grade_missing = _normalized_category(out[complication_col])
        grade_low = _complete_membership(grade.isin(low_grade), out.index, "COMPLICATION")
        grade_high = _complete_membership(grade.isin(high_grade), out.index, "COMPLICATION")
        early_cx, early_missing = _normalized_category(out[early_cx_col])
        early_zero = _complete_membership(early_cx.eq("0"), out.index, "COMPLICATION")
        early_one = _complete_membership(early_cx.eq("1"), out.index, "COMPLICATION")
        early_valid = early_zero | early_one
        early_invalid = ~early_missing & ~early_valid
        direct_context = early_one | early_missing
        grade_conflict = early_zero & (grade_low | grade_high)
        presence_bridge = grade_missing & early_zero
        complication_pass = (grade_low & direct_context) | presence_bridge
        complication_failure = grade_high & direct_context
        grade_known = complication_pass | complication_failure
    except (ValueError, TypeError) as exc:
        raise _component_block("COMPLICATION_GRADE_UNMAPPED", "COMPLICATION") from exc
    complication_unresolved = ~(complication_pass | complication_failure)
    if int(complication_pass.sum() + complication_failure.sum() + complication_unresolved.sum()) != len(out):
        raise _component_block("COMPLICATION_PARTITION_MISMATCH", "COMPLICATION")
    out["_v3_complication_missing"] = grade_missing
    out["_v3_complication_unmapped"] = ~grade_missing & ~grade_low & ~grade_high
    out["_v3_early_cx_missing"] = early_missing
    out["_v3_early_cx_invalid"] = early_invalid
    out["_v3_complication_presence_bridge"] = presence_bridge
    out["_v3_complication_conflict"] = grade_conflict
    out["_v3_complication_unresolved"] = complication_unresolved
    out["_v3_complication_known"] = grade_known
    out["_v3_failure_complication"] = complication_failure

    dg_values = _configured_values(surgery, "dg_ppg_values")
    tg_values = _configured_values(surgery, "tg_pg_values")
    surgery_value, surgery_missing = _normalized_category(out[surgery_col])
    out["_v3_surgery_group"] = pd.Series(pd.NA, index=out.index, dtype="string")
    out.loc[surgery_value.isin(dg_values), "_v3_surgery_group"] = "DG_PPG"
    out.loc[surgery_value.isin(tg_values), "_v3_surgery_group"] = "TG_PG"
    out["_v3_surgery_missing"] = surgery_missing
    out["_v3_surgery_unmapped"] = ~surgery_missing & out["_v3_surgery_group"].isna()
    out["_v3_surgery_known"] = out["_v3_surgery_group"].notna()

    try:
        discharge_at, discharge_missing, discharge_invalid, discharge_numeric = _parse_datetime(
            out[discharge_col], hospital_timezone=hospital_timezone
        )
    except (ValueError, TypeError) as exc:
        raise _component_block("DISCHARGE_DATE_PARSE_FAILED", "DISCHARGE") from exc
    discharge_text = out[discharge_col].astype("string").str.strip()
    discharge_raw_missing = (
        out[discharge_col].isna() | discharge_text.fillna("").eq("")
    )
    as_of_end = data_as_of_end_exclusive(
        version3.get("data_as_of"), hospital_timezone=hospital_timezone
    )
    as_of_date = as_of_end - pd.Timedelta(days=1)
    discharge_day = discharge_at.dt.normalize()
    try:
        discharge_before_surgery = discharge_day.notna() & discharge_day.lt(
            out["index_surgery_date"]
        )
    except (ValueError, TypeError) as exc:
        raise _component_block("DISCHARGE_BEFORE_SURGERY", "DISCHARGE_CHRONOLOGY") from exc
    discharge_after_as_of = discharge_at.notna() & discharge_at.ge(as_of_end)
    discharge_valid = (
        discharge_at.notna() & ~discharge_before_surgery & ~discharge_after_as_of
    )
    out["_v3_discharge_technical_valid"] = discharge_at.notna() & ~discharge_before_surgery
    discharge_pod = (discharge_day - out["index_surgery_date"]).dt.days
    discharge_limit = out["_v3_surgery_group"].map(DISCHARGE_POD_LIMITS)
    out["_v3_discharge_missing"] = discharge_raw_missing
    out["_v3_discharge_invalid"] = (
        (~discharge_raw_missing & discharge_at.isna())
        | discharge_before_surgery
        | discharge_after_as_of
    )
    out["_v3_discharge_known"] = discharge_valid
    out["_v3_failure_delayed_discharge"] = (
        discharge_valid
        & out["_v3_surgery_known"]
        & discharge_pod.gt(discharge_limit)
    )
    discharge_pass = discharge_valid & ~out["_v3_failure_delayed_discharge"]
    discharge_unresolved = ~(discharge_pass | out["_v3_failure_delayed_discharge"])
    if int(discharge_pass.sum() + out["_v3_failure_delayed_discharge"].sum() + discharge_unresolved.sum()) != len(out):
        raise _component_block("UNMAPPED_COMPONENT_VALUE_ERROR", "DISCHARGE_PARTITION")
    _ = (discharge_missing, discharge_invalid, discharge_numeric)

    readmission_anchor = str(readmission.get("anchor", "index_discharge"))
    followup_start = (
        out["index_surgery_date"] if readmission_anchor == "surgery" else discharge_day
    )
    followup_end = followup_start + pd.Timedelta(days=30)
    calendar_complete = discharge_valid & followup_end.le(as_of_date)
    readmission_missing_mask = pd.Series(False, index=out.index)
    readmission_invalid_mask = pd.Series(False, index=out.index)
    readmission_known = pd.Series(False, index=out.index)
    readmission_failure = pd.Series(False, index=out.index)
    readmission_conflict = pd.Series(False, index=out.index)
    readmission_chronology_invalid = pd.Series(False, index=out.index)
    records_after_as_of = discharge_after_as_of.copy()

    if readmission_mode in {
        "canonical_discharge_date",
        DERIVED_READMISSION_MODE,
    }:
        try:
            indicator, indicator_missing = _normalized_category(out[readmission_indicator_col])
            indicator_yes = _complete_membership(indicator.eq("1"), out.index, "READMISSION_INDICATOR")
            indicator_no = _complete_membership(indicator.eq("0"), out.index, "READMISSION_INDICATOR")
            indicator_invalid = ~indicator_missing & ~indicator_yes & ~indicator_no
        except (ValueError, TypeError) as exc:
            raise _component_block("READMISSION_INDICATOR_UNMAPPED", "READMISSION_INDICATOR") from exc
        try:
            readmission_at, _, readmission_invalid, readmission_numeric = _parse_datetime(
                out[readmission_date_col], hospital_timezone=hospital_timezone
            )
        except (ValueError, TypeError) as exc:
            raise _component_block("UNMAPPED_COMPONENT_VALUE_ERROR", "READMISSION") from exc
        raw_text = out[readmission_date_col].astype("string").str.strip()
        raw_missing = out[readmission_date_col].isna() | raw_text.fillna("").eq("")
        parsed_invalid = ~raw_missing & readmission_at.isna()
        try:
            chronology_invalid = (
                readmission_at.notna()
                & discharge_day.notna()
                & readmission_at.dt.normalize().le(discharge_day)
            )
        except (ValueError, TypeError) as exc:
            raise _component_block("READMISSION_CHRONOLOGY_INVALID", "READMISSION_CHRONOLOGY") from exc
        after_as_of = readmission_at.notna() & readmission_at.ge(as_of_end)
        delta_days = (readmission_at.dt.normalize() - discharge_day).dt.days
        within_window = delta_days.between(1, 30, inclusive="both")
        after_window = delta_days.gt(30)
        usable_date = readmission_at.notna() & ~chronology_invalid & ~after_as_of
        if readmission_mode == "canonical_discharge_date":
            first_date_confirmed = (
                readmission.get("readmission_date_is_first_post_discharge")
                is True
            )
            zero_missing_confirmed = (
                readmission.get(
                    "indicator_zero_missing_date_means_no_readmission"
                )
                is True
                and readmission.get(
                    "indicator_zero_missing_date_policy_confirmed"
                )
                is True
            )
            date_failure = usable_date & within_window & (
                indicator_yes | indicator_missing
            )
            readmission_conflict = usable_date & (
                (indicator_no & within_window)
                | (indicator_yes & after_window)
            )
            date_pass = (
                usable_date
                & after_window
                & first_date_confirmed
                & (indicator_no | indicator_missing)
            )
            zero_missing_pass = (
                indicator_no & raw_missing & zero_missing_confirmed
            )
            readmission_failure = date_failure
            readmission_known = date_failure | date_pass | zero_missing_pass
            readmission_missing_mask = indicator_missing | raw_missing
            readmission_invalid_mask = (
                indicator_invalid
                | parsed_invalid
                | chronology_invalid
                | after_as_of
            )
        else:
            # The approved Stage 12 producer emits readmit_30d=1 together
            # with the first inpatient billing episode start found on day
            # 1..30 after index discharge. A zero has no event date. Do not
            # infer across an inconsistent indicator/date pair.
            positive_within_window = indicator_yes & usable_date & within_window
            negative_without_date = indicator_no & raw_missing
            positive_contract_invalid = indicator_yes & ~positive_within_window
            negative_contract_invalid = indicator_no & ~raw_missing
            readmission_conflict = (
                positive_contract_invalid | negative_contract_invalid
            )
            readmission_failure = positive_within_window
            readmission_known = (
                positive_within_window | negative_without_date
            )
            readmission_missing_mask = (
                indicator_missing | (indicator_yes & raw_missing)
            )
            readmission_invalid_mask = (
                indicator_invalid
                | parsed_invalid
                | chronology_invalid
                | after_as_of
                | readmission_conflict
            )
        readmission_chronology_invalid = chronology_invalid
        records_after_as_of = records_after_as_of | after_as_of
        _ = (readmission_invalid, readmission_numeric)
    else:
        raise PreflightBlocked("P2 readmission mode invalid")

    out["_v3_readmission_missing"] = readmission_missing_mask
    out["_v3_readmission_invalid"] = readmission_invalid_mask
    readmission_unresolved = ~(readmission_known | readmission_failure)
    out["_v3_readmission_unresolved"] = readmission_unresolved
    out["_v3_readmission_conflict"] = readmission_conflict
    out["_v3_readmission_chronology_invalid"] = readmission_chronology_invalid
    out["_v3_readmission_known"] = readmission_known
    out["_v3_failure_readmission"] = readmission_failure
    readmission_pass = readmission_known & ~readmission_failure
    if int(readmission_pass.sum() + readmission_failure.sum() + readmission_unresolved.sum()) != len(out):
        raise _component_block("READMISSION_PARTITION_MISMATCH", "READMISSION")
    index_surgery_after_as_of = out["index_surgery_date"].ge(as_of_end)
    records_after_as_of = records_after_as_of | index_surgery_after_as_of
    out["_v3_records_after_data_as_of"] = records_after_as_of
    try:
        out["_v3_followup_observable"] = (
            calendar_complete
            & discharge_valid
            & readmission_known
            & ~readmission_invalid_mask
            & ~records_after_as_of
        )
    except (ValueError, TypeError) as exc:
        raise _component_block("FOLLOWUP_UNOBSERVABLE", "FOLLOWUP") from exc

    all_components_known = (
        out["_v3_surgery_known"]
        & out["_v3_complication_known"]
        & out["_v3_discharge_known"]
        & out["_v3_readmission_known"]
        & out["_v3_followup_observable"]
    )
    any_failure = (
        out["_v3_failure_complication"]
        | out["_v3_failure_delayed_discharge"]
        | out["_v3_failure_readmission"]
    )
    out[OUTCOME_STATE] = pd.Series("outcome_unresolved", index=out.index, dtype="string")
    out.loc[any_failure, OUTCOME_STATE] = "failure"
    out.loc[all_components_known & ~any_failure, OUTCOME_STATE] = "success"
    out["_v3_outcome_unresolved"] = out[OUTCOME_STATE].eq("outcome_unresolved")
    out["_v3_final_eligible"] = ~out["_v3_outcome_unresolved"]
    out[OUTPUT_LABEL] = pd.Series(pd.NA, index=out.index, dtype="Int64")
    out.loc[out[OUTCOME_STATE].eq("success"), OUTPUT_LABEL] = 1
    out.loc[out[OUTCOME_STATE].eq("failure"), OUTPUT_LABEL] = 0
    success_with_unresolved = out[OUTCOME_STATE].eq("success") & ~all_components_known
    failure_without_failed = out[OUTCOME_STATE].eq("failure") & ~any_failure
    if success_with_unresolved.any():
        raise _component_block("SUCCESS_WITH_UNRESOLVED_COMPONENT", "COMPOSITE")
    if failure_without_failed.any():
        raise _component_block("FAILURE_WITHOUT_FAILED_COMPONENT", "COMPOSITE")
    if not out[OUTCOME_STATE].isin(["success", "failure", "outcome_unresolved"]).all():
        raise _component_block("COMPOSITE_PARTITION_MISMATCH", "COMPOSITE")
    if len(out) != len(frame) or not out.index.equals(frame.index):
        raise _component_block("UNMAPPED_COMPONENT_VALUE_ERROR", "COMPONENT_OUTPUT_INDEX")
    return out


def _crosstab_report(
    *,
    recomputed: pd.Series,
    existing: pd.Series,
    eligible: pd.Series,
    patient: pd.Series,
    min_cell_count: int,
) -> dict[str, Any]:
    existing_numeric, existing_valid = _parse_existing_label(existing)
    compared = eligible & existing_valid
    masks = {
        "v3_0_existing_0": compared & recomputed.eq(0) & existing_numeric.eq(0),
        "v3_0_existing_1": compared & recomputed.eq(0) & existing_numeric.eq(1),
        "v3_1_existing_0": compared & recomputed.eq(1) & existing_numeric.eq(0),
        "v3_1_existing_1": compared & recomputed.eq(1) & existing_numeric.eq(1),
        "mismatch": compared & recomputed.ne(existing_numeric),
        "compared": compared,
        "existing_missing_or_invalid": ~existing_valid,
    }
    rendered = _episode_partition(
        masks, patient=patient, min_cell_count=min_cell_count
    )
    return {
        "table_2x2": {
            key: rendered[key]
            for key in (
                "v3_0_existing_0",
                "v3_0_existing_1",
                "v3_1_existing_0",
                "v3_1_existing_1",
            )
        },
        "mismatch": rendered["mismatch"],
        "compared": rendered["compared"],
        "existing_missing_or_invalid": rendered["existing_missing_or_invalid"],
    }


def _legacy_pair_report(
    left: pd.Series,
    right: pd.Series,
    *,
    patient: pd.Series,
    min_cell_count: int,
) -> dict[str, Any]:
    left_numeric, left_valid = _parse_existing_label(left)
    right_numeric, right_valid = _parse_existing_label(right)
    valid = left_valid & right_valid
    rendered = _episode_partition(
        {
            "compared": valid,
            "mismatch": valid & left_numeric.ne(right_numeric),
            "missing_or_invalid": ~valid,
        },
        patient=patient,
        min_cell_count=min_cell_count,
    )
    return rendered


def apply_technical_quarantine(
    frame: pd.DataFrame, *, legacy_label: pd.Series, expected_count: int | None = None
) -> pd.DataFrame:
    """Recompute the v2.1 technical audit predicate without changing outcome state."""
    _, legacy_valid = _parse_existing_label(legacy_label)
    technically_valid = (
        frame["_v3_surgery_known"]
        & frame["_v3_discharge_technical_valid"]
        & (frame["_v3_complication_known"] | frame["_v3_complication_missing"])
        & frame["_v3_readmission_known"]
        & legacy_valid
    )
    quarantine = ~technically_valid
    if expected_count is not None and int(quarantine.sum()) != expected_count:
        raise PreflightBlocked("P2 technical quarantine count mismatch")
    out = frame.copy()
    out["_v3_technical_quarantine"] = quarantine
    out["_v3_modeling_eligible"] = ~quarantine & out[OUTCOME_STATE].isin(["success", "failure"])
    return out


def build_canonical_episode_frame(
    frame: pd.DataFrame,
    *,
    config: Mapping[str, Any],
    reporter: AggregateReporter | None = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Run the authoritative P2 cohort, outcome, and eligibility pipeline.

    This is the shared row-level boundary for reconciliation and protected
    canonical finalization.  It deliberately reuses the existing component
    computation and technical-quarantine functions; callers must not derive a
    second Version 3 label from the returned flags.
    """

    cohort = _mapping(config.get("cohort"), message="P2 cohort contract missing")
    component_role = str(cohort.get("component_source_role", ""))
    expected = cohort.get("expected_source_candidate_row_count")
    if component_role not in ARTIFACT_ROLES:
        raise PreflightBlocked("P2 artifact roles invalid")
    if isinstance(expected, bool) or not isinstance(expected, int) or expected <= 0:
        raise PreflightBlocked("P2 expected cohort size invalid")
    if len(frame) != expected:
        raise _component_block("COMPONENT_ROW_COUNT_MISMATCH", "SOURCE_ROWS")

    artifact_specs = config.get("artifacts")
    if not isinstance(artifact_specs, list):
        raise PreflightBlocked("P2 artifact configuration invalid")
    label_columns = {
        str(spec.get("role")): str(spec.get("label_col", ""))
        for spec in artifact_specs
        if isinstance(spec, Mapping)
    }
    label_col = label_columns.get(component_role, "")

    eligible, cohort_audit = prepare_canonical_cohort(frame, config=config)
    component = _compute_v3_episode_frame(
        eligible, config=config, reporter=reporter
    )
    _unique_required_columns(component, {label_col})
    component = apply_technical_quarantine(
        component,
        legacy_label=component[label_col],
        expected_count=None,
    )
    return component, cohort_audit


def build_component_failure_diagnostic(
    frame: pd.DataFrame, *, config: Mapping[str, Any]
) -> dict[str, Any]:
    """Build a row-free diagnostic; it never emits a canonical label."""
    cohort = _mapping(config.get("cohort"), message="P2 cohort contract missing")
    version3 = _mapping(config.get("version3"), message="P2 Version 3 contract missing")
    complication = _mapping(version3.get("complication"), message="P2 complication contract missing")
    surgery = _mapping(version3.get("surgery"), message="P2 surgery contract missing")
    discharge = _mapping(version3.get("discharge"), message="P2 discharge contract missing")
    readmission = _mapping(version3.get("readmission"), message="P2 readmission contract missing")
    threshold = int(_mapping(config.get("privacy"), message="P2 privacy contract missing").get("min_cell_count", 10))

    def series(name: str) -> pd.Series:
        if not name or sum(column == name for column in frame.columns) != 1:
            return pd.Series(pd.NA, index=frame.index, dtype="string")
        value = frame[name]
        return value if isinstance(value, pd.Series) else pd.Series(pd.NA, index=frame.index, dtype="string")

    def parsed(values: pd.Series) -> tuple[pd.Series, pd.Series, pd.Series]:
        text = values.astype("string").str.strip()
        missing = values.isna() | text.fillna("").eq("")
        try:
            dates, _, _, _ = _parse_datetime(values, hospital_timezone=str(version3.get("hospital_timezone", "")))
        except (ValueError, TypeError):
            dates = pd.Series(pd.NaT, index=frame.index, dtype="datetime64[ns]")
        return dates, missing, ~missing & dates.isna()

    patient = series(str(cohort.get("patient_col", ""))).astype("string").str.strip()
    surgery_at, surgery_missing, surgery_invalid = parsed(series(str(cohort.get("surgery_date_col", ""))))
    surgery_day = surgery_at.dt.normalize()
    surgery_value, surgery_value_missing = _normalized_category(series(str(surgery.get("column", ""))))
    if surgery.get("encoding") == "raw_integer_code":
        numeric = pd.to_numeric(surgery_value, errors="coerce")
        code = numeric.map(lambda value: str(int(value)) if pd.notna(value) and float(value).is_integer() else pd.NA).astype("string")
        group = code.map(ELIGIBLE_SURGERY_CODES).astype("string")
    else:
        group = surgery_value.where(surgery_value.isin(["DG_PPG", "TG_PG"])).astype("string")
    eligible = patient.fillna("").ne("") & surgery_day.notna() & group.notna()

    grade, grade_missing = _normalized_category(series(str(complication.get("column", ""))))
    early, early_missing = _normalized_category(series(str(complication.get("early_cx_column", ""))))
    low = grade.isin(_configured_values(complication, "grade_below_ii_values"))
    high = grade.isin(_configured_values(complication, "grade_ii_or_higher_values"))
    early_zero, early_one = early.eq("0"), early.eq("1")
    bridge = grade_missing & early_zero
    conflict = early_zero & (low | high)
    complication_pass = ((low & (early_one | early_missing)) | bridge) & eligible
    complication_fail = (high & (early_one | early_missing)) & eligible
    complication_unresolved = eligible & ~(complication_pass | complication_fail)

    discharge_at, discharge_missing, discharge_parse_failed = parsed(series(str(discharge.get("column", ""))))
    discharge_day = discharge_at.dt.normalize()
    discharge_before = eligible & discharge_day.notna() & discharge_day.lt(surgery_day)
    pod = (discharge_day - surgery_day).dt.days
    limits = group.map(DISCHARGE_POD_LIMITS)
    discharge_known = eligible & discharge_day.notna() & ~discharge_before
    discharge_fail = discharge_known & pod.gt(limits)
    discharge_pass = discharge_known & ~discharge_fail

    indicator, indicator_missing = _normalized_category(series(str(readmission.get("indicator_column", ""))))
    indicator_zero, indicator_one = indicator.eq("0"), indicator.eq("1")
    indicator_invalid = ~indicator_missing & ~indicator_zero & ~indicator_one
    readmit_at, readmit_missing, readmit_parse_failed = parsed(series(str(readmission.get("readmission_date_column", ""))))
    delta = (readmit_at.dt.normalize() - discharge_day).dt.days
    chronology = eligible & delta.le(0) & delta.notna()
    day0 = eligible & delta.eq(0)
    day1_29 = eligible & delta.between(1, 29, inclusive="both")
    day30 = eligible & delta.eq(30)
    day31plus = eligible & delta.gt(30)
    conflict_readmit = eligible & ((indicator_zero & delta.between(1, 30, inclusive="both")) | (indicator_one & delta.gt(30)))
    readmit_fail = eligible & indicator_one & delta.between(1, 30, inclusive="both") & ~chronology
    zero_missing_confirmed = readmission.get("indicator_zero_missing_date_means_no_readmission") is True and readmission.get("indicator_zero_missing_date_policy_confirmed") is True
    first_confirmed = readmission.get("readmission_date_is_first_post_discharge") is True
    readmit_pass = eligible & ~conflict_readmit & ((indicator_zero & readmit_missing & zero_missing_confirmed) | (delta.gt(30) & first_confirmed & (indicator_zero | indicator_missing)))
    readmit_unresolved = eligible & ~(readmit_pass | readmit_fail)

    as_of_end = data_as_of_end_exclusive(version3.get("data_as_of"), hospital_timezone=str(version3.get("hospital_timezone", "")) )
    follow_complete = eligible & discharge_day.notna() & (discharge_day + pd.Timedelta(days=30)).lt(as_of_end)
    follow_unobservable = eligible & ~follow_complete
    any_failure = complication_fail | discharge_fail | readmit_fail
    all_pass = complication_pass & discharge_pass & readmit_pass & follow_complete
    success = eligible & all_pass & ~any_failure
    failure = eligible & any_failure
    unresolved = eligible & ~failure & ~success
    component_unresolved = complication_unresolved | ~discharge_known | readmit_unresolved | follow_unobservable

    def render(value: int) -> int | str:
        return value if value == 0 or value >= threshold else "SUPPRESSED"

    def counts(items: Mapping[str, pd.Series | int]) -> dict[str, int | str]:
        return {name: render(int(value if isinstance(value, int) else value.sum())) for name, value in items.items()}

    return {
        "diagnostic_version": "p2_component_reconciliation_failure_v1",
        "aggregate_only": True,
        "canonical_label_saved": False,
        "privacy": {"minimum_cell_count": threshold, "small_cells": "SUPPRESSED"},
        "cohort": counts({"source_episodes": len(frame), "eligible_episodes": eligible, "DG_PPG_episodes": eligible & group.eq("DG_PPG"), "TG_PG_episodes": eligible & group.eq("TG_PG")}),
        "dates": counts({"surgery_date_parse_failed": surgery_invalid | surgery_missing, "discharge_date_parse_failed": discharge_parse_failed, "discharge_before_surgery": discharge_before}),
        "complication": counts({"pass": complication_pass, "failure": complication_fail, "unresolved": complication_unresolved, "partition_total": complication_pass | complication_fail | complication_unresolved, "early_cx_bridge": eligible & bridge, "early_cx_conflict": eligible & conflict}),
        "readmission": counts({"indicator_missing": eligible & indicator_missing, "indicator_unmapped": eligible & indicator_invalid, "date_missing": eligible & readmit_missing, "date_parse_failed": eligible & readmit_parse_failed, "conflict": conflict_readmit, "chronology_invalid": chronology, "day_0": day0, "day_1_29": day1_29, "day_30": day30, "day_31_plus": day31plus, "pass": readmit_pass, "failure": readmit_fail, "unresolved": readmit_unresolved, "partition_total": readmit_pass | readmit_fail | readmit_unresolved}),
        "followup": counts({"complete": follow_complete, "unobservable": follow_unobservable}),
        "composite": counts({"success": success, "failure": failure, "unresolved": unresolved, "partition_total": success | failure | unresolved, "success_with_unresolved_component": success & component_unresolved, "failure_without_failed_component": failure & ~any_failure, "unresolved_with_failed_component": unresolved & any_failure}),
    }


def _build_reconciliation_report(
    frames: Mapping[str, pd.DataFrame],
    *,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Build a sanitized aggregate reconciliation report from in-memory frames."""

    cohort = _mapping(config.get("cohort"), message="P2 cohort contract missing")
    component_role = str(cohort.get("component_source_role", ""))
    required_roles = {component_role}
    if component_role not in ARTIFACT_ROLES or set(frames) != required_roles:
        raise PreflightBlocked("P2 artifact roles invalid")
    privacy = _mapping(config.get("privacy"), message="P2 privacy contract missing")
    min_cell_count = int(privacy.get("min_cell_count", 0))
    if min_cell_count < MIN_P2_CELL_COUNT:
        raise PreflightBlocked("P2 privacy threshold invalid")
    version3 = _mapping(config.get("version3"), message="P2 Version 3 contract missing")
    expected = cohort.get("expected_source_candidate_row_count")
    if isinstance(expected, bool) or not isinstance(expected, int) or expected <= 0:
        raise PreflightBlocked("P2 expected cohort size invalid")

    silent_reporter = AggregateReporter(
        min_cell_count=min_cell_count, stream=io.StringIO()
    )
    source_component = frames[component_role]
    component, cohort_audit = build_canonical_episode_frame(
        source_component, config=config, reporter=silent_reporter
    )

    prepared: dict[str, pd.DataFrame] = {component_role: component}
    base_keys = set(component["episode_key"])
    if len(component) != len(base_keys) or component["episode_key"].duplicated().any():
        raise PreflightBlocked("P2 comparison key is not one-to-one")

    artifact_specs = config.get("artifacts")
    if not isinstance(artifact_specs, list):
        raise PreflightBlocked("P2 artifact configuration invalid")
    label_columns = {
        str(spec.get("role")): str(spec.get("label_col", ""))
        for spec in artifact_specs
        if isinstance(spec, Mapping)
    }
    _unique_required_columns(component, {label_columns.get(component_role, "")})

    try:
        base = component.set_index("episode_key", drop=False)
        aligned_labels = {
            component_role: prepared[component_role].set_index("episode_key", drop=False).loc[
                base.index, label_columns[component_role]
            ]
        }
    except (ValueError, KeyError, TypeError) as exc:
        raise _component_block("EPISODE_KEY_MISSING_OR_INVALID", "KEY_ALIGNMENT") from exc

    patient = base["patient_id"]
    all_rows = pd.Series(True, index=base.index)
    surgery_known = base["_v3_surgery_known"]
    complication_known = base["_v3_complication_known"]
    discharge_known = base["_v3_discharge_known"]
    readmission_known = base["_v3_readmission_known"]
    followup_observable = base["_v3_followup_observable"]
    technical_quarantine = base["_v3_technical_quarantine"]
    final_eligible = base["_v3_modeling_eligible"]

    excluded_surgery = ~surgery_known
    excluded_complication = surgery_known & ~complication_known
    excluded_discharge = surgery_known & complication_known & ~discharge_known
    excluded_readmission = (
        surgery_known & complication_known & discharge_known & ~readmission_known
    )
    excluded_unobservable = (
        surgery_known
        & complication_known
        & discharge_known
        & readmission_known
        & ~followup_observable
    )
    flow_masks = {
        "initial_canonical_episodes": all_rows,
        "technical_quarantine": technical_quarantine,
        "outcome_unresolved": ~technical_quarantine & base[OUTCOME_STATE].eq("outcome_unresolved"),
        "final_analysis_eligible": final_eligible,
    }
    cohort_flow = _episode_partition(
        flow_masks, patient=patient, min_cell_count=min_cell_count
    )

    surgery_groups = _episode_partition(
        {
            "DG_PPG": base["_v3_surgery_group"].eq("DG_PPG"),
            "TG_PG": base["_v3_surgery_group"].eq("TG_PG"),
            "missing": base["_v3_surgery_missing"],
            "excluded_unmapped": base["_v3_surgery_unmapped"],
        },
        patient=patient,
        min_cell_count=min_cell_count,
    )
    component_missingness = _episode_partition(
        {
            "complication_missing": base["_v3_complication_missing"],
            "complication_unmapped": base["_v3_complication_unmapped"],
            "complication_unresolved": base["_v3_complication_unresolved"],
            "early_cx_missing": base["_v3_early_cx_missing"],
            "early_cx_invalid": base["_v3_early_cx_invalid"],
            "complication_presence_bridge": base["_v3_complication_presence_bridge"],
            "complication_conflict": base["_v3_complication_conflict"],
            "discharge_missing": base["_v3_discharge_missing"],
            "discharge_invalid": base["_v3_discharge_invalid"],
            "readmission_missing": base["_v3_readmission_missing"],
            "readmission_invalid": base["_v3_readmission_invalid"],
            "readmission_unresolved": base["_v3_readmission_unresolved"],
            "readmission_conflict": base["_v3_readmission_conflict"],
            "readmission_chronology_invalid": base["_v3_readmission_chronology_invalid"],
        },
        patient=patient,
        min_cell_count=min_cell_count,
    )
    component_missingness["records_after_data_as_of"] = _episode_partition(
        {"records_after_data_as_of": base["_v3_records_after_data_as_of"]},
        patient=patient,
        min_cell_count=min_cell_count,
    )["records_after_data_as_of"]
    follow_up = _episode_partition(
        {
            "observable": followup_observable,
            "outcome_unobservable": ~followup_observable,
        },
        patient=patient,
        min_cell_count=min_cell_count,
    )
    outcome = _episode_partition(
        outcome_masks := {
            "success": ~technical_quarantine & base[OUTCOME_STATE].eq("success"),
            "failure": ~technical_quarantine & base[OUTCOME_STATE].eq("failure"),
            "outcome_unresolved": ~technical_quarantine & base[OUTCOME_STATE].eq("outcome_unresolved"),
            "cohort_exclusion": technical_quarantine,
        },
        patient=patient,
        min_cell_count=min_cell_count,
    )
    membership_terms: list[pd.Series] = []
    for mask in outcome_masks.values():
        nullable_membership = mask.map(
            lambda value: pd.NA if pd.isna(value) else int(bool(value))
        ).astype("Int8")
        if nullable_membership.isna().any():
            raise _component_block("COMPOSITE_PARTITION_MISMATCH", "COMPOSITE")
        membership_terms.append(nullable_membership.astype("int8"))
    membership = sum(membership_terms)
    if not membership.eq(1).all() or int(membership.sum()) != len(base):
        raise _component_block("COMPOSITE_PARTITION_MISMATCH", "COMPOSITE")

    complication_failure = final_eligible & base["_v3_failure_complication"]
    delayed_failure = final_eligible & base["_v3_failure_delayed_discharge"]
    readmission_failure = final_eligible & base["_v3_failure_readmission"]
    failure_reasons = _episode_partition(
        {
            "complication_grade_ii_or_higher": complication_failure,
            "delayed_discharge": delayed_failure,
            "readmission_within_30_days": readmission_failure,
        },
        patient=patient,
        min_cell_count=min_cell_count,
    )
    combination_masks = {
        "success_no_failure": final_eligible & base[OUTPUT_LABEL].eq(1),
        "complication_only": complication_failure & ~delayed_failure & ~readmission_failure,
        "delayed_discharge_only": ~complication_failure & delayed_failure & ~readmission_failure,
        "readmission_only": ~complication_failure & ~delayed_failure & readmission_failure,
        "complication_and_delayed_discharge": (
            complication_failure & delayed_failure & ~readmission_failure
        ),
        "complication_and_readmission": (
            complication_failure & ~delayed_failure & readmission_failure
        ),
        "delayed_discharge_and_readmission": (
            ~complication_failure & delayed_failure & readmission_failure
        ),
        "all_three": complication_failure & delayed_failure & readmission_failure,
    }
    failure_combinations = _episode_partition(
        combination_masks, patient=patient, min_cell_count=min_cell_count
    )

    reconciliation = {
        role: _crosstab_report(
            recomputed=base[OUTPUT_LABEL],
            existing=aligned_labels[role],
            eligible=final_eligible,
            patient=patient,
            min_cell_count=min_cell_count,
        )
        for role in sorted(required_roles)
    }
    legacy_crosscheck: dict[str, Any] = {}

    per_patient = base.groupby("patient_id", sort=False)["episode_key"].nunique()
    repeated_patients = int(per_patient.gt(1).sum())
    repeated = _render_related_counts(
        {
            "all_patients": int(per_patient.size),
            "patients_with_multiple_episodes": repeated_patients,
        },
        min_cell_count,
    )
    reconciliation_status = (
        "BLOCKED"
        if bool(base["_v3_records_after_data_as_of"].any())
        else "PASS"
    )

    return {
        "report_version": REPORT_VERSION,
        "mode": "aggregate_only",
        "reconciliation_status": reconciliation_status,
        "privacy": {
            "small_cell_threshold_patients": min_cell_count,
            "small_cells_rendered_as": "SUPPRESSED",
            "secondary_partition_suppression": True,
        },
        "definition": {
            "sfd_used": False,
            "no_complication_grade_ii_or_higher": True,
            "DG_PPG_discharge_by_POD": 5,
            "TG_PG_discharge_by_POD": 7,
            "no_readmission_within_days": 30,
            "reconciliation_population": "modeling_eligible_resolved_only",
            "legacy_label_role": "V2_LIKELY_diagnostic_only",
            "pre_filter_exploratory": {
                "status": "PRE_FILTER_EXPLORATORY",
                "source_candidate_rows": expected,
                "technical_quarantine_count": cohort.get(
                    "pre_filter_exploratory_technical_quarantine_count"
                ),
                "canonical": False,
            },
            "observation_unit": "episode",
            "split_unit": "patient",
        },
        "cohort_audit": render_cohort_audit(cohort_audit, min_cell_count=min_cell_count),
        "cohort_flow": cohort_flow,
        "surgery_groups": surgery_groups,
        "component_missingness": component_missingness,
        "follow_up": follow_up,
        "v3_recomputed_outcome": outcome,
        "label_reconciliation": reconciliation,
        "legacy_label_crosscheck": legacy_crosscheck,
        "failure_reasons": failure_reasons,
        "failure_combinations": failure_combinations,
        "repeated_patients": repeated,
        "artifact_dependency": {
            "required_artifact_roles": sorted(required_roles),
            "loaded_roles": sorted(required_roles),
            "static_text_loaded": False,
            "static_text_deserialized": False,
            "static_text_integrity_status": "NOT_CHECKED_NOT_REQUIRED_FOR_P2",
            "role_status": {
                role: (
                    "LOADED_REQUIRED_FOR_P2"
                    if role in required_roles
                    else "NOT_CHECKED_NOT_REQUIRED_FOR_P2"
                )
                for role in sorted(ARTIFACT_ROLES)
            },
        },
        "preflight_run": False,
        "fold_generated": False,
        "training_run": False,
        "training_ready": False,
    }


def build_reconciliation_report(
    frames: Mapping[str, pd.DataFrame], *, config: Mapping[str, Any]
) -> dict[str, Any]:
    """Public boundary converting unanticipated pandas ValueError safely."""
    try:
        return _build_reconciliation_report(frames, config=config)
    except ComponentReconciliationBlocked:
        raise
    except ValueError as exc:
        raise _component_block(
            "UNMAPPED_COMPONENT_VALUE_ERROR", "COMPONENT_RECONCILIATION"
        ) from exc
