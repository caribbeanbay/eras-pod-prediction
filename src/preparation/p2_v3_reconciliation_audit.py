"""Researcher-invoked P2 canonical cohort and Version 3 reconciliation CLI."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import secrets
import stat
import sys
import tomllib
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence, TextIO

import pandas as pd

from p1_preflight import (
    AggregateReporter,
    PreflightBlocked,
    data_as_of_end_exclusive,
    validate_development_input,
    validate_development_paths,
    validate_hospital_timezone,
    _parse_datetime,
)
import p1_preflight_audit as p1_audit
from p2_v3_reconciliation import (
    ARTIFACT_ROLES,
    ComponentReconciliationBlocked,
    DERIVED_READMISSION_MODE,
    EXPECTED_P2_EPISODES,
    FAILURE_COMBINATIONS,
    MIN_P2_CELL_COUNT,
    OUTPUT_LABEL,
    build_reconciliation_report,
    build_component_failure_diagnostic,
    prepare_canonical_cohort,
    render_cohort_audit,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_ROOT = (PROJECT_ROOT / "configs").absolute()
P2_OUTPUT_ROOT = (
    PROJECT_ROOT / "data" / "processed" / ".p2_v3_reconciliation"
).absolute()
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "p2_v3_reconciliation.toml"
DEFAULT_OUTPUT = P2_OUTPUT_ROOT / "p2_v3_reconciliation_2512.json"
DEFAULT_DATA_AS_OF_OUTPUT = P2_OUTPUT_ROOT / "p2_data_as_of_provenance_2512.json"
DEFAULT_COMPONENT_FAILURE_OUTPUT = P2_OUTPUT_ROOT / "p2_component_reconciliation_failure_2512.json"
SHA256_PATTERN = re.compile(r"[0-9a-fA-F]{64}")
ALLOWED_READMISSION_MODES = frozenset(
    {"canonical_discharge_date", DERIVED_READMISSION_MODE}
)
DERIVED_READMISSION_INDICATOR_COLUMN = "readmit_30d"
DERIVED_READMISSION_DATE_COLUMN = "readmit_date"
DERIVED_READMISSION_SOURCE_ROLE = "stage12"
DERIVED_READMISSION_PRODUCER_PATH = (
    "notebooks/DB/04_extract_stage12_vars_2512.ipynb"
)
DERIVED_READMISSION_PRODUCER_SOURCE_SHA256 = (
    "3f545c3cdc6ff8b31a86b082a227849cf51b65286b555db9a34e37cc0d164ca0"
)
DERIVED_READMISSION_PRODUCER_SOURCE_CELL_COUNT = 33
DERIVED_READMISSION_LOGIC_VERSION = (
    "billing_inpatient_episode_start_day_1_30_v1"
)
NORMAL_RECONCILIATION_STAGES = frozenset({
    "MANIFEST_VALIDATE", "ARTIFACT_PATH_RESOLVE", "SHA_VERIFY",
    "ARTIFACT_LOAD", "SCHEMA_VALIDATE", "KEY_AND_CARDINALITY",
    "COMPONENT_RECONCILIATION", "V3_RECOMPUTE", "PRIVACY_VALIDATE",
    "REPORT_SERIALIZE", "REPORT_WRITE",
})
DEFAULT_SEMANTIC_MANIFEST = PROJECT_ROOT / "data/processed/.p1_schema_manifest/p1_schema_manifest_2512.json"

# Explicit, /tmp-confined subprocess integration hook. It cannot target project data.
_SYNTHETIC_CLI_ROOT_RAW = os.environ.get("P2_SYNTHETIC_CLI_TEST_ROOT")
if _SYNTHETIC_CLI_ROOT_RAW:
    _synthetic_cli_root = Path(_SYNTHETIC_CLI_ROOT_RAW).resolve(strict=True)
    _system_tmp = Path(tempfile.gettempdir()).resolve(strict=True)
    try:
        _synthetic_cli_root.relative_to(_system_tmp)
    except ValueError as exc:
        raise RuntimeError("synthetic CLI root must be under system temp") from exc
    if _synthetic_cli_root.is_symlink() or not _synthetic_cli_root.is_dir():
        raise RuntimeError("synthetic CLI root invalid")
    CONFIG_ROOT = (_synthetic_cli_root / "configs").absolute()
    P2_OUTPUT_ROOT = (_synthetic_cli_root / "processed" / ".p2_v3_reconciliation").absolute()
    DEFAULT_OUTPUT = P2_OUTPUT_ROOT / "p2_v3_reconciliation_2512.json"
    DEFAULT_DATA_AS_OF_OUTPUT = P2_OUTPUT_ROOT / "p2_data_as_of_provenance_2512.json"
    DEFAULT_COMPONENT_FAILURE_OUTPUT = P2_OUTPUT_ROOT / "p2_component_reconciliation_failure_2512.json"
    DEFAULT_SEMANTIC_MANIFEST = _synthetic_cli_root / "manifest.json"
    p1_audit.TRUSTED_INPUT_ROOT = (_synthetic_cli_root / "processed").absolute()
EARLY_CX_COLUMN = "D_Early Cx 발생 유무"
CD_COLUMN = "D_가장 높은 C-D Grade"
READMISSION_FLAG_COLUMN = "D_퇴원 후 Readmission 여부"
READMISSION_DATE_COLUMN = "D_Readmission Date"
DISCHARGE_COLUMN = "퇴원일"
READMIT_30D_COLUMN = "readmit_30d"
RAW_SURGERY_COLUMN = "B_Type of operations(1)"
GROUP_SURGERY_COLUMN = "surgery_type"
SEMANTIC_EVIDENCE_COLUMNS = (
    EARLY_CX_COLUMN, CD_COLUMN, READMISSION_FLAG_COLUMN,
    READMISSION_DATE_COLUMN, DISCHARGE_COLUMN, READMIT_30D_COLUMN,
)
SEMANTIC_EVIDENCE_REQUIRED_COLUMNS = ("환자번호", "수술일", *SEMANTIC_EVIDENCE_COLUMNS)
DATA_AS_OF_AUDIT_COLUMNS = (
    "수술일", DISCHARGE_COLUMN, READMISSION_FLAG_COLUMN, READMISSION_DATE_COLUMN,
)
PROVENANCE_DATE_KEYS = frozenset(
    {"data_as_of", "freeze_date", "snapshot_date", "extraction_snapshot_date", "db_snapshot_date"}
)


class ProvenanceAuditBlocked(PreflightBlocked):
    def __init__(self, stage: str, blocker_code: str, status: str = "BLOCKED_INTERNAL"):
        super().__init__(blocker_code)
        self.stage = stage
        self.blocker_code = blocker_code
        self.status = status


class ReconciliationAuditBlocked(PreflightBlocked):
    """PHI-safe normal reconciliation failure with an explicit pipeline stage."""

    def __init__(
        self,
        failure_stage: str,
        blocker_code: str,
        *,
        artifact_role: str = "NONE",
        exception_type: str = "PreflightBlocked",
        failure_substage: str = "NONE",
        diagnostic: Mapping[str, Any] | None = None,
        diagnostic_status: str | None = None,
    ) -> None:
        super().__init__(blocker_code)
        self.failure_stage = failure_stage
        self.blocker_code = blocker_code
        self.artifact_role = artifact_role
        self.exception_type = exception_type
        self.failure_substage = failure_substage
        self.diagnostic = diagnostic
        self.diagnostic_status = diagnostic_status


def _surgery_contract_evidence(frame: Any) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for column, encoding in (
        (RAW_SURGERY_COLUMN, "raw_integer_code"),
        (GROUP_SURGERY_COLUMN, "canonical_group_label"),
    ):
        present = column in frame.columns
        item: dict[str, Any] = {"present": present, "dtype": str(frame[column].dtype) if present else None}
        if present and encoding == "raw_integer_code":
            text = frame[column].astype("string").str.strip()
            missing = frame[column].isna() | text.fillna("").eq("")
            numeric = pd.to_numeric(text, errors="coerce")
            integer = numeric.notna() & numeric.mod(1).eq(0)
            values = numeric.where(integer).astype("Int64")
            counts = {f"code_{value}": int(values.eq(value).sum()) for value in (1, 2, 3, 4)}
            counts["missing"] = int(missing.sum())
            counts["non_integer"] = int((~missing & ~integer).sum())
            counts["unmapped"] = int((integer & ~values.isin([1,2,3,4])).sum())
            item["whitelisted_counts"] = _safe_related_counts(counts)
        elif present:
            text = frame[column].astype("string").str.strip()
            counts = {
                "DG_PPG": int(text.eq("DG_PPG").sum()),
                "TG_PG": int(text.eq("TG_PG").sum()),
                "missing": int(frame[column].isna().sum()),
                "non_integer": 0,
                "unmapped": int((frame[column].notna() & ~text.isin(["DG_PPG", "TG_PG"])).sum()),
            }
            item["whitelisted_counts"] = _safe_related_counts(counts)
        result[encoding] = item
    return result
REPORT_ROOT_KEYS = frozenset(
    {
        "report_version",
        "mode",
        "reconciliation_status",
        "privacy",
        "definition",
        "cohort_audit",
        "cohort_flow",
        "surgery_groups",
        "component_missingness",
        "follow_up",
        "v3_recomputed_outcome",
        "label_reconciliation",
        "legacy_label_crosscheck",
        "failure_reasons",
        "failure_combinations",
        "repeated_patients",
        "artifact_dependency",
        "preflight_run",
        "fold_generated",
        "training_run",
        "training_ready",
    }
)
EXPECTED_CONFIG_KEYS = frozenset(
    {"privacy", "integrity", "cohort", "artifacts", "version3"}
)


def semantic_blockers(config: Mapping[str, Any]) -> list[str]:
    """Return only non-sensitive names of unconfirmed semantic fields."""
    cohort = _mapping(config.get("cohort"))
    version3 = _mapping(config.get("version3"))
    complication = _mapping(version3.get("complication"))
    surgery = _mapping(version3.get("surgery"))
    discharge = _mapping(version3.get("discharge"))
    readmission = _mapping(version3.get("readmission"))
    blocked: list[str] = []
    def require(condition: bool, field: str) -> None:
        if not condition:
            blocked.append(field)
    require(cohort.get("component_source_role") == "stage12", "cohort.component_source_role")
    require(cohort.get("component_source_confirmed") is True, "cohort.component_source_confirmed")
    require(cohort.get("expected_source_candidate_row_count") == EXPECTED_P2_EPISODES, "cohort.expected_source_candidate_row_count")
    require(version3.get("data_as_of_confirmed") is True and _nonempty(version3.get("data_as_of")), "version3.data_as_of")
    if _nonempty(version3.get("data_as_of")):
        try:
            data_as_of_end_exclusive(version3.get("data_as_of"), hospital_timezone=str(version3.get("hospital_timezone", "")))
        except PreflightBlocked:
            require(False, "version3.data_as_of")
    require(complication.get("semantics_confirmed") is True, "version3.complication.semantics_confirmed")
    require(complication.get("mapping_confirmed") is True, "version3.complication.mapping_confirmed")
    require(_nonempty(complication.get("early_cx_column")), "version3.complication.early_cx_column")
    require(
        complication.get("presence_assisted_bridge_enabled") is True
        and complication.get("presence_assisted_bridge_confirmed") is True,
        "version3.complication.presence_assisted_bridge_confirmed",
    )
    require(complication.get("grade_below_ii_values") == ["1"] and complication.get("grade_ii_or_higher_values") == ["2", "3", "4", "5", "6", "7"], "version3.complication.mapping")
    policy = complication.get("missing_grade_policy")
    require(policy in {"unresolved", "no_recorded_complication"}, "version3.complication.missing_grade_policy")
    require(complication.get("missing_grade_policy_confirmed") is True, "version3.complication.missing_grade_policy_confirmed")
    if policy == "no_recorded_complication":
        require(complication.get("missing_grade_means_no_complication") is True and complication.get("missing_grade_semantics_confirmed") is True, "version3.complication.missing_grade_researcher_confirmation")
    require(surgery.get("mapping_confirmed") is True, "version3.surgery.mapping_confirmed")
    require(
        _nonempty(surgery.get("column"))
        and surgery.get("encoding") in {"raw_integer_code", "canonical_group_label"},
        "version3.surgery.column_encoding",
    )
    require(discharge.get("semantics_confirmed") is True, "version3.discharge.semantics_confirmed")
    require(readmission.get("semantics_confirmed") is True, "version3.readmission.semantics_confirmed")
    readmission_mode = readmission.get("mode")
    require(
        readmission_mode in ALLOWED_READMISSION_MODES,
        "version3.readmission.mode",
    )
    if readmission_mode == "canonical_discharge_date":
        require(
            readmission.get("canonical_source_fields_confirmed") is True
            and readmission.get("legacy_readmit_30d_forbidden") is True
            and readmission.get("indicator_column") != READMIT_30D_COLUMN,
            "version3.readmission.canonical_source_fields_confirmed",
        )
        require(
            readmission.get("indicator_zero_missing_date_policy_confirmed")
            is True,
            "version3.readmission.indicator_zero_missing_date_policy_confirmed",
        )
        require(
            readmission.get("readmission_date_first_event_confirmed") is True,
            "version3.readmission.readmission_date_first_event_confirmed",
        )
    elif readmission_mode == DERIVED_READMISSION_MODE:
        require(
            readmission.get("indicator_column")
            == DERIVED_READMISSION_INDICATOR_COLUMN
            and readmission.get("readmission_date_column")
            == DERIVED_READMISSION_DATE_COLUMN
            and readmission.get("derived_source_fields_confirmed") is True
            and readmission.get("legacy_fallback_forbidden") is True,
            "version3.readmission.derived_source_fields_confirmed",
        )
        require(
            readmission.get("derived_source_role")
            == DERIVED_READMISSION_SOURCE_ROLE
            and readmission.get("producer_path")
            == DERIVED_READMISSION_PRODUCER_PATH
            and readmission.get("producer_source_only_sha256")
            == DERIVED_READMISSION_PRODUCER_SOURCE_SHA256
            and readmission.get("producer_source_cell_count")
            == DERIVED_READMISSION_PRODUCER_SOURCE_CELL_COUNT
            and readmission.get("producer_logic_version")
            == DERIVED_READMISSION_LOGIC_VERSION
            and readmission.get("producer_lineage_confirmed") is True,
            "version3.readmission.derived_producer_lineage",
        )
    require(readmission.get("anchor") == "index_discharge" and readmission.get("anchor_confirmed") is True, "version3.readmission.anchor")
    require(readmission.get("window_days") == 30 and readmission.get("window_confirmed") is True, "version3.readmission.window_days")
    require(_nonempty(readmission.get("capture_scope")) and readmission.get("capture_scope_confirmed") is True, "version3.readmission.capture_scope")
    require(isinstance(readmission.get("capture_complete_within_scope"), bool) and readmission.get("capture_completeness_confirmed") is True, "version3.readmission.capture_completeness")
    require(isinstance(readmission.get("external_hospital_capture"), bool) and readmission.get("external_hospital_noncapture_confirmed") is True, "version3.readmission.external_hospital_capture")
    return sorted(set(blocked))


def validate_semantics(config: Mapping[str, Any]) -> None:
    if semantic_blockers(config):
        raise PreflightBlocked("BLOCKED_SEMANTICS")


def data_as_of_provenance_blockers(config: Mapping[str, Any]) -> list[str]:
    """Validate provenance-audit prerequisites without requiring data_as_of itself."""
    blocked = set(semantic_blockers(config))
    blocked.discard("version3.data_as_of")
    privacy = _mapping(config.get("privacy"))
    cohort = _mapping(config.get("cohort"))
    version3 = _mapping(config.get("version3"))
    discharge = _mapping(version3.get("discharge"))
    readmission = _mapping(version3.get("readmission"))
    if not _strict_int(privacy.get("min_cell_count")) or int(privacy.get("min_cell_count", 0)) < MIN_P2_CELL_COUNT:
        blocked.add("privacy.min_cell_count")
    if not _nonempty(cohort.get("patient_col")) or not _nonempty(cohort.get("surgery_date_col")):
        blocked.add("cohort.episode_columns")
    if not _nonempty(version3.get("hospital_timezone")):
        blocked.add("version3.hospital_timezone")
    if discharge.get("column") != DISCHARGE_COLUMN:
        blocked.add("version3.discharge.column")
    if readmission.get("indicator_column") != READMISSION_FLAG_COLUMN:
        blocked.add("version3.readmission.indicator_column")
    if readmission.get("readmission_date_column") != READMISSION_DATE_COLUMN:
        blocked.add("version3.readmission.readmission_date_column")
    try:
        specs = _artifact_specs(config)
        if not _nonempty(specs["stage12"].get("path")):
            blocked.add("artifacts.stage12.path")
    except PreflightBlocked:
        blocked.add("artifacts")
    supplied = version3.get("data_as_of")
    if _nonempty(supplied):
        try:
            data_as_of_end_exclusive(
                supplied, hospital_timezone=str(version3.get("hospital_timezone", ""))
            )
        except PreflightBlocked:
            blocked.add("version3.data_as_of")
    return sorted(blocked)


def _semantic_category(values: Any, *, valid: set[str], grouped: bool = False):
    def normalized(value: object) -> str | None:
        if pd.isna(value):
            return None
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped:
                return None
            try:
                numeric = float(stripped)
                return str(int(numeric)) if numeric.is_integer() else stripped
            except ValueError:
                return stripped
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            numeric = float(value)
            return str(int(numeric)) if numeric.is_integer() else str(value)
        return str(value)
    rendered = values.map(normalized).astype("string")
    if grouped:
        return rendered.map(lambda value: "missing" if pd.isna(value) or value == "" else ("1" if value == "1" else ("2_7" if value in {"2","3","4","5","6","7"} else "invalid")))
    return rendered.map(lambda value: "missing" if pd.isna(value) or value == "" else (value if value in valid else "invalid"))


def _safe_related_counts(counts: Mapping[str, int], threshold: int = MIN_P2_CELL_COUNT) -> dict[str, int | str]:
    if any(0 < int(value) < threshold for value in counts.values()):
        return {key: "SUPPRESSED" for key in counts}
    return {key: int(value) for key, value in counts.items()}


def _raw_missing(values: pd.Series) -> pd.Series:
    return values.isna() | values.astype("string").str.strip().fillna("").eq("")


def _aggregate_date_range(parsed: pd.Series) -> dict[str, str | None]:
    valid = parsed.dropna()
    return {
        "minimum": valid.min().strftime("%Y-%m-%d") if len(valid) else None,
        "maximum": valid.max().strftime("%Y-%m-%d") if len(valid) else None,
    }


def build_data_as_of_provenance_audit(
    frame: pd.DataFrame, *, provenance_candidates: Sequence[Mapping[str, str]] = ()
) -> dict[str, Any]:
    """Return non-identifying date/readmission aggregates only."""
    if frame.columns.duplicated().any() or set(frame.columns) != set(DATA_AS_OF_AUDIT_COLUMNS):
        raise PreflightBlocked("data_as_of audit columns missing or ambiguous")
    parsed: dict[str, pd.Series] = {}
    failures: dict[str, int] = {}
    ranges: dict[str, dict[str, str | None]] = {}
    for public_name, column in (
        ("surgery_date", "수술일"),
        ("discharge_date", DISCHARGE_COLUMN),
        ("readmission_date", READMISSION_DATE_COLUMN),
    ):
        values, _, _, _ = _parse_datetime(frame[column], hospital_timezone="Asia/Seoul")
        parsed[public_name] = values.dt.normalize()
        failures[public_name] = int((~_raw_missing(frame[column]) & values.isna()).sum())
        ranges[public_name] = _aggregate_date_range(parsed[public_name])

    discharge_before_surgery = (
        parsed["discharge_date"].notna()
        & parsed["surgery_date"].notna()
        & parsed["discharge_date"].lt(parsed["surgery_date"])
    )
    delta = (parsed["readmission_date"] - parsed["discharge_date"]).dt.days
    chronology_invalid = delta.notna() & delta.le(0)
    within_30 = delta.between(1, 30, inclusive="both")
    day_31_plus = delta.ge(31)
    interval_known = chronology_invalid | within_30 | day_31_plus
    intervals = _safe_related_counts(
        {
            "chronology_invalid_before_or_same_day": int(chronology_invalid.sum()),
            "days_1_to_30": int(within_30.sum()),
            "days_31_or_more": int(day_31_plus.sum()),
            "missing_or_invalid": int((~interval_known).sum()),
        }
    )

    indicator = _semantic_category(frame[READMISSION_FLAG_COLUMN], valid={"0", "1"})
    raw_date_present = ~_raw_missing(frame[READMISSION_DATE_COLUMN])
    cross = {
        f"indicator_{indicator_value}__date_{presence}": int(
            ((indicator == indicator_value) & (raw_date_present == (presence == "present"))).sum()
        )
        for indicator_value in ("0", "1", "missing", "invalid")
        for presence in ("present", "missing")
    }
    conflict = (indicator.eq("0") & within_30) | (indicator.eq("1") & day_31_plus)
    candidates = [
        {"date": str(item["date"]), "source": str(item["source"]), "key": str(item["key"])}
        for item in provenance_candidates
        if set(item) == {"date", "source", "key"}
        and re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(item["date"]))
        and str(item["date"]) != "2025-12-31"
    ]
    unique_dates = sorted({item["date"] for item in candidates})
    status = "FOUND_UNCONFIRMED" if len(unique_dates) == 1 else ("AMBIGUOUS" if len(unique_dates) > 1 else "NOT_FOUND")
    return {
        "report_version": "p2_data_as_of_provenance_v1",
        "audit_status": "COMPLETE",
        "privacy_status": "PASS",
        "data_as_of_status": status,
        "official_candidate": unique_dates[0] if status == "FOUND_UNCONFIRMED" else None,
        "provenance": candidates if status != "NOT_FOUND" else [],
        "automatic_inference": {
            "maximum_observed_date_used": False,
            "file_mtime_used": False,
            "surgery_cohort_end_used": False,
        },
        "date_parsing_failure_counts": _safe_related_counts(failures),
        "date_ranges": ranges,
        "chronology": {
            "discharge_before_surgery_count": _safe_related_counts(
                {"count": int(discharge_before_surgery.sum())}
            )["count"],
            "readmission_intervals": intervals,
        },
        "readmission_consistency": {
            "indicator_by_date_presence": _safe_related_counts(cross),
            "indicator_date_conflict_count": _safe_related_counts(
                {"count": int(conflict.sum())}
            )["count"],
        },
        "direct_identifiers_rendered": False,
        "row_level_output": False,
        "p2_ready": False,
        "fold_generated": False,
        "training_run": False,
        "model_evaluation_run": False,
    }


def _manifest_provenance_candidates(manifest: Mapping[str, Any]) -> list[dict[str, str]]:
    found: list[dict[str, str]] = []
    def visit(value: object, path: tuple[str, ...] = ()) -> None:
        if isinstance(value, Mapping):
            for key, child in value.items():
                name = str(key)
                if name.casefold() in PROVENANCE_DATE_KEYS and isinstance(child, str):
                    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", child):
                        found.append({"date": child, "source": "sanitized_manifest", "key": ".".join((*path, name))})
                visit(child, (*path, name))
        elif isinstance(value, list):
            for child in value:
                visit(child, path)
    visit(manifest)
    return found


def _file_provenance_candidates(paths: Sequence[Path]) -> list[dict[str, str]]:
    found: list[dict[str, str]] = []
    pattern = re.compile(
        r"(?i)\b(data_as_of|freeze_date|snapshot_date|extraction_snapshot_date|db_snapshot_date)\b['\"]?\s*[:=]\s*['\"]?(\d{4}-\d{2}-\d{2})"
    )
    for raw_path in paths:
        path = raw_path.resolve(strict=True)
        if path.suffix.lower() not in {".sql", ".log", ".json", ".toml", ".py"}:
            raise PreflightBlocked("provenance source type invalid")
        if path.stat().st_size > 10 * 1024 * 1024:
            raise PreflightBlocked("provenance source too large")
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            raise PreflightBlocked("provenance source could not be read") from exc
        try:
            source = str(path.relative_to(PROJECT_ROOT))
        except ValueError:
            source = path.name
        for match in pattern.finditer(text):
            found.append({"date": match.group(2), "source": source, "key": match.group(1).casefold()})
    return found


def _select_semantic_public_level(
    levels: Sequence[Mapping[str, int]], *, expected_total: int
) -> dict[str, Any]:
    """Publish exactly one predefined level; metadata is never treated as counts."""
    for number, raw_counts in enumerate(levels, start=1):
        counts = {str(key): int(value) for key, value in raw_counts.items()}
        if any(value < 0 for value in counts.values()) or sum(counts.values()) != expected_total:
            raise PreflightBlocked("semantic evidence hierarchy invariant failed")
        if all(value == 0 or value >= MIN_P2_CELL_COUNT for value in counts.values()):
            return {"selected_public_level": number, "published_counts": counts}
    raise PreflightBlocked("semantic evidence has no safe public level")


def build_semantic_evidence(
    frame: Any, *, config: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Build aggregate-only codebook evidence; never return rows or identifiers."""
    expected_columns = set(SEMANTIC_EVIDENCE_COLUMNS)
    if config is not None:
        surgery = _mapping(_mapping(config.get("version3")).get("surgery"))
        expected_columns = set(SEMANTIC_EVIDENCE_REQUIRED_COLUMNS)
        expected_columns.add(str(surgery.get("column", "")))
        expected_columns.update(
            column for column in (RAW_SURGERY_COLUMN, GROUP_SURGERY_COLUMN)
            if column in frame.columns
        )
    if frame.columns.duplicated().any() or set(frame.columns) != expected_columns:
        raise PreflightBlocked("semantic evidence columns missing or ambiguous")
    cohort_audit = None
    surgery_evidence = _surgery_contract_evidence(frame) if config is not None else None
    if config is not None:
        frame, cohort_audit = prepare_canonical_cohort(frame, config=config)
        if not len(frame):
            return {
                "audit_status": "BLOCKED_COHORT_MAPPING",
                "privacy_status": "PASS",
                "evidence_release_status": "NOT_RELEASED",
                "semantic_status": "BLOCKED_COHORT_MAPPING",
                "p2_ready": False,
                "surgery_column_contract": surgery_evidence,
                "cohort_audit": render_cohort_audit(cohort_audit),
                "row_level_output": False,
            }
    early = _semantic_category(frame[EARLY_CX_COLUMN], valid={"0", "1"})
    cd = _semantic_category(frame[CD_COLUMN], valid=set(), grouped=True)
    cross_raw = {
        f"early_{early_value}__cd_{cd_value}": int(((early == early_value) & (cd == cd_value)).sum())
        for early_value in ("0", "1", "missing", "invalid")
        for cd_value in ("missing", "1", "2_7", "invalid")
    }
    _ = cross_raw  # detailed 16-way cells remain internal only
    direct_below = early.ne("0") & cd.eq("1")
    direct_high = early.ne("0") & cd.eq("2_7")
    bridge_no = early.eq("0") & cd.eq("missing")
    known_grade_unknown = early.eq("1") & cd.eq("missing")
    conflict = early.eq("0") & cd.isin(["1", "2_7"])
    assigned = direct_below | direct_high | bridge_no | known_grade_unknown | conflict
    early_level1 = {
        "direct_below_II": int(direct_below.sum()),
        "direct_II_or_higher": int(direct_high.sum()),
        "presence_bridge_no_complication": int(bridge_no.sum()),
        "known_complication_grade_unknown": int(known_grade_unknown.sum()),
        "cross_source_conflict": int(conflict.sum()),
        "both_unavailable_or_invalid": int((~assigned).sum()),
    }
    early_levels = (
        early_level1,
        {
            "direct_grade_resolved": early_level1["direct_below_II"] + early_level1["direct_II_or_higher"],
            "presence_bridge_resolved": early_level1["presence_bridge_no_complication"],
            "unresolved_or_conflict": early_level1["known_complication_grade_unknown"] + early_level1["cross_source_conflict"] + early_level1["both_unavailable_or_invalid"],
        },
        {
            "complication_component_resolved": early_level1["direct_below_II"] + early_level1["direct_II_or_higher"] + early_level1["presence_bridge_no_complication"],
            "complication_component_unresolved": early_level1["known_complication_grade_unknown"] + early_level1["cross_source_conflict"] + early_level1["both_unavailable_or_invalid"],
        },
        {"complication_population_total": len(frame)},
    )
    early_public = _select_semantic_public_level(early_levels, expected_total=len(frame))

    flag = _semantic_category(frame[READMISSION_FLAG_COLUMN], valid={"0", "1"})
    current = _semantic_category(frame[READMIT_30D_COLUMN], valid={"0", "1"})
    discharge, _, _, _ = _parse_datetime(frame[DISCHARGE_COLUMN], hospital_timezone="Asia/Seoul")
    readmit_date, _, _, _ = _parse_datetime(frame[READMISSION_DATE_COLUMN], hospital_timezone="Asia/Seoul")
    delta = (readmit_date.dt.normalize() - discharge.dt.normalize()).dt.days
    candidate = pd.Series("unresolved", index=frame.index, dtype="string")
    readmission_contract = (
        _mapping(_mapping(config.get("version3")).get("readmission"))
        if config is not None else {}
    )
    zero_missing_confirmed = config is None or (
        readmission_contract.get("indicator_zero_missing_date_means_no_readmission") is True
        and readmission_contract.get("indicator_zero_missing_date_policy_confirmed") is True
    )
    first_date_confirmed = config is None or (
        readmission_contract.get("readmission_date_is_first_post_discharge") is True
        and readmission_contract.get("readmission_date_first_event_confirmed") is True
    )
    if zero_missing_confirmed:
        candidate.loc[flag.eq("0") & readmit_date.isna() & discharge.notna()] = "0"
    valid_flag_one = flag.eq("1") & discharge.notna() & readmit_date.notna() & delta.gt(0)
    candidate.loc[valid_flag_one & delta.le(30)] = "1"
    candidate.loc[valid_flag_one & delta.gt(30) & first_date_confirmed] = "0"
    readmit_raw = {
        f"candidate_{candidate_value}__current_{current_value}": int(((candidate == candidate_value) & (current == current_value)).sum())
        for candidate_value in ("0", "1", "unresolved")
        for current_value in ("0", "1", "missing", "invalid")
    }
    _ = readmit_raw  # detailed 12-way cells remain internal only
    agree_no = candidate.eq("0") & current.eq("0")
    agree_yes = candidate.eq("1") & current.eq("1")
    indicator_no_derived_yes = candidate.eq("1") & current.eq("0")
    indicator_yes_derived_no = candidate.eq("0") & current.eq("1")
    readmit_assigned = agree_no | agree_yes | indicator_no_derived_yes | indicator_yes_derived_no
    readmit_level1 = {
        "agree_no_readmission": int(agree_no.sum()),
        "agree_readmission": int(agree_yes.sum()),
        "indicator_no_derived_yes": int(indicator_no_derived_yes.sum()),
        "indicator_yes_derived_no": int(indicator_yes_derived_no.sum()),
        "not_comparable_or_invalid": int((~readmit_assigned).sum()),
    }
    readmit_levels = (
        readmit_level1,
        {
            "agreement": readmit_level1["agree_no_readmission"] + readmit_level1["agree_readmission"],
            "mismatch": readmit_level1["indicator_no_derived_yes"] + readmit_level1["indicator_yes_derived_no"],
            "not_comparable": readmit_level1["not_comparable_or_invalid"],
        },
        {
            "rule_supported": readmit_level1["agree_no_readmission"] + readmit_level1["agree_readmission"],
            "exception_or_unresolved": readmit_level1["indicator_no_derived_yes"] + readmit_level1["indicator_yes_derived_no"] + readmit_level1["not_comparable_or_invalid"],
        },
        {"readmission_population_total": len(frame)},
    )
    readmit_public = _select_semantic_public_level(readmit_levels, expected_total=len(frame))
    selected = (early_public["selected_public_level"], readmit_public["selected_public_level"])
    if selected == (4, 4):
        release_status, semantic_status = "TOTAL_ONLY", "BLOCKED_PRIVACY_LIMITED"
    elif 4 in selected:
        release_status, semantic_status = "PARTIAL", "BLOCKED_PRIVACY_LIMITED"
    else:
        release_status, semantic_status = "RELEASED", "BLOCKED_PENDING_CONFIRMATION"
    report = {
        "audit_status": "COMPLETE",
        "privacy_status": "PASS",
        "evidence_release_status": release_status,
        "semantic_status": semantic_status,
        "p2_ready": False,
        "privacy": {"min_cell_count": MIN_P2_CELL_COUNT, "positive_public_cells_at_least_threshold": True},
        "early_cx_cd": early_public,
        "readmission": readmit_public,
        "row_level_output": False,
    }
    if cohort_audit is not None:
        report["surgery_column_contract"] = surgery_evidence
        report["cohort_audit"] = render_cohort_audit(cohort_audit)
        report["population_role"] = "CANONICAL_ELIGIBLE_EPISODES"
        report["pre_filter_exploratory"] = {
            "status": "PRE_FILTER_EXPLORATORY",
            "source_candidate_rows": config["cohort"].get("expected_source_candidate_row_count"),
            "technical_quarantine_count": config["cohort"].get(
                "pre_filter_exploratory_technical_quarantine_count"
            ),
            "canonical": False,
        }
    return report


def run_semantic_evidence(config: Mapping[str, Any], manifest_path: Path) -> dict[str, Any]:
    """Researcher-invoked restricted load after sanitized schema/hash checks."""
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise PreflightBlocked("sanitized manifest could not be read") from exc
    artifacts = manifest.get("artifacts") if isinstance(manifest, Mapping) else None
    stage = artifacts.get("modality_stage12") if isinstance(artifacts, Mapping) else None
    if not isinstance(stage, Mapping) or stage.get("schema_status") != "LOADED":
        raise PreflightBlocked("sanitized manifest stage12 unavailable")
    columns = stage.get("columns")
    if not isinstance(columns, list):
        raise PreflightBlocked("sanitized manifest columns invalid")
    names = {str(item.get("name")) for item in columns if isinstance(item, Mapping)}
    missing_columns = sorted(set(SEMANTIC_EVIDENCE_REQUIRED_COLUMNS) - names)
    if missing_columns:
        raise PreflightBlocked("sanitized manifest semantic columns missing")
    raw_present = RAW_SURGERY_COLUMN in names
    group_present = GROUP_SURGERY_COLUMN in names
    if not raw_present and not group_present:
        raise PreflightBlocked("sanitized manifest surgery columns missing")
    surgery = _mapping(_mapping(config.get("version3")).get("surgery"))
    configured = (surgery.get("column"), surgery.get("encoding"))
    authoritative = (
        (RAW_SURGERY_COLUMN, "raw_integer_code") if raw_present
        else (GROUP_SURGERY_COLUMN, "canonical_group_label")
    )
    if configured != authoritative:
        raise PreflightBlocked("P2 surgery column encoding contract mismatch")
    expected_sha = stage.get("sha256")
    if not isinstance(expected_sha, str) or SHA256_PATTERN.fullmatch(expected_sha) is None:
        raise PreflightBlocked("sanitized manifest stage12 hash invalid")
    specs = _artifact_specs(config)
    raw = Path(str(specs["stage12"].get("path", "")))
    path = _resolve_path(raw)
    path = p1_audit.validate_trusted_input_path(path)
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise PreflightBlocked("stage12 integrity check failed") from exc
    if not secrets.compare_digest(digest.hexdigest().lower(), expected_sha.lower()):
        raise PreflightBlocked("stage12 integrity mismatch")
    load_columns = (*SEMANTIC_EVIDENCE_REQUIRED_COLUMNS, authoritative[0])
    if raw_present and group_present:
        load_columns = (*load_columns, GROUP_SURGERY_COLUMN)
    frame = p1_audit.load_table(path, expected_sha256=expected_sha, columns=load_columns)
    report = build_semantic_evidence(frame, config=config)
    report["source_evidence"] = {
        "source_role": "stage12", "sha256_match": True,
        "restricted_loader_used": True, "required_columns_present": True,
    }
    return report


def run_data_as_of_provenance_audit(
    config: Mapping[str, Any], manifest_path: Path, *, provenance_sources: Sequence[Path] = ()
) -> dict[str, Any]:
    """Restricted researcher-run audit; loads only four non-text clinical columns."""
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ProvenanceAuditBlocked("MANIFEST_READ", "MANIFEST_UNREADABLE", "BLOCKED_MANIFEST") from exc
    artifacts = manifest.get("artifacts") if isinstance(manifest, Mapping) else None
    stage = artifacts.get("modality_stage12") if isinstance(artifacts, Mapping) else None
    if not isinstance(stage, Mapping) or stage.get("schema_status") != "LOADED":
        raise ProvenanceAuditBlocked("MANIFEST_VALIDATE", "STAGE12_MANIFEST_UNAVAILABLE", "BLOCKED_MANIFEST")
    columns = stage.get("columns")
    names = {str(item.get("name")) for item in columns if isinstance(item, Mapping)} if isinstance(columns, list) else set()
    if not set(DATA_AS_OF_AUDIT_COLUMNS).issubset(names):
        raise ProvenanceAuditBlocked("MANIFEST_VALIDATE", "REQUIRED_COLUMNS_MISSING", "BLOCKED_MANIFEST")
    expected_sha = stage.get("sha256")
    if not isinstance(expected_sha, str) or SHA256_PATTERN.fullmatch(expected_sha) is None:
        raise ProvenanceAuditBlocked("MANIFEST_VALIDATE", "EXPECTED_SHA_INVALID", "BLOCKED_MANIFEST")
    try:
        specs = _artifact_specs(config)
        path = p1_audit.validate_trusted_input_path(
            _resolve_path(Path(str(specs["stage12"].get("path", ""))))
        )
    except (OSError, ValueError, PreflightBlocked) as exc:
        raise ProvenanceAuditBlocked("SHA_VERIFY", "STAGE12_PATH_INVALID") from exc
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise ProvenanceAuditBlocked("SHA_VERIFY", "STAGE12_INTEGRITY_READ_FAILED") from exc
    if not secrets.compare_digest(digest.hexdigest().lower(), expected_sha.lower()):
        raise ProvenanceAuditBlocked("SHA_VERIFY", "SHA256_MISMATCH", "BLOCKED_SHA_MISMATCH")
    try:
        candidates = _manifest_provenance_candidates(manifest)
        candidates.extend(_file_provenance_candidates(provenance_sources))
    except (OSError, UnicodeError, ValueError, PreflightBlocked) as exc:
        raise ProvenanceAuditBlocked("PROVENANCE_SCAN", "PROVENANCE_SOURCE_INVALID") from exc
    version3 = _mapping(config.get("version3"))
    if version3.get("data_as_of_confirmed") is True and isinstance(version3.get("data_as_of"), str):
        candidates.append({"date": version3["data_as_of"], "source": "configs/p2_v3_reconciliation.toml", "key": "version3.data_as_of"})
    try:
        frame = p1_audit.load_table(
            path, expected_sha256=expected_sha, columns=DATA_AS_OF_AUDIT_COLUMNS
        )
    except (OSError, ValueError, TypeError, PreflightBlocked) as exc:
        raise ProvenanceAuditBlocked("RESTRICTED_LOAD", "RESTRICTED_LOADER_FAILED", "BLOCKED_LOADER") from exc
    try:
        report = build_data_as_of_provenance_audit(frame, provenance_candidates=candidates)
    except (ValueError, TypeError, PreflightBlocked) as exc:
        raise ProvenanceAuditBlocked("REPORT_SERIALIZE", "AGGREGATE_REPORT_BUILD_FAILED") from exc
    report["source_evidence"] = {
        "source_role": "stage12",
        "sha256_match": True,
        "restricted_loader_used": True,
        "loaded_columns": list(DATA_AS_OF_AUDIT_COLUMNS),
        "free_text_loaded": False,
    }
    return report


def read_config(path: Path) -> dict[str, Any]:
    raw = _resolve_path(path)
    if raw.suffix.lower() != ".toml" or raw.is_symlink():
        raise PreflightBlocked("P2 config path invalid")
    try:
        relative = raw.relative_to(CONFIG_ROOT)
        current = CONFIG_ROOT
        if current.is_symlink():
            raise PreflightBlocked("P2 config path invalid")
        for part in relative.parts:
            current = current / part
            if current.is_symlink():
                raise PreflightBlocked("P2 config path invalid")
        resolved = raw.resolve(strict=True)
        resolved.relative_to(CONFIG_ROOT.resolve(strict=True))
    except PreflightBlocked:
        raise
    except (OSError, ValueError) as exc:
        raise PreflightBlocked("P2 config path invalid") from exc
    validate_development_input("development", raw)
    flags = os.O_RDONLY
    if hasattr(os, "O_CLOEXEC"):
        flags |= os.O_CLOEXEC
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = -1
    try:
        descriptor = os.open(raw, flags)
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode):
            raise PreflightBlocked("P2 config path invalid")
        with os.fdopen(descriptor, "rb") as handle:
            descriptor = -1
            return tomllib.load(handle)
    except PreflightBlocked:
        raise
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise PreflightBlocked("P2 config could not be read") from exc
    finally:
        if descriptor >= 0:
            os.close(descriptor)


def _mapping(value: object) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _nonempty(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _strict_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _valid_mapping_values(value: object) -> bool:
    return (
        isinstance(value, list)
        and bool(value)
        and all(
            isinstance(item, str)
            and bool(item)
            and item == item.strip()
            for item in value
        )
        and len(value) == len(set(value))
    )


def _resolve_path(raw: str | Path) -> Path:
    path = Path(raw)
    return path.absolute() if path.is_absolute() else (PROJECT_ROOT / path).absolute()


def _artifact_specs(config: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    artifacts = config.get("artifacts")
    if not isinstance(artifacts, list):
        raise PreflightBlocked("P2 artifact configuration invalid")
    specs: dict[str, Mapping[str, Any]] = {}
    for spec in artifacts:
        if not isinstance(spec, Mapping):
            raise PreflightBlocked("P2 artifact configuration invalid")
        role = spec.get("role")
        if role in specs or role not in ARTIFACT_ROLES:
            raise PreflightBlocked("P2 artifact configuration invalid")
        specs[str(role)] = spec
    if set(specs) != set(ARTIFACT_ROLES):
        raise PreflightBlocked("P2 artifact configuration invalid")
    return specs


def _validate_output_path(output_path: Path, input_paths: Sequence[Path]) -> Path:
    raw = _resolve_path(output_path)
    if raw.is_symlink() or raw.suffix.lower() != ".json":
        raise PreflightBlocked("P2 output path invalid")
    trusted_root = Path(p1_audit.TRUSTED_INPUT_ROOT).absolute()
    output_root_raw = Path(P2_OUTPUT_ROOT).absolute()
    for candidate in (output_root_raw, raw.parent, raw):
        try:
            relative = candidate.relative_to(trusted_root)
        except ValueError as exc:
            raise PreflightBlocked("P2 output path invalid") from exc
        current = trusted_root
        if current.is_symlink():
            raise PreflightBlocked("P2 output path invalid")
        for part in relative.parts:
            current = current / part
            if current.is_symlink():
                raise PreflightBlocked("P2 output path invalid")
    resolved = raw.resolve(strict=False)
    root = output_root_raw.resolve(strict=False)
    try:
        root.relative_to(trusted_root.resolve(strict=False))
        resolved.relative_to(root)
    except ValueError as exc:
        raise PreflightBlocked("P2 output path invalid") from exc
    if resolved == root or resolved in {
        path.resolve(strict=False) for path in input_paths
    }:
        raise PreflightBlocked("P2 output path invalid")
    if resolved.exists():
        raise PreflightBlocked("P2 output already exists")
    if resolved.parent.exists() and (
        resolved.parent.is_symlink() or not resolved.parent.is_dir()
    ):
        raise PreflightBlocked("P2 output path invalid")
    return resolved


def validate_config_contract(
    config: Mapping[str, Any], *, output_path: Path, reporter: AggregateReporter
) -> tuple[dict[str, Mapping[str, Any]], Path]:
    """Validate every semantic confirmation and path before any loader call."""

    validate_semantics(config)
    privacy = _mapping(config.get("privacy"))
    integrity = _mapping(config.get("integrity"))
    cohort = _mapping(config.get("cohort"))
    version3 = _mapping(config.get("version3"))
    complication = _mapping(version3.get("complication"))
    surgery = _mapping(version3.get("surgery"))
    discharge = _mapping(version3.get("discharge"))
    readmission = _mapping(version3.get("readmission"))
    specs = _artifact_specs(config)

    problems: dict[str, int] = {}
    unexpected_fields = len(set(config) - EXPECTED_CONFIG_KEYS)
    unexpected_fields += len(set(privacy) - {"min_cell_count"})
    unexpected_fields += len(
        set(cohort)
        - {
            "role",
            "component_source_role",
            "component_source_confirmed",
            "patient_col",
            "surgery_date_col",
            "expected_source_candidate_row_count",
            "pre_filter_exploratory_technical_quarantine_count",
            "episode_definition",
            "same_day_duplicate_policy",
            "model_observation_unit",
            "split_unit",
            "audit_expectations",
        }
    )
    unexpected_fields += sum(
        len(set(spec) - {"role", "path", "label_col"}) for spec in specs.values()
    )
    unexpected_fields += len(
        set(version3)
        - {
            "hospital_timezone",
            "data_as_of",
            "data_as_of_confirmed",
            "complication",
            "surgery",
            "discharge",
            "readmission",
        }
    )
    unexpected_fields += len(
        set(complication)
        - {
            "column",
            "early_cx_column",
            "semantics_confirmed",
            "missing_grade_means_no_complication",
            "missing_grade_semantics_confirmed",
            "missing_grade_policy",
            "missing_grade_policy_confirmed",
            "grade_below_ii_values",
            "grade_ii_or_higher_values",
            "mapping_confirmed",
            "presence_assisted_bridge_enabled",
            "presence_assisted_bridge_confirmed",
        }
    )
    unexpected_fields += len(
        set(surgery)
        - {"column", "encoding", "dg_ppg_values", "tg_pg_values", "excluded_values", "mapping_confirmed"}
    )
    unexpected_fields += len(set(discharge) - {"column", "semantics_confirmed"})
    unexpected_fields += len(
        set(readmission)
        - {
            "mode",
            "indicator_column",
            "readmission_date_column",
            "canonical_source_fields_confirmed",
            "legacy_readmit_30d_forbidden",
            "indicator_zero_missing_date_means_no_readmission",
            "indicator_zero_missing_date_policy_confirmed",
            "readmission_date_is_first_post_discharge",
            "readmission_date_first_event_confirmed",
            "derived_source_fields_confirmed",
            "derived_source_role",
            "producer_path",
            "producer_source_only_sha256",
            "producer_source_cell_count",
            "producer_logic_version",
            "producer_lineage_confirmed",
            "legacy_fallback_forbidden",
            "semantics_confirmed",
            "anchor",
            "anchor_confirmed",
            "window_days",
            "window_confirmed",
            "capture_scope",
            "capture_scope_confirmed",
            "capture_complete_within_scope",
            "capture_completeness_confirmed",
            "external_hospital_capture",
            "external_hospital_noncapture_confirmed",
        }
    )
    problems["unexpected_config_fields"] = unexpected_fields
    problems["invalid_privacy"] = int(
        not _strict_int(privacy.get("min_cell_count"))
        or int(privacy.get("min_cell_count", 0)) < MIN_P2_CELL_COUNT
    )
    problems["invalid_cohort"] = int(
        cohort.get("role") != "development"
        or not _nonempty(cohort.get("component_source_role"))
        or cohort.get("component_source_role") not in ARTIFACT_ROLES
        or cohort.get("component_source_confirmed") is not True
        or not _nonempty(cohort.get("patient_col"))
        or not _nonempty(cohort.get("surgery_date_col"))
        or not _strict_int(cohort.get("expected_source_candidate_row_count"))
        or cohort.get("expected_source_candidate_row_count") != EXPECTED_P2_EPISODES
        or cohort.get("pre_filter_exploratory_technical_quarantine_count") != 642
        or cohort.get("episode_definition") != "patient_plus_normalized_surgery_date"
        or cohort.get("same_day_duplicate_policy") != "hard_fail"
        or cohort.get("model_observation_unit") != "episode"
        or cohort.get("split_unit") != "patient"
    )
    expectations = cohort.get("audit_expectations")
    if expectations is not None:
        expected_audit = {
            "source_candidate_rows": 7491,
            "unique_patients": 7265,
            "eligible_episodes": 6857,
            "eligible_patients": 6802,
            "DG_PPG_episodes": 5213,
            "TG_PG_episodes": 1644,
            "excluded_episodes": 634,
            "eligible_repeated_surgery_patients": 55,
            "same_day_duplicate_rows": 0,
        }
        problems["invalid_cohort"] += int(
            not isinstance(expectations, Mapping) or dict(expectations) != expected_audit
        )
    problems["invalid_artifacts"] = sum(
        int(
            not _nonempty(spec.get("path"))
            or not _nonempty(spec.get("label_col"))
            or spec.get("label_col") == "ERAS_success_v3_recomputed"
        )
        for spec in specs.values()
    )
    problems["invalid_integrity_manifest"] = int(
        not set(integrity).issubset(set(ARTIFACT_ROLES))
    )
    invalid_hashes = 0
    for role, spec in specs.items():
        value = integrity.get(role)
        suffix = Path(str(spec.get("path", ""))).suffix.lower()
        if value not in (None, "") and (
            not isinstance(value, str) or SHA256_PATTERN.fullmatch(value) is None
        ):
            invalid_hashes += 1
    problems["invalid_integrity"] = invalid_hashes

    problems["invalid_version3_header"] = int(
        not _nonempty(version3.get("hospital_timezone"))
        or not _nonempty(version3.get("data_as_of"))
        or version3.get("data_as_of_confirmed") is not True
    )
    if _nonempty(version3.get("hospital_timezone")):
        try:
            validate_hospital_timezone(version3.get("hospital_timezone"))
        except PreflightBlocked:
            problems["invalid_version3_header"] += 1
    if _nonempty(version3.get("data_as_of")):
        try:
            data_as_of_end_exclusive(
                version3.get("data_as_of"),
                hospital_timezone=str(version3.get("hospital_timezone", "")),
            )
        except PreflightBlocked:
            problems["invalid_version3_header"] += 1

    grade_low = complication.get("grade_below_ii_values")
    grade_high = complication.get("grade_ii_or_higher_values")
    problems["invalid_complication"] = int(
        not _nonempty(complication.get("column"))
        or not _nonempty(complication.get("early_cx_column"))
        or complication.get("semantics_confirmed") is not True
        or not isinstance(
            complication.get("missing_grade_means_no_complication"), bool
        )
        or complication.get("missing_grade_policy_confirmed") is not True
        or complication.get("missing_grade_policy") not in {"unresolved", "no_recorded_complication"}
        or (
            complication.get("missing_grade_policy") == "no_recorded_complication"
            and (
                complication.get("missing_grade_semantics_confirmed") is not True
                or complication.get("missing_grade_means_no_complication") is not True
            )
        )
        or complication.get("mapping_confirmed") is not True
        or complication.get("presence_assisted_bridge_enabled") is not True
        or complication.get("presence_assisted_bridge_confirmed") is not True
        or not _valid_mapping_values(grade_low)
        or not _valid_mapping_values(grade_high)
        or bool(set(grade_low or []) & set(grade_high or []))
    )
    dg_values = surgery.get("dg_ppg_values")
    tg_values = surgery.get("tg_pg_values")
    problems["invalid_surgery"] = int(
        not _nonempty(surgery.get("column"))
        or surgery.get("mapping_confirmed") is not True
        or surgery.get("encoding") not in {"raw_integer_code", "canonical_group_label"}
        or dg_values != ["1", "4"]
        or tg_values != ["2", "3"]
        or surgery.get("excluded_values") != ["5", "6", "7", "8", "9", "99"]
    )
    problems["invalid_discharge"] = int(
        not _nonempty(discharge.get("column"))
        or discharge.get("semantics_confirmed") is not True
    )
    semantic_columns = [
        str(cohort.get("patient_col", "")),
        str(cohort.get("surgery_date_col", "")),
        str(complication.get("column", "")),
        str(complication.get("early_cx_column", "")),
        str(surgery.get("column", "")),
        str(discharge.get("column", "")),
    ]

    mode = readmission.get("mode")
    readmission_problem = int(mode not in ALLOWED_READMISSION_MODES)
    selected_readmission_columns: list[str] = []
    if mode == "canonical_discharge_date":
        selected_readmission_columns = [
            str(readmission.get("indicator_column", "")),
            str(readmission.get("readmission_date_column", "")),
        ]
        readmission_problem += int(
            not all(_nonempty(column) for column in selected_readmission_columns)
            or readmission.get("indicator_column") == READMIT_30D_COLUMN
            or readmission.get("canonical_source_fields_confirmed") is not True
            or readmission.get("legacy_readmit_30d_forbidden") is not True
            or not isinstance(readmission.get("indicator_zero_missing_date_means_no_readmission"), bool)
            or readmission.get("indicator_zero_missing_date_policy_confirmed") is not True
            or not isinstance(readmission.get("readmission_date_is_first_post_discharge"), bool)
            or readmission.get("readmission_date_first_event_confirmed") is not True
        )
    elif mode == DERIVED_READMISSION_MODE:
        selected_readmission_columns = [
            str(readmission.get("indicator_column", "")),
            str(readmission.get("readmission_date_column", "")),
        ]
        readmission_problem += int(
            selected_readmission_columns
            != [
                DERIVED_READMISSION_INDICATOR_COLUMN,
                DERIVED_READMISSION_DATE_COLUMN,
            ]
            or readmission.get("derived_source_fields_confirmed") is not True
            or readmission.get("derived_source_role")
            != DERIVED_READMISSION_SOURCE_ROLE
            or readmission.get("producer_path")
            != DERIVED_READMISSION_PRODUCER_PATH
            or readmission.get("producer_source_only_sha256")
            != DERIVED_READMISSION_PRODUCER_SOURCE_SHA256
            or readmission.get("producer_source_cell_count")
            != DERIVED_READMISSION_PRODUCER_SOURCE_CELL_COUNT
            or readmission.get("producer_logic_version")
            != DERIVED_READMISSION_LOGIC_VERSION
            or readmission.get("producer_lineage_confirmed") is not True
            or readmission.get("legacy_fallback_forbidden") is not True
        )
    problems["invalid_readmission"] = readmission_problem
    component_columns = [
        str(complication.get("column", "")),
        str(complication.get("early_cx_column", "")),
        str(surgery.get("column", "")),
        str(discharge.get("column", "")),
        *selected_readmission_columns,
    ]
    all_semantic_columns = [*semantic_columns, *selected_readmission_columns]
    problems["duplicate_semantic_columns"] = int(
        len(set(all_semantic_columns)) != len(all_semantic_columns) or "" in all_semantic_columns
    )
    normalized_components = {column.casefold() for column in component_columns}
    legacy_label_columns = {
        str(spec.get("label_col", "")).casefold() for spec in specs.values()
    }
    legacy_label_columns.update({"eras_success", OUTPUT_LABEL.casefold()})
    problems["legacy_label_used_as_component"] = int(
        bool(normalized_components & legacy_label_columns)
    )
    problems["sfd_component_configured"] = int(
        any("sfd" in column.strip().lower() for column in component_columns)
    )
    reserved_identifiers = {
        str(cohort.get("patient_col", "")).casefold(),
        str(cohort.get("surgery_date_col", "")).casefold(),
        "patient_id",
        "episode_key",
        "_key",
        "event_row_id",
        "환자번호",
    }
    problems["identifier_used_as_component"] = int(
        bool(normalized_components & reserved_identifiers)
    )
    normalized_label_columns = {
        str(spec.get("label_col", "")).casefold() for spec in specs.values()
    }
    problems["identifier_used_as_label"] = int(
        bool(normalized_label_columns & reserved_identifiers)
    )
    problems["duplicate_component_columns"] = int(
        len(set(component_columns)) != 6 or "" in component_columns
    )

    failed = any(problems.values())
    reporter.emit(
        "p2.config",
        status="FAIL" if failed else "PASS",
        counts=problems,
        flags={"loader_authorized": not failed},
    )
    if failed:
        raise PreflightBlocked("P2 configuration incomplete")

    component_role = str(_mapping(config.get("cohort")).get("component_source_role", ""))
    required_specs = {component_role: specs[component_role]}
    input_paths = [_resolve_path(str(spec["path"])) for spec in required_specs.values()]
    validate_development_paths(input_paths)
    resolved_output = _validate_output_path(output_path, input_paths)
    identity_config = {
        "cohort": {"labels": str(required_specs[component_role]["path"])},
        "modalities": {},
    }
    p1_audit.validate_runtime_source_identities(identity_config)
    return specs, resolved_output


def _open_private_parent_directory(target: Path) -> int:
    trusted_root = Path(p1_audit.TRUSTED_INPUT_ROOT).absolute().resolve(strict=True)
    target_parent = target.parent.resolve(strict=False)
    try:
        relative = target_parent.relative_to(trusted_root)
    except ValueError as exc:
        raise PreflightBlocked("P2 output path invalid") from exc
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
            try:
                os.mkdir(part, mode=0o700, dir_fd=descriptor)
            except FileExistsError:
                pass
            next_descriptor = os.open(part, flags, dir_fd=descriptor)
            metadata = os.fstat(next_descriptor)
            if not stat.S_ISDIR(metadata.st_mode) or stat.S_IMODE(metadata.st_mode) & 0o077:
                os.close(next_descriptor)
                raise PreflightBlocked("P2 output directory is not private")
            os.close(descriptor)
            descriptor = next_descriptor
        result = descriptor
        descriptor = -1
        return result
    except PreflightBlocked:
        raise
    except OSError as exc:
        raise PreflightBlocked("P2 output path invalid") from exc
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


def _validate_aggregate_report(report: Mapping[str, Any]) -> None:
    """Reject structures capable of carrying patient-level payloads."""

    if not isinstance(report, Mapping) or set(report) != set(REPORT_ROOT_KEYS):
        raise PreflightBlocked("P2 aggregate report invalid")

    privacy_threshold = MIN_P2_CELL_COUNT

    def exact_mapping(value: object, keys: set[str]) -> Mapping[str, Any]:
        if not isinstance(value, Mapping) or set(value) != keys:
            raise PreflightBlocked("P2 aggregate report invalid")
        return value

    def count_leaf(value: object) -> None:
        if value == "SUPPRESSED":
            return
        if (
            isinstance(value, int)
            and not isinstance(value, bool)
            and (value == 0 or value >= privacy_threshold)
        ):
            return
        raise PreflightBlocked("P2 aggregate report invalid")

    def count_cell(value: object) -> None:
        cell = exact_mapping(value, {"episode_count"})
        count_leaf(cell["episode_count"])

    def partition(value: object, keys: set[str]) -> None:
        rendered = exact_mapping(value, keys)
        for cell in rendered.values():
            count_cell(cell)

    if report["report_version"] != "p2_v3_reconciliation_v1":
        raise PreflightBlocked("P2 aggregate report invalid")
    if report["mode"] != "aggregate_only":
        raise PreflightBlocked("P2 aggregate report invalid")
    if report["reconciliation_status"] not in {"PASS", "BLOCKED"}:
        raise PreflightBlocked("P2 aggregate report invalid")
    privacy = exact_mapping(
        report["privacy"],
        {
            "small_cell_threshold_patients",
            "small_cells_rendered_as",
            "secondary_partition_suppression",
        },
    )
    if (
        not isinstance(privacy["small_cell_threshold_patients"], int)
        or isinstance(privacy["small_cell_threshold_patients"], bool)
        or privacy["small_cell_threshold_patients"] < MIN_P2_CELL_COUNT
        or privacy["small_cells_rendered_as"] != "SUPPRESSED"
        or privacy["secondary_partition_suppression"] is not True
    ):
        raise PreflightBlocked("P2 aggregate report invalid")
    privacy_threshold = privacy["small_cell_threshold_patients"]
    definition = exact_mapping(
        report["definition"],
        {
            "sfd_used",
            "no_complication_grade_ii_or_higher",
            "DG_PPG_discharge_by_POD",
            "TG_PG_discharge_by_POD",
            "no_readmission_within_days",
            "reconciliation_population",
            "legacy_label_role",
            "pre_filter_exploratory",
            "observation_unit",
            "split_unit",
        },
    )
    if (
        definition["sfd_used"] is not False
        or definition["no_complication_grade_ii_or_higher"] is not True
        or definition["DG_PPG_discharge_by_POD"] != 5
        or definition["TG_PG_discharge_by_POD"] != 7
        or definition["no_readmission_within_days"] != 30
        or definition["reconciliation_population"] != "modeling_eligible_resolved_only"
        or definition["legacy_label_role"] != "V2_LIKELY_diagnostic_only"
        or definition["observation_unit"] != "episode"
        or definition["split_unit"] != "patient"
        or not isinstance(definition["pre_filter_exploratory"], Mapping)
        or definition["pre_filter_exploratory"].get("status") != "PRE_FILTER_EXPLORATORY"
        or definition["pre_filter_exploratory"].get("canonical") is not False
    ):
        raise PreflightBlocked("P2 aggregate report invalid")

    exploratory = exact_mapping(
        definition["pre_filter_exploratory"],
        {"status", "source_candidate_rows", "technical_quarantine_count", "canonical"},
    )
    if (
        not _strict_int(exploratory["source_candidate_rows"])
        or exploratory["source_candidate_rows"] <= 0
        or exploratory["technical_quarantine_count"] != 642
    ):
        raise PreflightBlocked("P2 aggregate report invalid")
    cohort_audit = exact_mapping(
        report["cohort_audit"],
        {
            "status", "episode_definition", "same_day_duplicate_policy", "counts",
            "eligible_surgery_groups", "excluded_surgery_codes",
        },
    )
    if (
        cohort_audit["status"] != "COHORT_FIRST"
        or cohort_audit["episode_definition"] != "patient_plus_normalized_surgery_date"
        or cohort_audit["same_day_duplicate_policy"] != "HARD_FAIL"
    ):
        raise PreflightBlocked("P2 aggregate report invalid")
    counts = exact_mapping(
        cohort_audit["counts"],
        {
            "source_candidate_rows", "unique_patients", "unique_episodes",
            "eligible_patients", "eligible_episodes", "source_repeated_surgery_patients",
            "eligible_repeated_surgery_patients",
            "excluded_episodes",
            "same_day_duplicate_rows",
        },
    )
    for value in counts.values():
        count_leaf(value)
    for key in ("eligible_surgery_groups", "excluded_surgery_codes"):
        values = cohort_audit[key]
        if not isinstance(values, Mapping) or not values:
            raise PreflightBlocked("P2 aggregate report invalid")
        for value in values.values():
            count_leaf(value)

    partition(
        report["cohort_flow"],
        {
            "initial_canonical_episodes",
            "technical_quarantine",
            "outcome_unresolved",
            "final_analysis_eligible",
        },
    )
    partition(report["surgery_groups"], {"DG_PPG", "TG_PG", "missing", "excluded_unmapped"})
    partition(
        report["component_missingness"],
        {
            "complication_missing",
            "complication_unmapped",
            "complication_unresolved",
            "early_cx_missing",
            "early_cx_invalid",
            "complication_presence_bridge",
            "complication_conflict",
            "discharge_missing",
            "discharge_invalid",
            "readmission_missing",
            "readmission_invalid",
            "readmission_unresolved",
            "readmission_conflict",
            "readmission_chronology_invalid",
            "records_after_data_as_of",
        },
    )
    partition(report["follow_up"], {"observable", "outcome_unobservable"})
    partition(report["v3_recomputed_outcome"], {"success", "failure", "outcome_unresolved", "cohort_exclusion"})
    partition(
        report["failure_reasons"],
        {
            "complication_grade_ii_or_higher",
            "delayed_discharge",
            "readmission_within_30_days",
        },
    )
    partition(
        report["failure_combinations"],
        {"success_no_failure", *FAILURE_COMBINATIONS},
    )

    dependency = exact_mapping(
        report["artifact_dependency"],
        {
            "required_artifact_roles", "loaded_roles", "static_text_loaded",
            "static_text_deserialized", "static_text_integrity_status", "role_status",
        },
    )
    if (
        dependency["required_artifact_roles"] != ["stage12"]
        or dependency["loaded_roles"] != ["stage12"]
        or dependency["static_text_loaded"] is not False
        or dependency["static_text_deserialized"] is not False
        or dependency["static_text_integrity_status"] != "NOT_CHECKED_NOT_REQUIRED_FOR_P2"
    ):
        raise PreflightBlocked("P2 aggregate report invalid")
    role_status = exact_mapping(dependency["role_status"], set(ARTIFACT_ROLES))
    if role_status.get("stage12") != "LOADED_REQUIRED_FOR_P2" or any(
        role_status.get(role) != "NOT_CHECKED_NOT_REQUIRED_FOR_P2"
        for role in ARTIFACT_ROLES - {"stage12"}
    ):
        raise PreflightBlocked("P2 aggregate report invalid")

    reconciliation = exact_mapping(report["label_reconciliation"], {"stage12"})
    table_keys = {
        "v3_0_existing_0",
        "v3_0_existing_1",
        "v3_1_existing_0",
        "v3_1_existing_1",
    }
    for role_report in reconciliation.values():
        role_mapping = exact_mapping(
            role_report,
            {"table_2x2", "mismatch", "compared", "existing_missing_or_invalid"},
        )
        partition(role_mapping["table_2x2"], table_keys)
        for key in ("mismatch", "compared", "existing_missing_or_invalid"):
            count_cell(role_mapping[key])

    exact_mapping(report["legacy_label_crosscheck"], set())

    repeated = exact_mapping(
        report["repeated_patients"],
        {"all_patients", "patients_with_multiple_episodes"},
    )
    count_leaf(repeated["all_patients"])
    count_leaf(repeated["patients_with_multiple_episodes"])
    if any(
        report[key] is not False
        for key in ("preflight_run", "fold_generated", "training_run", "training_ready")
    ):
        raise PreflightBlocked("P2 aggregate report invalid")
    records_after_as_of = report["component_missingness"][
        "records_after_data_as_of"
    ]["episode_count"]
    if (
        isinstance(records_after_as_of, int)
        and (
            (records_after_as_of == 0 and report["reconciliation_status"] != "PASS")
            or (
                records_after_as_of > 0
                and report["reconciliation_status"] != "BLOCKED"
            )
        )
    ) or (
        records_after_as_of == "SUPPRESSED"
        and report["reconciliation_status"] != "BLOCKED"
    ):
        raise PreflightBlocked("P2 aggregate report invalid")


def _validate_data_as_of_report(report: Mapping[str, Any]) -> None:
    forbidden = {"patient_id", "환자번호", "research_id", "episode_key", "수술번호", "rows", "records"}
    def walk(value: object, key: str = "") -> None:
        if key.casefold() in {item.casefold() for item in forbidden}:
            raise PreflightBlocked("data_as_of report contains forbidden field")
        if isinstance(value, Mapping):
            for child_key, child in value.items():
                walk(child, str(child_key))
        elif isinstance(value, list):
            for child in value:
                walk(child, key)
    walk(report)
    if report.get("report_version") != "p2_data_as_of_provenance_v1":
        raise PreflightBlocked("data_as_of report invalid")
    if report.get("data_as_of_status") not in {"FOUND_UNCONFIRMED", "AMBIGUOUS", "NOT_FOUND"}:
        raise PreflightBlocked("data_as_of report invalid")
    if report.get("direct_identifiers_rendered") is not False or report.get("row_level_output") is not False:
        raise PreflightBlocked("data_as_of report invalid")
    if any(report.get(key) is not False for key in ("p2_ready", "fold_generated", "training_run", "model_evaluation_run")):
        raise PreflightBlocked("data_as_of report invalid")


def _validate_component_failure_diagnostic(report: Mapping[str, Any]) -> None:
    if not isinstance(report, Mapping):
        raise PreflightBlocked("P2 component diagnostic invalid")
    if report.get("diagnostic_version") != "p2_component_reconciliation_failure_v1":
        raise PreflightBlocked("P2 component diagnostic invalid")
    if report.get("aggregate_only") is not True or report.get("canonical_label_saved") is not False:
        raise PreflightBlocked("P2 component diagnostic invalid")
    forbidden = {"patient_id", "환자번호", "episode_key", "row", "rows", "raw_value", "date_value"}

    def visit(value: object, key: str = "") -> None:
        if key.casefold() in {item.casefold() for item in forbidden}:
            raise PreflightBlocked("P2 component diagnostic invalid")
        if isinstance(value, Mapping):
            for child_key, child in value.items():
                if not isinstance(child_key, str):
                    raise PreflightBlocked("P2 component diagnostic invalid")
                visit(child, child_key)
        elif isinstance(value, list):
            raise PreflightBlocked("P2 component diagnostic invalid")
        elif isinstance(value, int) and not isinstance(value, bool):
            if key not in {"minimum_cell_count"} and 0 < value < MIN_P2_CELL_COUNT:
                raise PreflightBlocked("P2 component diagnostic invalid")
        elif value not in {True, False, "SUPPRESSED", "p2_component_reconciliation_failure_v1"}:
            raise PreflightBlocked("P2 component diagnostic invalid")

    visit(report)


def write_private_json(
    report: Mapping[str, Any], output_path: Path, *, report_kind: str = "reconciliation"
) -> Path:
    if report_kind == "reconciliation":
        _validate_aggregate_report(report)
    elif report_kind == "data_as_of_provenance":
        _validate_data_as_of_report(report)
    elif report_kind == "component_failure_diagnostic":
        _validate_component_failure_diagnostic(report)
    else:
        raise PreflightBlocked("P2 report kind invalid")
    target = _validate_output_path(output_path, ())
    payload = (
        json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    ).encode("utf-8")
    parent_descriptor = -1
    temp_descriptor = -1
    temp_name: str | None = None
    try:
        parent_descriptor = _open_private_parent_directory(target)
        target = _validate_output_path(output_path, ())
        temp_name = f".p2-v3-{secrets.token_hex(16)}.tmp"
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        if hasattr(os, "O_CLOEXEC"):
            flags |= os.O_CLOEXEC
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        temp_descriptor = os.open(temp_name, flags, 0o600, dir_fd=parent_descriptor)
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
            pass
    except FileExistsError as exc:
        raise PreflightBlocked("P2 output already exists") from exc
    except PreflightBlocked:
        raise
    except OSError as exc:
        raise PreflightBlocked("P2 output could not be written") from exc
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


def run_reconciliation(
    config: Mapping[str, Any], *, output_path: Path, stream: TextIO | None = None
) -> tuple[Path, str]:
    threshold_value = _mapping(config.get("privacy")).get(
        "min_cell_count", MIN_P2_CELL_COUNT
    )
    threshold = (
        int(threshold_value)
        if _strict_int(threshold_value) and int(threshold_value) >= MIN_P2_CELL_COUNT
        else MIN_P2_CELL_COUNT
    )
    reporter = AggregateReporter(min_cell_count=threshold, stream=stream)
    try:
        preliminary_specs = _artifact_specs(config)
    except Exception as exc:
        raise _normal_reconciliation_block(exc, "MANIFEST_VALIDATE") from exc
    component_role = str(_mapping(config.get("cohort")).get("component_source_role", ""))
    required_roles = {component_role}
    for role in required_roles:
        spec = preliminary_specs[role]
        try:
            _resolve_path(str(spec["path"]))
        except Exception as exc:
            raise _normal_reconciliation_block(
                exc, "ARTIFACT_PATH_RESOLVE", artifact_role=role
            ) from exc
    try:
        specs, target = validate_config_contract(
            config, output_path=output_path, reporter=reporter
        )
    except Exception as exc:
        raise _normal_reconciliation_block(exc, "MANIFEST_VALIDATE") from exc
    patient_col = str(_mapping(config.get("cohort")).get("patient_col", ""))
    frames: dict[str, Any] = {}
    for role in required_roles:
        spec = specs[role]
        artifact_path = _resolve_path(str(spec["path"]))
        try:
            expected_sha = _required_artifact_sha256(role, artifact_path)
        except Exception as exc:
            raise _normal_reconciliation_block(
                exc, "SHA_VERIFY", artifact_role=role
            ) from exc
        try:
            frames[role] = p1_audit.load_table(
                artifact_path,
                patient_columns=(patient_col, "patient_id"),
                expected_sha256=expected_sha,
            )
        except Exception as exc:
            raise _normal_reconciliation_block(
                exc, "ARTIFACT_LOAD", artifact_role=role
            ) from exc
    try:
        report = build_reconciliation_report(frames, config=config)
    except ComponentReconciliationBlocked as exc:
        try:
            diagnostic = build_component_failure_diagnostic(
                frames[component_role], config=config
            )
        except Exception as diagnostic_exc:
            raise ReconciliationAuditBlocked(
                "COMPONENT_RECONCILIATION", "COMPONENT_DIAGNOSTIC_BUILD_FAILED",
                artifact_role=component_role,
                exception_type=diagnostic_exc.__class__.__name__,
                failure_substage="COMPONENT_DIAGNOSTIC",
            ) from diagnostic_exc
        raise ReconciliationAuditBlocked(
            "COMPONENT_RECONCILIATION",
            exc.blocker_code,
            artifact_role=component_role,
            exception_type=exc.__class__.__name__,
            failure_substage=exc.substage,
            diagnostic=diagnostic,
        ) from exc
    except Exception as exc:
        raise _normal_reconciliation_block(exc, "COMPONENT_RECONCILIATION") from exc
    try:
        _validate_aggregate_report(report)
    except Exception as exc:
        raise _normal_reconciliation_block(exc, "PRIVACY_VALIDATE") from exc
    try:
        json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2)
    except Exception as exc:
        raise _normal_reconciliation_block(exc, "REPORT_SERIALIZE") from exc
    try:
        written = write_private_json(report, target)
    except Exception as exc:
        raise _normal_reconciliation_block(exc, "REPORT_WRITE") from exc
    final_count = report["cohort_flow"]["final_analysis_eligible"]["episode_count"]
    success_count = report["v3_recomputed_outcome"]["success"]["episode_count"]
    failure_count = report["v3_recomputed_outcome"]["failure"]["episode_count"]
    status = report["reconciliation_status"]
    try:
        print(
            f"[p2.summary] status={status}, report_written=1, "
            f"final_analysis_eligible={final_count}, "
            f"v3_success={success_count}, v3_failure={failure_count}",
            file=stream,
        )
    except OSError:
        pass
    return written, str(status)


def _required_artifact_sha256(role: str, artifact_path: Path) -> str:
    """Verify the required P2 artifact against the sanitized manifest once."""
    if role != "stage12":
        raise PreflightBlocked("P2 required artifact role has no SHA contract")
    try:
        manifest = json.loads(DEFAULT_SEMANTIC_MANIFEST.read_text(encoding="utf-8"))
        artifacts = manifest.get("artifacts") if isinstance(manifest, Mapping) else None
        stage = artifacts.get("modality_stage12") if isinstance(artifacts, Mapping) else None
        expected = stage.get("sha256") if isinstance(stage, Mapping) else None
    except (OSError, UnicodeError, ValueError, TypeError) as exc:
        raise PreflightBlocked("P2 stage12 SHA manifest invalid") from exc
    if not isinstance(expected, str) or SHA256_PATTERN.fullmatch(expected) is None:
        raise PreflightBlocked("P2 stage12 SHA manifest invalid")
    digest = hashlib.sha256()
    try:
        with artifact_path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise PreflightBlocked("P2 stage12 SHA read failed") from exc
    if not secrets.compare_digest(digest.hexdigest().lower(), expected.lower()):
        raise PreflightBlocked("P2 stage12 integrity mismatch")
    return expected


def _normal_reconciliation_block(
    exc: Exception,
    default_stage: str,
    *,
    artifact_role: str = "NONE",
) -> ReconciliationAuditBlocked:
    """Map only exception type and fixed internal codes; never render its message."""
    message = str(exc)
    stage = default_stage
    code = "INTERNAL_INVARIANT_FAILED"
    if isinstance(exc, FileNotFoundError):
        if default_stage != "REPORT_WRITE":
            stage, code = "ARTIFACT_PATH_RESOLVE", "ARTIFACT_NOT_FOUND"
        else:
            code = "FILE_NOT_FOUND"
    elif isinstance(exc, PermissionError):
        if default_stage == "REPORT_WRITE":
            code = "REPORT_WRITE_PERMISSION_DENIED"
        else:
            stage, code = "ARTIFACT_PATH_RESOLVE", "ARTIFACT_PERMISSION_DENIED"
    elif "integrity mismatch" in message:
        stage, code = "SHA_VERIFY", "SHA_MISMATCH"
    elif "integrity approval" in message or "integrity_manifest" in message:
        stage, code = "SHA_VERIFY", "SHA_CONTRACT_INVALID"
    elif "output already exists" in message:
        stage, code = "REPORT_WRITE", "OUTPUT_EXISTS"
    elif "output directory is not private" in message:
        stage, code = "REPORT_WRITE", "OUTPUT_DIRECTORY_NOT_PRIVATE"
    elif "output could not be written" in message or default_stage == "REPORT_WRITE":
        stage, code = "REPORT_WRITE", "REPORT_WRITE_FAILED"
    elif any(token in message for token in ("column contract", "required column", "columns are ambiguous", "category mapping", "surgery encoding")):
        stage, code = "SCHEMA_VALIDATE", "SCHEMA_CONTRACT_INVALID"
    elif any(token in message for token in ("episode identity", "same-patient", "key sets", "one-to-one", "cross folds")):
        stage, code = "KEY_AND_CARDINALITY", "KEY_CARDINALITY_INVALID"
    elif any(token in message for token in ("readmission mode", "technical quarantine", "terminal state")):
        stage, code = "V3_RECOMPUTE", "V3_INVARIANT_FAILED"
    elif any(token in message for token in ("partition invariant", "expectation mismatch", "candidate row count mismatch")):
        stage, code = "COMPONENT_RECONCILIATION", "RECONCILIATION_INVARIANT_FAILED"
    elif "aggregate report invalid" in message:
        stage, code = "PRIVACY_VALIDATE", "PRIVACY_CONTRACT_INVALID"
    elif default_stage == "REPORT_SERIALIZE":
        code = "REPORT_SERIALIZATION_FAILED"
    elif default_stage == "MANIFEST_VALIDATE":
        code = "MANIFEST_INVALID"
    elif default_stage == "ARTIFACT_LOAD":
        code = "ARTIFACT_LOAD_FAILED"
    return ReconciliationAuditBlocked(
        stage,
        code,
        artifact_role=artifact_role,
        exception_type=exc.__class__.__name__,
    )


def _print_reconciliation_block(exc: ReconciliationAuditBlocked) -> None:
    diagnostic_field = (
        f"diagnostic_status={exc.diagnostic_status}, "
        if exc.diagnostic_status is not None
        else ""
    )
    print(
        "[p2.reconciliation] "
        f"status=BLOCKED, failure_stage={exc.failure_stage}, "
        f"failure_substage={exc.failure_substage}, "
        f"blocker_code={exc.blocker_code}, exception_type={exc.exception_type}, "
        f"artifact_role={exc.artifact_role}, {diagnostic_field}report_written=0, "
        "preflight_run=0, fold_generated=0, training_run=0"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="P2 aggregate-only canonical cohort and Version 3 reconciliation"
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--validate-config-only", action="store_true")
    parser.add_argument("--validate-semantic-evidence", action="store_true")
    parser.add_argument("--audit-data-as-of-provenance", action="store_true")
    parser.add_argument("--semantic-manifest", type=Path, default=DEFAULT_SEMANTIC_MANIFEST)
    parser.add_argument("--data-as-of-output", type=Path, default=DEFAULT_DATA_AS_OF_OUTPUT)
    parser.add_argument("--provenance-source", type=Path, action="append", default=[])
    return parser


def _print_provenance_block(exc: ProvenanceAuditBlocked) -> None:
    cause = exc.__cause__
    exception_type = cause.__class__.__name__ if cause is not None else exc.__class__.__name__
    print(
        f"[p2.data_as_of_provenance] status={exc.status}, stage={exc.stage}, "
        f"exception_type={exception_type}, blocker_code={exc.blocker_code}, "
        "report_written=0, preflight_run=0, fold_generated=0, training_run=0, "
        "model_evaluation_run=0"
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config = read_config(args.config)
        selected_modes = sum(bool(value) for value in (
            args.validate_semantic_evidence,
            args.validate_config_only,
            args.audit_data_as_of_provenance,
        ))
        if selected_modes > 1:
            raise PreflightBlocked("P2 audit modes are mutually exclusive")
        if args.audit_data_as_of_provenance:
            blocked = data_as_of_provenance_blockers(config)
            if blocked:
                print(
                    "[p2.data_as_of] status=BLOCKED_CONFIG, fields="
                    + ",".join(blocked)
                    + ", report_written=0, preflight_run=0, fold_generated=0, "
                    "training_run=0, model_evaluation_run=0"
                )
                return 2
            try:
                target = _validate_output_path(args.data_as_of_output, ())
            except PreflightBlocked as exc:
                raw_target = _resolve_path(args.data_as_of_output).resolve(strict=False)
                if raw_target.exists():
                    print(
                        f"[p2.data_as_of] status=BLOCKED_OUTPUT_EXISTS, "
                        f"output_path={raw_target}, report_written=0, "
                        "preflight_run=0, fold_generated=0, training_run=0, "
                        "model_evaluation_run=0"
                    )
                    return 2
                blocked = ProvenanceAuditBlocked("OUTPUT_PRECHECK", "OUTPUT_PATH_INVALID")
                blocked.__cause__ = exc
                _print_provenance_block(blocked)
                return 2
            try:
                report = run_data_as_of_provenance_audit(
                    config,
                    args.semantic_manifest,
                    provenance_sources=args.provenance_source,
                )
            except ProvenanceAuditBlocked as exc:
                _print_provenance_block(exc)
                return 2
            try:
                written = write_private_json(
                    report,
                    target,
                    report_kind="data_as_of_provenance",
                )
            except PreflightBlocked as exc:
                if target.exists():
                    print(
                        f"[p2.data_as_of] status=BLOCKED_OUTPUT_EXISTS, "
                        f"output_path={target}, report_written=0, "
                        "preflight_run=0, fold_generated=0, training_run=0, "
                        "model_evaluation_run=0"
                    )
                    return 2
                blocker_code = (
                    "OUTPUT_DIRECTORY_NOT_PRIVATE"
                    if str(exc) == "P2 output directory is not private"
                    else "REPORT_WRITE_FAILED"
                )
                blocked = ProvenanceAuditBlocked(
                    "REPORT_WRITE", blocker_code, "BLOCKED_REPORT_WRITE"
                )
                blocked.__cause__ = exc
                _print_provenance_block(blocked)
                return 2
            print(
                f"[p2.data_as_of] status={report['data_as_of_status']}, "
                f"report_written=1, output={written}"
            )
            return 0
        if args.validate_semantic_evidence:
            report = run_semantic_evidence(config, args.semantic_manifest)
            print(json.dumps(report, ensure_ascii=False, sort_keys=True))
            return 0
        if args.validate_config_only:
            blocked = semantic_blockers(config)
            if blocked:
                print(
                    "[p2.config] status=BLOCKED_SEMANTICS, fields="
                    + ",".join(blocked)
                    + ", loader_calls=0, sha_calls=0, files_written=0"
                )
                return 2
            print("[p2.config] status=SEMANTIC_READY, loader_calls=0, sha_calls=0, files_written=0")
            return 0
        try:
            _, status = run_reconciliation(config, output_path=args.output)
        except ReconciliationAuditBlocked as exc:
            if exc.diagnostic is not None:
                try:
                    write_private_json(
                        exc.diagnostic,
                        DEFAULT_COMPONENT_FAILURE_OUTPUT,
                        report_kind="component_failure_diagnostic",
                    )
                except Exception as diagnostic_exc:
                    if (
                        isinstance(diagnostic_exc, PreflightBlocked)
                        and str(diagnostic_exc) == "P2 output already exists"
                    ):
                        exc.diagnostic_status = "EXISTS"
                        _print_reconciliation_block(exc)
                        return 2
                    diagnostic_cause = diagnostic_exc.__cause__
                    failed = ReconciliationAuditBlocked(
                        "REPORT_WRITE", "COMPONENT_DIAGNOSTIC_WRITE_FAILED",
                        artifact_role=exc.artifact_role,
                        exception_type=(
                            diagnostic_cause.__class__.__name__
                            if diagnostic_cause is not None
                            else diagnostic_exc.__class__.__name__
                        ),
                        failure_substage="COMPONENT_DIAGNOSTIC",
                    )
                    _print_reconciliation_block(failed)
                    return 2
            _print_reconciliation_block(exc)
            return 2
    except (OSError, tomllib.TOMLDecodeError, PreflightBlocked, ValueError, TypeError) as exc:
        if args.audit_data_as_of_provenance:
            print(
                "[p2.data_as_of_provenance] status=BLOCKED_CONFIG, "
                f"stage=CONFIG_GATE, exception_type={exc.__class__.__name__}, "
                "blocker_code=CONFIG_READ_OR_STRUCTURE_INVALID, fields=config, "
                "report_written=0, preflight_run=0, fold_generated=0, training_run=0, "
                "model_evaluation_run=0"
            )
            return 2
        _print_reconciliation_block(
            _normal_reconciliation_block(exc, "MANIFEST_VALIDATE")
        )
        return 2
    except Exception as exc:
        if args.audit_data_as_of_provenance:
            print(
                "[p2.data_as_of_provenance] status=BLOCKED_INTERNAL, stage=DISPATCH, "
                f"exception_type={exc.__class__.__name__}, blocker_code=UNEXPECTED_INTERNAL_ERROR, "
                "report_written=0, preflight_run=0, fold_generated=0, training_run=0, "
                "model_evaluation_run=0"
            )
            return 2
        blocked = ReconciliationAuditBlocked(
            "MANIFEST_VALIDATE",
            "UNEXPECTED_INTERNAL_ERROR",
            exception_type=exc.__class__.__name__,
        )
        _print_reconciliation_block(blocked)
        return 2
    return 0 if status == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
