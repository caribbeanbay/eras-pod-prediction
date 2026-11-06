"""Researcher-invoked P1 aggregate-only development preflight.

This command reads only paths explicitly declared in a TOML configuration.
It validates every role/path before opening any patient table and creates the
patient-level fold lock only after every preflight gate passes.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import io
import os
import pickle
import re
import stat
import sys
import tomllib
import warnings
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from p0_aggregate_audit import (
    AuditState as P0AuditState,
    audit_episode_modality,
    audit_modality_role_schema,
)
from p1_preflight import (
    ALLOWED_AVAILABILITY_ROLES,
    ALLOWED_EVENT_ROLES,
    DEFAULT_HOSPITAL_TIMEZONE,
    LOCKED_TEST_START,
    MIN_PRIVACY_CELL_COUNT,
    REQUIRED_DISAMBIGUATOR_ROLES,
    AggregateReporter,
    PreflightBlocked,
    PreflightGate,
    audit_episode_keys,
    audit_episode_pod_uniqueness,
    audit_event_cutoff_leakage,
    audit_feature_contract,
    audit_followup_observability,
    audit_label_join_conservation,
    audit_lab_availability,
    audit_outcome_proxy_association,
    audit_sequence_leakage,
    build_development_fold_lock,
    data_as_of_end_exclusive,
    development_train_validation_split,
    emit_fold_summary,
    load_or_create_development_fold_lock,
    validate_development_input,
    validate_development_paths,
    validate_hospital_timezone,
    validate_protected_fold_path,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRUSTED_FOLD_ROOT = (PROJECT_ROOT / "data" / "processed").resolve(strict=False)
TRUSTED_INPUT_ROOT = TRUSTED_FOLD_ROOT
ALLOWED_INPUT_SUFFIXES = frozenset({".csv", ".pkl", ".pickle", ".xlsx", ".xls"})
FORBIDDEN_INPUT_DIRECTORY_PREFIXES = (
    "artifact",
    "chat",
    "export",
    "model",
    "output",
    "prediction",
    "report",
    "result",
)
PICKLE_INPUT_SUFFIXES = frozenset({".pkl", ".pickle"})
SHA256_PATTERN = re.compile(r"[0-9a-fA-F]{64}")
REQUIRED_MODALITIES = frozenset({"stage12", "stage2_db", "static_text", "pod_text"})
SURGERY_TYPE_MAP = {1: "DG_PPG", 2: "TG_PG", 3: "TG_PG", 4: "DG_PPG"}
LAST_POD = {"DG_PPG": 4, "TG_PG": 6}
SAFE_DATAFRAME_PICKLE_GLOBALS = frozenset(
    {
        ("builtins", "slice"),
        ("numpy", "dtype"),
        ("numpy", "ndarray"),
        ("numpy.core.multiarray", "_reconstruct"),
        ("numpy.core.numeric", "_frombuffer"),
        ("numpy._core.multiarray", "_reconstruct"),
        ("numpy._core.numeric", "_frombuffer"),
        ("pandas._libs.arrays", "__pyx_unpickle_NDArrayBacked"),
        ("pandas._libs.internals", "_unpickle_block"),
        ("pandas._libs.tslibs.nattype", "__nat_unpickle"),
        ("pandas._libs.tslibs.timestamps", "Timestamp"),
        ("pandas._libs.tslibs.timedeltas", "Timedelta"),
        ("pandas.core.arrays.boolean", "BooleanArray"),
        ("pandas.core.arrays.boolean", "BooleanDtype"),
        ("pandas.core.arrays.categorical", "Categorical"),
        ("pandas.core.arrays.datetimes", "DatetimeArray"),
        ("pandas.core.arrays.floating", "FloatingArray"),
        ("pandas.core.arrays.floating", "Float32Dtype"),
        ("pandas.core.arrays.floating", "Float64Dtype"),
        ("pandas.core.arrays.integer", "IntegerArray"),
        ("pandas.core.arrays.integer", "Int8Dtype"),
        ("pandas.core.arrays.integer", "Int16Dtype"),
        ("pandas.core.arrays.integer", "Int32Dtype"),
        ("pandas.core.arrays.integer", "Int64Dtype"),
        ("pandas.core.arrays.integer", "UInt8Dtype"),
        ("pandas.core.arrays.integer", "UInt16Dtype"),
        ("pandas.core.arrays.integer", "UInt32Dtype"),
        ("pandas.core.arrays.integer", "UInt64Dtype"),
        ("pandas.core.arrays.string_", "StringArray"),
        ("pandas.core.arrays.string_", "StringDtype"),
        ("pandas.core.arrays.timedeltas", "TimedeltaArray"),
        ("pandas.core.dtypes.dtypes", "CategoricalDtype"),
        ("pandas.core.frame", "DataFrame"),
        ("pandas.core.indexes.base", "Index"),
        ("pandas.core.indexes.base", "_new_Index"),
        ("pandas.core.indexes.category", "CategoricalIndex"),
        ("pandas.core.indexes.datetimes", "DatetimeIndex"),
        ("pandas.core.indexes.multi", "MultiIndex"),
        ("pandas.core.indexes.period", "PeriodIndex"),
        ("pandas.core.indexes.range", "RangeIndex"),
        ("pandas.core.indexes.timedeltas", "TimedeltaIndex"),
        ("pandas.core.internals.array_manager", "ArrayManager"),
        ("pandas.core.internals.managers", "BlockManager"),
    }
)


class _RestrictedDataFrameUnpickler(pickle.Unpickler):
    """Load only the narrow set of globals used by pandas DataFrames."""

    def find_class(self, module: str, name: str) -> Any:
        if (module, name) not in SAFE_DATAFRAME_PICKLE_GLOBALS:
            raise PreflightBlocked("pickle input contains a prohibited object")
        return super().find_class(module, name)


def _load_restricted_dataframe_pickle(payload: bytes) -> pd.DataFrame:
    source = io.BytesIO(payload)
    frame = _RestrictedDataFrameUnpickler(source).load()
    if source.tell() != len(payload) or not isinstance(frame, pd.DataFrame):
        raise PreflightBlocked("pickle input is not an approved DataFrame")
    return frame


def _resolve_path(raw: str) -> Path:
    path = Path(str(raw))
    return path.absolute() if path.is_absolute() else (PROJECT_ROOT / path).absolute()


def validate_trusted_input_path(path: str | Path) -> Path:
    raw = Path(path).absolute()
    if raw.is_symlink():
        raise PreflightBlocked("preflight input symlink is prohibited")
    resolved = raw.resolve(strict=False)
    try:
        relative = resolved.relative_to(TRUSTED_INPUT_ROOT)
    except ValueError as exc:
        raise PreflightBlocked("preflight input is outside the trusted data root") from exc
    directory_parts = [part.lower() for part in relative.parts[:-1]]
    forbidden_directory = any(
        prefix in part
        for part in directory_parts
        for prefix in FORBIDDEN_INPUT_DIRECTORY_PREFIXES
    )
    forbidden_filename = any(
        prefix in resolved.stem.lower()
        for prefix in FORBIDDEN_INPUT_DIRECTORY_PREFIXES
    )
    if (
        resolved == TRUSTED_INPUT_ROOT
        or resolved.suffix.lower() not in ALLOWED_INPUT_SUFFIXES
        or forbidden_directory
        or forbidden_filename
    ):
        raise PreflightBlocked("preflight input path is prohibited")
    validate_development_input("development", resolved)
    return resolved


def load_table(
    path: Path,
    *,
    patient_columns: tuple[str, ...] = (),
    expected_sha256: str | None = None,
    columns: tuple[str, ...] | None = None,
) -> pd.DataFrame:
    path = validate_trusted_input_path(path)
    dtype = {column: "string" for column in patient_columns if column}
    suffix = path.suffix.lower()
    if suffix in PICKLE_INPUT_SUFFIXES and not (
        isinstance(expected_sha256, str)
        and SHA256_PATTERN.fullmatch(expected_sha256)
    ):
        raise PreflightBlocked("pickle input lacks explicit integrity approval")
    flags = os.O_RDONLY
    if hasattr(os, "O_CLOEXEC"):
        flags |= os.O_CLOEXEC
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = -1
    captured_stderr = io.StringIO()
    captured_stdout = io.StringIO()
    try:
        descriptor = os.open(path, flags)
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode):
            raise PreflightBlocked("preflight input is not a trusted regular file")
        with os.fdopen(descriptor, "rb") as handle:
            descriptor = -1
            if suffix in PICKLE_INPUT_SUFFIXES:
                payload = handle.read()
                if not hmac.compare_digest(
                    hashlib.sha256(payload).hexdigest().lower(),
                    expected_sha256.lower(),
                ):
                    raise PreflightBlocked("pickle input integrity mismatch")
                source: Any = io.BytesIO(payload)
            else:
                source = handle
            with warnings.catch_warnings(
                record=True
            ) as captured_warnings, redirect_stdout(captured_stdout), redirect_stderr(
                captured_stderr
            ):
                warnings.simplefilter("always")
                if suffix == ".csv":
                    frame = pd.read_csv(
                        source,
                        dtype=dtype or None,
                        low_memory=False,
                        usecols=list(columns) if columns is not None else None,
                    )
                elif suffix in PICKLE_INPUT_SUFFIXES:
                    frame = _load_restricted_dataframe_pickle(payload)
                elif suffix in {".xlsx", ".xls"}:
                    frame = pd.read_excel(
                        source,
                        dtype=dtype or None,
                        usecols=list(columns) if columns is not None else None,
                    )
                else:
                    raise PreflightBlocked("unsupported preflight input format")
    except PreflightBlocked:
        raise
    except Exception as exc:
        raise PreflightBlocked("preflight input could not be loaded safely") from exc
    finally:
        if descriptor >= 0:
            os.close(descriptor)
    if captured_warnings or captured_stdout.getvalue() or captured_stderr.getvalue():
        raise PreflightBlocked("preflight input emitted unsafe diagnostics")
    if columns is not None:
        missing = set(columns) - set(frame.columns)
        if missing or frame.columns.duplicated().any():
            raise PreflightBlocked("preflight selected columns missing or ambiguous")
        frame = frame.loc[:, list(columns)]
    return frame


def read_config(path: Path) -> dict[str, Any]:
    with path.open("rb") as handle:
        return tomllib.load(handle)


def _config_paths(config: Mapping[str, Any]) -> list[Path]:
    paths: list[Path] = []
    cohort = config.get("cohort", {})
    fold = config.get("fold_lock", {})
    if cohort.get("labels"):
        paths.append(_resolve_path(cohort["labels"]))
    for path in config.get("modalities", {}).values():
        if path:
            paths.append(_resolve_path(path))
    for spec in config.get("events", []):
        if spec.get("path"):
            paths.append(_resolve_path(spec["path"]))
    for section in ("sequence", "proxies"):
        raw = config.get(section, {}).get("path")
        if raw:
            paths.append(_resolve_path(raw))
    for key in ("path", "protected_root"):
        if fold.get(key):
            paths.append(_resolve_path(fold[key]))
    return paths


def _source_entries(config: Mapping[str, Any]) -> list[tuple[str, Path]]:
    entries: list[tuple[str, Path]] = []
    cohort = config.get("cohort", {}) if isinstance(config.get("cohort", {}), dict) else {}
    if cohort.get("labels"):
        entries.append(("cohort_labels", _resolve_path(cohort["labels"])))
    modalities = (
        config.get("modalities", {})
        if isinstance(config.get("modalities", {}), dict)
        else {}
    )
    entries.extend(
        (f"modality_{role}", _resolve_path(path))
        for role, path in modalities.items()
        if path
    )
    events = config.get("events", []) if isinstance(config.get("events", []), list) else []
    entries.extend(
        (f"event_{spec.get('role')}", _resolve_path(spec["path"]))
        for spec in events
        if isinstance(spec, dict) and spec.get("path")
    )
    for section in ("sequence", "proxies"):
        spec = config.get(section, {}) if isinstance(config.get(section, {}), dict) else {}
        path = spec.get("path")
        if path:
            entries.append((section, _resolve_path(path)))
    return entries


def _source_paths(config: Mapping[str, Any]) -> list[Path]:
    return [path for _, path in _source_entries(config)]


def _source_integrity_hash(config: Mapping[str, Any], key: str) -> str | None:
    integrity = config.get("integrity", {})
    if not isinstance(integrity, dict):
        return None
    value = integrity.get(key)
    return value if isinstance(value, str) and value else None


def validate_runtime_source_identities(config: Mapping[str, Any]) -> None:
    """Reject canonical aliases and hard-linked role reuse before any table load."""

    seen_paths: set[Path] = set()
    seen_inodes: set[tuple[int, int]] = set()
    for _, source_path in _source_entries(config):
        canonical = validate_trusted_input_path(source_path)
        if canonical in seen_paths:
            raise PreflightBlocked("duplicate preflight source prohibited")
        seen_paths.add(canonical)
        if not canonical.exists():
            continue
        flags = os.O_RDONLY
        if hasattr(os, "O_CLOEXEC"):
            flags |= os.O_CLOEXEC
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        descriptor = -1
        try:
            descriptor = os.open(canonical, flags)
            metadata = os.fstat(descriptor)
            if not stat.S_ISREG(metadata.st_mode):
                raise PreflightBlocked("preflight input is not a trusted regular file")
            identity = (int(metadata.st_dev), int(metadata.st_ino))
            if identity in seen_inodes:
                raise PreflightBlocked("duplicate preflight source prohibited")
            seen_inodes.add(identity)
        except PreflightBlocked:
            raise
        except OSError as exc:
            raise PreflightBlocked("preflight input could not be validated safely") from exc
        finally:
            if descriptor >= 0:
                os.close(descriptor)


def validate_config_contract(config: Mapping[str, Any], *, reporter: AggregateReporter) -> None:
    cohort = config.get("cohort", {}) if isinstance(config.get("cohort", {}), dict) else {}
    modalities = config.get("modalities", {}) if isinstance(config.get("modalities", {}), dict) else {}
    episode = config.get("episode", {}) if isinstance(config.get("episode", {}), dict) else {}
    lab = config.get("lab", {}) if isinstance(config.get("lab", {}), dict) else {}
    follow_up = (
        config.get("follow_up", {})
        if isinstance(config.get("follow_up", {}), dict)
        else {}
    )
    fold = config.get("fold_lock", {}) if isinstance(config.get("fold_lock", {}), dict) else {}
    sequence = config.get("sequence", {}) if isinstance(config.get("sequence", {}), dict) else {}
    proxies = config.get("proxies", {}) if isinstance(config.get("proxies", {}), dict) else {}
    features = config.get("features", {}) if isinstance(config.get("features", {}), dict) else {}
    privacy = config.get("privacy", {}) if isinstance(config.get("privacy", {}), dict) else {}
    integrity = config.get("integrity", {}) if isinstance(config.get("integrity", {}), dict) else {}
    event_specs = config.get("events", []) if isinstance(config.get("events", []), list) else []

    def missing_value(mapping: Mapping[str, Any], key: str) -> bool:
        if key not in mapping or mapping[key] is None:
            return True
        value = mapping[key]
        return value == "" or value == [] or value == {}

    def nonempty_string(value: Any) -> bool:
        return isinstance(value, str) and bool(value.strip())

    def strict_int(value: Any) -> bool:
        return isinstance(value, int) and not isinstance(value, bool)

    missing_sections = sum(
        int(not isinstance(config.get(name), expected))
        for name, expected in (
            ("cohort", dict),
            ("modalities", dict),
            ("episode", dict),
            ("lab", dict),
            ("follow_up", dict),
            ("events", list),
            ("sequence", dict),
            ("proxies", dict),
            ("features", dict),
            ("fold_lock", dict),
            ("integrity", dict),
        )
    )
    required_cohort_fields = {
        "role",
        "labels",
        "patient_col",
        "surgery_date_col",
        "label_col",
        "surgery_type_col",
    }
    missing_cohort_fields = sum(
        int(not nonempty_string(cohort.get(field))) for field in required_cohort_fields
    )
    invalid_cohort_role = int(cohort.get("role") != "development")
    unconfirmed_authoritative_anchor = int(
        cohort.get("authoritative_pre_filter_anchor_confirmed") is not True
    )
    missing_modalities = sum(
        int(not nonempty_string(modalities.get(role))) for role in REQUIRED_MODALITIES
    )
    unexpected_modalities = len(set(modalities) - REQUIRED_MODALITIES)
    disambiguators = episode.get("disambiguators", {})
    if not isinstance(disambiguators, dict):
        disambiguators = {}
    missing_disambiguators = len(set(REQUIRED_DISAMBIGUATOR_ROLES) - set(disambiguators))
    missing_disambiguator_targets = sum(
        int(not nonempty_string(value)) for value in disambiguators.values()
    )
    duplicate_disambiguator_targets = (
        len(disambiguators.values()) - len(set(disambiguators.values()))
        if isinstance(disambiguators, dict)
        else 0
    )
    event_roles = [spec.get("role") for spec in event_specs if isinstance(spec, dict)]
    missing_event_roles = len(ALLOWED_EVENT_ROLES - set(event_roles))
    unexpected_event_roles = len(set(event_roles) - ALLOWED_EVENT_ROLES)
    duplicate_event_roles = len(event_roles) - len(set(event_roles))
    noncanonical_event_ids = sum(
        int(isinstance(spec, dict) and spec.get("event_id_col") != "event_row_id")
        for spec in event_specs
    )
    noncanonical_event_episode_keys = sum(
        int(isinstance(spec, dict) and spec.get("episode_key_col") != "episode_key")
        for spec in event_specs
    )
    incomplete_event_specs = sum(
        int(
            not isinstance(spec, dict)
            or not all(
                nonempty_string(spec.get(key))
                for key in (
                    "role",
                    "path",
                    "event_id_col",
                    "episode_key_col",
                    "event_time_col",
                )
            )
        )
        for spec in event_specs
    )
    lab_candidates = lab.get("candidates", {})
    if not isinstance(lab_candidates, dict):
        lab_candidates = {}
    unexpected_lab_roles = len(set(lab_candidates) - ALLOWED_AVAILABILITY_ROLES)
    unconfigured_lab_candidate_roles = len(ALLOWED_AVAILABILITY_ROLES - set(lab_candidates))
    missing_lab_candidate_targets = sum(
        int(not nonempty_string(value)) for value in lab_candidates.values()
    )
    duplicate_lab_targets = (
        len(lab_candidates.values()) - len(set(lab_candidates.values()))
        if isinstance(lab_candidates, dict)
        else 0
    )
    missing_lab_fields = sum(
        int(missing_value(lab, key))
        for key in (
            "event_role",
            "reference_time_col",
            "cutoff_col",
            "time_precision_confirmed",
        )
    ) + int(not lab_candidates)
    invalid_lab_event_role = int(lab.get("event_role") != "lab")
    invalid_lab_confirmed_type = int(not isinstance(lab.get("confirmed"), bool))
    invalid_lab_precision_type = int(
        not isinstance(lab.get("time_precision_confirmed"), bool)
    )
    selected_role = lab.get("selected_role")
    invalid_selected_role = int(
        selected_role not in (None, "")
        and selected_role not in ALLOWED_AVAILABILITY_ROLES
    )
    confirmed_without_selection = int(
        lab.get("confirmed") is True
        and (
            selected_role not in ALLOWED_AVAILABILITY_ROLES
            or selected_role not in lab_candidates
        )
    )
    lab_event_spec = next(
        (
            spec
            for spec in event_specs
            if isinstance(spec, dict) and spec.get("role") == "lab"
        ),
        {},
    )
    confirmed_time_mismatch = int(
        lab.get("confirmed") is True
        and selected_role in lab_candidates
        and lab_event_spec.get("event_time_col") != lab_candidates.get(selected_role)
    )
    allowed_follow_up_fields = {
        "data_as_of",
        "hospital_timezone",
        "discharge_date_col",
        "readmission_date_col",
        "readmission_window_days",
    }
    missing_follow_up_fields = sum(
        int(missing_value(follow_up, key))
        for key in allowed_follow_up_fields
    )
    unexpected_follow_up_fields = len(
        set(follow_up) - allowed_follow_up_fields
    )
    invalid_follow_up_window = int(
        not strict_int(follow_up.get("readmission_window_days"))
        or follow_up.get("readmission_window_days") != 30
    )
    duplicate_follow_up_date_columns = int(
        nonempty_string(follow_up.get("discharge_date_col"))
        and follow_up.get("discharge_date_col")
        == follow_up.get("readmission_date_col")
    )
    invalid_hospital_timezone = 0
    if nonempty_string(follow_up.get("hospital_timezone")):
        try:
            validate_hospital_timezone(follow_up["hospital_timezone"])
        except PreflightBlocked:
            invalid_hospital_timezone = 1
    invalid_data_as_of = 0
    if nonempty_string(follow_up.get("data_as_of")):
        try:
            data_as_of_end_exclusive(
                follow_up["data_as_of"],
                hospital_timezone=follow_up.get(
                    "hospital_timezone", DEFAULT_HOSPITAL_TIMEZONE
                ),
            )
        except PreflightBlocked:
            invalid_data_as_of = 1
    missing_sequence_fields = sum(
        int(missing_value(sequence, key))
        for key in (
            "path",
            "episode_key_col",
            "pod_col",
            "los_col",
            "feature_columns",
            "los_association_threshold",
        )
    )
    invalid_sequence_features = int(
        not isinstance(sequence.get("feature_columns"), list)
        or not sequence.get("feature_columns")
        or any(not nonempty_string(value) for value in sequence.get("feature_columns", []))
        or len(sequence.get("feature_columns", []))
        != len(set(sequence.get("feature_columns", [])))
    )
    noncanonical_sequence_episode_key = int(
        sequence.get("episode_key_col") != "episode_key"
    )
    invalid_sequence_threshold = int(
        isinstance(sequence.get("los_association_threshold"), bool)
        or not isinstance(sequence.get("los_association_threshold"), (int, float))
        or not 0 < float(sequence.get("los_association_threshold", 0)) <= 1
    )
    proxy_columns = proxies.get("columns", {})
    if not isinstance(proxy_columns, dict):
        proxy_columns = {}
    required_proxy_roles = {"measurement_count", "last_observed_pod", "note_count"}
    missing_proxy_roles = len(required_proxy_roles - set(proxy_columns))
    unexpected_proxy_roles = len(set(proxy_columns) - required_proxy_roles)
    missing_proxy_targets = sum(
        int(not nonempty_string(value)) for value in proxy_columns.values()
    )
    duplicate_proxy_targets = len(proxy_columns.values()) - len(set(proxy_columns.values()))
    missing_proxy_fields = sum(
        int(missing_value(proxies, key))
        for key in ("path", "episode_key_col", "outcome_col", "correlation_threshold")
    ) + int(not proxy_columns)
    invalid_proxy_threshold = int(
        isinstance(proxies.get("correlation_threshold"), bool)
        or not isinstance(proxies.get("correlation_threshold"), (int, float))
        or not 0 < float(proxies.get("correlation_threshold", 0)) <= 1
    )
    noncanonical_proxy_episode_key = int(
        proxies.get("episode_key_col") != "episode_key"
    )
    proxy_outcome_mismatch = int(
        bool(proxies.get("outcome_col"))
        and proxies.get("outcome_col") != cohort.get("label_col")
    )
    feature_columns = features.get("columns")
    missing_feature_contract = int(
        not isinstance(feature_columns, list)
        or not feature_columns
        or any(not nonempty_string(value) for value in (feature_columns or []))
        or len(feature_columns or []) != len(set(feature_columns or []))
    )
    unconfirmed_feature_contract = int(features.get("confirmed") is not True)
    unlisted_sequence_features = (
        len(set(sequence.get("feature_columns", [])) - set(feature_columns or []))
        if isinstance(sequence.get("feature_columns"), list)
        and isinstance(feature_columns, list)
        else 0
    )
    missing_fold_fields = sum(
        int(missing_value(fold, key))
        for key in ("path", "protected_root", "seed", "n_splits", "validation_fold")
    )
    invalid_fold_configuration = int(
        not strict_int(fold.get("seed"))
        or not strict_int(fold.get("n_splits"))
        or not strict_int(fold.get("validation_fold"))
        or (strict_int(fold.get("n_splits")) and fold["n_splits"] < 2)
        or (
            strict_int(fold.get("n_splits"))
            and strict_int(fold.get("validation_fold"))
            and not 0 <= fold["validation_fold"] < fold["n_splits"]
        )
    )
    invalid_path_values = sum(
        int(not nonempty_string(value))
        for value in [
            cohort.get("labels"),
            *[modalities.get(role) for role in REQUIRED_MODALITIES],
            *[
                spec.get("path") if isinstance(spec, dict) else None
                for spec in event_specs
            ],
            sequence.get("path"),
            proxies.get("path"),
            fold.get("path"),
            fold.get("protected_root"),
        ]
    )
    source_entries = _source_entries(config)
    allowed_integrity_keys = {key for key, _ in source_entries}
    unexpected_integrity_keys = len(set(integrity) - allowed_integrity_keys)
    invalid_integrity_hashes = sum(
        int(
            value not in (None, "")
            and (
                not isinstance(value, str)
                or SHA256_PATTERN.fullmatch(value) is None
            )
        )
        for value in integrity.values()
    )
    unapproved_pickle_inputs = sum(
        int(
            path.suffix.lower() in PICKLE_INPUT_SUFFIXES
            and not (
                isinstance(integrity.get(key), str)
                and SHA256_PATTERN.fullmatch(integrity[key]) is not None
            )
        )
        for key, path in source_entries
    )
    resolved_source_paths: list[Path] = []
    invalid_source_locations = 0
    for _, source_path in source_entries:
        try:
            resolved_source_paths.append(validate_trusted_input_path(source_path))
        except PreflightBlocked:
            invalid_source_locations += 1
    duplicate_source_paths = len(resolved_source_paths) - len(set(resolved_source_paths))
    invalid_protected_location = 0
    invalid_fold_path_contract = 0
    if nonempty_string(fold.get("path")) and nonempty_string(fold.get("protected_root")):
        configured_root = _resolve_path(fold["protected_root"])
        configured_target = _resolve_path(fold["path"])
        root_is_trusted = (
            configured_root == TRUSTED_FOLD_ROOT
            or TRUSTED_FOLD_ROOT in configured_root.parents
        )
        target_is_below_root = (
            configured_target != configured_root
            and configured_root in configured_target.parents
        )
        invalid_protected_location = int(not root_is_trusted or not target_is_below_root)
        try:
            validate_protected_fold_path(
                configured_target,
                protected_root=configured_root,
                trusted_root=TRUSTED_FOLD_ROOT,
            )
        except PreflightBlocked:
            invalid_fold_path_contract = 1
    invalid_privacy_threshold = int(
        not strict_int(privacy.get("min_cell_count"))
        or (
            strict_int(privacy.get("min_cell_count"))
            and privacy["min_cell_count"] < MIN_PRIVACY_CELL_COUNT
        )
    )
    empty_paths = sum(
        int(not value)
        for value in [
            cohort.get("labels"),
            *[modalities.get(role) for role in REQUIRED_MODALITIES],
            sequence.get("path"),
            proxies.get("path"),
            fold.get("path"),
            fold.get("protected_root"),
        ]
    )
    failed = any(
        (
            missing_sections,
            missing_cohort_fields,
            invalid_cohort_role,
            unconfirmed_authoritative_anchor,
            missing_modalities,
            unexpected_modalities,
            missing_disambiguators,
            missing_disambiguator_targets,
            duplicate_disambiguator_targets,
            missing_event_roles,
            unexpected_event_roles,
            duplicate_event_roles,
            noncanonical_event_ids,
            noncanonical_event_episode_keys,
            incomplete_event_specs,
            unexpected_lab_roles,
            unconfigured_lab_candidate_roles,
            missing_lab_candidate_targets,
            duplicate_lab_targets,
            missing_lab_fields,
            invalid_lab_event_role,
            invalid_lab_confirmed_type,
            invalid_lab_precision_type,
            invalid_selected_role,
            confirmed_without_selection,
            confirmed_time_mismatch,
            missing_follow_up_fields,
            unexpected_follow_up_fields,
            invalid_follow_up_window,
            duplicate_follow_up_date_columns,
            invalid_hospital_timezone,
            invalid_data_as_of,
            missing_sequence_fields,
            invalid_sequence_features,
            noncanonical_sequence_episode_key,
            invalid_sequence_threshold,
            missing_proxy_fields,
            missing_proxy_roles,
            unexpected_proxy_roles,
            missing_proxy_targets,
            duplicate_proxy_targets,
            invalid_proxy_threshold,
            noncanonical_proxy_episode_key,
            proxy_outcome_mismatch,
            missing_feature_contract,
            unconfirmed_feature_contract,
            unlisted_sequence_features,
            missing_fold_fields,
            invalid_fold_configuration,
            invalid_path_values,
            unexpected_integrity_keys,
            invalid_integrity_hashes,
            unapproved_pickle_inputs,
            duplicate_source_paths,
            invalid_source_locations,
            invalid_protected_location,
            invalid_fold_path_contract,
            invalid_privacy_threshold,
            empty_paths,
        )
    )
    reporter.emit(
        "preflight.config",
        status="FAIL" if failed else "PASS",
        counts={
            "missing_sections": missing_sections,
            "missing_cohort_fields": missing_cohort_fields,
            "invalid_cohort_role": invalid_cohort_role,
            "unconfirmed_authoritative_anchor": unconfirmed_authoritative_anchor,
            "missing_modalities": missing_modalities,
            "unexpected_modalities": unexpected_modalities,
            "missing_disambiguators": missing_disambiguators,
            "missing_disambiguator_targets": missing_disambiguator_targets,
            "duplicate_disambiguator_targets": duplicate_disambiguator_targets,
            "missing_event_roles": missing_event_roles,
            "unexpected_event_roles": unexpected_event_roles,
            "duplicate_event_roles": duplicate_event_roles,
            "noncanonical_event_ids": noncanonical_event_ids,
            "noncanonical_event_episode_keys": noncanonical_event_episode_keys,
            "incomplete_event_specs": incomplete_event_specs,
            "unexpected_lab_roles": unexpected_lab_roles,
            "unconfigured_lab_candidate_roles": unconfigured_lab_candidate_roles,
            "missing_lab_candidate_targets": missing_lab_candidate_targets,
            "duplicate_lab_targets": duplicate_lab_targets,
            "missing_lab_fields": missing_lab_fields,
            "invalid_lab_event_role": invalid_lab_event_role,
            "invalid_lab_confirmed_type": invalid_lab_confirmed_type,
            "invalid_lab_precision_type": invalid_lab_precision_type,
            "invalid_selected_role": invalid_selected_role,
            "confirmed_without_selection": confirmed_without_selection,
            "confirmed_time_mismatch": confirmed_time_mismatch,
            "missing_follow_up_fields": missing_follow_up_fields,
            "unexpected_follow_up_fields": unexpected_follow_up_fields,
            "invalid_follow_up_window": invalid_follow_up_window,
            "duplicate_follow_up_date_columns": duplicate_follow_up_date_columns,
            "invalid_hospital_timezone": invalid_hospital_timezone,
            "invalid_data_as_of": invalid_data_as_of,
            "missing_sequence_fields": missing_sequence_fields,
            "invalid_sequence_features": invalid_sequence_features,
            "noncanonical_sequence_episode_key": noncanonical_sequence_episode_key,
            "invalid_sequence_threshold": invalid_sequence_threshold,
            "missing_proxy_fields": missing_proxy_fields,
            "missing_proxy_roles": missing_proxy_roles,
            "unexpected_proxy_roles": unexpected_proxy_roles,
            "missing_proxy_targets": missing_proxy_targets,
            "duplicate_proxy_targets": duplicate_proxy_targets,
            "invalid_proxy_threshold": invalid_proxy_threshold,
            "noncanonical_proxy_episode_key": noncanonical_proxy_episode_key,
            "proxy_outcome_mismatch": proxy_outcome_mismatch,
            "missing_feature_contract": missing_feature_contract,
            "unconfirmed_feature_contract": unconfirmed_feature_contract,
            "unlisted_sequence_features": unlisted_sequence_features,
            "missing_fold_fields": missing_fold_fields,
            "invalid_fold_configuration": invalid_fold_configuration,
            "invalid_path_values": invalid_path_values,
            "unexpected_integrity_keys": unexpected_integrity_keys,
            "invalid_integrity_hashes": invalid_integrity_hashes,
            "unapproved_pickle_inputs": unapproved_pickle_inputs,
            "duplicate_source_paths": duplicate_source_paths,
            "invalid_source_locations": invalid_source_locations,
            "invalid_protected_location": invalid_protected_location,
            "invalid_fold_path_contract": invalid_fold_path_contract,
            "invalid_privacy_threshold": invalid_privacy_threshold,
            "empty_paths": empty_paths,
        },
    )
    if failed:
        raise PreflightBlocked("P1 preflight configuration incomplete")

    validate_development_input(cohort["role"], _resolve_path(cohort["labels"]))
    validate_development_paths(_config_paths(config))


def _prepare_cutoffs(
    labels: pd.DataFrame,
    *,
    label_col: str,
    surgery_type_col: str,
    data_as_of: object,
    gate: PreflightGate,
    hospital_timezone: str = DEFAULT_HOSPITAL_TIMEZONE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if surgery_type_col not in labels.columns:
        source = "B_Type of operations(1)"
        if source not in labels.columns:
            gate.block("surgery_type")
            raise PreflightBlocked("surgery type contract missing")
        labels[surgery_type_col] = pd.to_numeric(labels[source], errors="coerce").map(
            SURGERY_TYPE_MAP
        )
    known = labels[surgery_type_col].isin(LAST_POD)
    unexpected = int((labels[surgery_type_col].notna() & ~known).sum())
    excluded_non_analysis = int((~known).sum())
    analysis = labels.loc[known].copy()
    outcome = (
        pd.to_numeric(analysis[label_col], errors="coerce")
        if label_col in analysis.columns
        else pd.Series(pd.NA, index=analysis.index)
    )
    invalid_outcomes = int((outcome.isna() | ~outcome.isin([0, 1])).sum())
    cutoff_pod = analysis[surgery_type_col].map(LAST_POD)
    proposed_cutoff = (
        analysis["index_surgery_date"]
        + pd.to_timedelta(cutoff_pod + 1, unit="D")
        - pd.Timedelta(nanoseconds=1)
    )
    as_of_end = data_as_of_end_exclusive(
        data_as_of, hospital_timezone=hospital_timezone
    )
    cross_year_cutoffs = int(proposed_cutoff.ge(LOCKED_TEST_START).sum())
    cutoffs_after_data_as_of = int(proposed_cutoff.ge(as_of_end).sum())
    failed = bool(
        unexpected
        or invalid_outcomes
        or analysis.empty
        or cutoffs_after_data_as_of
    )
    gate.reporter.emit(
        "cohort.analysis_anchor",
        status="FAIL" if failed else "PASS",
        counts={
            "label_episodes": len(labels),
            "analysis_episodes": len(analysis),
            "excluded_non_analysis_episodes": excluded_non_analysis,
            "unexpected_surgery_types": unexpected,
            "invalid_outcomes": invalid_outcomes,
            "cross_year_cutoffs": cross_year_cutoffs,
            "cutoffs_after_data_as_of": cutoffs_after_data_as_of,
        },
        suppress_counts=(
            {
                "label_episodes",
                "analysis_episodes",
                "excluded_non_analysis_episodes",
            }
            if 0 < excluded_non_analysis < gate.reporter.min_cell_count
            else ()
        ),
    )
    gate.block("analysis_anchor", failed)
    gate.block("observation_window", bool(cutoffs_after_data_as_of))
    if failed:
        raise PreflightBlocked("analysis anchor invalid")
    analysis[label_col] = outcome.astype(int)
    analysis["prediction_cutoff_pod"] = cutoff_pod.astype(int)
    analysis["prediction_cutoff_at"] = proposed_cutoff
    return analysis, analysis[
        [
            "episode_key",
            "index_surgery_date",
            "prediction_cutoff_pod",
            "prediction_cutoff_at",
        ]
    ]


def _audit_modality(
    labels: pd.DataFrame,
    modality: pd.DataFrame,
    *,
    role: str,
    patient_col: str,
    surgery_date_col: str,
    gate: PreflightGate,
) -> None:
    pod_level = role == "pod_text"
    p0_state = P0AuditState()
    captured_stderr = io.StringIO()
    with warnings.catch_warnings(record=True) as captured_warnings, redirect_stdout(
        io.StringIO()
    ), redirect_stderr(captured_stderr):
        warnings.simplefilter("always")
        audit_modality_role_schema(
            role,
            modality,
            context=f"p1.{role}.schema",
            state=p0_state,
        )
        audit_episode_modality(
            labels,
            modality,
            context=f"p1.{role}.identity",
            patient_col=patient_col,
            surgery_date_col=surgery_date_col,
            pod_level=pod_level,
            state=p0_state,
        )
    unsafe_diagnostics = len(captured_warnings) + int(bool(captured_stderr.getvalue()))
    if unsafe_diagnostics:
        p0_state.block(unsafe_diagnostics)
    gate.reporter.emit(
        f"modality.{role}.contract",
        status="FAIL" if p0_state.blockers else "PASS",
        counts={"blocker_categories": p0_state.blockers},
    )
    gate.block(f"modality_{role}", bool(p0_state.blockers))
    if "episode_key" not in modality.columns:
        gate.block(f"modality_{role}_episode_key")
        return
    key_columns = ["episode_key", "POD"] if pod_level else ["episode_key"]
    if not set(key_columns).issubset(modality.columns):
        gate.block(f"modality_{role}_key_contract")
        return
    if pod_level:
        audit_episode_pod_uniqueness(
            modality,
            episode_key_col="episode_key",
            pod_col="POD",
            gate=gate,
            context=f"leakage.episode_pod.{role}",
        )
    episode_rows = modality[["episode_key"]].drop_duplicates()
    label_keys = labels[["episode_key"]].drop_duplicates()
    modality_keys = set(episode_rows["episode_key"].dropna().astype("string"))
    anchor_keys = set(label_keys["episode_key"].dropna().astype("string"))
    unmatched_labels = len(anchor_keys - modality_keys)
    orphan_modality = len(modality_keys - anchor_keys)
    gate.reporter.emit(
        f"modality.{role}.coverage",
        status="FAIL" if orphan_modality else "PASS",
        counts={
            "label_episodes": len(label_keys),
            "modality_episodes": len(modality_keys),
            "unmatched_label_episodes": unmatched_labels,
            "orphan_modality_episodes": orphan_modality,
        },
        rates={"coverage": (len(anchor_keys & modality_keys), len(anchor_keys))},
        suppress_counts=(
            {
                "label_episodes",
                "modality_episodes",
                "unmatched_label_episodes",
                "orphan_modality_episodes",
            }
            if any(
                0 < value < gate.reporter.min_cell_count
                for value in (unmatched_labels, orphan_modality)
            )
            else ()
        ),
    )
    gate.block(f"modality_{role}_orphan", bool(orphan_modality))
    left_joined = label_keys.merge(
        episode_rows.assign(__modality_present=True),
        on="episode_key",
        how="left",
        validate="one_to_one",
    )
    audit_label_join_conservation(
        label_keys,
        left_joined[["episode_key"]],
        episode_key_col="episode_key",
        gate=gate,
        context=f"leakage.label_anchor_join.{role}",
    )


def run_preflight(config: Mapping[str, Any], *, reporter: AggregateReporter) -> None:
    validate_config_contract(config, reporter=reporter)
    validate_runtime_source_identities(config)
    gate = PreflightGate(reporter)
    cohort = config["cohort"]
    follow_up = config["follow_up"]
    hospital_timezone = follow_up["hospital_timezone"]
    data_as_of = follow_up["data_as_of"]
    patient_columns = (cohort["patient_col"], "patient_id")
    labels = load_table(
        _resolve_path(cohort["labels"]),
        patient_columns=patient_columns,
        expected_sha256=_source_integrity_hash(config, "cohort_labels"),
    )
    all_labels, episode_summary = audit_episode_keys(
        labels,
        patient_col=cohort["patient_col"],
        surgery_date_col=cohort["surgery_date_col"],
        candidate_columns=config["episode"]["disambiguators"],
        gate=gate,
        hospital_timezone=hospital_timezone,
    )
    analysis_labels, cutoffs = _prepare_cutoffs(
        all_labels,
        label_col=cohort["label_col"],
        surgery_type_col=cohort["surgery_type_col"],
        data_as_of=data_as_of,
        gate=gate,
        hospital_timezone=hospital_timezone,
    )
    audit_followup_observability(
        analysis_labels,
        discharge_date_col=follow_up["discharge_date_col"],
        readmission_date_col=follow_up["readmission_date_col"],
        outcome_col=cohort["label_col"],
        data_as_of=data_as_of,
        readmission_window_days=follow_up["readmission_window_days"],
        gate=gate,
        hospital_timezone=hospital_timezone,
    )

    for role in sorted(REQUIRED_MODALITIES):
        modality = load_table(
            _resolve_path(config["modalities"][role]),
            patient_columns=patient_columns,
            expected_sha256=_source_integrity_hash(config, f"modality_{role}"),
        )
        _audit_modality(
            analysis_labels,
            modality,
            role=role,
            patient_col=cohort["patient_col"],
            surgery_date_col=cohort["surgery_date_col"],
            gate=gate,
        )

    event_frames: dict[str, pd.DataFrame] = {}
    event_specs: dict[str, Mapping[str, Any]] = {}
    for spec in config["events"]:
        role = spec["role"]
        event_frame = load_table(
            _resolve_path(spec["path"]),
            patient_columns=patient_columns,
            expected_sha256=_source_integrity_hash(config, f"event_{role}"),
        )
        event_frames[role] = event_frame
        event_specs[role] = spec
        if role != "lab" or config["lab"].get("confirmed") is True:
            audit_event_cutoff_leakage(
                event_frame,
                cutoffs,
                role=role,
                event_id_col=spec["event_id_col"],
                episode_key_col=spec["episode_key_col"],
                event_time_col=spec["event_time_col"],
                cutoff_col=config["lab"]["cutoff_col"],
                data_as_of=data_as_of,
                gate=gate,
                hospital_timezone=hospital_timezone,
            )

    lab = config["lab"]
    lab_role = lab["event_role"]
    lab_spec = event_specs[lab_role]
    audit_lab_availability(
        event_frames[lab_role],
        cutoffs,
        candidate_columns=lab["candidates"],
        selected_role=lab["selected_role"],
        confirmed=lab.get("confirmed") is True,
        time_precision_confirmed=lab.get("time_precision_confirmed") is True,
        event_id_col=lab_spec["event_id_col"],
        episode_key_col=lab_spec["episode_key_col"],
        reference_time_col=lab["reference_time_col"],
        cutoff_col=lab["cutoff_col"],
        data_as_of=data_as_of,
        gate=gate,
        hospital_timezone=hospital_timezone,
    )

    sequence = config["sequence"]
    sequence_frame = load_table(
        _resolve_path(sequence["path"]),
        patient_columns=patient_columns,
        expected_sha256=_source_integrity_hash(config, "sequence"),
    )
    audit_sequence_leakage(
        sequence_frame,
        cutoffs=cutoffs,
        episode_key_col=sequence["episode_key_col"],
        pod_col=sequence["pod_col"],
        los_col=sequence["los_col"],
        cutoff_pod_col="prediction_cutoff_pod",
        feature_columns=sequence["feature_columns"],
        los_association_threshold=float(sequence["los_association_threshold"]),
        gate=gate,
    )
    audit_episode_pod_uniqueness(
        sequence_frame,
        episode_key_col=sequence["episode_key_col"],
        pod_col=sequence["pod_col"],
        gate=gate,
        context="leakage.episode_pod.sequence",
    )
    audit_feature_contract(
        sequence["feature_columns"],
        gate=gate,
        context="leakage.feature_contract.sequence",
        additional_identifier_names={
            cohort["patient_col"],
            cohort["surgery_date_col"],
            cohort["label_col"],
            cohort["surgery_type_col"],
            *config["episode"]["disambiguators"].values(),
        },
        additional_proxy_names=config["proxies"]["columns"].values(),
        additional_outcome_only_names={
            "discharge",
            "readmission",
            follow_up["discharge_date_col"],
            follow_up["readmission_date_col"],
        },
    )
    sequence_episode_rows = sequence_frame[[sequence["episode_key_col"]]].drop_duplicates()
    sequence_episode_rows = sequence_episode_rows.rename(
        columns={sequence["episode_key_col"]: "episode_key"}
    )
    sequence_keys = set(sequence_episode_rows["episode_key"].dropna().astype("string"))
    analysis_keys = set(analysis_labels["episode_key"].dropna().astype("string"))
    missing_sequence_episodes = len(analysis_keys - sequence_keys)
    orphan_sequence_episodes = len(sequence_keys - analysis_keys)
    reporter.emit(
        "sequence.episode_coverage",
        status="FAIL" if orphan_sequence_episodes else "PASS",
        counts={
            "label_episodes": len(analysis_keys),
            "sequence_episodes": len(sequence_keys),
            "missing_sequence_episodes": missing_sequence_episodes,
            "orphan_sequence_episodes": orphan_sequence_episodes,
        },
        rates={"coverage": (len(analysis_keys & sequence_keys), len(analysis_keys))},
        suppress_counts=(
            {
                "label_episodes",
                "sequence_episodes",
                "missing_sequence_episodes",
                "orphan_sequence_episodes",
            }
            if any(
                0 < value < reporter.min_cell_count
                for value in (missing_sequence_episodes, orphan_sequence_episodes)
            )
            else ()
        ),
    )
    gate.block("sequence_orphan_episode", bool(orphan_sequence_episodes))
    sequence_left_join = analysis_labels[["episode_key"]].merge(
        sequence_episode_rows.assign(__sequence_present=True),
        on="episode_key",
        how="left",
        validate="one_to_one",
    )
    audit_label_join_conservation(
        analysis_labels[["episode_key"]],
        sequence_left_join[["episode_key"]],
        episode_key_col="episode_key",
        gate=gate,
        context="leakage.label_anchor_join.sequence",
    )

    proxies = config["proxies"]
    proxy_frame = load_table(
        _resolve_path(proxies["path"]),
        patient_columns=patient_columns,
        expected_sha256=_source_integrity_hash(config, "proxies"),
    )
    proxy_columns = [proxies["episode_key_col"], *proxies["columns"].values()]
    proxy_episode_rows = proxy_frame[proxy_columns].copy()
    proxy_contract_passed = audit_label_join_conservation(
        analysis_labels[["episode_key"]],
        proxy_episode_rows[[proxies["episode_key_col"]]].rename(
            columns={proxies["episode_key_col"]: "episode_key"}
        ),
        episode_key_col="episode_key",
        gate=gate,
        context="leakage.proxy_episode_cohort",
    )
    if not proxy_contract_passed:
        raise PreflightBlocked("proxy episode cohort invalid")
    proxy_anchored = analysis_labels[
        ["episode_key", cohort["label_col"]]
    ].merge(
        proxy_episode_rows,
        left_on="episode_key",
        right_on=proxies["episode_key_col"],
        how="left",
        validate="one_to_one",
    )
    audit_label_join_conservation(
        analysis_labels[["episode_key"]],
        proxy_anchored[["episode_key"]],
        episode_key_col="episode_key",
        gate=gate,
        context="leakage.label_anchor_join.proxies",
    )
    audit_outcome_proxy_association(
        proxy_anchored,
        outcome_col=cohort["label_col"],
        proxy_columns=proxies["columns"],
        correlation_threshold=float(proxies["correlation_threshold"]),
        gate=gate,
    )
    audit_feature_contract(
        config["features"]["columns"],
        gate=gate,
        context="leakage.feature_contract.all_stages",
        additional_identifier_names={
            cohort["patient_col"],
            cohort["surgery_date_col"],
            cohort["label_col"],
            cohort["surgery_type_col"],
            *config["episode"]["disambiguators"].values(),
        },
        additional_proxy_names=proxies["columns"].values(),
        additional_outcome_only_names={
            "discharge",
            "readmission",
            follow_up["discharge_date_col"],
            follow_up["readmission_date_col"],
        },
    )

    if gate.ready and episode_summary.final_key_confirmed:
        fold = config["fold_lock"]
        validation_fold = int(fold["validation_fold"])
        candidate_fold_map = build_development_fold_lock(
            analysis_labels,
            label_col=cohort["label_col"],
            n_splits=int(fold["n_splits"]),
            seed=int(fold["seed"]),
            validation_fold=validation_fold,
            hospital_timezone=hospital_timezone,
        )
        development_train_validation_split(
            analysis_labels,
            candidate_fold_map,
            validation_fold=validation_fold,
            label_col=cohort["label_col"],
            gate=gate,
            hospital_timezone=hospital_timezone,
        )
        emit_fold_summary(
            analysis_labels,
            candidate_fold_map,
            label_col=cohort["label_col"],
            reporter=reporter,
            hospital_timezone=hospital_timezone,
        )
        if not gate.ready:
            raise PreflightBlocked("fold lock validation blocked")
        gate.authorize_fold_persistence(candidate_fold_map.attrs["manifest_hash"])
        load_or_create_development_fold_lock(
            analysis_labels,
            _resolve_path(fold["path"]),
            protected_root=_resolve_path(fold["protected_root"]),
            trusted_root=TRUSTED_FOLD_ROOT,
            label_col=cohort["label_col"],
            n_splits=int(fold["n_splits"]),
            seed=int(fold["seed"]),
            validation_fold=validation_fold,
            gate=gate,
            hospital_timezone=hospital_timezone,
        )
        gate.finalize()
        return
    else:
        gate.block("fold_lock_not_created")
        reporter.emit(
            "fold_lock.persistence",
            status="BLOCKED",
            flags={"patient_level_file_written": False},
        )
    gate.finalize()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="P1 aggregate-only development preflight and fold lock"
    )
    parser.add_argument("--config", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    reporter = AggregateReporter(min_cell_count=5)
    try:
        config_path = args.config.resolve(strict=False)
        validate_development_input("development", config_path)
        config = read_config(config_path)
        min_cell_count = config.get("privacy", {}).get("min_cell_count", 5)
        if (
            isinstance(min_cell_count, bool)
            or not isinstance(min_cell_count, int)
            or min_cell_count < MIN_PRIVACY_CELL_COUNT
        ):
            raise PreflightBlocked("privacy configuration invalid")
        reporter = AggregateReporter(min_cell_count=min_cell_count)
        run_preflight(config, reporter=reporter)
    except PreflightBlocked:
        reporter.emit(
            "preflight.abort",
            status="BLOCKED",
            flags={"patient_values_rendered": False},
        )
        return 2
    except Exception:
        reporter.emit(
            "preflight.abort",
            status="BLOCKED",
            flags={"internal_error": True, "patient_values_rendered": False},
        )
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
