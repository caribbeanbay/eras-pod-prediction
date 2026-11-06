"""Immutable Stage 2 V3.1 structured feature contract.

This module contains feature parsing and fold-local dynamic preprocessing only.
It deliberately has no patient-artifact loader, split generator, model, report
writer, or command-line entry point.  The Stage 2 runner must supply the locked
canonical cohort, the locked nested-fold assignments, and the surgery group for
each episode.

The dynamic time axis is postoperative POD0 through POD6.  Preoperative values
remain in the exact locked Stage 1 19-feature branch and are never relabelled as
POD0.  A ``None`` entry in :data:`DYNAMIC_SOURCE_MAP` is structural missingness:
the source extract has no approved measurement for that feature and slot.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd


FEATURE_POLICY_VERSION = "stage2_structured_dynamic_v3_1_event_v6"

CRP_LEFT_CENSOR_POLICY = "half_reported_detection_limit"
CRP_LEFT_CENSOR_PATTERN = r"^<\s*(?P<limit>(?:\d+(?:\.\d+)?|\.\d+))$"
BT_VALID_RANGE = (34.0, 42.0)
OP_TIME_MINUTE_PATTERN = (
    r"^(?P<minutes>[+-]?(?:\d+(?:\.\d+)?|\.\d+))\s*"
    r"(?:min|mins|minute|minutes)?$"
)


class FeatureContractError(ValueError):
    """Raised when a Stage 2 feature-contract invariant is violated."""


class _FrozenDict(dict):
    """JSON-serialisable dictionary whose public mutation methods are disabled."""

    def _immutable(self, *_args: object, **_kwargs: object) -> None:
        raise TypeError("feature manifest is immutable")

    __setitem__ = _immutable
    __delitem__ = _immutable
    clear = _immutable
    pop = _immutable
    popitem = _immutable
    setdefault = _immutable
    update = _immutable


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return _FrozenDict({str(key): _freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    return value


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


# Exact locked Stage 1 strict-v2 feature order.  Stage 2 adds to this branch;
# it must not silently replace, reorder, or re-interpret these 19 variables.
STATIC_STAGE1_FEATURES = (
    "나이",
    "BMI",
    "D_pre op WBC",
    "D_pre op Hb",
    "D_pre op HS CRP",
    "D_pre op Albumin",
    "E_Creatinine_PODpre-op",
    "E_AST_PODpre-op",
    "E_ALT_PODpre-op",
    "E_Total_bilirubin_PODpre-op",
    "E_BT_max_PODpre-op",
    "A_술전EMR,ESD",
    "A_History of Malignancy of other organs",
    "A_History of abdominal operations",
    "A_History of gastric operations",
    "A_Family history of gastric cancer",
    "A_Preop.Chemotherapy",
    "A_Precop.CT M stage",
    "A_Preop.EUS N stage",
)
STAGE1_FEATURE_MANIFEST_SHA256 = (
    "7bcf0a946eef29e84e1b497153b01005b379bfbc8dd2aff23fb1fd9eeb04c139"
)

APPROACH_SOURCE_COLUMN = "B_Open, Laparoscopic, Robot"
OP_TIME_SOURCE_COLUMN = "B_Op time(min)"
EBL_SOURCE_COLUMN = "B_EBL(ml)"
RESECTION_SOURCE_COLUMN = "B_Resection of other organs"
INTRAOPERATIVE_SOURCE_COLUMNS = (
    APPROACH_SOURCE_COLUMN,
    OP_TIME_SOURCE_COLUMN,
    EBL_SOURCE_COLUMN,
    RESECTION_SOURCE_COLUMN,
)

INTRAOPERATIVE_NUMERIC_COLUMNS = (
    OP_TIME_SOURCE_COLUMN,
    EBL_SOURCE_COLUMN,
)
INTRAOPERATIVE_MODEL_COLUMNS = (
    OP_TIME_SOURCE_COLUMN,
    EBL_SOURCE_COLUMN,
    "B_is_open",
    "B_is_lap",
    "B_is_robot",
    "B_resection_0",
    "B_resection_1",
    "B_resection_2",
)
INTRAOPERATIVE_CATEGORICAL_GROUPS = (
    ("B_is_open", "B_is_lap", "B_is_robot"),
    ("B_resection_0", "B_resection_1", "B_resection_2"),
)
INTRAOPERATIVE_PASSTHROUGH_COLUMNS = tuple(
    column
    for column in INTRAOPERATIVE_MODEL_COLUMNS
    if column not in INTRAOPERATIVE_NUMERIC_COLUMNS
)

TIME_STEPS = ("POD0", "POD1", "POD2", "POD3", "POD4", "POD5", "POD6")
DYNAMIC_FEATURES = (
    "WBC",
    "Hb",
    "CRP",
    "Albumin",
    "Creatinine",
    "AST",
    "ALT",
    "Total_bilirubin",
    "BT_max",
    "SBP",
    "DBP",
    "HR",
    "Weight",
)
GROUP_LAST_INDEX = _freeze({"DG_PPG": 4, "TG_PG": 6})
MASK_USED_AS_MODEL_INPUT = False


def _dynamic_slot(
    *,
    lab_day: int | None,
    postoperative_day: int,
    include_bt: bool = True,
    include_weight: bool = True,
) -> dict[str, str | None]:
    if lab_day is None:
        laboratory: dict[str, str | None] = {
            feature: None for feature in DYNAMIC_FEATURES[:8]
        }
    else:
        laboratory = {
            "WBC": f"D_POD WBC #{lab_day}",
            "Hb": f"D_POD Hb #{lab_day}",
            "CRP": f"D_POD HS CRP #{lab_day}",
            "Albumin": f"D_POD Albumin #{lab_day}",
            "Creatinine": f"E_Creatinine_POD{lab_day}",
            "AST": f"E_AST_POD{lab_day}",
            "ALT": f"E_ALT_POD{lab_day}",
            "Total_bilirubin": f"E_Total_bilirubin_POD{lab_day}",
        }
    return {
        **laboratory,
        # BT is an end-of-POD daily aggregate.  The approved source contains
        # E_BT_max_POD0; weight has no approved POD0 source field.
        "BT_max": (
            f"E_BT_max_POD{postoperative_day}" if include_bt else None
        ),
        "SBP": f"E_SBP_mean_POD{postoperative_day}",
        "DBP": f"E_DBP_mean_POD{postoperative_day}",
        "HR": f"E_HR_mean_POD{postoperative_day}",
        "Weight": (
            f"E_Weight_delta_pct_POD{postoperative_day}"
            if include_weight
            else None
        ),
    }


# Exact approved wide-source mapping.  Labs are approved at POD2 and POD5;
# absence at the remaining slots is structural rather than an episode value.
DYNAMIC_SOURCE_MAP = _freeze(
    {
        "POD0": _dynamic_slot(
            lab_day=None,
            postoperative_day=0,
            include_bt=True,
            include_weight=False,
        ),
        "POD1": _dynamic_slot(lab_day=None, postoperative_day=1),
        "POD2": _dynamic_slot(lab_day=2, postoperative_day=2),
        "POD3": _dynamic_slot(lab_day=None, postoperative_day=3),
        "POD4": _dynamic_slot(lab_day=None, postoperative_day=4),
        "POD5": _dynamic_slot(lab_day=5, postoperative_day=5),
        "POD6": _dynamic_slot(lab_day=None, postoperative_day=6),
    }
)


def _ordered_unique(values: Iterable[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(values))


STAGE2_SOURCE_COLUMNS = _ordered_unique(
    (
        *STATIC_STAGE1_FEATURES,
        *INTRAOPERATIVE_SOURCE_COLUMNS,
        *(
            source
            for time_step in TIME_STEPS
            for source in DYNAMIC_SOURCE_MAP[time_step].values()
            if source is not None
        ),
    )
)
NON_STAGE1_SOURCE_COLUMNS = _ordered_unique(
    (
        *INTRAOPERATIVE_SOURCE_COLUMNS,
        *(
            source
            for time_step in TIME_STEPS
            for source in DYNAMIC_SOURCE_MAP[time_step].values()
            if source is not None
        ),
    )
)


FORBIDDEN_IDENTIFIER_FEATURES = frozenset(
    {
        "환자번호",
        "연구번호",
        "수술번호",
        "patient_id",
        "research_id",
        "surgery_id",
        "episode_key",
        "_key",
    }
)
FORBIDDEN_OUTCOME_FEATURES = frozenset(
    {
        "ERAS_success",
        "canonical_label",
        "eras_canonical_outcome",
        "modeling_eligible",
        "complication_status",
        "discharge_status",
        "readmission_status",
        "composite_outcome_status",
        "D_Early Cx 발생 유무",
        "D_가장 높은 C-D Grade",
        "퇴원일",
        "LOS_POD",
        "readmit_30d",
        "D_퇴원 후 Readmission 여부",
        "D_Readmission Date",
    }
)


_FEATURE_MANIFEST_MUTABLE: dict[str, Any] = {
    "version": "stage2_structured_event_driven_v3_1_feature_contract_v6",
    "lineage": {
        "stage1_feature_policy": "stage1_preoperative_strict_19_v2",
        "stage1_feature_manifest_sha256": STAGE1_FEATURE_MANIFEST_SHA256,
        "canonical_and_nested_fold_lineage": (
            "runner_must_verify_exact_locked_artifact_and_manifest_sha256"
        ),
    },
    "prediction_landmark": {
        "time_axis": list(TIME_STEPS),
        "POD0_definition": "postoperative_calendar_day_0_not_preoperative",
        "daily_aggregate_timing": "end_of_postoperative_calendar_day",
        "not_intra_day_real_time": True,
        "DG_PPG_last_included_index": GROUP_LAST_INDEX["DG_PPG"],
        "TG_PG_last_included_index": GROUP_LAST_INDEX["TG_PG"],
        "future_step_policy": "not_read_and_not_emitted",
    },
    "static_stage1_features": list(STATIC_STAGE1_FEATURES),
    "intraoperative": {
        "source_columns": list(INTRAOPERATIVE_SOURCE_COLUMNS),
        "model_columns": list(INTRAOPERATIVE_MODEL_COLUMNS),
        "numeric_columns": list(INTRAOPERATIVE_NUMERIC_COLUMNS),
        "categorical_one_hot_groups": [
            list(group) for group in INTRAOPERATIVE_CATEGORICAL_GROUPS
        ],
        "approach_codes": {
            "0": "open",
            "1": "lap",
            "2": "robot",
            "3": "conversion_grouped_with_open",
        },
        "categorical_missing_representation": "NaN_across_entire_one_hot_group",
        "categorical_missing_imputation": (
            "fold_local_inner_training_modal_category_no_missingness_indicator"
        ),
        "missingness_indicator_columns": [],
        "operation_time_unit": "minutes",
        "operation_time_accepted_examples": ["120", "200min"],
        "operation_time_pattern": OP_TIME_MINUTE_PATTERN,
        "operation_time_unrecognized_policy": "set_missing_before_fold_local_imputation",
        "EBL_zero_tokens_casefolded": ["minimal", "min", "trace", "0", "none"],
        "EBL_unrecognized_policy": "set_missing_before_fold_local_imputation",
        "resection_codes": [0, 1, 2],
        "resection_encoding": (
            "one_hot_fold_local_modal_imputation_no_missingness_indicator"
        ),
        "categorical_invalid_or_unmapped_policy": (
            "set_missing_before_fold_local_modal_imputation"
        ),
    },
    "dynamic": {
        "features": list(DYNAMIC_FEATURES),
        "source_map": {
            time_step: dict(DYNAMIC_SOURCE_MAP[time_step])
            for time_step in TIME_STEPS
        },
        "structural_missing_slots": [
            [time_step, feature]
            for time_step in TIME_STEPS
            for feature in DYNAMIC_FEATURES
            if DYNAMIC_SOURCE_MAP[time_step][feature] is None
        ],
        "raw_missing_representation": "NaN",
        "unrecognized_nonmissing_numeric_policy": (
            "set_missing_before_event_detection_and_fold_local_scaling"
        ),
        "BT_valid_range_inclusive_celsius": list(BT_VALID_RANGE),
        "BT_outside_range_policy": "set_missing_before_event_detection",
        "CRP_left_censor_policy": CRP_LEFT_CENSOR_POLICY,
        "CRP_left_censor_pattern": CRP_LEFT_CENSOR_PATTERN,
        "scaler_fit_scope": (
            "observed_values_from_inner_training_episodes_and_only_slots_at_or_before_group_cutoff"
        ),
        "scaler": "per_feature_population_standardization",
        "within_episode_imputation": "causal_forward_fill_only_before_scaling",
        "backward_fill": False,
        "constant_feature_scale": 1.0,
        "initial_missing_after_scaling": (
            "zero_equivalent_to_inner_training_observed_value_mean"
        ),
        "missingness_mask_used_as_model_input": MASK_USED_AS_MODEL_INPUT,
        "update_mask_used_as_model_input": False,
        "event_POD_indices_used_as_value_channels": False,
        "recurrent_encoding": "event_only_cumulative_state",
        "event_definition": (
            "valid_POD_with_at_least_one_new_valid_source_measurement"
        ),
        "no_measurement_POD_policy": "omit_recurrent_state_no_dummy_event",
        "max_events_per_episode": len(TIME_STEPS),
        "event_padding": {
            "value_channels": 0.0,
            "POD_index": -1,
        },
    },
    "leakage_guards": {
        "outcome_columns_forbidden": sorted(FORBIDDEN_OUTCOME_FEATURES),
        "identifier_columns_forbidden": sorted(FORBIDDEN_IDENTIFIER_FEATURES),
        "DG_PPG_POD5_POD6_excluded_from_scaler_fit": True,
        "future_prefix_values_zeroed": True,
        "missingness_and_update_masks_internal_only": True,
        "split_source": "locked_nested_fold_manifest_only",
    },
}
FEATURE_MANIFEST_PAYLOAD = _freeze(_FEATURE_MANIFEST_MUTABLE)
FEATURE_MANIFEST_SHA256 = hashlib.sha256(
    _canonical_json(FEATURE_MANIFEST_PAYLOAD).encode("utf-8")
).hexdigest()


def _required_columns(frame: pd.DataFrame, columns: Sequence[str], *, context: str) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise FeatureContractError(
            f"{context}: missing required source columns (count={len(missing)})"
        )


def _source_missing_mask(series: pd.Series) -> pd.Series:
    mask = series.isna()
    if pd.api.types.is_object_dtype(series.dtype) or pd.api.types.is_string_dtype(
        series.dtype
    ):
        mask = mask | series.astype("string").str.strip().eq("").fillna(False)
    return mask.astype(bool)


def _strict_numeric(series: pd.Series, *, column: str) -> pd.Series:
    missing = _source_missing_mask(series)
    parsed = pd.to_numeric(series.mask(missing), errors="coerce").astype("float64")
    invalid = (~missing) & (parsed.isna() | ~np.isfinite(parsed))
    return parsed.mask(missing | invalid)


def _parse_operation_minutes(series: pd.Series, *, column: str) -> pd.Series:
    """Parse the documented minute forms (for example ``120``/``200min``)."""

    missing = _source_missing_mask(series)
    text = series.astype("string").str.strip().str.casefold()
    minutes = pd.to_numeric(
        text.str.extract(OP_TIME_MINUTE_PATTERN, expand=False),
        errors="coerce",
    ).astype("float64")
    invalid = (~missing) & (minutes.isna() | ~np.isfinite(minutes))
    return minutes.mask(missing | invalid)


def _parse_crp(series: pd.Series, *, column: str) -> pd.Series:
    """Apply the locked Stage 1 left-censor rule to a CRP source column."""

    missing = _source_missing_mask(series)
    text = series.astype("string").str.strip()
    numeric = pd.to_numeric(text.mask(missing), errors="coerce").astype("float64")
    reported_limit = pd.to_numeric(
        text.str.extract(CRP_LEFT_CENSOR_PATTERN, expand=False),
        errors="coerce",
    )
    valid_left_censor = (
        reported_limit.notna()
        & np.isfinite(reported_limit)
        & reported_limit.gt(0)
    )
    numeric = numeric.mask(valid_left_censor, reported_limit / 2.0)
    invalid = (~missing) & (numeric.isna() | ~np.isfinite(numeric))
    return numeric.mask(missing | invalid)


def _parse_dynamic_source(
    series: pd.Series,
    *,
    feature: str,
    column: str,
) -> pd.Series:
    if feature == "CRP":
        return _parse_crp(series, column=column)
    parsed = _strict_numeric(series, column=column)
    if feature == "BT_max":
        lower, upper = BT_VALID_RANGE
        parsed = parsed.mask(parsed.notna() & ~parsed.between(lower, upper))
    return parsed


def _strict_integer_code(
    series: pd.Series,
    *,
    column: str,
    allowed: frozenset[int],
) -> tuple[pd.Series, pd.Series]:
    missing = _source_missing_mask(series)
    parsed = pd.to_numeric(series.mask(missing), errors="coerce").astype("float64")
    invalid_numeric = (~missing) & (
        parsed.isna() | ~np.isfinite(parsed) | (parsed != np.floor(parsed))
    )
    invalid_domain = (~missing) & ~parsed.isin(allowed)
    coerced_missing = missing | invalid_numeric | invalid_domain
    return parsed.mask(coerced_missing), coerced_missing


def parse_intraoperative(frame: pd.DataFrame) -> pd.DataFrame:
    """Parse the exact approved B block into a numeric model matrix.

    Open (0) and conversion-to-open (3) share ``B_is_open``.  Missing approach
    and resection values are represented as ``NaN`` across their complete
    one-hot group.  The runner must modal-impute each group using inner-training
    data only; no explicit missingness indicator is exposed to the model.
    """

    if not isinstance(frame, pd.DataFrame):
        raise FeatureContractError("parse_intraoperative: frame must be a DataFrame")
    _required_columns(
        frame,
        INTRAOPERATIVE_SOURCE_COLUMNS,
        context="parse_intraoperative",
    )

    op_time = _parse_operation_minutes(
        frame[OP_TIME_SOURCE_COLUMN], column=OP_TIME_SOURCE_COLUMN
    )

    ebl_source = frame[EBL_SOURCE_COLUMN]
    ebl_missing = _source_missing_mask(ebl_source)
    ebl_normalized = ebl_source.astype("string").str.strip().str.casefold()
    zero_tokens = frozenset({"minimal", "min", "trace", "0", "none"})
    ebl_for_parse = ebl_source.mask(ebl_normalized.isin(zero_tokens), 0.0)
    ebl = pd.to_numeric(
        ebl_for_parse.mask(ebl_missing), errors="coerce"
    ).astype("float64")
    if bool((ebl.dropna() < 0).any()):
        raise FeatureContractError(f"{EBL_SOURCE_COLUMN}: negative value")

    approach, approach_missing = _strict_integer_code(
        frame[APPROACH_SOURCE_COLUMN],
        column=APPROACH_SOURCE_COLUMN,
        allowed=frozenset({0, 1, 2, 3}),
    )
    resection, resection_missing = _strict_integer_code(
        frame[RESECTION_SOURCE_COLUMN],
        column=RESECTION_SOURCE_COLUMN,
        allowed=frozenset({0, 1, 2}),
    )

    parsed = pd.DataFrame(index=frame.index)
    parsed[OP_TIME_SOURCE_COLUMN] = op_time
    parsed[EBL_SOURCE_COLUMN] = ebl
    parsed["B_is_open"] = approach.isin([0.0, 3.0]).astype("float64")
    parsed["B_is_lap"] = approach.eq(1.0).fillna(False).astype("float64")
    parsed["B_is_robot"] = approach.eq(2.0).fillna(False).astype("float64")
    parsed.loc[
        approach_missing,
        list(INTRAOPERATIVE_CATEGORICAL_GROUPS[0]),
    ] = np.nan
    for code in (0, 1, 2):
        parsed[f"B_resection_{code}"] = (
            resection.eq(float(code)).fillna(False).astype("float64")
        )
    parsed.loc[
        resection_missing,
        list(INTRAOPERATIVE_CATEGORICAL_GROUPS[1]),
    ] = np.nan
    parsed = parsed.loc[:, INTRAOPERATIVE_MODEL_COLUMNS].astype("float64")

    if tuple(parsed.columns) != INTRAOPERATIVE_MODEL_COLUMNS:
        raise FeatureContractError("parse_intraoperative: output schema drift")
    if any(not pd.api.types.is_numeric_dtype(dtype) for dtype in parsed.dtypes):
        raise FeatureContractError("parse_intraoperative: non-numeric output")
    return parsed


def build_dynamic_raw(frame: pd.DataFrame) -> np.ndarray:
    """Build the unscaled ``episode x POD0..6 x feature`` tensor.

    Source missingness and structural missingness remain ``NaN``.  Missingness
    is converted to zero only after a fold-local scaler has been fitted.
    """

    if not isinstance(frame, pd.DataFrame):
        raise FeatureContractError("build_dynamic_raw: frame must be a DataFrame")
    dynamic_columns = _ordered_unique(
        source
        for time_step in TIME_STEPS
        for source in DYNAMIC_SOURCE_MAP[time_step].values()
        if source is not None
    )
    _required_columns(frame, dynamic_columns, context="build_dynamic_raw")

    raw = np.full(
        (len(frame), len(TIME_STEPS), len(DYNAMIC_FEATURES)),
        np.nan,
        dtype=np.float64,
    )
    cache: dict[str, np.ndarray] = {}
    for time_index, time_step in enumerate(TIME_STEPS):
        for feature_index, feature in enumerate(DYNAMIC_FEATURES):
            source = DYNAMIC_SOURCE_MAP[time_step][feature]
            if source is None:
                continue
            if source not in cache:
                cache[source] = _parse_dynamic_source(
                    frame[source], feature=feature, column=source
                ).to_numpy(
                    dtype=np.float64,
                    copy=True,
                )
            raw[:, time_index, feature_index] = cache[source]
    return raw


@dataclass(frozen=True)
class DynamicScalerState:
    """Fold-local per-feature scaler state."""

    mean: np.ndarray
    scale: np.ndarray
    observation_count: np.ndarray
    feature_names: tuple[str, ...] = DYNAMIC_FEATURES
    time_steps: tuple[str, ...] = TIME_STEPS

    def __post_init__(self) -> None:
        expected = (len(DYNAMIC_FEATURES),)
        for name in ("mean", "scale", "observation_count"):
            value = np.asarray(getattr(self, name))
            if value.shape != expected:
                raise FeatureContractError(f"scaler state {name}: invalid shape")
            copied = value.copy()
            copied.setflags(write=False)
            object.__setattr__(self, name, copied)
        if self.feature_names != DYNAMIC_FEATURES or self.time_steps != TIME_STEPS:
            raise FeatureContractError("scaler state feature/time contract mismatch")
        if not np.all(np.isfinite(self.mean)):
            raise FeatureContractError("scaler state mean is not finite")
        if not np.all(np.isfinite(self.scale)) or bool(np.any(self.scale <= 0)):
            raise FeatureContractError("scaler state scale must be finite and positive")
        if bool(np.any(self.observation_count <= 0)):
            raise FeatureContractError("scaler state feature without training observation")


@dataclass(frozen=True)
class DynamicEventBatch:
    """Padded event-only recurrent inputs.

    ``values`` has shape ``(episodes, 7, 13)``.  Only the first ``lengths[i]``
    rows are real update events; remaining rows are zero padding.
    ``pod_indices`` stores the corresponding POD index and uses ``-1`` only for
    padding.  Neither an observed-value mask nor an update mask is exposed as a
    model input.
    """

    values: np.ndarray
    pod_indices: np.ndarray
    lengths: np.ndarray

    def __post_init__(self) -> None:
        values = np.asarray(self.values)
        pod_indices = np.asarray(self.pod_indices)
        lengths = np.asarray(self.lengths)
        if values.ndim != 3 or values.shape[1:] != (
            len(TIME_STEPS),
            len(DYNAMIC_FEATURES),
        ):
            raise FeatureContractError("event values have invalid shape")
        if pod_indices.shape != (values.shape[0], len(TIME_STEPS)):
            raise FeatureContractError("event POD indices have invalid shape")
        if lengths.shape != (values.shape[0],):
            raise FeatureContractError("event lengths have invalid shape")
        if values.dtype != np.float32 or not np.all(np.isfinite(values)):
            raise FeatureContractError("event values must be finite float32")
        if not np.issubdtype(pod_indices.dtype, np.integer):
            raise FeatureContractError("event POD indices must be integer")
        if not np.issubdtype(lengths.dtype, np.integer):
            raise FeatureContractError("event lengths must be integer")
        if bool(np.any((lengths < 0) | (lengths > len(TIME_STEPS)))):
            raise FeatureContractError("event lengths outside 0..7")
        for row_index, length_value in enumerate(lengths):
            length = int(length_value)
            emitted = pod_indices[row_index, :length]
            padded = pod_indices[row_index, length:]
            if bool(np.any((emitted < 0) | (emitted >= len(TIME_STEPS)))):
                raise FeatureContractError("event POD index outside POD0..POD6")
            if length > 1 and bool(np.any(np.diff(emitted) <= 0)):
                raise FeatureContractError("event POD indices are not increasing")
            if bool(np.any(padded != -1)):
                raise FeatureContractError("event POD padding must be -1")
            if bool(np.any(values[row_index, length:, :] != 0.0)):
                raise FeatureContractError("event value padding must be zero")
        for name, value in (
            ("values", values),
            ("pod_indices", pod_indices.astype(np.int64, copy=False)),
            ("lengths", lengths.astype(np.int64, copy=False)),
        ):
            copied = value.copy()
            copied.setflags(write=False)
            object.__setattr__(self, name, copied)


def _validated_raw(raw: np.ndarray) -> np.ndarray:
    try:
        values = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise FeatureContractError("dynamic raw tensor is not numeric") from exc
    expected_tail = (len(TIME_STEPS), len(DYNAMIC_FEATURES))
    if values.ndim != 3 or values.shape[1:] != expected_tail:
        raise FeatureContractError(
            "dynamic raw tensor must have shape "
            f"(n,{len(TIME_STEPS)},{len(DYNAMIC_FEATURES)})"
        )
    if bool(np.isinf(values).any()):
        raise FeatureContractError("dynamic raw tensor contains infinity")
    return values


def _validated_groups(groups: Sequence[object], *, n_rows: int) -> tuple[str, ...]:
    if isinstance(groups, (str, bytes)):
        raise FeatureContractError("groups must be one value per episode")
    values = tuple(groups)
    if len(values) != n_rows:
        raise FeatureContractError("groups length does not match episode count")
    normalized: list[str] = []
    for value in values:
        if pd.isna(value) or not isinstance(value, str) or value not in GROUP_LAST_INDEX:
            raise FeatureContractError("groups contains missing or unsupported value")
        normalized.append(value)
    return tuple(normalized)


def _validated_train_indices(
    train_indices: Sequence[int],
    *,
    n_rows: int,
) -> np.ndarray:
    if isinstance(train_indices, (str, bytes)):
        raise FeatureContractError("train_indices must be integer positions")
    positions: list[int] = []
    for value in tuple(train_indices):
        if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, np.integer)
        ):
            raise FeatureContractError("train_indices must contain integers only")
        position = int(value)
        if position < 0 or position >= n_rows:
            raise FeatureContractError("train_indices contains out-of-range position")
        positions.append(position)
    if not positions:
        raise FeatureContractError("train_indices is empty")
    if len(set(positions)) != len(positions):
        raise FeatureContractError("train_indices contains duplicate position")
    return np.asarray(positions, dtype=np.int64)


def fit_dynamic_scaler(
    raw: np.ndarray,
    train_indices: Sequence[int],
    groups: Sequence[object],
) -> DynamicScalerState:
    """Fit a per-feature scaler on inner-training, observable cells only.

    The scaler uses actually observed values; a forward-filled value does not
    receive extra statistical weight.  For a DG/PPG episode, POD5 and POD6 are
    excluded *before* computing every
    mean, standard deviation, and observation count.  Consequently those cells
    cannot influence preprocessing even if the raw source happens to contain a
    value.  TG/PG contributes through POD6.
    """

    values = _validated_raw(raw)
    normalized_groups = _validated_groups(groups, n_rows=len(values))
    positions = _validated_train_indices(train_indices, n_rows=len(values))

    observable = np.zeros(values.shape[:2], dtype=bool)
    for position in positions:
        last_index = GROUP_LAST_INDEX[normalized_groups[int(position)]]
        observable[int(position), : last_index + 1] = True
    training_values = values[positions]
    training_observable = observable[positions]

    means = np.empty(len(DYNAMIC_FEATURES), dtype=np.float64)
    scales = np.empty(len(DYNAMIC_FEATURES), dtype=np.float64)
    counts = np.empty(len(DYNAMIC_FEATURES), dtype=np.int64)
    for feature_index, feature in enumerate(DYNAMIC_FEATURES):
        feature_values = training_values[:, :, feature_index]
        selected = feature_values[
            training_observable & ~np.isnan(feature_values)
        ]
        if selected.size == 0:
            raise FeatureContractError(
                f"fit_dynamic_scaler: no observable training values for {feature}"
            )
        means[feature_index] = float(np.mean(selected))
        standard_deviation = float(np.std(selected, ddof=0))
        scales[feature_index] = (
            standard_deviation if standard_deviation > 0.0 else 1.0
        )
        counts[feature_index] = int(selected.size)
    return DynamicScalerState(
        mean=means,
        scale=scales,
        observation_count=counts,
    )


def _validated_landmark_index(landmark_index: int | None) -> int | None:
    if landmark_index is None:
        return None
    if isinstance(landmark_index, (bool, np.bool_)) or not isinstance(
        landmark_index, (int, np.integer)
    ):
        raise FeatureContractError("landmark_index must be an integer POD position")
    normalized = int(landmark_index)
    if normalized < 0 or normalized >= len(TIME_STEPS):
        raise FeatureContractError("landmark_index is outside POD0..POD6")
    return normalized


def _causal_locf(
    values: np.ndarray,
    groups: tuple[str, ...],
    *,
    landmark_index: int | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Forward fill within an episode without reading any future slot.

    Returns the filled tensor and an internal observed-value mask.  The mask is
    intentionally not returned by the public transform and is never a model
    channel.
    """

    filled = np.full_like(values, np.nan, dtype=np.float64)
    observed_mask = np.zeros(values.shape, dtype=bool)
    for row_index, group in enumerate(groups):
        effective_last = GROUP_LAST_INDEX[group]
        if landmark_index is not None:
            effective_last = min(effective_last, landmark_index)
        for feature_index in range(len(DYNAMIC_FEATURES)):
            last_observed = np.nan
            for time_index in range(effective_last + 1):
                current = values[row_index, time_index, feature_index]
                if not np.isnan(current):
                    last_observed = current
                    observed_mask[row_index, time_index, feature_index] = True
                if not np.isnan(last_observed):
                    filled[row_index, time_index, feature_index] = last_observed
    return filled, observed_mask


def transform_dynamic(
    raw: np.ndarray,
    state: DynamicScalerState,
    groups: Sequence[object],
    landmark_index: int | None = None,
) -> np.ndarray:
    """Create a causal cumulative prediction tensor.

    Within each episode and feature, an observed value can carry forward only
    to the current or a later POD.  No future value can fill an earlier slot.
    Initial missing values remain missing through scaling and then become zero,
    which is the inner-training observed-value mean in standardised space.
    ``landmark_index`` creates a POD-k snapshot by zeroing every k+1+ slot.
    The returned model tensor always has exactly 13 value channels; no mask is
    concatenated.
    """

    values = _validated_raw(raw)
    if not isinstance(state, DynamicScalerState):
        raise FeatureContractError("state must be a DynamicScalerState")
    normalized_groups = _validated_groups(groups, n_rows=len(values))
    normalized_landmark = _validated_landmark_index(landmark_index)

    causal_values, _internal_observed_mask = _causal_locf(
        values,
        normalized_groups,
        landmark_index=normalized_landmark,
    )
    transformed = (
        causal_values - state.mean[None, None, :]
    ) / state.scale[None, None, :]
    transformed = np.nan_to_num(
        transformed,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    for row_index, group in enumerate(normalized_groups):
        last_index = GROUP_LAST_INDEX[group]
        if normalized_landmark is not None:
            last_index = min(last_index, normalized_landmark)
        transformed[row_index, last_index + 1 :, :] = 0.0
    if not np.all(np.isfinite(transformed)):
        raise FeatureContractError("transform_dynamic produced non-finite values")
    return transformed.astype(np.float32, copy=False)


def transform_dynamic_events(
    raw: np.ndarray,
    state: DynamicScalerState,
    groups: Sequence[object],
    landmark_index: int | None = None,
) -> DynamicEventBatch:
    """Compress cumulative dynamic states to genuine measurement events.

    A recurrent update is emitted only for a valid POD containing at least one
    newly observed, clinically valid source value.  A calendar day with no new
    measurement is omitted rather than represented by a repeated LOCF state or
    a dummy zero state.  At a real event the value vector is the causal
    cumulative state available at the *end* of that POD.  This is daily
    end-of-POD updating, not intra-day real-time inference.

    ``landmark_index`` excludes every later source cell before event detection.
    The internal observed/update masks determine compression only and are not
    returned or concatenated to the 13 model value channels.  Episodes with no
    valid update have length zero; consumers must use the static branch rather
    than inventing a recurrent event.
    """

    values = _validated_raw(raw)
    if not isinstance(state, DynamicScalerState):
        raise FeatureContractError("state must be a DynamicScalerState")
    normalized_groups = _validated_groups(groups, n_rows=len(values))
    normalized_landmark = _validated_landmark_index(landmark_index)

    causal_values, internal_observed_mask = _causal_locf(
        values,
        normalized_groups,
        landmark_index=normalized_landmark,
    )
    # An event exists only when the current POD contributes at least one new
    # parsed source value.  Carry-forward cells never create an update event.
    internal_update_mask = internal_observed_mask.any(axis=2)
    standardized = (
        causal_values - state.mean[None, None, :]
    ) / state.scale[None, None, :]
    standardized = np.nan_to_num(
        standardized,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    ).astype(np.float32, copy=False)

    event_values = np.zeros_like(standardized, dtype=np.float32)
    event_pod_indices = np.full(
        (len(values), len(TIME_STEPS)),
        -1,
        dtype=np.int64,
    )
    lengths = np.zeros(len(values), dtype=np.int64)
    for row_index in range(len(values)):
        event_indices = np.flatnonzero(internal_update_mask[row_index])
        length = int(event_indices.size)
        lengths[row_index] = length
        if length == 0:
            continue
        event_values[row_index, :length, :] = standardized[
            row_index, event_indices, :
        ]
        event_pod_indices[row_index, :length] = event_indices

    return DynamicEventBatch(
        values=event_values,
        pod_indices=event_pod_indices,
        lengths=lengths,
    )


def _forbidden_feature_reason(feature: str) -> str | None:
    normalized = feature.strip().casefold()
    exact_identifiers = {value.casefold() for value in FORBIDDEN_IDENTIFIER_FEATURES}
    exact_outcomes = {value.casefold() for value in FORBIDDEN_OUTCOME_FEATURES}
    if normalized in exact_identifiers:
        return "identifier"
    if normalized in exact_outcomes:
        return "outcome"
    identifier_fragments = (
        "patient_id",
        "research_id",
        "surgery_id",
        "episode_key",
        "환자번호",
        "연구번호",
        "수술번호",
    )
    if any(fragment in normalized for fragment in identifier_fragments):
        return "identifier"
    outcome_fragments = (
        "eras_success",
        "canonical_outcome",
        "readmission_status",
        "complication_status",
        "discharge_status",
        "modeling_eligible",
    )
    if any(fragment in normalized for fragment in outcome_fragments):
        return "outcome"
    return None


def validate_feature_contract(
    feature_names: Sequence[str] | None = None,
) -> bool:
    """Validate the immutable contract and optionally a proposed model schema."""

    if len(STATIC_STAGE1_FEATURES) != 19 or len(set(STATIC_STAGE1_FEATURES)) != 19:
        raise FeatureContractError("Stage 1 feature contract is not exact 19")
    if len(TIME_STEPS) != 7 or len(DYNAMIC_FEATURES) != 13:
        raise FeatureContractError("dynamic feature/time dimensions drifted")
    if MASK_USED_AS_MODEL_INPUT is not False:
        raise FeatureContractError("missingness mask must not be a model input")
    if dict(GROUP_LAST_INDEX) != {"DG_PPG": 4, "TG_PG": 6}:
        raise FeatureContractError("surgery-group cutoff contract drifted")
    if tuple(DYNAMIC_SOURCE_MAP) != TIME_STEPS:
        raise FeatureContractError("dynamic source-map time order drifted")
    if DYNAMIC_SOURCE_MAP["POD0"]["BT_max"] != "E_BT_max_POD0":
        raise FeatureContractError("approved POD0 BT source is missing")
    for time_step in TIME_STEPS:
        if tuple(DYNAMIC_SOURCE_MAP[time_step]) != DYNAMIC_FEATURES:
            raise FeatureContractError("dynamic source-map feature order drifted")
    if tuple(INTRAOPERATIVE_MODEL_COLUMNS) != (
        OP_TIME_SOURCE_COLUMN,
        EBL_SOURCE_COLUMN,
        "B_is_open",
        "B_is_lap",
        "B_is_robot",
        "B_resection_0",
        "B_resection_1",
        "B_resection_2",
    ):
        raise FeatureContractError("intraoperative model schema drifted")
    if INTRAOPERATIVE_CATEGORICAL_GROUPS != (
        ("B_is_open", "B_is_lap", "B_is_robot"),
        ("B_resection_0", "B_resection_1", "B_resection_2"),
    ):
        raise FeatureContractError("intraoperative categorical groups drifted")

    observed_sha256 = hashlib.sha256(
        _canonical_json(FEATURE_MANIFEST_PAYLOAD).encode("utf-8")
    ).hexdigest()
    if observed_sha256 != FEATURE_MANIFEST_SHA256:
        raise FeatureContractError("feature manifest SHA-256 mismatch")

    proposed = (
        tuple(STATIC_STAGE1_FEATURES)
        + tuple(INTRAOPERATIVE_MODEL_COLUMNS)
        + tuple(DYNAMIC_FEATURES)
        if feature_names is None
        else tuple(feature_names)
    )
    if any(not isinstance(feature, str) or not feature.strip() for feature in proposed):
        raise FeatureContractError("feature names must be nonempty strings")
    forbidden = [
        (feature, _forbidden_feature_reason(feature))
        for feature in proposed
        if _forbidden_feature_reason(feature) is not None
    ]
    if forbidden:
        reasons = sorted({reason for _, reason in forbidden if reason is not None})
        raise FeatureContractError(
            "forbidden Stage 2 feature detected "
            f"(count={len(forbidden)}, kinds={','.join(reasons)})"
        )
    return True


# Fail at import if the source contract itself is internally inconsistent.
validate_feature_contract()


__all__ = [
    "APPROACH_SOURCE_COLUMN",
    "BT_VALID_RANGE",
    "CRP_LEFT_CENSOR_PATTERN",
    "CRP_LEFT_CENSOR_POLICY",
    "DYNAMIC_FEATURES",
    "DYNAMIC_SOURCE_MAP",
    "DynamicEventBatch",
    "DynamicScalerState",
    "EBL_SOURCE_COLUMN",
    "FEATURE_MANIFEST_PAYLOAD",
    "FEATURE_MANIFEST_SHA256",
    "FEATURE_POLICY_VERSION",
    "FeatureContractError",
    "GROUP_LAST_INDEX",
    "INTRAOPERATIVE_CATEGORICAL_GROUPS",
    "INTRAOPERATIVE_MODEL_COLUMNS",
    "INTRAOPERATIVE_NUMERIC_COLUMNS",
    "INTRAOPERATIVE_PASSTHROUGH_COLUMNS",
    "INTRAOPERATIVE_SOURCE_COLUMNS",
    "MASK_USED_AS_MODEL_INPUT",
    "NON_STAGE1_SOURCE_COLUMNS",
    "OP_TIME_MINUTE_PATTERN",
    "OP_TIME_SOURCE_COLUMN",
    "RESECTION_SOURCE_COLUMN",
    "STAGE1_FEATURE_MANIFEST_SHA256",
    "STAGE2_SOURCE_COLUMNS",
    "STATIC_STAGE1_FEATURES",
    "TIME_STEPS",
    "build_dynamic_raw",
    "fit_dynamic_scaler",
    "parse_intraoperative",
    "transform_dynamic",
    "transform_dynamic_events",
    "validate_feature_contract",
]
