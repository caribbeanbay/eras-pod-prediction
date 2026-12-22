"""Test 보정 진단 전용. 고정 확률을 읽은 호출자가 넘기는 배열로만 계산한다."""
import io
import math
from pathlib import Path
from types import SimpleNamespace

from table23_bootstrap import ALL_METRICS, PANELS, _functions


METRICS = ("calibration_intercept_in_large", "calibration_slope")
FRAMES = ("LANDMARK_FIRST", "COHORT_FIRST")
REPLICATES = 2000
MINIMUM_VALID = 1900
MINIMUM_PATIENTS = 10
SEED = 20260830


class DiagnosticUnavailable(ValueError):
    """원 보정 솔버가 단일 지표를 추정할 수 없을 때."""


def load_backend(root):
    """원 프로젝트를 import하지 않고 확인한 수치 계산 함수와 상수만 불러온다."""
    import numpy as np
    import pandas as pd

    src = Path(root).resolve() / "src"
    solver = _functions(
        src / "p3_stage1_calibration_lock.py",
        ("_sigmoid", "_logit", "_validated_binary_outcome", "_fit_logistic_coefficients"),
        "8e4f959549deaece0efa6462bc4435bd0b83b22bf90a2734a5a9778eabfd05e0",
        {"np": np, "PreflightBlocked": DiagnosticUnavailable, "CLIP_EPSILON": 1e-6},
        {"CLIP_EPSILON": 1e-6},
    )
    diagnostic = _functions(
        src / "p3_stage1_temporal_validation_v2.py",
        ("_calibration_intercept_in_large", "_binary_domain", "_single_metric", "_ci"),
        "123ea18cb3180222f44cc7647700bfde8177d99b42f5ec5b1f25630620c7f2c2",
        {"np": np, "math": math, "calibration": solver, "PreflightBlocked": DiagnosticUnavailable},
    )
    bootstrap = _functions(
        src / "p3_stage2_structured_dynamic_temporal_validation_v3_1.py",
        ("patient_cluster_bootstrap_suite",),
        "1efab1aa46f051fe1805f7ee78b8f5d4568341a77e4afbed2a2a76c269256c48",
        {"np": np, "pd": pd, "math": math, "Stage2TemporalBlocked": ValueError,
         "METRIC_NAMES": ALL_METRICS},
        {"N_BOOTSTRAP": REPLICATES, "MIN_VALID_BOOTSTRAP": MINIMUM_VALID,
         "MIN_CELL_COUNT": MINIMUM_PATIENTS, "BOOTSTRAP_SEED": SEED, "METRIC_NAMES": ALL_METRICS},
    )
    return SimpleNamespace(suite=bootstrap.patient_cluster_bootstrap_suite,
                           metric=diagnostic._single_metric, interval=diagnostic._ci)


def calibration(engine, y, ids, groups, score, group, pod, *, frame, metrics=METRICS):
    """Compute only requested diagnostics; confidential support/replicate counts never returned."""
    import numpy as np

    metrics = tuple(metrics)
    if (group, pod) not in PANELS or frame not in FRAMES:
        raise ValueError("UNSUPPORTED_PANEL_OR_FRAME")
    if len(set(metrics)) != len(metrics) or not set(metrics) <= set(METRICS):
        raise ValueError("UNSUPPORTED_METRIC")
    if not metrics:
        return {}
    y, ids, groups = np.asarray(y), np.asarray(ids, dtype=object), np.asarray(groups)
    score = np.asarray(score, dtype=float)
    if (y.ndim != 1 or not len(y) or y.shape != ids.shape or y.shape != groups.shape
            or score.shape != (len(y), 7) or not np.isin(y, [0, 1]).all()
            or not np.isin(groups, ("DG_PPG", "TG_PG")).all()
            or not all(isinstance(person, (str, bytes)) and person.strip() for person in ids)):
        raise ValueError("UNVERIFIED_INPUT_AXES")
    if np.isinf(score).any() or ((score < 0) | (score > 1)).any():
        raise ValueError("INVALID_PROBABILITY")
    p = score[:, pod]
    active = (groups == group) & np.isfinite(p)
    if any(len(set(ids[active & (y == label)])) < MINIMUM_PATIENTS for label in (0, 1)):
        return {name: {"status": "SUPPRESSED_INSUFFICIENT_CLASS_SUPPORT"} for name in metrics}

    # Preserve original episode order and the first-appearance order of patient IDs.
    if frame == "LANDMARK_FIRST":
        y, ids, p = y[active], ids[active], p[active]
        active = np.ones(y.shape, dtype=bool)
    values = {}
    result = {}
    for name in metrics:
        try:
            estimate = engine.metric(name, y[active], p[active])
            if not math.isfinite(estimate):
                raise DiagnosticUnavailable()
            values[name] = estimate
        except (DiagnosticUnavailable, np.linalg.LinAlgError, FloatingPointError):
            result[name] = {"status": "NONESTIMABLE_POINT_ESTIMATE"}
    if not values:
        return result

    # The original suite traverses five metrics. Only the two calibration
    # diagnostics are requested; skipping the others preserves every RNG draw.
    def single_metric(name, labels, prob):
        return engine.metric(name, labels, prob) if name in values else math.nan

    backend = SimpleNamespace(
        _metric_values=lambda labels, prob: {name: values.get(name, math.nan) for name in ALL_METRICS},
        _single_metric=single_metric, _ci=engine.interval,
    )
    with io.StringIO() as private_progress:
        rows = engine.suite(
            y, ids, {"panel": {"mask": active, "probability": p}}, temporal=backend,
            replicates=REPLICATES, seed=SEED, minimum_valid=MINIMUM_VALID, stream=private_progress,
        )["panel"]
    for name in values:
        row = rows[name]
        if row["ci_status"] == "NONESTIMABLE_INSUFFICIENT_VALID_REPLICATES":
            result[name] = {"status": "NONESTIMABLE_INSUFFICIENT_VALID_REPLICATES"}
            continue
        estimate, low, high = (row[k] for k in ("point_estimate", "lower_95", "upper_95"))
        if (row["ci_status"] != "ESTIMATED" or not MINIMUM_VALID <= row["valid_replicates"] <= REPLICATES
                or not all(math.isfinite(x) for x in (estimate, low, high)) or low > high):
            raise ValueError("INVALID_BOOTSTRAP_RESULT")
        result[name] = {"status": "ESTIMATED", "estimate": float(estimate),
                        "low": float(low), "high": float(high)}
    return result
