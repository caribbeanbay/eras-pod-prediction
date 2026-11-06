"""고정 Stage3 예측의 임상 POD 추가 보고. import 시 파일·자료 접근 없음.

연구자 실행 전용. 모델 적합·추론·재보정·임계값 최적화는 하지 않는다.
기존 AUROC/AP/Brier/보정 계수는 완료된 평가 보고서에서 그대로 가져온다.
"""
from __future__ import annotations

import csv
from copy import deepcopy
import json
from pathlib import Path

import numpy as np

COMPARISONS = ("structured_gru", "nursing_transformer", "late_logistic")
LANDMARKS = (("DG_PPG", 2), ("TG_PG", 3), ("TG_PG", 4))
MINIMUM_PATIENTS = 10
CONTINUOUS_METRICS = (
    "failure_auroc", "failure_average_precision", "brier_score",
    "calibration_intercept_in_large", "calibration_slope",
)
OPERATING_METRICS = (
    "sensitivity", "specificity", "ppv", "npv",
    "high_risk_per_100", "missed_failures_per_100",
)


class ClinicalMetricsError(ValueError):
    """실제 자료 값을 포함하지 않는 고정 오류 코드."""


def require(condition, code):
    if not condition:
        raise ClinicalMetricsError(code)


def operating_metrics(y, p, threshold):
    """ERAS 실패=1, p>=threshold를 고위험으로 판정. 분모 0은 NaN."""
    y = np.asarray(y)
    p = np.asarray(p)
    high = p >= threshold
    tp = int(np.sum(high & (y == 1)))
    fp = int(np.sum(high & (y == 0)))
    tn = int(np.sum(~high & (y == 0)))
    fn = int(np.sum(~high & (y == 1)))
    def ratio(numerator, denominator):
        return numerator / denominator if denominator else float("nan")
    return {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "sensitivity": ratio(tp, tp + fn),
        "specificity": ratio(tn, tn + fp),
        "ppv": ratio(tp, tp + fp), "npv": ratio(tn, tn + fn),
        "high_risk_per_100": 100 * ratio(tp + fp, len(y)),
        "missed_failures_per_100": 100 * ratio(fn, len(y)),
    }


def cluster_draws(patients, replicates, seed):
    """환자 순서는 기존 first-appearance 규칙, 중복 추출 횟수 보존."""
    unique = list(dict.fromkeys(patients))
    positions = {p: np.flatnonzero(patients == p) for p in unique}
    rng = np.random.Generator(np.random.PCG64(seed))
    for _ in range(replicates):
        sampled = rng.choice(len(unique), size=len(unique), replace=True)
        yield np.concatenate([positions[unique[int(i)]] for i in sampled])


def interval(point, values, minimum_valid):
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    point_available = bool(np.isfinite(point))
    enough = point_available and len(finite) >= minimum_valid
    bounds = np.quantile(finite, [0.025, 0.975]) if enough else [None, None]
    return {
        "point_estimate": float(point) if point_available else None,
        "lower_95": float(bounds[0]) if enough else None,
        "upper_95": float(bounds[1]) if enough else None,
        "valid_replicates": len(finite),
        "ci_status": "AVAILABLE" if enough else (
            "UNDEFINED_DENOMINATOR" if not point_available else "INSUFFICIENT_VALID_REPLICATES"),
    }


def quantile_bins(p, requested_bins=5):
    """예측확률로만 5개 분위 구간을 만들며 동일 확률을 분리하지 않는다."""
    p = np.asarray(p, dtype=float)
    if not len(p):
        return np.asarray([], dtype=float), np.asarray([], dtype=int)
    edges = np.unique(np.quantile(p, np.linspace(0, 1, requested_bins + 1)))
    if len(edges) == 1:
        return np.asarray([edges[0], edges[0]]), np.zeros(len(p), dtype=int)
    assignments = np.searchsorted(edges[1:-1], p, side="right")
    return edges, assignments


def _validate(episodes, labels_failure, predictions):
    count = len(episodes)
    labels = np.asarray(labels_failure)
    require(count > 0 and labels.shape == (count,) and np.isin(labels, [0, 1]).all(),
            "CLINICAL_LABELS_INVALID")
    keys = [e.key for e in episodes]
    require(len(set(keys)) == count, "CLINICAL_DUPLICATE_EPISODE")
    patients = np.asarray([e.patient for e in episodes], dtype=object)
    groups = np.asarray([e.surgery_group for e in episodes], dtype=object)
    require(all(isinstance(p, str) and p.strip() for p in patients), "CLINICAL_PATIENT_INVALID")
    require(np.isin(groups, ["DG_PPG", "TG_PG"]).all(), "CLINICAL_GROUP_INVALID")
    require(set(predictions) == set(COMPARISONS), "CLINICAL_COMPARISONS_INVALID")
    allowed = np.arange(7)[None, :] <= np.where(groups == "DG_PPG", 4, 6)[:, None]
    arrays, common_mask = {}, None
    for name in COMPARISONS:
        p = np.asarray(predictions[name], dtype=float)
        require(p.shape == (count, 7), "CLINICAL_PROBABILITY_SHAPE_INVALID")
        mask = np.isfinite(p)
        require(not np.isinf(p).any() and ((p[mask] >= 0) & (p[mask] <= 1)).all(),
                "CLINICAL_PROBABILITY_INVALID")
        require(not (mask & ~allowed).any(), "CLINICAL_AFTER_GROUP_CUTOFF")
        if common_mask is None:
            common_mask = mask
        require(np.array_equal(mask, common_mask), "CLINICAL_COMPARISON_MASK_MISMATCH")
        arrays[name] = p
    return labels.astype(int), patients, groups, arrays


def _existing_row(report, name, group, pod):
    rows = report.get("comparisons", {}).get(name, {}).get("pod_metrics", [])
    found = [r for r in rows if r.get("group") == group and r.get("pod") == pod]
    require(len(found) == 1, "CLINICAL_EXISTING_POD_REPORT_MISSING")
    return deepcopy(found[0])


def build_report(episodes, labels_failure, predictions, *, existing_report,
                 thresholds=None, threshold_role=None, replicates=2000,
                 seed=20260830, progress=None):
    """입력 배열 변경이나 파일 I/O가 없는 순수 계산."""
    require(type(replicates) is int and replicates >= 20, "CLINICAL_BOOTSTRAP_INVALID")
    require(type(seed) is int and seed >= 0, "CLINICAL_SEED_INVALID")
    thresholds = [] if thresholds is None else list(thresholds)
    require(len(thresholds) <= 10 and len(set(thresholds)) == len(thresholds)
            and all(np.isfinite(t) and 0 < t < 1 for t in thresholds), "CLINICAL_THRESHOLD_INVALID")
    require((thresholds and threshold_role in {"previously_fixed", "exploratory"})
            or (not thresholds and threshold_role is None), "CLINICAL_THRESHOLD_ROLE_REQUIRED")
    require(existing_report.get("status") == "STAGE3_TEMPORAL_TEST_COMPLETE"
            and existing_report.get("positive_class") == "ERAS_failure", "CLINICAL_EXISTING_REPORT_INVALID")
    y, patients, groups, arrays = _validate(episodes, labels_failure, predictions)
    minimum_valid = int(np.ceil(replicates * 0.95))
    summaries, operating, calibration, jobs = [], [], [], []
    for group, pod in LANDMARKS:
        eligible = groups == group
        for name in COMPARISONS:
            p = arrays[name][:, pod]
            active = eligible & np.isfinite(p)
            ids = patients[active]
            support = [len(set(patients[active & (y == label)])) for label in (0, 1)]
            sufficient = min(support) >= MINIMUM_PATIENTS
            original = _existing_row(existing_report, name, group, pod)
            require(original.get("scored_episodes") == int(active.sum())
                    and original.get("eligible_episodes") == int(eligible.sum())
                    and original.get("scored_patients") == len(set(ids)), "CLINICAL_REPORT_DENOMINATOR_MISMATCH")
            failure = int(y[active].sum())
            summary = {
                "group": group, "pod": pod, "comparison": name,
                "eligible_episodes": int(eligible.sum()), "scored_episodes": int(active.sum()),
                "missing_prediction_episodes": int((eligible & ~active).sum()),
                "scored_patients": len(set(ids)),
                "failure_episodes": failure if sufficient else None,
                "success_episodes": int(active.sum()) - failure if sufficient else None,
                "prevalence": float(y[active].mean()) if sufficient else None,
                "mean_predicted_probability": float(p[active].mean()) if sufficient else None,
                "status": "AVAILABLE" if sufficient else "SUPPRESSED_INSUFFICIENT_CLASS_SUPPORT",
                "existing_pod_performance": original,
            }
            summaries.append(summary)
            if not sufficient:
                continue
            require(original.get("status") == "AVAILABLE", "CLINICAL_EXISTING_STATUS_MISMATCH")
            for t in thresholds:
                point = operating_metrics(y[active], p[active], t)
                row = {"group": group, "pod": pod, "comparison": name, "threshold": t,
                       "threshold_role": threshold_role, "decision_rule": "failure_probability_greater_than_or_equal",
                       "scored_episodes": int(active.sum()),
                       **{key: point[key] for key in ("tp", "fp", "tn", "fn")}, "metrics": {}}
                operating.append(row)
                jobs.append({"kind": "threshold", "active": active, "p": p, "threshold": t,
                             "point": point, "row": row,
                             "draws": {key: [] for key in OPERATING_METRICS}})
            edges, assignments = quantile_bins(p[active])
            full_bins = np.full(len(y), -1, dtype=int)
            full_bins[active] = assignments
            for b in range(max(0, len(edges) - 1)):
                members = active & (full_bins == b)
                n = int(members.sum())
                n_patients = len(set(patients[members]))
                available = n_patients >= MINIMUM_PATIENTS
                row = {"group": group, "pod": pod, "comparison": name, "bin_index": b,
                       "bin_lower": float(edges[b]), "bin_upper": float(edges[b + 1]),
                       "last_bin_includes_upper": b == len(edges) - 2,
                       "episodes": n, "patients": n_patients,
                       "failure_episodes": int(y[members].sum()) if available else None,
                       "mean_predicted_probability": float(p[members].mean()) if available else None,
                       "observed_failure_rate": float(y[members].mean()) if available else None,
                       "ci_lower": None, "ci_upper": None, "valid_replicates": 0,
                       "ci_status": "NOT_COMPUTED",
                       "status": "AVAILABLE" if available else ("EMPTY_BIN" if n == 0 else "SMALL_BIN")}
                calibration.append(row)
                if available:
                    jobs.append({"kind": "bin", "active": members, "row": row, "draws": []})
    for completed, indices in enumerate(cluster_draws(patients, replicates, seed), 1):
        for job in jobs:
            selected = indices[job["active"][indices]]
            if job["kind"] == "threshold":
                values = operating_metrics(y[selected], job["p"][selected], job["threshold"])
                for key in OPERATING_METRICS:
                    job["draws"][key].append(values[key])
            else:
                job["draws"].append(float(y[selected].mean()) if len(selected) else float("nan"))
        if progress and (completed % 250 == 0 or completed == replicates):
            progress({"stage": "CLINICAL_PATIENT_CLUSTER_BOOTSTRAP", "completed": completed,
                      "total": replicates})
    for job in jobs:
        if job["kind"] == "threshold":
            job["row"]["metrics"] = {key: interval(job["point"][key], job["draws"][key], minimum_valid)
                                      for key in OPERATING_METRICS}
        else:
            ci = interval(job["row"]["observed_failure_rate"], job["draws"], minimum_valid)
            job["row"].update(ci_lower=ci["lower_95"], ci_upper=ci["upper_95"],
                              valid_replicates=ci["valid_replicates"], ci_status=ci["ci_status"])
            if ci["ci_status"] == "AVAILABLE" and ci["lower_95"] == ci["upper_95"] and ci["point_estimate"] in (0, 1):
                # 같은 outcome만 있는 구간의 경험적 재표집으로는 불확실성을 추정하기 어렵다.
                job["row"].update(ci_lower=None, ci_upper=None, ci_status="BOUNDARY_DEGENERATE")
    return {
        "status": "STAGE3_CLINICAL_METRICS_COMPLETE", "positive_class": "ERAS_failure",
        "population": "2026_0101_0731_temporal_test", "primary_comparison": "late_logistic",
        "analysis_role": "supplementary_after_initial_test_evaluation",
        "model_training": "NOT_RUN", "model_inference": "NOT_RUN", "recalibration": "NOT_RUN",
        "threshold_selection": "NOT_PERFORMED", "threshold_role": threshold_role,
        "thresholds": thresholds, "finalization": "five_fold_equal_probability_mean",
        "existing_metrics": "COPIED_WITHOUT_REFITTING_FROM_COMPLETED_TEST_REPORT",
        "bootstrap": {"unit": "patient_cluster", "estimand": "episode_weighted", "replicates": replicates,
                      "seed": seed, "minimum_valid_replicates": minimum_valid, "confidence_level": 0.95,
                      "interval": "percentile", "same_draws_across_models_and_landmarks": True,
                      "multiple_comparisons_adjusted": False},
        "calibration_method": {"bins_requested": 5, "strategy": "prediction_quantiles_without_splitting_ties",
                               "edges_fixed_during_bootstrap": True, "interval_type": "pointwise_not_simultaneous_band",
                               "minimum_distinct_patients_per_plotted_bin": MINIMUM_PATIENTS,
                               "smoothing_or_probability_adjustment": False},
        "summary_rows": summaries, "threshold_rows": operating, "calibration_rows": calibration,
    }


def _csv_rows(report):
    for row in report["summary_rows"]:
        common = {k: row[k] for k in ("group", "pod", "comparison", "scored_episodes", "scored_patients")}
        for key in ("eligible_episodes", "missing_prediction_episodes", "failure_episodes", "success_episodes",
                    "prevalence", "mean_predicted_probability"):
            yield {**common, "kind": "cohort", "metric": key, "point_estimate": row[key], "status": row["status"]}
        previous = row["existing_pod_performance"]
        for key in CONTINUOUS_METRICS:
            ci = previous.get("performance", {}).get(key, {})
            point = ci.get("point_estimate", previous.get(key))
            yield {**common, "kind": "existing_performance", "metric": key,
                   "point_estimate": point,
                   **{k: ci.get(k) for k in ("lower_95", "upper_95", "valid_replicates")},
                   "status": (ci.get("ci_status", previous.get("status")) if point is not None else "METRIC_NOT_AVAILABLE")}
    for row in report["threshold_rows"]:
        common = {k: row[k] for k in ("group", "pod", "comparison", "scored_episodes", "threshold", "threshold_role")}
        for key in ("tp", "fp", "tn", "fn"):
            yield {**common, "kind": "confusion_count", "metric": key, "point_estimate": row[key], "status": "AVAILABLE"}
        for key, value in row["metrics"].items():
            yield {**common, "kind": "operating_point", "metric": key,
                   **{k: value[k] for k in ("point_estimate", "lower_95", "upper_95", "valid_replicates")},
                   "status": value["ci_status"]}


def _write_csv(path, rows):
    rows = list(rows)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def text_summary(report):
    lines = ["Stage3 임상 POD 추가 평가", "양성=ERAS 실패; 기존 5-fold 동일 가중 확률 평균",
             "재학습·재추론·확률 재보정·최적 임계값 선택 없음",
             "추가 보고는 초기 Test 평가 후 보완 분석입니다.",
             "20%·30%·50% 등을 지정했다면 비교용 탐색 기준이며 임상 적용 기준으로 확정한 것이 아닙니다.",
             "기존 연속형 성능과 보정 계수는 clinical_metrics.json / clinical_metrics.csv에 원래 값으로 포함합니다.", ""]
    def fmt(value):
        return "NA" if value is None else f"{value:.4f}"
    for row in report["summary_rows"]:
        lines.append(f"[{row['comparison']}] {row['group']} POD{row['pod']}: "
                     f"평가/대상={row['scored_episodes']}/{row['eligible_episodes']}, "
                     f"실패={row['failure_episodes']}, 실패율={fmt(row['prevalence'])}")
    for row in report["threshold_rows"]:
        lines.append(f"\n[{row['comparison']}] {row['group']} POD{row['pod']} "
                     f"기준={row['threshold']:.0%} ({row['threshold_role']}) "
                     f"TP/FP/TN/FN={row['tp']}/{row['fp']}/{row['tn']}/{row['fn']}")
        for key, ci in row["metrics"].items():
            lines.append(f"  {key}={fmt(ci['point_estimate'])} "
                         f"[{fmt(ci['lower_95'])}, {fmt(ci['upper_95'])}] "
                         f"CI={ci['ci_status']} valid={ci['valid_replicates']}")
    lines.extend(["", "보정곡선: 가로=평균 예측 실패확률, 세로=관찰 실패율. 대각선과 가까울수록 일치합니다.",
                  "대각선 위=관찰 실패율이 예측보다 높음, 아래=예측보다 낮음.",
                  "오차막대는 구간별 점별 95% 신뢰구간이며 전체 곡선의 동시 신뢰대가 아닙니다.",
                  "동일 확률은 분리하지 않으므로 실제 구간 수가 5개보다 적을 수 있습니다.",
                  "10명 미만 구간은 곡선에 표시하지 않습니다. NA/빈 구간은 실패율 0이 아닙니다.",
                  "구간의 모든 수술이 성공/실패여서 bootstrap CI가 한 점으로 퇴화하면 BOUNDARY_DEGENERATE로 표시하며 오차막대를 그리지 않습니다.",
                  "민감도=실제 실패 중 고위험 분류 비율. 특이도=실제 성공 중 저위험 분류 비율.",
                  "PPV=고위험 분류 중 실제 실패 비율. NPV=저위험 분류 중 실제 성공 비율.",
                  "high_risk_per_100=100수술당 고위험 분류 수. missed_failures_per_100=100수술당 놓친 실패 수.",
                  "PPV·NPV는 실패율에 영향을 받습니다. NPV 하나만으로 퇴원 가능성을 판단하지 않습니다.",
                  "TG/PG는 표본이 작아 점추정치와 신뢰구간을 함께 해석합니다.",
                  "이 보고서는 서버 내부 집계 결과입니다. 외부 공유 전 기존 연구의 소표본 공개 규칙을 확인하세요."])
    return "\n".join(lines) + "\n"


def write_outputs(report, output_dir):
    """연구자가 명시적으로 호출할 때만 새 결과 폴더 하나를 만든다."""
    from clinical_plots import render_calibration
    output = Path(output_dir)
    require(not output.exists(), "CLINICAL_OUTPUT_ALREADY_EXISTS")
    output.mkdir(parents=True, exist_ok=False)
    _write_csv(output / "clinical_metrics.csv", _csv_rows(report))
    _write_csv(output / "calibration_bins.csv", report["calibration_rows"])
    with (output / "summary.txt").open("x", encoding="utf-8") as handle:
        handle.write(text_summary(report))
    figures = render_calibration(report, output)
    report = {**report, "output_files": ["clinical_metrics.csv", "calibration_bins.csv", "summary.txt", *figures]}
    # 완료 JSON을 마지막에 쓴다. 기존 파일을 덮어쓰지 않는다.
    with (output / "clinical_metrics.json").open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
    return report["output_files"] + ["clinical_metrics.json"]
