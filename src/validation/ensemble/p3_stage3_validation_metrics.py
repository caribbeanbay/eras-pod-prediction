"""연구자 실행용 Stage3 Validation 집계. import 시 자료/파일 접근 없음.

이미 생성된 예측을 평가하는 함수만 제공한다. 학습, 모델 선택, 보정 적합,
파일 저장은 하지 않는다. 기존 POD 집계와 patient-cluster bootstrap을 호출한다.
"""
from __future__ import annotations

from collections.abc import Mapping
import re
from typing import Any

import numpy as np


COMPARISONS = ("structured_gru", "nursing_transformer", "late_logistic")
GROUP_CUTOFFS = {"DG_PPG": 4, "TG_PG": 6}


class ValidationMetricsError(ValueError):
    """환자 값이 없는 고정 오류 코드만 전달한다."""


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise ValidationMetricsError(code)


class _BootstrapProgress:
    """기존 bootstrap의 집계 진행 출력만 callback으로 전달한다."""

    def __init__(self, callback):
        self.callback = callback
        self.buffer = ""

    def write(self, text):
        self.buffer += text
        while "\n" in self.buffer:
            line, self.buffer = self.buffer.split("\n", 1)
            matched = re.search(r"completed=(\d+), total=(\d+)", line)
            if matched:
                self.callback({"stage": "VALIDATION_PATIENT_CLUSTER_BOOTSTRAP",
                               "completed": int(matched[1]), "total": int(matched[2])})
        return len(text)

    def flush(self):
        return None


def _denominators(patients, eligible, active):
    missing = eligible & ~active
    return {
        "eligible_episodes": int(eligible.sum()),
        "scored_episodes": int(active.sum()),
        "missing_prediction_episodes": int(missing.sum()),
        "eligible_patients": int(len(set(patients[eligible]))),
        "scored_patients": int(len(set(patients[active]))),
        "patients_with_missing_prediction_episode": int(len(set(patients[missing]))),
        "patient_count_note": "patients_can_have_both_scored_and_missing_episodes",
    }


def build_validation_report(
    episodes, labels_failure, predictions: Mapping[str, Any], *,
    stage2, temporal, progress=None, metric_backend=None, aggregate_pod=None,
    paired_delta=None,
):
    """고정 예측의 전체/수술군 cutoff 및 모든 POD 성능과 95% CI를 반환한다.

    ``stage2``는 기존 Stage2 development 모듈이다. ``temporal``은 기존
    Stage2 temporal-validation 모듈이며, ``metric_backend``에는 해당 코드가
    ``development._shared_modules()[1]``로 받는 Stage1 temporal 객체를 전달한다.
    ``aggregate_pod``는 합성 검사에서 기존 함수의 순수 본문을 주입하기 위한
    인수이다. 기본값은 기존 ``aggregate_pod_metrics``를 그대로 사용한다.
    ``paired_delta``도 합성 함수 주입용이며 기본값은 기존 실험 함수다.
    late logistic과 GRU의 사전 지정 대응 비교만 수행하며 모델 선택은 하지 않는다.

    예측은 모든 비교군에서 같은 episode 순서와 같은 유효 POD mask여야 한다.
    수술군 마지막 POD의 예측은 모두 있어야 하며, 그 이전 예측이 없는 경우
    기존 규칙에 따라 해당 POD 지표에서만 빠지고 분모에 명시한다.
    """
    _require(metric_backend is not None, "VALIDATION_METRIC_BACKEND_REQUIRED")
    _require(callable(getattr(stage2, "_metrics", None)), "VALIDATION_METRICS_API_INVALID")
    _require(callable(getattr(temporal, "patient_cluster_bootstrap_suite", None)),
             "VALIDATION_BOOTSTRAP_API_INVALID")
    _require((temporal.N_BOOTSTRAP, temporal.BOOTSTRAP_SEED,
              temporal.MIN_VALID_BOOTSTRAP, temporal.MIN_CELL_COUNT)
             == (2000, 20260830, 1900, 10), "VALIDATION_BOOTSTRAP_POLICY_CHANGED")
    _require(isinstance(predictions, Mapping) and set(predictions) == set(COMPARISONS),
             "VALIDATION_COMPARISONS_INVALID")
    count = len(episodes)
    labels = np.asarray(labels_failure)
    _require(count > 0 and labels.shape == (count,) and np.isin(labels, [0, 1]).all(),
             "VALIDATION_LABELS_INVALID")
    labels = labels.astype(np.int64)
    patients = np.asarray([e.patient for e in episodes], dtype=object)
    groups = np.asarray([e.surgery_group for e in episodes], dtype=object)
    _require(all(isinstance(p, str) and p.strip() for p in patients),
             "VALIDATION_PATIENT_IDENTITY_INVALID")
    _require(all(g in GROUP_CUTOFFS for g in groups), "VALIDATION_SURGERY_GROUP_INVALID")
    cutoffs = np.asarray([GROUP_CUTOFFS[g] for g in groups])
    allowed = np.arange(7)[None, :] <= cutoffs[:, None]
    arrays, common_mask = {}, None
    for name in COMPARISONS:
        try:
            probability = np.asarray(predictions[name], dtype=float)
        except (ValueError, TypeError):
            raise ValidationMetricsError("VALIDATION_PROBABILITY_INVALID") from None
        _require(probability.shape == (count, 7), "VALIDATION_PROBABILITY_SHAPE_INVALID")
        _require(not np.isinf(probability).any(), "VALIDATION_PROBABILITY_INVALID")
        finite = np.isfinite(probability)
        _require(((probability[finite] >= 0) & (probability[finite] <= 1)).all(),
                 "VALIDATION_PROBABILITY_INVALID")
        _require(not (finite & ~allowed).any(), "VALIDATION_PREDICTION_AFTER_GROUP_CUTOFF")
        _require(finite[np.arange(count), cutoffs].all(),
                 "VALIDATION_GROUP_CUTOFF_PREDICTION_MISSING")
        if common_mask is None:
            common_mask = finite
        _require(np.array_equal(finite, common_mask), "VALIDATION_COMMON_POD_MASK_MISMATCH")
        arrays[name] = probability
    if aggregate_pod is None:
        from p3_stage3_gru_klue_development import aggregate_pod_metrics
        aggregate_pod = aggregate_pod_metrics

    estimands, destinations, comparisons = {}, {}, {}
    minimum = temporal.MIN_CELL_COUNT

    def register(key, row, eligible, score):
        active = eligible & np.isfinite(score)
        row.update(_denominators(patients, eligible, active))
        support = [len(set(patients[active & (labels == label)])) for label in (0, 1)]
        sufficient = len(set(patients[active])) >= minimum and min(support) >= minimum
        if not sufficient:
            row["status"] = "SUPPRESSED_INSUFFICIENT_CLASS_SUPPORT"
            return
        _require(row.get("status") == "AVAILABLE", "VALIDATION_AGGREGATE_POLICY_MISMATCH")
        estimands[key] = {"mask": active, "probability": score}
        destinations[key] = row

    for name in COMPARISONS:
        if progress:
            progress({"stage": "VALIDATION_POINT_METRICS", "comparison": name})
        probability = arrays[name]
        full_score = probability[np.arange(count), cutoffs]
        full_rows = {}
        for group in ("overall", "DG_PPG", "TG_PG"):
            eligible = np.ones(count, dtype=bool) if group == "overall" else groups == group
            support = [len(set(patients[eligible & (labels == label)])) for label in (0, 1)]
            row = {"group": group,
                   "pod": None if group == "overall" else GROUP_CUTOFFS[group],
                   "definition": "DG_PPG_POD4_TG_PG_POD6_one_prediction_per_episode",
                   "clinical_priority": False}
            if len(set(patients[eligible])) >= minimum and min(support) >= minimum:
                row.update(status="AVAILABLE", episodes=int(eligible.sum()),
                           patients=int(len(set(patients[eligible]))),
                           **stage2._metrics(labels[eligible], full_score[eligible]))
            register(f"{name}:cutoff:{group}", row, eligible, full_score)
            full_rows[group] = row
        pod_rows = aggregate_pod(episodes, labels, probability, stage2=stage2,
                                 min_patients=minimum)
        expected = {(group, pod) for group, last in (("overall", 6), ("DG_PPG", 4), ("TG_PG", 6))
                    for pod in range(last + 1)}
        _require(len(pod_rows) == len(expected)
                 and {(r["group"], r["pod"]) for r in pod_rows} == expected,
                 "VALIDATION_POD_AGGREGATE_SHAPE_INVALID")
        for row in pod_rows:
            group, pod = row["group"], row["pod"]
            eligible = np.ones(count, dtype=bool) if group == "overall" else groups == group
            if pod > 4:
                eligible &= groups == "TG_PG"
            register(f"{name}:pod:{group}:{pod}", row, eligible, probability[:, pod])
        comparisons[name] = {
            "role": "primary_prespecified" if name == "late_logistic" else "reference",
            "group_cutoff_performance": full_rows, "pod_metrics": pod_rows,
        }
    if progress:
        progress({"stage": "VALIDATION_BOOTSTRAP_STARTED", "estimands": len(estimands),
                  "replicates": temporal.N_BOOTSTRAP})
    bootstrap = (temporal.patient_cluster_bootstrap_suite(
        labels, patients, estimands, temporal=metric_backend,
        replicates=temporal.N_BOOTSTRAP, seed=temporal.BOOTSTRAP_SEED,
        minimum_valid=temporal.MIN_VALID_BOOTSTRAP,
        stream=_BootstrapProgress(progress) if progress else None,
    ) if estimands else {})
    _require(set(bootstrap) == set(estimands), "VALIDATION_BOOTSTRAP_OUTPUT_INVALID")
    for key, metrics in bootstrap.items():
        destinations[key]["performance"] = metrics
    if paired_delta is None:
        from p3_stage3_fusion_experiments import paired_delta as existing_paired_delta
        paired_delta = existing_paired_delta
    paired = []
    baseline, candidate = arrays["structured_gru"], arrays["late_logistic"]
    for group, pod in (("overall", None), ("DG_PPG", 2), ("TG_PG", 3), ("TG_PG", 4)):
        eligible = np.ones(count, dtype=bool) if group == "overall" else groups == group
        base_score = baseline[np.arange(count), cutoffs] if pod is None else baseline[:, pod]
        candidate_score = candidate[np.arange(count), cutoffs] if pod is None else candidate[:, pod]
        active = eligible & np.isfinite(base_score) & np.isfinite(candidate_score)
        if progress:
            progress({"stage": "VALIDATION_PAIRED_BOOTSTRAP_STARTED", "group": group,
                      "pod": pod, "comparison": "late_logistic", "reference": "structured_gru"})
        result = paired_delta(labels[active], base_score[active], candidate_score[active],
                              patients[active], replicates=temporal.N_BOOTSTRAP,
                              seed=temporal.BOOTSTRAP_SEED)
        paired.append({"group": group, "pod": pod, "comparison": "late_logistic",
                       "reference": "structured_gru", **result})
        if progress:
            progress({"stage": "VALIDATION_PAIRED_BOOTSTRAP_COMPLETE", "group": group,
                      "pod": pod, "comparison": "late_logistic", "reference": "structured_gru"})
    if progress:
        progress({"stage": "VALIDATION_METRICS_COMPLETE"})
    return {
        "status": "VALIDATION_METRICS_COMPLETE",
        "population": "2024_2025_temporal_validation",
        "positive_class": "ERAS_failure", "primary_comparison": "late_logistic",
        "model_selection": "NOT_PERFORMED",
        "labels_used_for": "final_metrics_only",
        "overall_definition": "DG_PPG_POD4_TG_PG_POD6_not_mean_of_POD_metrics",
        "overall_POD5_6_population": "TG_PG_only",
        "minimum_class_patients": minimum,
        "paired_deltas_role": "prespecified_primary_comparison_no_model_selection",
        "paired_deltas": paired,
        "paired_bootstrap": {
            "unit": "patient_cluster", "replicates_requested": temporal.N_BOOTSTRAP,
            "seed": temporal.BOOTSTRAP_SEED, "confidence_level": 0.95,
            "interval": "percentile", "minimum_class_patients": 10,
            "minimum_valid_replicates": int(temporal.N_BOOTSTRAP * 0.9),
            "validity_rule": "existing_paired_delta_90_percent",
            "difference_direction": "late_logistic_minus_structured_gru",
        },
        "bootstrap": {"unit": "patient_cluster", "estimand": "episode_weighted",
                      "replicates_requested": temporal.N_BOOTSTRAP,
                      "seed": temporal.BOOTSTRAP_SEED,
                      "minimum_valid_replicates": temporal.MIN_VALID_BOOTSTRAP,
                      "confidence_level": 0.95, "interval": "percentile",
                      "same_draws_for_all_comparisons_and_estimands": True,
                      "model_refit": False},
        "comparisons": comparisons,
    }
