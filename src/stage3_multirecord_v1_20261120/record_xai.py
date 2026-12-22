"""고정 모델의 문서 종류별 제외 실험. 공유용 보고에는 사전 지정한 집계만 쓴다."""
import numpy as np

from documents import RECORD_TYPES
from evaluation_contract import ensure


def evaluated_full(path, episodes):
    """해당 코호트의 완료된 전체 입력 평가와 순서·레이블·POD 축을 대조한다."""
    with np.load(path, allow_pickle=False) as saved:
        scores = saved["augmented_probability"]
        ensure(np.array_equal(saved["episode_key"], [e.key for e in episodes])
               and np.array_equal(saved["patient"], [e.patient for e in episodes])
               and np.array_equal(saved["fold"], [e.inner_fold for e in episodes])
               and np.array_equal(saved["group"], [e.surgery_group for e in episodes])
               and np.array_equal(saved["failure"], [1 - e.canonical_label for e in episodes])
               and np.array_equal(saved["pod"], np.arange(7))
               and scores.shape == (len(episodes), 7)
               and np.array_equal(saved["evaluable"], np.isfinite(scores)), "XAI_EVALUATION_POPULATION_CHANGED")
    return scores


def check_full(actual, saved):
    ensure(actual.shape == saved.shape
           and np.array_equal(np.isfinite(actual), np.isfinite(saved))
           and np.allclose(actual, saved, equal_nan=True, rtol=1e-6, atol=1e-7),
           "XAI_FULL_PREDICTIONS_CHANGED")


def effect(delta):
    return {"mean_change": float(np.mean(delta)),
            "mean_absolute_change": float(np.mean(np.abs(delta)))}


def summarize(episodes, full, masked, present, landmarks, minimum):
    """결합 입력의 본문 토큰이 landmark까지 남은 수술에서 변화를 구하고, 고유 환자는 한 번만 센다."""
    ensure(minimum == 10, "XAI_SMALL_CELL_POLICY_CHANGED")
    shape = (len(episodes), 7)
    ensure(full.shape == shape and set(masked) == set(present) == set(RECORD_TYPES), "XAI_INCOMPLETE_GRID")
    patients = np.asarray([e.patient for e in episodes])
    groups = np.asarray([e.surgery_group for e in episodes])
    failure = np.asarray([1 - e.canonical_label for e in episodes])
    rows = {f"{group}_POD{pod}": {} for group, pod in landmarks}
    for family in RECORD_TYPES:
        removed = masked[family]
        exposure = present[family]
        ensure(removed.shape == exposure.shape == shape and exposure.dtype == np.bool_
               and np.array_equal(np.isfinite(full), np.isfinite(removed)), "XAI_POD_SUPPORT_CHANGED")
        for group, pod in landmarks:
            row = rows[f"{group}_POD{pod}"]
            eligible = (groups == group) & np.isfinite(full[:, pod])
            exposed = eligible & exposure[:, pod]
            if any(np.unique(patients[exposed & (failure == y)]).size < minimum for y in (0, 1)):
                row[family] = {"status": "SUPPRESSED"}
                continue
            delta = full[:, pod] - removed[:, pod]
            block = {"status": "AVAILABLE", "with_record_by_pod": effect(delta[exposed])}
            total = np.unique(patients[eligible]).size
            covered = np.unique(patients[exposed]).size
            absent = eligible & ~exposed
            # 전체·보유 수의 차이 또는 두 평균의 조합에서 미보유 소수 셀이 드러나는 것을 막는다.
            if any(0 < n < minimum for n in (total - covered, np.unique(patients[absent]).size, absent.sum())):
                block["coverage"] = {"status": "SUPPRESSED"}
            else:
                block["coverage"] = {"eligible_patients": int(total), "with_record_patients": int(covered),
                                     "eligible_episodes": int(eligible.sum()), "with_record_episodes": int(exposed.sum())}
                block["all_evaluable"] = effect(delta[eligible])
            row[family] = block
    return rows
