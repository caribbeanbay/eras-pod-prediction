"""고정 Nursing 입력·예측 대조 및 이번 실행에만 쓰는 원내 예측 저장."""
import hashlib
import os
from pathlib import Path
import tempfile

import numpy as np

from form_episodes import LAST_POD


class EvaluationContractError(ValueError):
    """고정된 비교 조건을 위반했을 때 식별정보 없이 사유를 전달한다."""


def ensure(condition, code):
    if not condition:
        raise EvaluationContractError(code)


def baseline_grid(values, groups):
    probabilities = np.asarray(values, dtype=float)
    cutoffs = np.array([LAST_POD[g] for g in groups])
    ensure(probabilities.shape == (len(groups), 7), "BASELINE_GRID_SHAPE_CHANGED")
    finite = np.isfinite(probabilities)
    ensure(not np.isinf(probabilities).any() and
           ((0 <= probabilities[finite]) & (probabilities[finite] <= 1)).all(), "INVALID_BASELINE_PROBABILITY")
    ensure(finite[np.arange(len(groups)), cutoffs].all() and
           not (finite & (np.arange(7) > cutoffs[:, None])).any(), "BASELINE_CUTOFF_CHANGED")
    return probabilities


def pod_mask(prepared, groups, indices):
    first = prepared.event_pod_indices[indices, 0]
    last = np.array([LAST_POD[g] for g in np.asarray(groups)[indices]])
    ensure((prepared.event_lengths[indices] > 0).all() and ((0 <= first) & (first <= last)).all(),
           "INVALID_STRUCTURED_POD_WINDOW")
    days = np.arange(7)
    return (first[:, None] <= days) & (days <= last[:, None])


def checkpoint_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def reference_folds(state, cohort, inputs, baseline, digest):
    """기존 평가의 input_signature는 순서가 있는 episodes(키·label 포함), registry,
    간호 입력, event cutoffs를 결속한다. 저장 예측에는 행별 키가 따로 없다."""
    binding = state["binding"]
    ensure(binding["training_binding"] == baseline and binding[cohort + "_digest"] == digest,
           "HISTORICAL_COHORT_IDENTITY_CHANGED")
    if cohort == "test":
        ensure(binding["test_metadata"] == inputs.test_metadata, "HISTORICAL_TEST_METADATA_CHANGED")
    groups = [e.surgery_group for e in inputs.episodes]
    predictions = state["fold_predictions"]
    ensure(set(predictions) == set(range(5)), "HISTORICAL_FOLD_SET_CHANGED")
    return [baseline_grid(predictions[k]["nursing_transformer"], groups) for k in range(5)]


def save_predictions(path, episodes, augmented, nursing):
    """모든 행의 키·정답·fold·POD 마스크를 확률과 함께 원내 전용 파일로 저장한다."""
    ensure(augmented.shape == nursing.shape == (len(episodes), 7) and
           np.array_equal(np.isfinite(augmented), np.isfinite(nursing)), "POD_SUPPORT_CHANGED")
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        pending = Path(stream.name)
    try:
        with pending.open("wb") as stream:
            np.savez_compressed(stream, patient=[e.patient for e in episodes], episode_key=[e.key for e in episodes],
                                failure=[1-e.canonical_label for e in episodes],
                                fold=[e.inner_fold for e in episodes], group=[e.surgery_group for e in episodes],
                                pod=np.arange(7), evaluable=np.isfinite(nursing),
                                augmented_probability=augmented, nursing_probability=nursing)
        os.replace(pending, path)
    finally:
        pending.unlink(missing_ok=True)
