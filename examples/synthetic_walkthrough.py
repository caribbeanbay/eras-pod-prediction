"""완전히 합성한 입력으로 기존 연결·앙상블·평가 함수를 확인한다.

실제 환자자료를 읽거나 변형한 예제가 아니다. 아래 사람 표식·2050년 날짜·
레이블·확률은 예제 작성을 위해 만든 값이다. 모델 학습/추론, BERT 다운로드,
DB/CSV/체크포인트 읽기와 결과 파일 저장을 수행하지 않는다.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

# 이 세 모듈은 정적 검토한 소스이며 import 시 자료를 읽지 않는다.
# 전체 연구 runner, 실제 자료 loader와 모델 모듈을 import하지 않는다.
SOURCE = Path(__file__).resolve().parents[1] / "src"
for directory in (SOURCE, SOURCE / "stage3_validation_20261017",
                  SOURCE / "stage3_clinical_metrics_20261022"):
    sys.path.insert(0, str(directory))

from p0_episode import add_episode_identity, link_events_to_episodes
from p3_stage3_validate_ensemble import COMPARISONS, equal_probability_mean
from clinical_metrics import operating_metrics


def make_synthetic_registry() -> pd.DataFrame:
    """동일한 합성 사람의 두 수술을 포함한 네 episode를 메모리에서 만든다."""
    return pd.DataFrame({
        "synthetic_person": ["SYNTHETIC_A", "SYNTHETIC_A", "SYNTHETIC_B", "SYNTHETIC_C"],
        "surgery": ["2050-01-10 08:00", "2050-03-10 09:00", "2050-04-10 10:00", "2050-05-10 11:00"],
        "admission": ["2050-01-09", "2050-03-09", "2050-04-09", "2050-05-09"],
        "discharge": ["2050-01-16", "2050-03-16", "2050-04-18", "2050-05-18"],
        "surgery_group": ["DG_PPG", "DG_PPG", "TG_PG", "TG_PG"],
        "last_pod": [4, 4, 6, 6],
    })


def make_synthetic_events() -> pd.DataFrame:
    """DG/PPG cutoff 뒤의 POD5 이벤트 1개를 포함한다. 실제 측정값은 없다."""
    return pd.DataFrame({
        "patient_id": ["SYNTHETIC_A", "SYNTHETIC_A", "SYNTHETIC_A", "SYNTHETIC_B", "SYNTHETIC_C"],
        "event_time": ["2050-01-12 09:00", "2050-03-12 12:00", "2050-01-15 08:00",
                       "2050-04-13 10:00", "2050-05-14 11:00"],
        "synthetic_event": ["first_surgery_POD2", "second_surgery_POD2", "after_DG_cutoff",
                            "TG_POD3", "TG_POD4"],
    })


def make_synthetic_fold_predictions() -> dict:
    """모델이 산출한 값이 아닌 합성 확률로 기존 5-fold 평균 계약을 예시한다."""
    base = np.tile(np.asarray([0.2, 0.4, 0.6, 0.8])[:, None], (1, 7))
    base[:2, 5:] = np.nan  # DG/PPG의 허용 POD는 0-4이다.
    return {
        fold: {name: base.copy() + (fold - 2) * 0.01 for name in COMPARISONS}
        for fold in range(5)
    }


def run_synthetic_walkthrough() -> dict:
    registry = make_synthetic_registry()
    episodes = add_episode_identity(
        registry, patient_col="synthetic_person", surgery_date_col="surgery",
        context="synthetic.identity",
    )
    linked, audit = link_events_to_episodes(
        make_synthetic_events(), episodes, event_time_col="event_time",
        window_start_col="admission", window_end_col="discharge", min_pod=0,
        max_pod_col="last_pod", context="synthetic.link", unmatched_policy="drop",
    )
    ensemble = equal_probability_mean(make_synthetic_fold_predictions())
    # 임계값 0.5는 예제 동작 확인용 상수이다. 연구의 Youden 임계값이 아니다.
    metrics = operating_metrics(np.asarray([0, 0, 1, 1]), ensemble["structured_gru"][:, 2], 0.5)
    return {
        "status": "SYNTHETIC_EXAMPLE_COMPLETE",
        "input_origin": "HAND_CONSTRUCTED_SYNTHETIC_ONLY",
        "synthetic_people": int(episodes.patient_id.nunique()),
        "synthetic_episodes": int(len(episodes)),
        "matched_synthetic_events": int(audit.matched_events),
        "unmatched_synthetic_events": int(audit.unmatched_events),
        "linked_PODs": sorted(int(v) for v in linked.POD.unique()),
        "five_fold_mean_equals_synthetic_base": bool(np.allclose(
            ensemble["structured_gru"][:, 2], [0.2, 0.4, 0.6, 0.8])),
        "synthetic_operating_counts_only": {key: metrics[key] for key in ("tp", "fp", "tn", "fn")},
        "clinical_interpretation": "NONE_SYNTHETIC_FUNCTION_CHECK_ONLY",
        "training": "NOT_RUN", "inference": "NOT_RUN", "database": "NOT_OPENED",
        "checkpoint": "NOT_OPENED", "files_written": 0,
    }


def main() -> int:
    print("[synthetic] " + json.dumps(run_synthetic_walkthrough(), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
