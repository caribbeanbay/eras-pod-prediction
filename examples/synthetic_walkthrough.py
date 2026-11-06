"""Exercise existing linkage, ensemble, and metric functions with synthetic inputs.

The identifiers, dates in 2050, labels, and probabilities below are invented for
this example; they are not read from or derived from patient data. This script
does not train models, run model inference, download BERT, read databases,
CSV files, or checkpoints, or save result files.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

# These three modules were statically reviewed and do not read data on import.
# Research runners, real-data loaders, and model modules are not imported.
SOURCE = Path(__file__).resolve().parents[1] / "src"
for directory in (SOURCE / "common", SOURCE / "validation" / "ensemble",
                  SOURCE / "evaluation" / "clinical_metrics"):
    sys.path.insert(0, str(directory))

from p0_episode import add_episode_identity, link_events_to_episodes
from p3_stage3_validate_ensemble import COMPARISONS, equal_probability_mean
from clinical_metrics import operating_metrics


def make_synthetic_registry() -> pd.DataFrame:
    """Create four episodes in memory, including two surgeries for one synthetic person."""
    return pd.DataFrame({
        "synthetic_person": ["SYNTHETIC_A", "SYNTHETIC_A", "SYNTHETIC_B", "SYNTHETIC_C"],
        "surgery": ["2050-01-10 08:00", "2050-03-10 09:00", "2050-04-10 10:00", "2050-05-10 11:00"],
        "admission": ["2050-01-09", "2050-03-09", "2050-04-09", "2050-05-09"],
        "discharge": ["2050-01-16", "2050-03-16", "2050-04-18", "2050-05-18"],
        "surgery_group": ["DG_PPG", "DG_PPG", "TG_PG", "TG_PG"],
        "last_pod": [4, 4, 6, 6],
    })


def make_synthetic_events() -> pd.DataFrame:
    """Include one POD5 event beyond the DG/PPG cutoff, with no real measurements."""
    return pd.DataFrame({
        "patient_id": ["SYNTHETIC_A", "SYNTHETIC_A", "SYNTHETIC_A", "SYNTHETIC_B", "SYNTHETIC_C"],
        "event_time": ["2050-01-12 09:00", "2050-03-12 12:00", "2050-01-15 08:00",
                       "2050-04-13 10:00", "2050-05-14 11:00"],
        "synthetic_event": ["first_surgery_POD2", "second_surgery_POD2", "after_DG_cutoff",
                            "TG_POD3", "TG_POD4"],
    })


def make_synthetic_fold_predictions() -> dict:
    """Demonstrate the five-fold mean contract using invented, not model-generated, probabilities."""
    base = np.tile(np.asarray([0.2, 0.4, 0.6, 0.8])[:, None], (1, 7))
    base[:2, 5:] = np.nan  # DG/PPG permits POD0-4 only.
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
    # The 0.5 threshold is an example constant, not a study-derived Youden threshold.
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
