"""Synthetic source-release regression checks without input files, models, or real-data fixtures."""
from __future__ import annotations

from contextlib import redirect_stdout
import io
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from synthetic_walkthrough import (
    add_episode_identity, equal_probability_mean, link_events_to_episodes,
    make_synthetic_events, make_synthetic_fold_predictions, make_synthetic_registry,
    np, operating_metrics, pd, run_synthetic_walkthrough,
)
from p0_episode import EpisodeIdentityError, EpisodeLinkageError
from p3_stage3_validate_ensemble import ValidationError
from clinical_metrics import cluster_draws


class SyntheticPublicAPI(unittest.TestCase):
    def setUp(self):
        # Capture aggregate output from synthetic identity checks to keep test output readable.
        self.stdout = redirect_stdout(io.StringIO())
        self.stdout.__enter__()
        self.addCleanup(self.stdout.__exit__, None, None, None)

    def episodes(self):
        return add_episode_identity(make_synthetic_registry(), patient_col="synthetic_person",
                                    surgery_date_col="surgery", context="synthetic.test")

    def test_same_person_different_surgery_keeps_two_episodes(self):
        rows = self.episodes()
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows.patient_id.nunique(), 3)
        self.assertNotEqual(rows.loc[0, "episode_key"], rows.loc[1, "episode_key"])
        self.assertTrue(rows.episode_key.equals(rows._key))
        self.assertTrue(rows.index_surgery_date.dt.hour.eq(0).all())

    def test_same_day_duplicate_cannot_be_silently_kept(self):
        frame = make_synthetic_registry()
        frame.loc[1, "surgery"] = "2050-01-10 20:00"
        with self.assertRaises(EpisodeIdentityError):
            add_episode_identity(frame, patient_col="synthetic_person", surgery_date_col="surgery",
                                 context="synthetic.duplicate")

    def test_pod_linking_uses_the_correct_surgery_and_cutoff(self):
        episodes = self.episodes()
        linked, audit = link_events_to_episodes(
            make_synthetic_events(), episodes, event_time_col="event_time",
            window_start_col="admission", window_end_col="discharge", min_pod=0,
            max_pod_col="last_pod", context="synthetic.pods",
        )
        self.assertEqual((audit.total_events, audit.matched_events, audit.unmatched_events), (5, 4, 1))
        by_name = linked.set_index("synthetic_event")
        self.assertEqual(by_name.loc["first_surgery_POD2", "episode_key"], episodes.loc[0, "episode_key"])
        self.assertEqual(by_name.loc["second_surgery_POD2", "episode_key"], episodes.loc[1, "episode_key"])
        self.assertNotIn("after_DG_cutoff", by_name.index)
        self.assertEqual(by_name.loc["TG_POD3", "POD"], 3)
        self.assertEqual(by_name.loc["TG_POD4", "POD"], 4)

    def test_ambiguous_episode_link_is_rejected(self):
        episodes = self.episodes()
        # Without POD or admission bounds, both surgeries for the same person are candidates.
        with self.assertRaises(EpisodeLinkageError):
            link_events_to_episodes(make_synthetic_events(), episodes, event_time_col="event_time",
                                    context="synthetic.ambiguous")

    def test_equal_five_fold_mean_preserves_mask_and_inputs(self):
        folds = make_synthetic_fold_predictions()
        original = folds[0]["structured_gru"].copy()
        out = equal_probability_mean(folds)
        for name in out:
            np.testing.assert_allclose(out[name][:, 2], [0.2, 0.4, 0.6, 0.8])
            self.assertTrue(np.isnan(out[name][:2, 5:]).all())
        np.testing.assert_equal(folds[0]["structured_gru"], original)

    def test_ensemble_rejects_missing_fold_and_changed_mask(self):
        folds = make_synthetic_fold_predictions()
        del folds[4]
        with self.assertRaisesRegex(ValidationError, "FIVE_FOLDS_REQUIRED"):
            equal_probability_mean(folds)
        folds = make_synthetic_fold_predictions()
        folds[4]["structured_gru"][0, 2] = np.nan
        with self.assertRaisesRegex(ValidationError, "FOLD_POD_MASK_CHANGED"):
            equal_probability_mean(folds)

    def test_operating_metric_boundary_and_undefined_denominator(self):
        result = operating_metrics(np.array([0, 1, 0, 1]), np.array([0.1, 0.5, 0.8, 0.2]), 0.5)
        self.assertEqual({k: result[k] for k in ("tp", "fp", "tn", "fn")},
                         {"tp": 1, "fp": 1, "tn": 1, "fn": 1})
        self.assertEqual(result["sensitivity"], 0.5)
        self.assertEqual(result["specificity"], 0.5)
        missing = operating_metrics(np.array([0, 0]), np.array([0.1, 0.2]), 0.5)
        self.assertTrue(np.isnan(missing["sensitivity"]))
        self.assertTrue(np.isnan(missing["ppv"]))

    def test_cluster_resampling_keeps_all_episodes_of_a_person(self):
        persons = np.array(["SYNTHETIC_A", "SYNTHETIC_A", "SYNTHETIC_B", "SYNTHETIC_C"], dtype=object)
        first = list(cluster_draws(persons, replicates=20, seed=19))
        second = list(cluster_draws(persons, replicates=20, seed=19))
        for draw, repeated in zip(first, second):
            np.testing.assert_array_equal(draw, repeated)
            self.assertEqual(int(np.sum(draw == 0)), int(np.sum(draw == 1)))

    def test_walkthrough_is_explicitly_synthetic(self):
        result = run_synthetic_walkthrough()
        self.assertEqual(result["status"], "SYNTHETIC_EXAMPLE_COMPLETE")
        self.assertEqual(result["input_origin"], "HAND_CONSTRUCTED_SYNTHETIC_ONLY")
        self.assertEqual(result["files_written"], 0)
        self.assertEqual(result["training"], "NOT_RUN")
        self.assertEqual(result["checkpoint"], "NOT_OPENED")


if __name__ == "__main__":
    unittest.main()
