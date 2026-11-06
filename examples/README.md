# Fully synthetic example

This directory does not use actual patient data, study results, or stored models.
Synthetic person identifiers, dates in 2050, labels, and probabilities are created directly in the example code.
The example is not a pseudonymized or modified sample of patient data.

Run from the source-package root:

```bash
python -B examples/synthetic_walkthrough.py
python -B -m unittest discover -s tests -p 'test_synthetic_public_api.py' -v
```

Python 3.11 or later, NumPy, and pandas are required. No GPU, PyTorch, Transformers,
database, or external model download is required.

The example calls existing source functions without modifying them to demonstrate:

- `p0_episode.add_episode_identity`: Constructs surgical episodes from a synthetic person identifier and a normalized surgery date.
- `p0_episode.link_events_to_episodes`: Links events to the corresponding surgery using synthetic admission/discharge periods and POD windows.
- `p3_stage3_validate_ensemble.equal_probability_mean`: Averages probabilities from exactly five folds with equal weights while retaining the common POD mask.
- `clinical_metrics.operating_metrics`: Computes a confusion matrix from synthetic probabilities at a fixed threshold.
- The tests also check that the existing `cluster_draws` function resamples multiple episodes belonging to the same person together.

Output consists of `[synthetic]` status messages and synthetic aggregates. No result files are saved.
The threshold of 0.5 and the probabilities are for functional checks; they are not the manuscript's thresholds, performance estimates, or cohort denominators.
These checks do not replace real-data execution, end-to-end training-pipeline verification, or compatibility checks with existing checkpoints.
