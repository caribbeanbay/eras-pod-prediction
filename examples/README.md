# Fully synthetic example

All person identifiers, dates in 2050, labels, and probabilities are created directly in the example code. They do not come from actual patients, study results, or saved models.

Run from the repository root after installing `requirements-synthetic.txt`:

```bash
python -B examples/synthetic_walkthrough.py
python -B -m unittest discover -s tests -p 'test_synthetic_public_api.py' -v
```

Python 3.11 or later, NumPy, and pandas are required. No GPU, PyTorch, Transformers, database, or external model download is needed. Platform-specific setup commands are in [Environment](../docs/ENVIRONMENT.md).

The example reuses existing source functions:

| Function | Behavior illustrated |
|---|---|
| `p0_episode.add_episode_identity` | Builds an episode identity from a person identifier and normalized surgery date. |
| `p0_episode.link_events_to_episodes` | Links events using synthetic admission/discharge intervals and POD windows. |
| `p3_stage3_validate_ensemble.equal_probability_mean` | Equally averages probabilities from exactly five folds while preserving a common POD mask. |
| `clinical_metrics.operating_metrics` | Computes confusion-matrix metrics from synthetic probabilities at a fixed threshold. |

The tests also check that the existing `cluster_draws` function samples multiple episodes belonging to the same person together.

The script prints `[synthetic]` status messages and synthetic aggregates. It does not save result files. `SYNTHETIC_EXAMPLE_COMPLETE` indicates completion of this example only. Its threshold of 0.5, probabilities, and sample sizes are illustrative; they are not study thresholds, performance estimates, or denominators.

These checks do not execute the full training pipeline, validate actual patient inputs, or establish compatibility with existing checkpoints.
