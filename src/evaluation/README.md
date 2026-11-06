# Evaluation

Temporal test evaluation, clinical-landmark metrics, and reused Stage 1/2 evaluation contracts.

These are the canonical, byte-preserved distribution sources. Use the [workflow launcher](../../tools/run_workflow.py) rather than running a relocated research file directly: file-relative imports, roots, and source signatures still use the original layout. The launcher prepares that layout before starting a researcher-selected workflow.

| Source | Existing role |
|---|---|
| [p3_evaluate_locked_test_2026.py](p3_evaluate_locked_test_2026.py) | Stage 1/2 test interface and canonical-outcome/selection helpers reused by Stage 3 |
| [p3_stage1_calibration_lock.py](p3_stage1_calibration_lock.py) | Stage 1 calibration and operating-point contracts |
| [clinical_metrics/clinical_metrics.py](clinical_metrics/clinical_metrics.py) | Clinical-POD performance, calibration, and uncertainty calculations |
| [clinical_metrics/clinical_plots.py](clinical_metrics/clinical_plots.py) | Plotting functions for in-memory aggregate clinical reports |
| [clinical_metrics/clinical_source.py](clinical_metrics/clinical_source.py) | Binding existing test predictions to their evaluation inputs |
| [clinical_metrics/run.py](clinical_metrics/run.py) | Additional clinical-landmark metrics from existing predictions |
| [temporal_test/p3_stage3_test_ensemble.py](temporal_test/p3_stage3_test_ensemble.py) | Test inference and evaluation using the frozen validation-compatible ensemble |
| [temporal_test/p3_stage3_test_source.py](temporal_test/p3_stage3_test_source.py) | Existing test preparation, outcome, and cohort-selection adapter |
| [temporal_test/run.py](temporal_test/run.py) | Temporal test evaluation with the same frozen ensemble |

Real-data execution belongs to the researcher. This directory contains no patient inputs, trained weights, or research outputs. Reused historical modules are dependencies; listing them does not mean that every model is trained or that every standalone historical command is supported by this distribution.

See the [source map](../README.md), [layout and compatibility guide](../../docs/SOURCE_LAYOUT.md), and [research commands](../../docs/RESEARCH_WORKFLOW.md).
