# Validation

Frozen five-fold temporal validation and reused Stage 1/2 temporal-validation helpers.

These are the canonical, byte-preserved distribution sources. Use the [workflow launcher](../../tools/run_workflow.py) rather than running a relocated research file directly: file-relative imports, roots, and source signatures still use the original layout. The launcher prepares that layout before starting a researcher-selected workflow.

| Source | Existing role |
|---|---|
| [p3_stage1_temporal_validation_v2.py](p3_stage1_temporal_validation_v2.py) | Existing Stage 1 temporal-validation and metric helpers |
| [p3_stage2_structured_dynamic_temporal_validation_v3_1.py](p3_stage2_structured_dynamic_temporal_validation_v3_1.py) | Existing temporal preprocessing, event checks, and evaluation helpers |
| [ensemble/p3_stage3_validate_ensemble.py](ensemble/p3_stage3_validate_ensemble.py) | Saved-fold model restoration and equal-weight probability averaging |
| [ensemble/p3_stage3_validation_metrics.py](ensemble/p3_stage3_validation_metrics.py) | Validation metric and uncertainty summaries |
| [ensemble/p3_stage3_validation_source.py](ensemble/p3_stage3_validation_source.py) | Existing temporal-validation cohort and input adapter |
| [ensemble/run.py](ensemble/run.py) | Temporal validation with the saved five-fold ensemble |

Real-data execution belongs to the researcher. This directory contains no patient inputs, trained weights, or research outputs. Reused historical modules are dependencies; listing them does not mean that every model is trained or that every standalone historical command is supported by this distribution.

See the [source map](../README.md), [layout and compatibility guide](../../docs/SOURCE_LAYOUT.md), and [research commands](../../docs/RESEARCH_WORKFLOW.md).
