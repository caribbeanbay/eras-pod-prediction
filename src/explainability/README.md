# Explainability

Frozen-ensemble input-occlusion sensitivity analysis and aggregate XAI summaries.

These are the canonical, byte-preserved distribution sources. Use the [workflow launcher](../../tools/run_workflow.py) rather than running a relocated research file directly: file-relative imports, roots, and source signatures still use the original layout. The launcher prepares that layout before starting a researcher-selected workflow.

| Source | Existing role |
|---|---|
| [run.py](run.py) | Input-occlusion sensitivity analysis with the frozen ensemble |
| [xai_compute.py](xai_compute.py) | Grouped input-occlusion sensitivity calculations |
| [xai_source.py](xai_source.py) | Restoration of the frozen ensemble and corresponding XAI inputs |
| [xai_summary.py](xai_summary.py) | Aggregate XAI summaries and plots |

Real-data execution belongs to the researcher. This directory contains no patient inputs, trained weights, or research outputs. Reused historical modules are dependencies; listing them does not mean that every model is trained or that every standalone historical command is supported by this distribution.

See the [source map](../README.md), [layout and compatibility guide](../../docs/SOURCE_LAYOUT.md), and [research commands](../../docs/RESEARCH_WORKFLOW.md).
