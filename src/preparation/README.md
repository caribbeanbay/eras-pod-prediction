# Preparation

Existing cohort, outcome, episode-input, and nursing-note preparation contracts.

These are the canonical, byte-preserved distribution sources. Use the [workflow launcher](../../tools/run_workflow.py) rather than running a relocated research file directly: file-relative imports, roots, and source signatures still use the original layout. The launcher prepares that layout before starting a researcher-selected workflow.

| Source | Existing role |
|---|---|
| [p1_preflight.py](p1_preflight.py) | Development preflight and fold-lock safeguards |
| [p1_preflight_audit.py](p1_preflight_audit.py) | Preflight audit functions reused by cohort loaders |
| [p1_schema_manifest.py](p1_schema_manifest.py) | Schema-manifest definitions and disclosure-controlled schema audit |
| [p2_finalize_canonical.py](p2_finalize_canonical.py) | Canonical episode-artifact finalization and verification helpers |
| [p2_finalize_nested_folds.py](p2_finalize_nested_folds.py) | Existing nested-fold assignment and verification contracts |
| [p2_v3_reconciliation.py](p2_v3_reconciliation.py) | Canonical outcome recomputation and reconciliation definitions |
| [p2_v3_reconciliation_audit.py](p2_v3_reconciliation_audit.py) | Canonical-cohort and outcome audit helpers |
| [p3_newdb_preparation_v3_1.py](p3_newdb_preparation_v3_1.py) | Shared preparation contracts, episode definitions, and validation helpers |
| [p3_prepare_locked_test_2026.py](p3_prepare_locked_test_2026.py) | Original test-extraction/preparation interface and reused preparation helpers |
| [p3_stage3_existing_train_source.py](p3_stage3_existing_train_source.py) | Existing development episodes, labels, folds, and admission-window adapter |
| [p3_stage3_gru_klue_development.py](p3_stage3_gru_klue_development.py) | Shared development-input preparation, daily event cutoffs, and adapter functions |
| [p3_stage3_nursing_note_source.py](p3_stage3_nursing_note_source.py) | Nursing-note schema mapping and patient/surgery/admission linkage |

Real-data execution belongs to the researcher. This directory contains no patient inputs, trained weights, or research outputs. Reused historical modules are dependencies; listing them does not mean that every model is trained or that every standalone historical command is supported by this distribution.

See the [source map](../README.md), [layout and compatibility guide](../../docs/SOURCE_LAYOUT.md), and [research commands](../../docs/RESEARCH_WORKFLOW.md).
