# Code map

## Start with tasks

`python -B run.py list` shows the supported workflow entry points. Ordinary users do not
need to execute or inspect every module under `src/`. Use [Research workflow](RESEARCH_WORKFLOW.md)
for original argument contracts and [Environment](ENVIRONMENT.md) for dependencies.

```text
run.py                         Task catalog and subprocess launcher
src/
  README.md                    Implementation guide
  figures/                     Figure 1–5 programs and shared plotting helpers
  stage3_resumable_20261016/    Training and resumption
  stage3_validation_20261017/  Five-fold validation ensemble
  stage3_test_20261017/        Temporal test ensemble
  stage3_clinical_metrics_20261022/  Clinical metrics and calibration
  stage3_xai_20261026/         Explainability and supplementary plots
  p0_*.py, p1_*.py, p2_*.py,
  p3_*.py                      Shared, provenance-bound research dependencies
configs/                       Original shared study configuration
examples/                      Fully synthetic walkthrough
tests/                         Synthetic and source-only tests
tools/                         Release/environment/compatibility utilities
docs/                          English research and release documentation
```

## Why shared modules remain at the source root

Static import tracing from the Stage3 workflow directories reaches all 27 remaining
top-level Python modules, including indirect imports and literal `importlib.import_module`
targets. These files are not an independently executable checklist. Static tracing is a
dependency inventory, not proof that every branch is exercised on each model comparison.

| Role | Modules under `src/` | Reason to retain |
|---|---|---|
| Episode linkage and preflight | `p0_episode.py`, `p0_aggregate_audit.py`, `p1_preflight.py`, `p1_preflight_audit.py`, `p1_schema_manifest.py` | Episode identity, linkage contracts, and shared audit helpers |
| Outcomes and splits | `p2_v3_reconciliation.py`, `p2_v3_reconciliation_audit.py`, `p2_finalize_canonical.py`, `p2_finalize_nested_folds.py` | Canonical outcome and cohort/fold helpers |
| Stage1 dependencies | `p3_stage1_logistic_smoke.py`, `p3_stage1_logistic_strict.py`, `p3_stage1_lightgbm_strict.py`, `p3_stage1_calibration_lock.py`, `p3_stage1_temporal_validation_v2.py` | Reused preprocessing, model, and calibration definitions; `smoke` is imported by the strict implementation |
| Stage2 dependencies | `p3_stage2_feature_contract_v3_1.py`, `p3_stage2_structured_dynamic_development_v3_1.py`, `p3_stage2_structured_dynamic_temporal_validation_v3_1.py` | Feature contracts, dynamic preprocessing, and evaluation helpers |
| Test-input integration | `p3_newdb_preparation_v3_1.py`, `p3_prepare_locked_test_2026.py`, `p3_evaluate_locked_test_2026.py` | Episode and prepared-test contracts reused by Stage3 |
| Stage3 inputs and models | `p3_stage3_existing_train_source.py`, `p3_stage3_nursing_note_source.py`, `p3_stage3_text_contract_v3_1.py`, `p3_stage3_gru_klue_development.py`, `p3_stage3_gru_klue_model.py`, `p3_stage3_transformer_model.py`, `p3_stage3_fusion_models.py` | Frozen input adapters and structured/text/fusion model definitions |

## Compatibility boundary

Training resumption binds file names and bytes for 16 source files in
`src/stage3_resumable_20261016/p3_stage3_run_checkpoint.py::source_signature`.
Validation, test, and XAI also retain provenance checks. Translating comments or renaming
these modules can invalidate existing artifacts even when tensor operations are unchanged.

The cleanup therefore preserves all non-figure analysis files and existing configurations
byte for byte. Five plotting files are moved together to `src/figures/`; Figure 3–5 adjust
their default repository-root lookup for the added directory level. The task launcher is
separate from the frozen implementation and forwards original command-line arguments in a
new process. It does not replace outcome, preprocessing, model, or evaluation functions.

Checks for this change are source-only and synthetic. Actual checkpoint loading and research
data execution are the researcher's responsibility in the authorized environment. Do not
remove or weaken provenance checks to make a reorganized checkout accept an old checkpoint.

A later package-wide rename can be developed as a separate migration with explicit source
and checkpoint mapping. It is not required to read or use this repository.
