# Source map

This directory contains the preserved research implementation. Start with the workflow launcher and use the tables below to locate the implementation for a specific task.

- [Repository overview and license](../README.md)
- [Research workflow and input requirements](../docs/RESEARCH_WORKFLOW.md)
- [Workflow launcher](../tools/run_workflow.py)

From the repository root, list the available workflows with:

```bash
python -B tools/run_workflow.py --help
```

The launcher routes to the existing implementation; it does not define a new model or evaluation method. Real-data extraction, training, inference, evaluation, and plotting are researcher-run operations within an authorized environment. The repository does not provide patient data or trained weights.

## Workflow entry points

The ten entry points below are the main places to start. Figure generators are grouped under `figures/`; training, evaluation, metrics, and XAI entry points retain their original paths.

| Launcher workflow | Existing entry point | Purpose |
|---|---|---|
| `train` | [stage3_resumable_20261016/run.py](stage3_resumable_20261016/run.py) | Stage 3 development experiments, early stopping, and checkpoint resumption |
| `validation` | [stage3_validation_20261017/run.py](stage3_validation_20261017/run.py) | Temporal validation with the saved five-fold ensemble |
| `test` | [stage3_test_20261017/run.py](stage3_test_20261017/run.py) | Temporal test evaluation with the same frozen ensemble |
| `metrics` | [stage3_clinical_metrics_20261022/run.py](stage3_clinical_metrics_20261022/run.py) | Additional clinical-landmark metrics from existing predictions |
| `figure1` | [figures/p3_jamia_figure1.py](figures/p3_jamia_figure1.py) | Study and model framework schematic |
| `figure2` | [figures/p3_jamia_figure2.py](figures/p3_jamia_figure2.py) | Performance trajectories across postoperative days |
| `figure3` | [figures/p3_jamia_figure3.py](figures/p3_jamia_figure3.py) | ROC and precision-recall curves at clinical landmarks |
| `figure4` | [figures/p3_jamia_figure4.py](figures/p3_jamia_figure4.py) | Test confusion matrices using validation-selected Youden thresholds |
| `figure5` | [figures/p3_jamia_figure5.py](figures/p3_jamia_figure5.py) | Calibration curves at clinical landmarks |
| `xai` | [stage3_xai_20261026/run.py](stage3_xai_20261026/run.py) | Input-occlusion sensitivity analysis with the frozen ensemble |

The clinically prioritized landmarks are DG/PPG postoperative day (POD) 2 and TG/PG POD 3 and 4. DG/PPG comprises distal and pylorus-preserving gastrectomy; TG/PG comprises total and proximal gastrectomy. The positive outcome is ERAS failure. Full command arguments, cohort contracts, and the distinction between synthetic examples and actual research execution are described in the [research workflow](../docs/RESEARCH_WORKFLOW.md).

## Stage 3 training and resumption

These modules form the experiment and checkpoint implementation behind `train`.

| Module | Role |
|---|---|
| [stage3_resumable_20261016/p3_stage3_fusion_experiments.py](stage3_resumable_20261016/p3_stage3_fusion_experiments.py) | Experiment orchestration, input checks, and comparison configuration |
| [stage3_resumable_20261016/p3_stage3_fusion_training.py](stage3_resumable_20261016/p3_stage3_fusion_training.py) | Structured, text, late-logistic, and exploratory gated-fusion training engines |
| [stage3_resumable_20261016/p3_stage3_gru_klue_training.py](stage3_resumable_20261016/p3_stage3_gru_klue_training.py) | Shared inner-fold training engine and training settings |
| [stage3_resumable_20261016/p3_stage3_transformer_development.py](stage3_resumable_20261016/p3_stage3_transformer_development.py) | POD-text development helpers and fixed text-window policy |
| [stage3_resumable_20261016/p3_stage3_pod_text.py](stage3_resumable_20261016/p3_stage3_pod_text.py) | Daily nursing-note assembly, token chunks, and text-coverage checks |
| [stage3_resumable_20261016/p3_stage3_run_checkpoint.py](stage3_resumable_20261016/p3_stage3_run_checkpoint.py) | Run-level checkpoint management and configuration/source/input binding |
| [stage3_resumable_20261016/p3_stage3_training_checkpoint.py](stage3_resumable_20261016/p3_stage3_training_checkpoint.py) | Epoch-level training state and resume contracts |

The adjacent [p3_stage3_fusion_resumable_v1.toml](stage3_resumable_20261016/p3_stage3_fusion_resumable_v1.toml) contains the distributed configuration. Distributed defaults are not, by themselves, proof of historical effective CLI settings.

## Frozen validation and test evaluation

| Module | Role |
|---|---|
| [stage3_validation_20261017/p3_stage3_validate_ensemble.py](stage3_validation_20261017/p3_stage3_validate_ensemble.py) | Saved-fold model restoration and equal-weight probability averaging |
| [stage3_validation_20261017/p3_stage3_validation_source.py](stage3_validation_20261017/p3_stage3_validation_source.py) | Existing temporal-validation cohort and input adapter |
| [stage3_validation_20261017/p3_stage3_validation_metrics.py](stage3_validation_20261017/p3_stage3_validation_metrics.py) | Validation metric and uncertainty summaries |
| [stage3_test_20261017/p3_stage3_test_ensemble.py](stage3_test_20261017/p3_stage3_test_ensemble.py) | Test inference and evaluation using the frozen validation-compatible ensemble |
| [stage3_test_20261017/p3_stage3_test_source.py](stage3_test_20261017/p3_stage3_test_source.py) | Existing test preparation, outcome, and cohort-selection adapter |

## Clinical metrics and XAI support

| Module | Role |
|---|---|
| [stage3_clinical_metrics_20261022/clinical_source.py](stage3_clinical_metrics_20261022/clinical_source.py) | Binding existing test predictions to their evaluation inputs |
| [stage3_clinical_metrics_20261022/clinical_metrics.py](stage3_clinical_metrics_20261022/clinical_metrics.py) | Clinical-POD performance, calibration, and uncertainty calculations |
| [stage3_clinical_metrics_20261022/clinical_plots.py](stage3_clinical_metrics_20261022/clinical_plots.py) | Plotting functions for in-memory aggregate clinical reports |
| [stage3_xai_20261026/xai_source.py](stage3_xai_20261026/xai_source.py) | Restoration of the frozen ensemble and corresponding XAI inputs |
| [stage3_xai_20261026/xai_compute.py](stage3_xai_20261026/xai_compute.py) | Grouped input-occlusion sensitivity calculations |
| [stage3_xai_20261026/xai_summary.py](stage3_xai_20261026/xai_summary.py) | Aggregate XAI summaries and plots |

## Model architecture and Stage 3 inputs

The final comparisons use a structured GRU, a nursing-note Transformer, and late-logistic fusion. Earlier implementation names remain because their classes and helpers are reused by these comparisons; a filename does not identify a separate active experiment.

| Module | Role |
|---|---|
| [p3_stage3_fusion_models.py](p3_stage3_fusion_models.py) | Separate structured-GRU and nursing-Transformer wrappers and fusion components |
| [p3_stage3_gru_klue_model.py](p3_stage3_gru_klue_model.py) | Shared GRU model components, model configuration, and KLUE encoder loader |
| [p3_stage3_transformer_model.py](p3_stage3_transformer_model.py) | Shared causal POD-Transformer model components |
| [p3_stage3_existing_train_source.py](p3_stage3_existing_train_source.py) | Existing development episodes, labels, folds, and admission-window adapter |
| [p3_stage3_gru_klue_development.py](p3_stage3_gru_klue_development.py) | Shared development-input preparation, daily event cutoffs, and adapter functions |
| [p3_stage3_nursing_note_source.py](p3_stage3_nursing_note_source.py) | Nursing-note schema mapping and patient/surgery/admission linkage |
| [p3_stage3_text_contract_v3_1.py](p3_stage3_text_contract_v3_1.py) | Text-input policy and episode/record contracts |

## Reused Stage 1/2 and preparation implementation

Stage 3 imports these modules to preserve the existing preparation, preprocessing, outcome, and evaluation definitions. Their presence does not mean every historical model is trained by a Stage 3 command.

| Module | Role |
|---|---|
| [p3_newdb_preparation_v3_1.py](p3_newdb_preparation_v3_1.py) | Shared preparation contracts, episode definitions, and validation helpers |
| [p3_prepare_locked_test_2026.py](p3_prepare_locked_test_2026.py) | Original test-extraction/preparation interface and reused preparation helpers |
| [p3_evaluate_locked_test_2026.py](p3_evaluate_locked_test_2026.py) | Stage 1/2 test interface and canonical-outcome/selection helpers reused by Stage 3 |
| [p3_stage1_logistic_smoke.py](p3_stage1_logistic_smoke.py) | Protected Stage 1 cohort, fold, and preprocessing infrastructure |
| [p3_stage1_logistic_strict.py](p3_stage1_logistic_strict.py) | Fixed Stage 1 feature definitions and preprocessing/model helpers |
| [p3_stage1_lightgbm_strict.py](p3_stage1_lightgbm_strict.py) | Historical Stage 1 LightGBM implementation and helpers still referenced by shared modules |
| [p3_stage1_calibration_lock.py](p3_stage1_calibration_lock.py) | Stage 1 calibration and operating-point contracts |
| [p3_stage1_temporal_validation_v2.py](p3_stage1_temporal_validation_v2.py) | Existing Stage 1 temporal-validation and metric helpers |
| [p3_stage2_feature_contract_v3_1.py](p3_stage2_feature_contract_v3_1.py) | Fixed structured-feature and surgery-group/POD contracts |
| [p3_stage2_structured_dynamic_development_v3_1.py](p3_stage2_structured_dynamic_development_v3_1.py) | Existing event-based GRU preprocessing and development implementation |
| [p3_stage2_structured_dynamic_temporal_validation_v3_1.py](p3_stage2_structured_dynamic_temporal_validation_v3_1.py) | Existing temporal preprocessing, event checks, and evaluation helpers |

Some standalone historical extraction commands require source files or nonpublic inputs outside this package. See [release notes](../RELEASE_NOTES.md) before treating this directory as a complete CDW-to-model pipeline.

## Episode, cohort, and outcome contracts

These foundational modules remain dependencies of the current frozen-cohort loaders.

| Module | Role |
|---|---|
| [p0_episode.py](p0_episode.py) | Patient-plus-surgery episode identity, event linkage, and patient-group split safeguards |
| [p0_aggregate_audit.py](p0_aggregate_audit.py) | Episode-linkage aggregate audit helpers |
| [p1_preflight.py](p1_preflight.py) | Development preflight and fold-lock safeguards |
| [p1_preflight_audit.py](p1_preflight_audit.py) | Preflight audit functions reused by cohort loaders |
| [p1_schema_manifest.py](p1_schema_manifest.py) | Schema-manifest definitions and disclosure-controlled schema audit |
| [p2_v3_reconciliation.py](p2_v3_reconciliation.py) | Canonical outcome recomputation and reconciliation definitions |
| [p2_v3_reconciliation_audit.py](p2_v3_reconciliation_audit.py) | Canonical-cohort and outcome audit helpers |
| [p2_finalize_canonical.py](p2_finalize_canonical.py) | Canonical episode-artifact finalization and verification helpers |
| [p2_finalize_nested_folds.py](p2_finalize_nested_folds.py) | Existing nested-fold assignment and verification contracts |

## Why bound implementation names and locations are retained

The static dependency review found that all 55 Python files in this directory were reachable from the ten main entry points through imports, including literal dynamic imports. This is a conservative file-level dependency result: it does not mean every function runs, every model is trained, or every historical CLI is independently usable.

The checkpoint binding includes source filenames and source bytes, and several modules resolve configuration/input roots from their file locations. Moving files, renaming modules, or editing even comments in bound source files can therefore change source identity or path resolution. The 50 non-figure Python files and all four TOML configurations therefore retain their existing contents and locations. The five figure generators are not part of the recorded training/validation/test source signatures; they are grouped under `figures/`, with their package-root defaults adjusted to preserve the same root. The launcher hides this plotting-path change from workflow commands.

Do not delete a file solely because its name contains an older date, `smoke`, or an earlier stage. A deeper refactor would need a separate code version and researcher-run verification against the original checkpoints and predictions. Static source checks and synthetic tests do not establish real-data checkpoint or prediction equivalence.

## Language of source files

Examples, source-management tools, and figure-generator explanations use English. Bound research files retain historical comments and docstrings because even a comment-only edit changes their source bytes. Korean registry/database field names are input schema keys, not prose to translate. Changing those keys would change extraction or preprocessing behavior. A fully translated or repackaged training implementation must be a separate code version and undergo researcher-run binding and prediction verification before replacing the preserved source.
