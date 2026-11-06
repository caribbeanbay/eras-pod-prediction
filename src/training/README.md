# Training

Stage 3 resumable training and reused Stage 1/2 development modules.

These are the canonical, byte-preserved distribution sources. Use the [workflow launcher](../../tools/run_workflow.py) rather than running a relocated research file directly: file-relative imports, roots, and source signatures still use the original layout. The launcher prepares that layout before starting a researcher-selected workflow.

| Source | Existing role |
|---|---|
| [p3_stage1_lightgbm_strict.py](p3_stage1_lightgbm_strict.py) | Historical Stage 1 LightGBM implementation and helpers still referenced by shared modules |
| [p3_stage1_logistic_smoke.py](p3_stage1_logistic_smoke.py) | Protected Stage 1 cohort, fold, and preprocessing infrastructure |
| [p3_stage1_logistic_strict.py](p3_stage1_logistic_strict.py) | Fixed Stage 1 feature definitions and preprocessing/model helpers |
| [p3_stage2_structured_dynamic_development_v3_1.py](p3_stage2_structured_dynamic_development_v3_1.py) | Existing event-based GRU preprocessing and development implementation |
| [resumable/p3_stage3_fusion_experiments.py](resumable/p3_stage3_fusion_experiments.py) | Experiment orchestration, input checks, and comparison configuration |
| [resumable/p3_stage3_fusion_resumable_v1.toml](resumable/p3_stage3_fusion_resumable_v1.toml) | Distributed resumable-training configuration; defaults do not establish historical CLI overrides |
| [resumable/p3_stage3_fusion_training.py](resumable/p3_stage3_fusion_training.py) | Structured, text, late-logistic, and exploratory gated-fusion training engines |
| [resumable/p3_stage3_gru_klue_training.py](resumable/p3_stage3_gru_klue_training.py) | Shared inner-fold training engine and training settings |
| [resumable/p3_stage3_pod_text.py](resumable/p3_stage3_pod_text.py) | Daily nursing-note assembly, token chunks, and text-coverage checks |
| [resumable/p3_stage3_run_checkpoint.py](resumable/p3_stage3_run_checkpoint.py) | Run-level checkpoint management and configuration/source/input binding |
| [resumable/p3_stage3_training_checkpoint.py](resumable/p3_stage3_training_checkpoint.py) | Epoch-level training state and resume contracts |
| [resumable/p3_stage3_transformer_development.py](resumable/p3_stage3_transformer_development.py) | POD-text development helpers and fixed text-window policy |
| [resumable/run.py](resumable/run.py) | Stage 3 development experiments, early stopping, and checkpoint resumption |

Real-data execution belongs to the researcher. This directory contains no patient inputs, trained weights, or research outputs. Reused historical modules are dependencies; listing them does not mean that every model is trained or that every standalone historical command is supported by this distribution.

See the [source map](../README.md), [layout and compatibility guide](../../docs/SOURCE_LAYOUT.md), and [research commands](../../docs/RESEARCH_WORKFLOW.md).
