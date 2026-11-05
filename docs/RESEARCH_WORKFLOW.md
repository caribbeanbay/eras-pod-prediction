# Research workflow

This guide documents the included Stage3 research workflow: training, fixed five-fold Validation/Test evaluation, clinical metrics, Figures 1–5, and XAI. Researchers run operations involving actual study inputs, checkpoints, predictions, metrics, and figures in their authorized environment. The commands below were not executed against study materials during source preparation.

The repository does not include the private inputs or weights required for these commands. It also does not include an independently executable pipeline for the initial database construction and every preceding preprocessing step. For a runnable example without study materials, use the [synthetic walkthrough](../examples/README.md).

## Entry points

Run commands from the repository root using the root dispatcher:

```bash
python -B run.py list
python -B run.py --help
```

These two commands do not import the analysis modules. To run an analysis, use `python -B run.py <task> -- <runner arguments>`. The dispatcher forwards arguments to the corresponding existing runner.

| Task | Source entry point | Role |
|---|---|---|
| `train` | `src/stage3_resumable_20261016/run.py` | Patient-level five-fold training, early stopping, and resumption. |
| `validate` | `src/stage3_validation_20261017/run.py` | Equal-weight mean of saved fold-model probabilities. |
| `test` | `src/stage3_test_20261017/run.py` | Applies the same fixed ensemble to the 2026 Test set. |
| `clinical` | `src/stage3_clinical_metrics_20261022/run.py` | Calibration, Brier score, and related metrics from saved Test predictions. |
| `figure1` | `src/figures/p3_jamia_figure1.py` | Study-design schematic. |
| `figure2` | `src/figures/p3_jamia_figure2.py` | POD-specific AUROC/AP from existing aggregates. |
| `figure3` | `src/figures/p3_jamia_figure3.py` | ROC/PR curves at the clinically prioritized POD. |
| `figure4` | `src/figures/p3_jamia_figure4.py` | Validation-derived thresholds and Test confusion matrices. |
| `figure5` | `src/figures/p3_jamia_figure5.py` | Calibration curves from existing clinical summaries. |
| `xai` | `src/stage3_xai_20261026/run.py` | Prediction reproduction checks and input sensitivity analysis for the fixed ensemble. |

Shared Stage1/2 and p0/p1/p2 modules supply existing definitions, preprocessing, and integrity checks. Their presence does not imply that every historical standalone runner is supported. Use the entry points above; see [Release notes](../RELEASE_NOTES.md) for omitted standalone dependencies.

## Environment and compatibility

The source requires Python 3.11 or later. The researcher-confirmed original run versions are Python 3.12.3, NumPy 1.26.4, PyTorch 2.12.0.dev20260408+cu128, and Transformers 5.14.1. This is a partial record, and `requirements.in` is not a full environment lock. See [Environment](ENVIRONMENT.md).

The existing training configuration specifies CUDA, a device-name check, BF16, and a fixed KLUE-BERT revision. Preserve the study's model, preprocessing, and integrity settings when reusing existing results. Pretrained model files are not bundled; the research code expects its configured revision in a local cache.

Checkpoints bind source, configuration, input, and environment information. Earlier release-specific path changes can affect these checks. Keep this source copy separate from the original research installation. Retained source bytes, including existing Korean comments in frozen analysis files, preserve their role in source bindings; they do not establish full checkpoint compatibility. Do not disable a binding check to treat a changed run as reproduction of the original.

## Input and path contracts

The training configuration is `src/stage3_resumable_20261016/p3_stage3_fusion_resumable_v1.toml`. It references `configs/p3_stage1_logistic_strict_v3_1.toml` and the existing nested-fold configuration. Test uses the outcome definition in `configs/p2_v3_1_derived_readmission.toml`. Paths in these files describe private input contracts; the files at those paths are not supplied by the repository.

The existing workflow expects:

- Development/Validation Registry inputs with DB-derived columns appended, and the prepared Test CSV and preparation information.
- Canonical outcomes, patient-level fold assignments, semantic manifests, and integrity sidecars.
- The research database containing the existing `nursing_note` table. Episodes use the patient identifier, normalized surgery date, and relevant admission/discharge interval.
- Five trained fold checkpoints and their training report; downstream steps also use saved Validation/Test predictions and binding information.

Code resolves `data/` and `outputs/` against the project root. The Test runner derives an absolute project root from its source location when `--root` is omitted; an explicitly supplied Test `--root` must be absolute. For clinical metrics, figures, and XAI, `--root .` identifies the root holding the source/configuration and the researcher's authorized inputs.

## Commands and outputs

These commands document the existing sequence; they do not require repeating completed research. Reuse existing results at the appropriate stage. The shown output paths are examples of the original directory contracts. Preserve existing outputs and choose separate paths when producing a new run.

### 1. Training or resumption

```bash
python -B run.py train -- --output outputs/stage3_fusion_resumable_v1/experiments.json --checkpoint-dir outputs/stage3_fusion_resumable_v1/checkpoints
```

Training produces the experiment report and fold checkpoints. Add `--resume` only when resuming the same run with its existing configuration and output paths.

### 2. Validation and Test

```bash
python -B run.py validate -- --checkpoint-dir outputs/stage3_fusion_resumable_v1/checkpoints --training-report outputs/stage3_fusion_resumable_v1/experiments.json --output outputs/stage3_validation_20261017/validation.json
python -B run.py test -- --run-name test294_original_20261013 --data-as-of 2026-09-15 --checkpoint-dir outputs/stage3_fusion_resumable_v1/checkpoints --training-report outputs/stage3_fusion_resumable_v1/experiments.json --output outputs/stage3_test_20261017/test.json
```

The final probabilities are the equal-weight mean from the same five folds. These steps do not select a new model or retrain it. They produce evaluation reports and the saved predictions consumed by downstream analysis. The displayed Test run name and data-as-of date are the existing workflow arguments; they are not a new cohort-selection rule.

### 3. Clinical metrics

```bash
python -B run.py clinical -- --root . --test-dir outputs/stage3_test_20261017 --output-dir outputs/stage3_clinical_metrics_20261022
```

This step uses saved Test predictions and produces clinical summaries, including `clinical_metrics.json`. Without a supplied threshold, it produces calibration and threshold-independent metrics. Figure 4 handles its Validation-derived operating thresholds separately.

### 4. Figures 1–5

```bash
python -B run.py figure1 -- --output-dir outputs/jamia_figures
python -B run.py figure2 -- --report outputs/stage3_test_20261017/test.json --output-dir outputs/jamia_figures
python -B run.py figure3 -- --root . --test-dir outputs/stage3_test_20261017 --output-dir outputs/jamia_figures
python -B run.py figure4 -- --root . --validation-dir outputs/stage3_validation_20261017 --output-dir outputs/jamia_figures --select-validation-thresholds
python -B run.py figure4 -- --root . --test-dir outputs/stage3_test_20261017 --output-dir outputs/jamia_figures --apply-validation-thresholds
python -B run.py figure5 -- --root . --report outputs/stage3_clinical_metrics_20261022/clinical_metrics.json --output-dir outputs/jamia_figures
```

Figure 4 selects model- and surgery-group/POD-specific Youden thresholds on Validation, saves them, and applies them unchanged to Test. No Test threshold search is part of this workflow. Test is not used for model selection, preprocessing fitting, or recalibration.

Figures 2–5 accept `--font-file` when a suitable font is available. Figure 1 has no such option. Researchers generate and inspect the final figures, including labels, denominators, legends, fonts, and clipping. The repository contains generation code, not final study figures.

### 5. XAI

```bash
python -B run.py xai -- --root . --test-dir outputs/stage3_test_20261017 --checkpoint-dir outputs/stage3_fusion_resumable_v1/checkpoints --training-report outputs/stage3_fusion_resumable_v1/experiments.json --output-dir outputs/stage3_xai_20261026
```

XAI reads original inputs and checkpoints and performs inference with the fixed ensemble; it is not limited to reading saved predictions. It produces explanation and sensitivity-analysis artifacts. The optional `--include-text-review` creates HTML for nursing-note review and is omitted from the example above. Internal explanation artifacts and individual predictions remain outside the source release.

XAI summary functions are implemented in `src/stage3_xai_20261026/xai_summary.py`. This module has no standalone CLI, so the dispatcher does not invent a summary command.

## Optional limited checkpoint inspection

This tool is for researchers working with their own existing checkpoints. It is separate from synthetic testing and was not run on study checkpoints during source preparation. From a separate source-release copy, in the original research Python environment:

```bash
python -B tools/check_checkpoint_compatibility.py --checkpoint-dir "/absolute/path/to/existing/checkpoints"
```

The default comparison uses the included resumable Stage3 TOML. Use `--config` only to compare another source TOML. The tool expects the frozen configuration format with all TrainingSettings/FusionSettings fields explicit; configurations relying on omitted dataclass defaults may report metadata differences.

The tool reads `run.json` and `structured_gru.pt`, `nursing_transformer.pt`, and `late_logistic.pt` under `fold_0`–`fold_4`, plus the source/TOML, installed-library versions, and the local public BERT configuration at the fixed revision. It does not read `complete.pt`, training reports, patient predictions, databases, CSV inputs, or actual fold inputs. It performs no training, forward pass, GPU execution, download, or result-file write.

Loading uses `torch.load(weights_only=True, map_location="cpu")` for trusted researcher-created checkpoints. A rejected load is reported without retrying unsafe pickle loading or expanding the pickle allowlist. The text-model structure is constructed from the local BERT config; pretrained weights are not loaded or downloaded.

| Output | Meaning |
|---|---|
| `source_exact`, `environment_exact` | `MATCH` or `DIFFERENT` for the existing signature/version fields; not full reproduction. |
| `config_exact`, `config_difference_kind` | Whether settings match and whether differences are limited to paths. Earlier CLI overrides can also explain differences. |
| `phase_metadata` | Internal consistency of phase completion, fold, engine, settings, runtime, and manifest links. |
| `strict_model_load` | Selected weights match the current model's keys, shapes, and dtypes, contain no NaN/Inf, and load on CPU with `strict=True`. |
| `encoder_config=NOT_CHECKED` | The fixed-revision local BERT config is unavailable; no automatic download occurs. |
| `patient_input_binding`, `full_phase_binding` | Always `NOT_CHECKED`; private input/index digests are not recomputed. |
| `training_report_selection`, `fold_prediction_completion` | Always `NOT_CHECKED`; final selection reports and completed out-of-fold predictions are not read. |
| `preprocessing_reproduction`, `prediction_reproduction`, `gpu_runtime` | Always `NOT_CHECKED`. |
| `LIMITED_CHECK_COMPLETE` | The planned limited checks finished; this is not a full-compatibility or performance-reproduction pass. |
| `INCOMPLETE` | Loading/structure inspection failed or a required limited check could not run; a fixed error code is reported. |

Structure inspection can continue when source, environment, or configuration differs. Consequently, exit code 0 and `LIMITED_CHECK_COMPLETE` do not establish that the original Validation/Test binding guards will pass. The tool does not modify checkpoints or remove existing guards.

Its source-only synthetic test uses fake model objects and temporary synthetic JSON/TOML:

```bash
python -B tools/test_checkpoint_compatibility_synthetic.py
```

## Interpreting completion

Report source preparation, static/synthetic checks, and actual-data execution separately. Source preparation does not establish completed training, successful reproduction, or generated final figures. Researchers retain responsibility for executing the applicable commands and confirming their actual study outputs. Public access and licensing are separate release decisions described in [Release and model policy](RELEASE_AND_MODEL_POLICY.md).
