# Research workflow

See the [note-scope comparison](NOTE_SCOPE.md) for the physician-note comparator, secondary encoder and current figures. The list below describes the earlier workflows.

This guide documents the existing research entry points. Start with the [repository README](../README.md) for package scope, licensing, and the synthetic example, and use the [source map](../src/README.md) to find implementation modules.

The package contains the existing Stage 3 resumable training workflow, frozen five-fold temporal validation/test evaluation, clinical metrics, Figures 1-5, and supplementary XAI figures. During the original source-package preparation, seven personal-server absolute-path defaults were replaced with project-relative defaults. The current cleanup preserves all 50 non-figure Python sources and four TOML configurations. Five plotting entry points are grouped under `src/figures/`; file-relative root defaults are adjusted to keep the same project root.

Patient data, databases, prepared inputs, cohort/fold/label files, trained weights, patient-level predictions, reports, logs, and notebooks are excluded. The package alone does not reproduce the manuscript results. Researchers execute all real-data processing, training, inference, performance evaluation, and result plotting within an authorized environment.

## Start from one launcher

Run commands from the repository root. The standard-library launcher routes to an existing script and passes workflow arguments through:

```bash
python -B tools/run_workflow.py --list
python -B tools/run_workflow.py --help
```

These two commands list canonical source locations without importing project modules, restoring legacy files, loading models, or executing a workflow. Selecting a workflow first restores allowlisted, byte-identical source copies to the original paths and then runs the original script with the same Python executable. The launcher does not change the working directory, inject a root/configuration value, or bypass any original integrity check. An explicit workflow command can perform real-data processing and must be run only by the researcher.

| Workflow | Canonical source | Restored execution path |
|---|---|---|
| `train` | `src/training/resumable/run.py` | `src/stage3_resumable_20261016/run.py` |
| `validation` | `src/validation/ensemble/run.py` | `src/stage3_validation_20261017/run.py` |
| `test` | `src/evaluation/temporal_test/run.py` | `src/stage3_test_20261017/run.py` |
| `metrics` | `src/evaluation/clinical_metrics/run.py` | `src/stage3_clinical_metrics_20261022/run.py` |
| `figure1` through `figure5` | `src/figures/p3_jamia_figureN.py` | Unchanged canonical figure path |
| `xai` | `src/explainability/run.py` | `src/stage3_xai_20261026/run.py` |

Legacy direct commands work after `python -B tools/restore_legacy_layout.py`. On a fresh clone those legacy files do not exist yet. Never execute the relocated training/validation/evaluation/XAI modules directly from their canonical folders: their unchanged relative-path assumptions require the restored layout. The launcher performs that preparation automatically. See [source layout](SOURCE_LAYOUT.md) for conflict handling and upgrades.

## Compatibility limits

- Existing checkpoints bind source content, settings, inputs, and library versions. Earlier path-default edits in the source package or a different environment can fail those bindings. Do not overwrite the original research source folder or assume this package can directly resume every historical checkpoint.
- Source filenames and contents contribute to checkpoint signatures; several scripts also derive roots from their own locations. The organized sources preserve their bytes, including bound comments and Korean schema keys. Restoration recreates the original filenames, dated directories, and configuration paths using ordinary copies, not symlinks. The original signature functions are unchanged.
- Integrity and binding guards remain in place. Do not disable hashes or cohort conditions to avoid errors.
- Static import coverage is not a demonstration of GPU execution, real-data contracts, or historical prediction reproduction.
- The entire raw-CDW acquisition, database construction, and initial Registry/POD preparation workflow is outside this package's scope. Some original modules are included because Stage 3 imports shared functions from them; their presence does not establish standalone reproducibility of every earlier experiment.
- The repository is private. Project-authored code is licensed under [PolyForm Noncommercial 1.0.0](../LICENSE). Third-party terms remain separate; see [third-party notices](../THIRD_PARTY_NOTICES.md).

## Environment

The source uses `tomllib` and requires Python 3.11 or later. `requirements.in` lists dependencies identified from source imports; it is not a lock file for the actual training environment. The researcher must verify the original PyTorch/CUDA/driver combination and exact package versions. Current package versions are not evidence of historical execution settings.

The training configuration specifies CUDA requirements, GPU-name checks, BF16, and a pinned KLUE-BERT model ID/revision. Do not disable those checks or replace the model revision as an organizational change. Pretrained model files are not distributed with this package and must be prepared in an authorized local cache.

Example installation for a separate environment, after checking compatibility:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.in
```

The static source audit needs only the standard library and does not import or execute project modules:

```bash
python3.11 -B tools/audit_source_only.py
```

## Input and path contracts

The canonical training configuration is `src/training/resumable/p3_stage3_fusion_resumable_v1.toml`; its unchanged bytes are restored to `src/stage3_resumable_20261016/p3_stage3_fusion_resumable_v1.toml` for execution. It references `configs/p3_stage1_logistic_strict_v3_1.toml` and the existing nested-fold configuration. Test evaluation uses the outcome definition in `configs/p2_v3_1_derived_readmission.toml`. These paths describe required nonpublic input contracts, not bundled data.

The researcher must prepare and verify:

- Development/validation inputs formed by adding DB-derived columns to the original registry, plus the prepared test CSV and preparation metadata.
- Existing canonical outcomes, patient-level fold assignments, semantic manifests, and integrity sidecars.
- An authorized database containing `nursing_note`. Episode linkage uses patient identifier plus normalized surgery date and the corresponding admission/discharge interval.
- The completed five-fold checkpoints, the training report from that run, and stored validation/test predictions and binding metadata.

The source uses project-relative `data/` and `outputs/` paths. Do not copy these nonpublic inputs into a distribution package. Connect them only within a separate authorized research environment.

All examples below assume execution from the repository root. When `--root` is omitted, the test runner derives an absolute root from its source location; an explicitly supplied test `--root` must be absolute. For metrics, figures, and XAI, `--root .` identifies the base for source, configurations, and authorized inputs. Existing checkpoint binding requirements still apply.

## Researcher execution sequence

These are workflow examples, not requests to repeat completed research. Reuse existing results at the appropriate step. If an output path is already populated, do not overwrite it; select another path after reviewing the existing workflow's rules.

### 1. Train or resume

Use the established training inputs and patient-level folds. Add `--resume` only when resuming the same configuration and checkpoint directory.

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python tools/run_workflow.py train --output outputs/stage3_fusion_resumable_v1/experiments.json --checkpoint-dir outputs/stage3_fusion_resumable_v1/checkpoints
```

### 2. Validate, then test

The same five fold-specific probability predictions are averaged with equal weights. These stages do not select or retrain a new model.

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python tools/run_workflow.py validation --checkpoint-dir outputs/stage3_fusion_resumable_v1/checkpoints --training-report outputs/stage3_fusion_resumable_v1/experiments.json --output outputs/stage3_validation_20261017/validation.json
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python tools/run_workflow.py test --run-name test294_original_20261013 --data-as-of 2026-09-15 --checkpoint-dir outputs/stage3_fusion_resumable_v1/checkpoints --training-report outputs/stage3_fusion_resumable_v1/experiments.json --output outputs/stage3_test_20261017/test.json
```

### 3. Compute clinical metrics from stored test predictions

Omitting a threshold produces calibration and threshold-independent metrics. Figure 4 threshold selection is a separate step below.

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python tools/run_workflow.py metrics --root . --test-dir outputs/stage3_test_20261017 --output-dir outputs/stage3_clinical_metrics_20261022
```

### 4. Generate figures from the existing results

Figure 4 first selects and stores model- and surgery-group/POD-specific Youden thresholds in validation. Those fixed thresholds are then applied to test. Do not optimize thresholds on test.

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python tools/run_workflow.py figure1 --output-dir outputs/jamia_figures
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python tools/run_workflow.py figure2 --report outputs/stage3_test_20261017/test.json --output-dir outputs/jamia_figures
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python tools/run_workflow.py figure3 --root . --test-dir outputs/stage3_test_20261017 --output-dir outputs/jamia_figures
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python tools/run_workflow.py figure4 --root . --validation-dir outputs/stage3_validation_20261017 --output-dir outputs/jamia_figures --select-validation-thresholds
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python tools/run_workflow.py figure4 --root . --test-dir outputs/stage3_test_20261017 --output-dir outputs/jamia_figures --apply-validation-thresholds
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python tools/run_workflow.py figure5 --root . --report outputs/stage3_clinical_metrics_20261022/clinical_metrics.json --output-dir outputs/jamia_figures
```

Figures 2-5 accept a common font file via `--font-file` when needed. Figure 1 does not have that option and retains its source-defined style. The researcher checks the actual exported figures for fonts, clipping, denominators, and legend consistency.

### 5. XAI with the same frozen ensemble

This step reads the original inputs and checkpoints and runs model inference, as well as reading saved predictions. It is therefore a researcher-only workflow.

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python tools/run_workflow.py xai --root . --test-dir outputs/stage3_test_20261017 --checkpoint-dir outputs/stage3_fusion_resumable_v1/checkpoints --training-report outputs/stage3_fusion_resumable_v1/experiments.json --output-dir outputs/stage3_xai_20261026
```

The optional `--include-text-review` creates an internal nursing-note review HTML file. It is intentionally absent from the distribution examples above. Checkpoints, resume states, internal explanations, and individual predictions are not public artifacts. Only researcher-reviewed aggregate tables and figures should be used in the manuscript.

## Limited checkpoint checks without retraining

Keep the source package separate from the original research folder. Do not overwrite existing `src/`, `outputs/`, or checkpoints. The researcher activates the original Python environment and supplies the checkpoint location explicitly; checkpoints must not be copied into the distribution folder.

```bash
PYTHONDONTWRITEBYTECODE=1 python tools/restore_legacy_layout.py
PYTHONDONTWRITEBYTECODE=1 python tools/check_checkpoint_compatibility.py --checkpoint-dir "/absolute/path/to/existing/checkpoints"
```

The default comparison configuration is the package's resumable Stage 3 TOML. Supply `--config` only when comparing another source TOML. The check targets the frozen format with every TrainingSettings/FusionSettings field explicit; configurations relying on omitted dataclass defaults may produce metadata differences.

From research artifacts, the tool reads only `run.json` and `structured_gru.pt`, `nursing_transformer.pt`, and `late_logistic.pt` under `fold_0` through `fold_4`. It also reads package source/TOML, installed library versions, and the pinned local public BERT configuration. It does not read `complete.pt`, training reports, patient predictions, databases, CSV files, or actual fold inputs. It does not traverse directories, train, perform a forward pass, use a GPU, download models, or save result files.

Use only trusted checkpoints produced by the researcher. Loading is restricted to `torch.load(weights_only=True, map_location="cpu")`. A safe-loading failure produces a fixed error; the tool does not retry with `weights_only=False` or expand a pickle allowlist. Text model structure is created from the local public BERT configuration without loading pretrained weights.

| Output | Meaning |
|---|---|
| `source_exact` / `environment_exact` | `MATCH` or `DIFFERENT` under the existing signature/version fields; not full input reproduction |
| `config_exact` / `config_difference_kind` | Compares TOML and saved settings, distinguishing path-only from other differences; historical CLI overrides can also cause differences |
| `phase_metadata` | Internal consistency of phase completion, fold, engine, settings, runtime, and manifest binding |
| `strict_model_load` | Selected `best_state` or fusion `model` matches the current package model's keys/shapes/dtypes, is finite, and loads on CPU with `strict=True` |
| `encoder_config=NOT_CHECKED` | Pinned local BERT configuration unavailable; no text-model structure check or automatic download |
| `patient_input_binding` / `full_phase_binding` | Always `NOT_CHECKED`; actual input and index digests are not recomputed |
| `training_report_selection` / `fold_prediction_completion` | Always `NOT_CHECKED`; final model-selection reports and completed OOF predictions are not read |
| `preprocessing_reproduction` / `prediction_reproduction` / `gpu_runtime` | Always `NOT_CHECKED` |
| `LIMITED_CHECK_COMPLETE` | Planned limited checks completed; not a full compatibility or original-performance reproduction pass |
| `INCOMPLETE` | Safe loading/structure checks failed or a required limited check could not run; only fixed error codes are printed |

Structural checks can proceed when `source_exact`, `environment_exact`, or `config_exact` is `DIFFERENT`. Exit code 0 and `LIMITED_CHECK_COMPLETE` still mean only completion of these limited checks. They do not establish that the validation/test runner's strict bindings pass. The checker neither disables guards nor modifies checkpoints. Original-input, preprocessing, and prediction reproduction require separate researcher verification.

The earlier package preparation included 21 synthetic checker tests and static source checks. Those tests used standard-library fake model objects and temporary synthetic JSON/TOML only, not real PyTorch models or study checkpoints:

```bash
python -B tools/test_checkpoint_compatibility_synthetic.py
```

## Remaining release preparation

- Verify historical package versions, GPU/CUDA conditions, execution compatibility, and checkpoint bindings in the research environment.
- Confirm the correspondence between the manuscript's final runners, configurations, actual CLI overrides, and the distributed source. Configuration defaults alone do not establish every effective historical argument.
- State the scope of initial database construction and preprocessing reproducibility; do not describe auxiliary modules as the full raw-data construction pipeline.
- Preserve third-party notices. The own-code license and private repository URL are established; a public release, reviewer access, release tag, and any DOI remain separate actions.
- Package only files in [SOURCE_MANIFEST.txt](../SOURCE_MANIFEST.txt). `.gitignore` is an additional safeguard, not a privacy guarantee. Do not archive or upload the entire research project.

This organizational update comprises role-based source folders, a byte-preserving legacy source restorer, documentation, and a launcher with static/synthetic verification. It does not execute real-data workflows or establish historical checkpoint compatibility. Existing checkpoints and predictions are not rewritten.

