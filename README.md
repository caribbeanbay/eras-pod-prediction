# Day-specific ERAS prediction after gastrectomy

[**Note-scope comparison and source map**](docs/NOTE_SCOPE.md) · [Synthetic figures](src/figures/note_scope/README.md) · [Release policy](docs/RELEASE_AND_MODEL_POLICY.md)

This repository contains research code for assessing the added value of nursing notes in postoperative prediction after gastrectomy for gastric cancer. The paired comparison holds the structured GRU input fixed and contrasts five physician note types alone with the same types plus nursing documentation. KLUE-BERT is the primary encoder. Frozen EXAONE is a secondary analysis.

Start with [scope_inputs.py](src/stage3_note_scope/scope_inputs.py) for the comparator, [scope_models.py](src/stage3_note_scope/scope_models.py) for fitting and fusion, and [scope_metrics.py](src/stage3_note_scope/scope_metrics.py) for paired estimation. To try a CPU-only check with generated inputs, install the [minimal requirements](requirements-synthetic.txt) and run `python -I -B tests/test_note_scope_release.py -v`.

The [source manifest](SOURCE_MANIFEST.txt) lists the distributed files. No clinical records, study results or trained weights accompany this source release. The research runs require controlled inputs and study-specific provenance. The [license](LICENSE) is PolyForm Noncommercial 1.0.0.

## Historical workflows

The original code for structured models, nursing-only KLUE-BERT and late-logistic fusion remains available below. These commands refer to the earlier experiments. The note-scope analysis above has separate entry points.

### Guide to the earlier package

| Start here | Purpose |
|---|---|
| [Synthetic example](examples/README.md) | A data-free demonstration for new users |
| [Workflow commands](docs/RESEARCH_WORKFLOW.md) | Training, validation, test, metrics, figures, and XAI |
| [Source map](src/README.md) | Implementation files grouped by role, including reused Stage 1/2 dependencies |
| [Source layout and compatibility](docs/SOURCE_LAYOUT.md) | Canonical folders, legacy source restoration, and safe upgrade instructions |
| [Environment](docs/ENVIRONMENT.md) | Installation and historical-environment limitations |
| [Release and model policy](docs/RELEASE_AND_MODEL_POLICY.md) | Private access, licensed code scope, and excluded material |

Use one launcher to find the ten research workflows:

```bash
python -B tools/run_workflow.py --list
python -B tools/run_workflow.py --help
```

Listing and top-level help do not read research artifacts, restore sources, or execute research workflows. To run a workflow, use `python tools/run_workflow.py WORKFLOW [original arguments]` from the repository root. The launcher first verifies and restores allowlisted source copies at their original paths, then delegates to the unchanged runner without changing its defaults or the working directory. See the workflow guide for complete arguments. Real-data workflows are researcher-run operations.

The Git-tracked `src/` tree contains role-based folders. Legacy paths are generated locally from the same source bytes and are individually ignored by Git. They preserve file-relative roots, import names, and source-signature lookup. Conflicting files are never overwritten. Use a separate checkout rather than copying this package over the original research directory. Do not run canonical research scripts directly from their new folders; use the launcher or restore the legacy layout first. The synthetic example reads only three reviewed pure modules directly and needs no restoration.

## License and permitted use

Unless a file explicitly states otherwise, the project-authored analysis code, configuration files, documentation, and fully synthetic examples and tests provided in this repository are licensed under the **[PolyForm Noncommercial License 1.0.0](LICENSE)**.

SPDX identifier: `PolyForm-Noncommercial-1.0.0`.

Read the [official license](https://polyformproject.org/licenses/noncommercial/1.0.0) for the complete terms. The following is a summary, not an amendment to the license:

- The license permits use and modification for its permitted purposes, and redistribution under its distribution and notice conditions.
- Noncommercial purposes are permitted. The license also expressly permits use by the charitable, educational, public-research, public-safety or health, environmental-protection, and government organizations listed in its terms, regardless of funding source or associated funding obligations.
- It is therefore not an academic-research-only license. Uses outside the permitted purposes, including commercial uses not otherwise permitted by the license, require separate permission from the licensor.
- Redistribution must preserve the license terms or their URL and any applicable required notices.
- Third-party software, pretrained models, and their artifacts retain their own licenses. This repository's license does not relicense them; see [third-party notices](THIRD_PARTY_NOTICES.md).

Describe this package as source code under noncommercial license terms, rather than as OSI-approved open-source software. The license is not evidence of clinical validation or authorization for clinical deployment.

**Patient data and trained model weights are excluded from this code package.** This license grants no access to patient databases, registry exports, clinical notes, prepared inputs, patient-level labels or predictions, trained weights, or training/resume checkpoints. Their provision on request is not promised.

## Quick start: fully synthetic example

Use Python 3.11 or later. The example requires no patient data, trained weights, GPU, or BERT download.

```bash
python3.11 -m venv .venv-synthetic
.venv-synthetic/bin/python -m pip install -r requirements-synthetic.txt
.venv-synthetic/bin/python -B examples/synthetic_walkthrough.py
.venv-synthetic/bin/python -B -m unittest discover -s tests -p 'test_synthetic_public_api.py' -v
```

See [environment setup](docs/ENVIRONMENT.md) for Windows instructions. The example reuses existing functions to demonstrate:

- Separate surgical episodes for the same synthetic patient on different surgery dates.
- Event alignment using admission dates, surgery dates, and group-specific postoperative-day (POD) windows.
- Equal-weight averaging of probability predictions from five folds.
- Confusion-matrix computation using synthetic probabilities. The example threshold of 0.5 is not the study's validation-derived Youden threshold.

`SYNTHETIC_EXAMPLE_COMPLETE` indicates completion of the example checks, not reproduction of manuscript performance or validation of a real model. Inputs are generated entirely synthetically, are not derived from patients, and do not produce result files. See [example details](examples/README.md).

## Package scope

| Included source and documentation | Excluded research material |
|---|---|
| Stage 3 training, resumption, validation/test evaluation, and shared preprocessing code | Patient databases, nursing notes, registry exports, and prepared CSV files |
| Model architecture, episode/POD contracts, and configuration structure | Actual cohort/fold/label assignments and patient-level predictions |
| Clinical-metric, Figure 1-5, and XAI plotting code | Trained model weights, training/resume checkpoints, and actual execution logs |
| Documentation, synthetic examples/tests, and source-packaging tools | Actual result tables/figures, notebook outputs, and server credentials |

This is not a standalone implementation of the entire clinical data warehouse (CDW) acquisition and database-construction pipeline. Some Stage 1/2 modules are dependencies reused by Stage 3 for existing definitions and preprocessing. Missing standalone dependencies for the original extraction workflow are documented in [release notes](RELEASE_NOTES.md). Subsequent pre-submission supplementary-analysis scripts are outside this Stage 3 package.

Frozen configurations retain the original data-contract denominators and integrity checks. These checks were not disabled to make synthetic examples pass. Reproducing manuscript results requires the nonpublic inputs and the original environment and checkpoints. This package is not a model ready for clinical deployment at another institution.

## Research entry points

Researchers run real-data workflows themselves within an authorized environment. [Research workflow documentation](docs/RESEARCH_WORKFLOW.md) describes input contracts, commands, and limited checkpoint checks. Listing these entry points is not an instruction to repeat completed training.

| Task | Canonical source location (execute via launcher) |
|---|---|
| Stage 3 training and resumption | `src/training/resumable/run.py` |
| Frozen five-fold validation | `src/validation/ensemble/run.py` |
| Test evaluation with the same ensemble | `src/evaluation/temporal_test/run.py` |
| Clinical metrics | `src/evaluation/clinical_metrics/run.py` |
| Figures 1-5 | `src/figures/p3_jamia_figure1.py` through `src/figures/p3_jamia_figure5.py` |
| XAI | `src/explainability/run.py` |

Test results must not be used to select models, fit preprocessing, select thresholds, or fit recalibration parameters. Figure 4 applies validation-selected Youden thresholds for each model and surgery-group/POD combination to the test cohort without reselection. Retraining with changed conditions constitutes a separate model version.

## Environment

- `requirements-synthetic.txt`: NumPy and pandas dependencies for the synthetic example.
- `requirements.in`: Direct dependencies and documented API lower bounds for the full source package; this is not a lock file for the historical training environment.
- `tools/print_environment.py`: Prints installed versions of specified packages without reading data, models, or logs.

```bash
python -B tools/print_environment.py
```

Historical package versions, CUDA combinations, and CLI overrides must not be inferred from the current environment. See [environment verification](docs/ENVIRONMENT.md) and [third-party notices](THIRD_PARTY_NOTICES.md).

## Source-only checks and packaging

```bash
python -B tools/audit_source_only.py
python -B tools/prepare_public_release.py
python -B tools/restore_legacy_layout.py --check-only
python -B -m unittest discover -s tests -p 'test_release_manifest.py' -v
python -B -m unittest discover -s tests -p 'test_workflow_launcher.py' -v
python -B -m unittest discover -s tests -p 'test_figure_layout.py' -v
python -B -m unittest discover -s tests -p 'test_legacy_layout.py' -v
python -B -m unittest discover -s tools -p 'test_print_environment.py' -v
python -B tools/prepare_public_release.py --archive ../ERAS_public_code.zip
```

The launcher tests mock source preparation and subprocess execution; layout tests use temporary synthetic source files. Neither runs a research workflow. `--check-only` verifies source bytes and reports whether legacy source copies are present; it does not load or certify any checkpoint. For the researcher's limited checkpoint check, first run `python -B tools/restore_legacy_layout.py`, then follow the workflow guide.

The `public` names in existing packaging commands are historical tool names; they do not publish the repository or confer unrestricted reuse rights. Distribution remains subject to [LICENSE](LICENSE).

Packaging reads only the code and documentation listed in [SOURCE_MANIFEST.txt](SOURCE_MANIFEST.txt), including `LICENSE`. It does not traverse research-data, model, or result directories or Git history, and it does not overwrite an existing ZIP. These checks are not a privacy certification. The repository was prepared from allowlisted source files with a new Git history; `.gitattributes` preserves source/configuration line endings. See [Git registration and access](docs/GIT_RELEASE.md).

## Data, model requests, and citation

Patient data and trained model weights are not distributed in this package. Do not describe them as available on request. See [release and model policy](docs/RELEASE_AND_MODEL_POLICY.md) for scope and handling of model requests. A model retrained on altered or de-identified inputs is a separate version requiring its own evaluation.

Add only verified manuscript bibliographic details, release tags, and a DOI if one is actually issued. A private repository URL alone does not provide reviewer access. Public availability must not be claimed before it is established. Citation requests do not replace the license conditions.

## Issues and changes

Report problems using reproducible synthetic inputs and patient-free error codes. Do not attach actual patient data, checkpoints, predictions, or execution logs to issues. Record changes to analysis logic as separate versions and distinguish them from the original manuscript results.

