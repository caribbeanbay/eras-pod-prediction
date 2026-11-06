# ERAS prediction by postoperative day

Analysis source code for predicting enhanced recovery after surgery (ERAS) failure after gastrectomy for gastric cancer. The package includes a structured-data GRU, a nursing-note KLUE-BERT Transformer, late-logistic fusion, and equal-weight averaging of five fold-specific probability predictions.

**Repository access: Private. License: PolyForm Noncommercial 1.0.0 (adopted November 6, 2026). Public release has not been performed.**

Repository: [caribbeanbay/eras-pod-prediction](https://github.com/caribbeanbay/eras-pod-prediction). Only authorized GitHub accounts can access this private repository. Adding a license does not change repository visibility or automatically grant repository access.

The current cleanup groups Figure 1-5 generators in `src/figures/` and translates example/tool/plotting explanations into English. It preserves the model, preprocessing, and evaluation source files and configurations. Existing models, predictions, and the manuscript are untouched. No patient-data processing, training, inference, or real-data validation was performed for this update.

## Repository guide

| Start here | Purpose |
|---|---|
| [Synthetic example](examples/README.md) | A data-free demonstration for new users |
| [Workflow commands](docs/RESEARCH_WORKFLOW.md) | Training, validation, test, metrics, figures, and XAI |
| [Source map](src/README.md) | Implementation files grouped by role, including reused Stage 1/2 dependencies |
| [Environment](docs/ENVIRONMENT.md) | Installation and historical-environment limitations |
| [Release and model policy](docs/RELEASE_AND_MODEL_POLICY.md) | Private access, licensed code scope, and excluded material |

Use one launcher to find the ten research workflows:

```bash
python -B tools/run_workflow.py --list
python -B tools/run_workflow.py --help
```

Listing and top-level help do not import project modules or execute research workflows. To run a workflow, use `python tools/run_workflow.py WORKFLOW [original arguments]` from the repository root. The launcher delegates to the existing script without changing its defaults or the working directory. See the workflow guide for complete arguments. Real-data workflows are researcher-run operations.

The non-figure research files and dated implementation folders are retained because source signatures and file-relative paths are used by checkpoint and input binding. Plotting entry points are grouped separately under [`src/figures/`](src/figures/README.md). The [source map](src/README.md) explains why older-looking modules remain dependencies; they are not interchangeable experimental runners.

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

| Task | Entry point |
|---|---|
| Stage 3 training and resumption | `src/stage3_resumable_20261016/run.py` |
| Frozen five-fold validation | `src/stage3_validation_20261017/run.py` |
| Test evaluation with the same ensemble | `src/stage3_test_20261017/run.py` |
| Clinical metrics | `src/stage3_clinical_metrics_20261022/run.py` |
| Figures 1-5 | `src/figures/p3_jamia_figure1.py` through `src/figures/p3_jamia_figure5.py` |
| XAI | `src/stage3_xai_20261026/run.py` |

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
python -B -m unittest discover -s tests -p 'test_release_manifest.py' -v
python -B -m unittest discover -s tests -p 'test_workflow_launcher.py' -v
python -B -m unittest discover -s tests -p 'test_figure_layout.py' -v
python -B -m unittest discover -s tools -p 'test_print_environment.py' -v
python -B tools/prepare_public_release.py --archive ../ERAS_public_code.zip
```

The launcher tests mock subprocess execution and never run a research workflow.

The `public` names in existing packaging commands are historical tool names; they do not publish the repository or confer unrestricted reuse rights. Distribution remains subject to [LICENSE](LICENSE).

Packaging reads only the code and documentation listed in [SOURCE_MANIFEST.txt](SOURCE_MANIFEST.txt), including `LICENSE`. It does not traverse research-data, model, or result directories or Git history, and it does not overwrite an existing ZIP. These checks are not a privacy certification. The repository was prepared from allowlisted source files with a new Git history; `.gitattributes` preserves source/configuration line endings. See [Git registration and access](docs/GIT_RELEASE.md).

## Data, model requests, and citation

Patient data and trained model weights are not distributed in this package. Do not describe them as available on request. See [release and model policy](docs/RELEASE_AND_MODEL_POLICY.md) for scope and handling of model requests. A model retrained on altered or de-identified inputs is a separate version requiring its own evaluation.

Add only verified manuscript bibliographic details, release tags, and a DOI if one is actually issued. A private repository URL alone does not provide reviewer access. Public availability must not be claimed before it is established. Citation requests do not replace the license conditions.

## Issues and changes

Report problems using reproducible synthetic inputs and patient-free error codes. Do not attach actual patient data, checkpoints, predictions, or execution logs to issues. Record changes to analysis logic as separate versions and distinguish them from the original manuscript results.

