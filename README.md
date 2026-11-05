# ERAS postoperative-day prediction

Analysis source code for predicting failure of enhanced recovery after surgery (ERAS) following gastrectomy for gastric cancer. The repository contains the study's structured-data GRU, nursing-note KLUE-BERT Transformer, late-logistic fusion, and evaluation using an equal-weight mean of predictions from five folds.

**Repository status:** registered as a private GitHub repository on November 5, 2026. Public release and the license for this project's own code remain undecided. Patient data and trained weights are not distributed.

[Repository](https://github.com/caribbeanbay/eras-pod-prediction) · [Code map](docs/CODE_MAP.md) · [Research workflow](docs/RESEARCH_WORKFLOW.md) · [Environment](docs/ENVIRONMENT.md)

## Quick start: fully synthetic example

The example requires Python 3.11 or later, NumPy, and pandas. It does not require a GPU, database, pretrained model download, or trained checkpoint. Run from the repository root:

```bash
python3.11 -m venv .venv-synthetic
.venv-synthetic/bin/python -m pip install -r requirements-synthetic.txt
.venv-synthetic/bin/python -B examples/synthetic_walkthrough.py
.venv-synthetic/bin/python -B -m unittest discover -s tests -p 'test_synthetic_public_api.py' -v
```

For Windows commands, see [Environment](docs/ENVIRONMENT.md). The example calls existing source functions for episode identity, event-to-episode linkage, five-fold probability averaging, and confusion-matrix metrics. All inputs are invented in code, and no result files are written.

`SYNTHETIC_EXAMPLE_COMPLETE` means that the example completed. It does not establish reproduction of study performance or checkpoint compatibility. The example threshold of 0.5 is unrelated to the study's Validation-derived Youden thresholds. See [Example details](examples/README.md).

## Included analysis code

Use the root dispatcher to locate and invoke the existing runners:

```bash
python -B run.py list
python -B run.py --help
```

Listing tasks and displaying dispatcher help do not import the analysis modules. Research commands use `python -B run.py <task> -- <runner arguments>`:

| Task | Included analysis |
|---|---|
| `train` | Stage3 training and resumption |
| `validate` | Fixed five-fold Validation |
| `test` | Test using the same ensemble |
| `clinical` | Clinical metrics |
| `figure1`–`figure5` | Figures 1–5 |
| `xai` | XAI analyses |

The dispatcher forwards arguments to the existing runners. [Research workflow](docs/RESEARCH_WORKFLOW.md) provides the commands and private-input requirements. [Code map](docs/CODE_MAP.md) identifies the implementation files.

The repository includes shared preprocessing, episode/POD definitions, model code, configuration, synthetic examples, and source-release tools. Some Stage1/2 modules are dependencies reused by Stage3. The package does not provide an independently executable pipeline for the initial clinical data warehouse extraction, database construction, and every preceding preprocessing step. Missing standalone dependencies are documented in [Release notes](RELEASE_NOTES.md).

Excluded materials include patient databases and nursing notes; Registry and preprocessed inputs; patient-level cohort, fold, and label assignments; trained weights and resume states; individual predictions; actual execution logs, result tables, figures, and notebook outputs; and server access information.

## Reproducibility boundary

This is the study's analysis source, not a complete distribution of the materials required to reproduce its numerical results. Full reproduction requires the original private inputs, checkpoints, configuration, and compatible execution environment. The code is not presented as a clinical deployment model ready for use at another institution.

The configured data contracts and integrity checks remain part of the code. Existing checkpoints also depend on source, configuration, input, and environment bindings. Release-specific path changes can affect those bindings; preserve the original research installation when assessing compatibility. Frozen analysis source and its existing Korean comments are retained where source bytes participate in these bindings. Preserving those bytes does not establish compatibility with an actual checkpoint.

Test data are not used to fit preprocessing, select models, choose thresholds, or recalibrate models. Figure 4 selects model- and surgery-group/POD-specific Youden thresholds on Validation and applies those fixed values to Test. Any retraining or analytical changes require a separately identified version.

The [research workflow](docs/RESEARCH_WORKFLOW.md) documents inputs, commands, outputs, and the limits of the optional checkpoint inspection tool. Researchers run all operations involving actual study data, checkpoints, metrics, and figures in their authorized environment. Source preparation and synthetic checks do not establish that those operations have been completed.

## Environment

- `requirements-synthetic.txt` contains dependencies for the synthetic example.
- `requirements.in` lists direct research-code dependencies and known API minimums; it is not an environment lock.
- The original run manifest versions confirmed by the researcher are Python **3.12.3**, NumPy **1.26.4**, PyTorch **2.12.0.dev20260408+cu128**, and Transformers **5.14.1**. This is a partial record, not a complete environment specification.
- `tools/print_environment.py` reports selected installed package versions without reading study inputs or checkpoints.

```bash
python -B tools/print_environment.py
```

See [Environment](docs/ENVIRONMENT.md) for the distinction between recorded run versions, current installed versions, and configuration defaults. KLUE-BERT attribution and dependency notices are in [Third-party notices](THIRD_PARTY_NOTICES.md).

## Source checks and packaging

```bash
python -B tools/audit_source_only.py
python -B tools/prepare_public_release.py
python -B -m unittest discover -s tests -p 'test_release_manifest.py' -v
python -B -m unittest discover -s tools -p 'test_print_environment.py' -v
python -B tools/prepare_public_release.py --archive ../ERAS_public_code.zip
```

These tools operate on the source allowlist in [SOURCE_MANIFEST.txt](SOURCE_MANIFEST.txt). They do not search study-data, model, or result directories or copy Git history. The packaging tool does not overwrite an existing archive. These checks assess the defined source boundary; they do not certify privacy or research reproducibility. See [Git release](docs/GIT_RELEASE.md).

## Access, licensing, and issues

The repository currently requires GitHub access permission. A public-release decision and an explicit license for the project's own code are pending. No trained-weight or patient-data access is promised. Citation details, a release tag, or a DOI will be added only when established.

Report issues with synthetic reproductions and error descriptions free of patient information. Do not attach patient data, checkpoints, individual predictions, or study logs. Changes to analysis logic should be documented separately from the frozen study version.
