# Environment and verification scope

This document describes dependencies identified from source code and installation/recording procedures for the researcher. The training server's installed packages, CUDA, drivers, and effective CLI overrides were not inspected during this source-packaging work. Installing the latest versions does not establish reproduction of the manuscript predictions.

## Synthetic-example environment

The fully synthetic example requires Python 3.11 or later and NumPy/pandas only. It requires no database, pretrained model, GPU, or trained checkpoint. Use a separate virtual environment rather than modifying the original research environment.

Linux/macOS:

```bash
python3.11 -m venv .venv-synthetic
.venv-synthetic/bin/python -m pip install -r requirements-synthetic.txt
.venv-synthetic/bin/python -B examples/synthetic_walkthrough.py
.venv-synthetic/bin/python -B -m unittest discover -s tests -p 'test_synthetic_public_api.py'
```

Windows PowerShell:

```powershell
py -3.11 -m venv .venv-synthetic
.\.venv-synthetic\Scripts\python.exe -m pip install -r requirements-synthetic.txt
.\.venv-synthetic\Scripts\python.exe -B examples/synthetic_walkthrough.py
.\.venv-synthetic\Scripts\python.exe -B -m unittest discover -s tests -p 'test_synthetic_public_api.py'
```

See the README's synthetic-example section for filenames and functional scope. Synthetic checks do not establish patient-data quality, manuscript performance, or compatibility with trained weights.

## Research-pipeline dependencies

| Component | Use identified in source | Version interpretation |
|---|---|---|
| Python | `tomllib`, dataclasses, type annotations | Use Python 3.11 or later. |
| NumPy/pandas | Arrays, episode linkage, preprocessing | Historical research versions were not verified during packaging. |
| scikit-learn | Classifiers, preprocessing, performance metrics | `OneHotEncoder(sparse_output=False)` requires at least 1.2. This lower bound does not guarantee compatibility of the complete workflow. |
| PyTorch | GRU/Transformer, training/inference, checkpoints | Historical version/CUDA build were not verified during packaging. The code uses CUDA BF16, activation checkpointing, and the `weights_only` API. |
| Transformers | KLUE-BERT tokenizer/encoder | Historical version was not verified during packaging. Model ID and revision are pinned separately. |
| Matplotlib/seaborn | Figure and XAI visualization | Historical versions and installed fonts were not verified during packaging. |
| LightGBM | Optional execution paths in included Stage 1 comparison modules | Not required for the synthetic example. |
| tzdata | The `Asia/Seoul` time zone on Windows | May be needed by research loaders. Not required for the synthetic example. |

`requirements.in` records direct dependencies and identified API lower bounds. It is not a lock file pinning versions and every transitive dependency. `requirements-synthetic.txt` contains only the synthetic example's minimal dependencies.

The version introducing `sparse_output` is documented in the [official scikit-learn reference](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.OneHotEncoder.html). Select a PyTorch installation command appropriate for the supported OS/GPU combination using the [official installation guide](https://pytorch.org/get-started/locally/). Before reusing the original weights, verify the actual historical environment rather than replacing packages with their latest versions.

## Print current package versions

The researcher runs these commands in the virtual environment used for the original study. The tool reads installed-package metadata only. It does not read project modules, databases, patient inputs, checkpoints, or training reports. It does not print package-source URLs, usernames, installation paths, tokens, environment variables, or server names.

```bash
python -B tools/print_environment.py
python -B tools/print_environment.py --format requirements
```

Output lists selected package versions in the current environment; it is not evidence that they match the historical training environment. If the environment has changed, the researcher must compare it with historical records. The `--format requirements` option also writes only to stdout and does not save a file automatically. Add only verified versions to a separate version-constraint file. This snapshot does not include all transitive dependencies or CUDA drivers.

Synthetic checks for the metadata tool:

```bash
python -B -m unittest discover -s tools -p 'test_print_environment.py'
```

## Configuration is distinct from library versions

The existing Stage 3 TOML specifies `klue/bert-base`, revision `77c8b3d707df785034b4e50f2da5d37be5f0f546`, a chunk length of 512, BF16, and an RTX 5090 device check. These are source-configuration values, not verified effective CLI overrides from an actual run. Cache presence and contents were not checked during this work. Model artifacts are not included in the source package; training/evaluation code is configured to load that revision from a local cache.

Changes to package versions, GPU type/precision, or CLI overrides can affect results and checkpoint bindings. Source packaging must not modify existing model, preprocessing, or integrity checks, or label a run as an unchanged reproduction when its results differ. Preserve original run directories and checkpoints.

## Remaining environment verification

- The researcher verifies the Python/package versions and CUDA/driver combination used in the original study.
- The researcher holding the original run records verifies historical CLI overrides.
- Finalize a version-constraint file after recording a verified environment snapshot and the scope of reproduction checks.
- Report successful synthetic-example execution separately from reproduction of the actual research pipeline.

Packaging status: **Environment documentation and metadata tool prepared / Actual server environment not inspected / Historical research-environment lock not established by this packaging work.**
