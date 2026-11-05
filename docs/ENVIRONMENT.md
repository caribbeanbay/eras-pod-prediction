# Environment

The synthetic example and the research pipeline have different dependency requirements. A successful synthetic run does not establish that an environment can reproduce the study's predictions.

## Synthetic example

Use Python 3.11 or later in a separate environment. Only NumPy and pandas are required; no database, GPU, pretrained model, or checkpoint is needed.

Linux/macOS:

```bash
python3.11 -m venv .venv-synthetic
.venv-synthetic/bin/python -m pip install -r requirements-synthetic.txt
.venv-synthetic/bin/python -B examples/synthetic_walkthrough.py
.venv-synthetic/bin/python -B -m unittest discover -s tests -p 'test_synthetic_public_api.py' -v
```

Windows PowerShell:

```powershell
py -3.11 -m venv .venv-synthetic
.\.venv-synthetic\Scripts\python.exe -m pip install -r requirements-synthetic.txt
.\.venv-synthetic\Scripts\python.exe -B examples/synthetic_walkthrough.py
.\.venv-synthetic\Scripts\python.exe -B -m unittest discover -s tests -p 'test_synthetic_public_api.py' -v
```

## Confirmed original run versions

The researcher confirmed the following entries from the original run manifest:

| Component | Recorded version |
|---|---|
| Python | `3.12.3` |
| NumPy | `1.26.4` |
| PyTorch | `2.12.0.dev20260408+cu128` |
| Transformers | `5.14.1` |

This is a **partial original-run record**, not a complete environment lock. It does not specify every direct or transitive dependency, an installation source for the development PyTorch build, the CUDA driver/toolkit combination, or all runtime CLI overrides. No claim is made that installing current package releases reproduces the original run.

## Research-code dependencies

| Component | Role and constraint |
|---|---|
| Python | The source uses `tomllib`; Python 3.11 or later is required by the source. The recorded run used 3.12.3. |
| NumPy and pandas | Arrays, episode linkage, and preprocessing. The NumPy version above is confirmed; a complete pandas/environment record is not supplied. |
| scikit-learn | Classifiers, preprocessing, and metrics. `OneHotEncoder(sparse_output=False)` requires at least 1.2; this API minimum is not a complete compatibility guarantee. |
| PyTorch | GRU/Transformer models, training, inference, and checkpoints. The source uses BF16, activation checkpointing, and `weights_only` loading. |
| Transformers | KLUE-BERT tokenization and encoding. The model identifier and revision are configured separately from the package version. |
| Matplotlib and seaborn | Figure and XAI visualization. Font files are not included. |
| LightGBM | Optional execution paths in included Stage1 comparison modules; not needed for the synthetic example. |
| tzdata | May be needed for the research loader's `Asia/Seoul` timezone on Windows; not needed for the synthetic example. |

`requirements.in` records direct dependencies and known API minimums. It does not pin all versions or transitive dependencies. `requirements-synthetic.txt` is limited to the synthetic example.

For reference, see the official [OneHotEncoder API](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.OneHotEncoder.html) and [PyTorch installation guide](https://pytorch.org/get-started/locally/). A current installation command is not a substitute for the original research environment.

## Report selected currently installed versions

Researchers may run this tool in the intended environment:

```bash
python -B tools/print_environment.py
python -B tools/print_environment.py --format requirements
```

The tool reads installed-package metadata. It does not import project modules or read study inputs, checkpoints, or training reports. It prints selected versions to stdout and does not save a file, expose installation paths, or print environment variables.

Its output describes the **current environment**. It does not prove that this was the original training environment, and the requirements-style output is not a complete lock. The tool's synthetic test is:

```bash
python -B -m unittest discover -s tools -p 'test_print_environment.py' -v
```

## Configuration versus observed runtime

The existing Stage3 TOML specifies `klue/bert-base`, revision `77c8b3d707df785034b4e50f2da5d37be5f0f546`, chunk length 512, BF16, and an RTX 5090 device check. These are source configuration values, not confirmation of every actual runtime argument. Model files are excluded; the research code expects the configured revision in a local model cache.

Package versions, device/precision settings, and CLI overrides can affect both predictions and checkpoint bindings. Preserve the original execution environment and model revision when reproducing existing results. The source release does not remove the original integrity checks.

A complete environment lock and demonstrated compatibility of the source-release copy with the original checkpoints remain separate from the confirmed manifest entries and synthetic checks described here.
