# Third-party software and pretrained models

This repository does not bundle third-party library source code or pretrained weights. Researchers install the required packages separately. Project-authored code, documentation, and synthetic examples are covered by the [PolyForm Noncommercial License 1.0.0](LICENSE), adopted on November 6, 2026. This license does not replace the existing terms for third-party software, models, or tokenizers. Patient data and trained model weights are excluded from this package.

## KLUE-BERT

- Model ID: `klue/bert-base`.
- Model card: https://huggingface.co/klue/bert-base
- License stated on the model card when checked on November 4, 2026: **CC BY-SA 4.0**.
- The model revision remains the one specified in the existing research TOML configuration. This package does not include weight or tokenizer files.
- If distribution of fine-tuned weights is considered separately, review the original model's attribution, license, and modification-notice requirements for that distribution. Do not assume that the license for project-authored Python code also applies to model artifacts.

## Main runtime dependencies

The code uses NumPy, pandas, scikit-learn, PyTorch, Transformers, Matplotlib, seaborn, and LightGBM, among other packages. See `requirements.in` for the dependency list and `docs/ENVIRONMENT.md` for the scope of environment verification. Consult each installed distribution or official repository for its complete license terms.

Font files are not included. Users must provide fonts that they are entitled to use when configuring figure generation.

## Frozen EXAONE encoder

The secondary implementation targets [LGAI-EXAONE/EXAONE-4.0-32B-AWQ](https://huggingface.co/LGAI-EXAONE/EXAONE-4.0-32B-AWQ). The model identifier and pinned upstream revision are in the [encoder source](src/stage3_exaone_c/encoder_exaone.py). Obtain the model and its tokenizer separately under the provider's terms. The repository license covers project-authored code only. No pretrained parameters, tokenizers, font files or third-party model implementation are bundled.
