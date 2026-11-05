# Third-party software and pretrained models

This repository does not bundle third-party library source or pretrained weights. Dependencies are installed separately. The license for this project's own code has not been selected; it does not replace any third-party terms.

## KLUE-BERT

- Model identifier: `klue/bert-base`.
- [Official model card](https://huggingface.co/klue/bert-base).
- The source-release documentation records the model card's license label as **CC BY-SA 4.0**, checked on November 4, 2026.
- The model revision is fixed in the existing TOML configuration. Tokenizer files and weights are not included in this repository.

Any future distribution of fine-tuned weights would require a separate decision and applicable attribution, license, and modification notices. The license for a pretrained model should not be assumed to be the license for this project's Python source.

## Runtime dependencies

Dependencies include NumPy, pandas, scikit-learn, PyTorch, Transformers, Matplotlib, seaborn, and LightGBM. See [requirements.in](requirements.in) for direct dependencies and [Environment](docs/ENVIRONMENT.md) for version-recording limits. Consult each installed distribution or official repository for its license text.

No font files are bundled. Researchers using a custom font for figure generation must supply a font they are entitled to use.
