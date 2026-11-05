# Repository access and source packaging

[caribbeanbay/eras-pod-prediction](https://github.com/caribbeanbay/eras-pod-prediction) was registered as a **private** repository on November 5, 2026. Public release and the license for this project's own code remain undecided.

The repository was created from the source allowlist with a separate Git history. It does not include the original research directory or its Git history.

## Clone with authorized access

Authenticate with a GitHub account that has repository access, then clone into a separate directory:

```bash
git clone https://github.com/caribbeanbay/eras-pod-prediction.git
cd eras-pod-prediction
```

A private repository URL alone does not provide reviewer access. When review access is needed, the researcher can arrange repository access or provide an allowlisted source archive through the appropriate review channel.

## Check and package the source

From the source-only repository:

```bash
python -B tools/audit_source_only.py
python -B tools/prepare_public_release.py
python -B tools/prepare_public_release.py --archive ../ERAS_public_code.zip
```

Packaging follows [SOURCE_MANIFEST.txt](../SOURCE_MANIFEST.txt), and an existing archive is not overwritten. The tools do not copy Git history or search data, model, and result directories. Static checks do not execute the analysis pipeline. Synthetic checks are documented in the [README](../README.md).

Keep the repository and source archives separate from the original research installation. Limit commits to source, configuration, documentation, and synthetic support files. `.gitignore` complements the allowlist but is not itself a guarantee that a file is suitable for release.

## Public-release metadata

- Decide public visibility and an explicit license for the project's own code before presenting the repository as an open-source release. Add a license file to the source allowlist only after that decision.
- Record actual release tags and citation details when available. Distinguish a code version from a manuscript version.
- Include a DOI only after one has been issued.
- Preserve the stated exclusions for patient data, trained weights, individual predictions, and actual execution outputs.
- Describe the partial original-run environment record accurately; do not call it a complete environment lock.

The source scope and model-distribution policy are documented in [Release and model policy](RELEASE_AND_MODEL_POLICY.md).
