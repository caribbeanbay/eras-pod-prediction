# Registering source code in Git

On November 5, 2026, 81 code and documentation files were initially registered on the `main` branch of [caribbeanbay/eras-pod-prediction](https://github.com/caribbeanbay/eras-pod-prediction). The initial source commit was `0707e59`. The [PolyForm Noncommercial License 1.0.0](../LICENSE) was added following the researcher's decision on November 6, 2026. The repository remains **Private**; no public-visibility change is performed.

The original research directory and its `.git` history were not copied. The committed contents of 59 existing source/configuration files were compared byte-for-byte against the source before packaging. This comparison concerned code only; it did not read research data or checkpoints.

To obtain the registered repository, authenticate using a GitHub account with repository access and run the following commands. Do not overwrite the original research directory.

```bash
git clone https://github.com/caribbeanbay/eras-pod-prediction.git
cd eras-pod-prediction
```

Section 1 can also be used in the registered repository. Section 2 is for **creating a separate, new, empty repository only**. There is no need to reinitialize the existing repository.

## 1. Check the source allowlist

From a code-only repository or a new directory containing an unpacked allowlist-based ZIP:

```bash
python -B tools/prepare_public_release.py
python -B tools/audit_source_only.py
```

Neither check executes project functions. Passing source checks does not establish reproduction of manuscript performance. Use the separate README commands for synthetic checks.

## 2. Git setup for a new empty repository

```bash
git init -b main
git add -- .gitignore .gitattributes LICENSE README.md RELEASE_NOTES.md SOURCE_MANIFEST.txt THIRD_PARTY_NOTICES.md requirements.in requirements-synthetic.txt src configs tools examples tests docs
git diff --cached --stat
git -c core.whitespace=cr-at-eol diff --cached --check
git status --short
```

Use these commands **only in a new directory unpacked from an allowlist-based ZIP**. Inspect staged files and the diff before committing. Do not run `git add .` or `git add -A` in the original research directory containing data.

```bash
git commit -m "Prepare ERAS analysis source release"
```

The remote URL below is the one currently used. Do not repeat `remote add` in a repository where it is already configured. Review staged files before uploading changes, and do not force-overwrite existing branch history.

```bash
git remote add origin "https://github.com/caribbeanbay/eras-pod-prediction.git"
git push -u origin main
```

## 3. Release metadata

- Project-authored code, documentation, and synthetic examples are covered by **PolyForm Noncommercial License 1.0.0**, as decided on November 6, 2026. Include `LICENSE` in the allowlist and distributed ZIP. Applying a license is separate from changing visibility from Private to Public. Do not describe code under noncommercial terms as OSI-approved open-source software.
- Record the actual repository URL and release tag in the README and manuscript. Distinguish code versions from document versions such as manuscript ver1.1.
- Record a DOI only after one has actually been issued.
- Distinguish the historical research environment from the current environment. Include only verified, nonsecret package-version information in release documentation.

State the restrictions on patient data and weights, together with the package's source scope. Do not claim that this package alone immediately reproduces every manuscript result.
