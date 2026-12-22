# Source-package changes and static checks

This file preserves dated source-packaging records. Statements about pending work in older entries describe the status at that time. See the current README and release policy for repository access and licensing.

## Paired note-scope analysis

- Added the physician-only comparison, multi-record training, frozen EXAONE, fusion, paired inference, calibration and selected attribution modules. The original source-layout map remains unchanged.
- Separated the design drawing and synthetic Figure 2–5 examples from private readers. The historical figure commands still refer to the original experiments.
- Added CPU-only tests for paired differences, Holm families, suppression and the bound bootstrap/calibration functions. The source allowlist permits only the two shell entry points bound by the research code.
- See [scope and limitations](docs/NOTE_SCOPE.md) before using the research scripts.

## 2026-11-06: Role-based research sources with a legacy execution layout

- Moved 50 research Python files into `training/`, `validation/`, `evaluation/`, `explainability/`, `preparation/`, and `common/` below `src/`. The five figure generators remain in `src/figures/`. The training TOML moved with its runner; three other TOML configurations remain under `configs/`.
- Preserved every relocated source byte and all four configuration contents. Original checkpoint signatures, model classes, preprocessing/evaluation logic, and settings were not rewritten.
- Added `tools/legacy_source_layout.json` and `tools/restore_legacy_layout.py`. The helper validates the 51 moved Python/TOML files and restores identical ordinary source copies to their historical paths. It retains identical files, rejects conflicts before normal writes, and never overwrites a destination. Generated legacy copies are individually ignored by Git and excluded from packaging.
- The existing workflow launcher automatically prepares that source layout before researcher execution. Workflow names, forwarded arguments, Python executable, and working directory remain unchanged. Canonical browsing paths must not replace legacy paths in direct research commands. The limited checkpoint checker requires an explicit source-restoration step first.
- Updated role guides, source-only packaging, the synthetic example's pure-function import paths, and launcher checks. The static audit uses the package allowlist rather than traversing generated legacy copies.
- All 78 package/layout/launcher tests and 24 tool tests passed locally: 102 synthetic or source-only checks in total. These include temporary dummy-source signature/path checks, byte preservation, no-overwrite conflicts, mocked child execution, and the actual standard-library helper in a synthetic checkout. Source syntax/dependency checks and the 98-file allowlist check also passed.
- No actual checkpoint, patient input, prediction, or research output was read or changed. These tests establish the layout mechanism, not historical runtime compatibility or prediction equivalence. Existing environment and input-binding checks still apply.
- Repository visibility remains Private, with PolyForm Noncommercial 1.0.0 unchanged.

## 2026-11-06: Grouped figure scripts and English source explanations

- Moved the five figure entry points from the `src/` root to `src/figures/`, and added a figure-directory guide. The `figure1` through `figure5` workflow names in `tools/run_workflow.py` remain unchanged. Direct figure-script commands now use the new directory.
- Adjusted file-relative project-root discovery in Figures 3-5 for the extra directory level. The calculation, plotting, threshold, and input-selection logic was preserved.
- Translated explanatory comments, docstrings, CLI help, and human-readable messages in the synthetic example, distribution tools, related synthetic tests, and figure scripts into English. Dependency-file comments were also translated; dependency constraints were preserved.
- Preserved the bytes and locations of all 50 non-figure research Python sources and all four TOML configurations. Some comments in these source-signature-bound files remain in Korean, as do original schema keys. A larger package migration would require a separate compatibility review.
- Updated the source allowlist, launcher paths, documentation links, and static layout tests. All 45 package tests and 24 tool tests passed using synthetic inputs or mocked execution. The source audit and 87-file allowlist check also passed.
- No patient-data workflow, model loading, inference, research-metric calculation, or research-figure generation was performed. Historical checkpoint compatibility and performance reproduction were not evaluated by these tests.
- The repository remains Private under PolyForm Noncommercial 1.0.0. Patient data and trained model weights are excluded.

## 2026-11-06: English documentation and workflow navigation

- All nine Markdown documents in the source distribution now use English, including the source map.
- Added `tools/run_workflow.py` as one launcher for the ten existing research entry points. It forwards workflow arguments and preserves the working directory and environment; the implementation and defaults remain in their original scripts.
- Added `src/README.md` with a role-based map covering all 55 existing Python modules. Static import analysis found these files reachable from the main entry points; this does not imply that every function runs or every historical model is trained.
- Preserved all existing source/configuration filenames, relative locations, and bytes. Source signatures and file-relative root calculations are reasons to retain the dated implementation directories.
- Added 20 synthetic launcher tests with child-process execution mocked. Source AST/TOML checks, allowlisted packaging checks, and documentation-link checks passed. These checks did not execute patient-data workflows or verify historical checkpoint/prediction equivalence.
- The repository remains Private under PolyForm Noncommercial 1.0.0. Patient data and trained weights remain outside the distribution scope.

## November 4, 2026: Source-package preparation

- The existing 55 Python files and four TOML files under `src/` and `configs/` were not modified. Original models, predictions, and patient data were neither accessed nor modified.
- The README was reorganized around the synthetic quick start, package scope, environment, and Git registration. Detailed research execution instructions were moved to `docs/RESEARCH_WORKFLOW.md`.
- A synthetic episode/POD linkage, five-fold averaging, and confusion-matrix example was added, together with synthetic tests and a tool that prints selected installed-package versions.
- `tools/prepare_public_release.py` was added to check and package allowlisted source files only. It does not traverse result/model directories or copy Git history.
- Third-party model-license references and handling of requests for weights were documented separately. Unverified institutional approval rules were not introduced as new author queries.
- At that time, the actual environment lock, remote repository URL, and license for project-authored code were marked as unconfirmed. The package was not described as a verified end-to-end reproduction of every research analysis.
- Recorded final static checks: All 55 existing Python source files and four TOML files passed syntax checks, with zero missing local imports in the static analysis. All 81 allowlisted files passed syntax/format and known sensitive-pattern checks.
- Recorded synthetic checks: Nine checks reusing existing functions, 11 checks of file/path boundaries, and three checks of environment-metadata output passed, for 23 in total. These were not reproduction checks of study performance, patient data, or existing trained weights.

The remainder preserves the earlier source-draft record from October 30, 2026. The seven path changes made then were retained; they were not newly introduced in the November 4 work.

This is a record of source-packaging work, not a research-results report. Data, models, and execution logs were not read, and project modules were not imported for the static audit.

## Included scope

- The existing final resumable Stage 3 training runner, frozen five-fold validation/test evaluation, clinical metrics and XAI runners, and their statically identified source dependencies.
- Figure 1-5 generation code. Actual performance values were not manually copied into code to generate new figures.
- Existing Stage 1 strict, nested-fold, test-outcome, and Stage 3 training TOML configurations referenced by Stage 3.
- A separate README, static dependency list, source allowlist, and AST audit tool.

## Path changes made only in the source-distribution draft

| Relative file | Change |
|---|---|
| `src/p3_jamia_figure3.py` | Replaced the personal absolute default root with a project root derived from the file location. |
| `src/p3_jamia_figure4.py` | Same change. |
| `src/p3_jamia_figure5.py` | Same change. |
| `src/stage3_clinical_metrics_20261022/run.py` | Same change. |
| `src/stage3_test_20261017/p3_stage3_test_ensemble.py` | Same change. |
| `src/stage3_xai_20261026/run.py` | Same change. |
| `src/stage3_resumable_20261016/p3_stage3_fusion_resumable_v1.toml` | Changed the database path to `data/raw/registry_2607_original.db`; the existing loader resolves it relative to the project root. |

Apart from these seven changes, this packaging step did not change model, evaluation, preprocessing, or cohort-selection logic. Original source files were preserved. Source/configuration binding checks were not changed or disabled, so compatibility with the original checkpoints requires separate verification.

## Static-check scope and limitations

`tools/audit_source_only.py` checks only `src/**/*.py`, `src/**/*.toml`, and `configs/*.toml`. It performs AST parsing and in-memory compilation using Python 3.11 syntax rules, TOML parsing, and checks of direct imports and string-literal `import_module()` references. It also checks patterns for personal absolute paths, email addresses, and known credential tokens. It does not execute project code or create bytecode or audit-log files. A syntax check does not establish execution under Python 3.11 or compatibility of installed libraries.

This static check establishes the presence of matching module filenames. It does not guarantee actual `sys.path` resolution, runtime-constructed module names, package-API compatibility, the validity of stored models and data contracts, or successful end-to-end execution. The original source-path insertion order was preserved.

Data, models, results, and notebooks are not on the allowlist. Expected denominators, data-contract paths, and fixed integrity constants retained in TOML are part of the original source configuration. They were not obtained by opening or computing on actual data during packaging. Not every standalone configuration for initial preprocessing and auxiliary modules requiring real data is included.

Standalone execution of the initial Stage 1/2 re-extraction workflow, which is outside this package's scope, requires the following additional source/configuration files. These were not included in the draft, and the README does not provide commands for that initial preprocessing workflow.

- `src/p3_extract_new_test_2026.py`: A dynamic source dependency used by the preparation module to read test-item aliases.
- `configs/p3_stage2_structured_dynamic_development_v3_1.toml`
- `configs/p3_stage1_temporal_validation_v3_1_v2.toml`
- `configs/p3_stage2_structured_dynamic_temporal_validation_v3_1.toml`
- An output-free, source-only representation of the original producer. Actual notebooks and code snapshots were not copied.

The temporal configurations above are used in standalone execution paths of the existing Stage 1/2 evaluator. The included Stage 3 test-input loader does not call that evaluator's `check_required_inputs()`. It uses the provided outcome TOML and researcher-prepared test CSV/preparation metadata through a separate `_load_test_artifacts()` function. Zero missing static imports must therefore be distinguished from provision of the entire preprocessing pipeline.

Identified dependency names were recorded in `requirements.in`. Actual installed versions and the CUDA environment were not checked. At the time of this draft, exact version pinning, checkpoint compatibility, full execution verification, and repository registration remained outstanding.

## Limited checkpoint-checking tool

`tools/check_checkpoint_compatibility.py` and standard-library synthetic tests were added. Only when run by the researcher, the tool safely loads 15 phases across five folds and strictly loads selected weights into the current source-distribution model architecture. It does not call the original loader's unsafe pickle loading or repository objects that write files or locks. It reuses the original source-signature functions and pure model classes, and distinguishes provenance, environment, and current-TOML differences from structural compatibility.

Patient inputs, complete input binding, preprocessing, and prediction reproduction remain `NOT_CHECKED`. Adding this tool did not change frozen model code or configurations. Its 21 synthetic tests passed; actual data/checkpoint execution was not performed by Codex.
