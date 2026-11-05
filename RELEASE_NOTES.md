# Release notes

These notes describe source packaging and documentation. They are not a report of study results or a claim that the released code has reproduced them.

## November 5, 2026: repository and documentation

- Registered the source-only repository at [caribbeanbay/eras-pod-prediction](https://github.com/caribbeanbay/eras-pod-prediction) as **private**. Public release and a license for the project's own code remain undecided.
- Reorganized documentation around the included analysis code, synthetic quick start, research entry points, and reproducibility limits.
- Added a root dispatcher for the existing analysis runners and grouped Figure 1–5 scripts under `src/figures/`. The dispatcher keeps the existing runner arguments.
- Retained frozen analysis source bytes, including existing Korean comments where they participate in source bindings. Source preservation is distinct from compatibility testing against actual checkpoints.
- Recorded the researcher-confirmed original run versions: Python 3.12.3, NumPy 1.26.4, PyTorch 2.12.0.dev20260408+cu128, and Transformers 5.14.1. These entries do not constitute a full environment lock.
- Patient data, trained weights, individual predictions, and actual study outputs remain outside this source package.

## November 4, 2026: source-release support

Added a fully synthetic walkthrough and tests that reuse existing episode/POD linkage, five-fold averaging, and clinical-metric functions. Added source-allowlist packaging and a selected-package version-reporting tool. Separated the detailed research workflow, environment notes, third-party notices, and release/model policy from the README.

The recorded checks for that revision covered Python/TOML syntax, statically discoverable local imports, allowlisted file boundaries, and synthetic examples. They did not execute the study pipeline, inspect actual patient inputs, or validate model performance. Later edits require their own source and synthetic checks.

## October 30, 2026: analysis-source package

The package includes Stage3 resumable training, fixed five-fold Validation/Test evaluation, clinical metrics, Figures 1–5, XAI, and shared source dependencies. Included Stage1/2 modules support reused definitions and preprocessing; they do not make the initial data-extraction pipeline independently executable.

The following path changes were applied in the source-release copy:

| File (current path) | Change |
|---|---|
| `src/figures/p3_jamia_figure3.py` | Replaced a personal absolute default root with the project root derived from the source location. |
| `src/figures/p3_jamia_figure4.py` | Same root change. |
| `src/figures/p3_jamia_figure5.py` | Same root change. |
| `src/stage3_clinical_metrics_20261022/run.py` | Same root change. |
| `src/stage3_test_20261017/p3_stage3_test_ensemble.py` | Same root change. |
| `src/stage3_xai_20261026/run.py` | Same root change. |
| `src/stage3_resumable_20261016/p3_stage3_fusion_resumable_v1.toml` | Changed the database path to `data/raw/registry_2607_original.db`, resolved by the existing loader against the project root. |

These packaging changes did not alter model, preprocessing, cohort-selection, or evaluation logic. They did not remove source/configuration binding checks. Compatibility with the original checkpoints is therefore a separate question from model-structure compatibility.

## Initial extraction and standalone dependencies

The following dependencies are outside the package's standalone execution scope:

- `src/p3_extract_new_test_2026.py`, used dynamically for preparation-module examination aliases.
- `configs/p3_stage2_structured_dynamic_development_v3_1.toml`.
- `configs/p3_stage1_temporal_validation_v3_1_v2.toml`.
- `configs/p3_stage2_structured_dynamic_temporal_validation_v3_1.toml`.
- Output-free source representations of earlier producers whose notebook and source-snapshot artifacts were not copied.

The temporal configurations above belong to standalone Stage1/2 evaluator paths. The included Stage3 Test loader uses its own `_load_test_artifacts()` with the supplied outcome TOML and researcher-prepared Test inputs rather than calling that evaluator's `check_required_inputs()`. A complete static import set is not equivalent to a complete extraction and preprocessing distribution.

## Checkpoint inspection tool

`tools/check_checkpoint_compatibility.py` supports researcher-run, limited inspection of the 15 saved model phases across five folds. It separates source, environment, and configuration comparisons from strict loading into the current model structures. Its synthetic tests use standard-library fixtures and fake model objects.

The tool does not establish patient-input binding, full phase binding, preprocessing reproduction, prediction reproduction, or GPU execution. See the exact output meanings in [Research workflow](docs/RESEARCH_WORKFLOW.md). No actual checkpoint inspection is implied by inclusion of this tool or by its synthetic tests.

## Scope of static checks

`tools/audit_source_only.py` checks the allowlisted Python/TOML source using AST parsing, in-memory compilation, TOML parsing, directly named imports, and literal `import_module()` references. It also checks specified personal-path and credential patterns without executing project modules.

Static checks do not resolve every runtime import, validate package APIs, establish private input contracts, or demonstrate successful end-to-end execution. Configured expected denominators and integrity constants are retained source settings, not values obtained by inspecting study data during packaging.
