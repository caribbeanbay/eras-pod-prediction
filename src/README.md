# Source map

See the [note-scope comparison](../docs/NOTE_SCOPE.md) for the physician-note comparator, secondary encoder and current figures. The list below describes the earlier workflows.

The tracked source files are grouped by function. All 50 non-figure Python research files and the moved training TOML retain their prior bytes; the three TOML files under `configs/` also remain unchanged. Figure generators stay together in `figures/`.

| Directory | Python files | Purpose |
|---|---:|---|
| [training/](training/README.md) | 12 | Resumable Stage 3 training and reused Stage 1/2 development code |
| [validation/](validation/README.md) | 6 | Frozen-ensemble validation and temporal-validation helpers |
| [evaluation/](evaluation/README.md) | 9 | Temporal test evaluation and clinical metrics |
| [explainability/](explainability/README.md) | 4 | Frozen-ensemble input-occlusion XAI |
| [preparation/](preparation/README.md) | 12 | Cohort, outcome, and input preparation contracts |
| [common/](common/README.md) | 7 | Shared model, episode, feature, and text components |
| [figures/](figures/README.md) | 5 | Figure 1-5 generators |

## Run workflows through the launcher

```bash
python -B tools/run_workflow.py --list
```

Run this command from the repository root. Listing workflows and top-level launcher help do not import research modules or run a research workflow. The existing names `train`, `validation`, `test`, `metrics`, `xai`, and `figure1` through `figure5` are retained.

| Workflow | Canonical source location |
|---|---|
| `train` | [training/resumable/run.py](training/resumable/run.py) |
| `validation` | [validation/ensemble/run.py](validation/ensemble/run.py) |
| `test` | [evaluation/temporal_test/run.py](evaluation/temporal_test/run.py) |
| `metrics` | [evaluation/clinical_metrics/run.py](evaluation/clinical_metrics/run.py) |
| `xai` | [explainability/run.py](explainability/run.py) |
| `figure1` | [figures/p3_jamia_figure1.py](figures/p3_jamia_figure1.py) |
| `figure2` | [figures/p3_jamia_figure2.py](figures/p3_jamia_figure2.py) |
| `figure3` | [figures/p3_jamia_figure3.py](figures/p3_jamia_figure3.py) |
| `figure4` | [figures/p3_jamia_figure4.py](figures/p3_jamia_figure4.py) |
| `figure5` | [figures/p3_jamia_figure5.py](figures/p3_jamia_figure5.py) |

These links are for code navigation. Do not directly execute relocated non-figure scripts from these canonical locations. The [launcher](../tools/run_workflow.py) first restores byte-identical source copies at their original relative paths, then invokes the original runner. Figures retain their grouped entry points. Full researcher-run arguments are in the [research workflow](../docs/RESEARCH_WORKFLOW.md).

## How existing checkpoint contracts are preserved

The implementation still checks the same source signatures, module filenames, and file-relative roots. Replacing those checks or renaming classes would risk changing the meaning of checkpoint compatibility. Instead, [the source-only layout manifest](../tools/legacy_source_layout.json) maps each relocated file to its original path and records its source digest. The [restoration tool](../tools/restore_legacy_layout.py) makes ordinary byte-identical copies at those paths, without editing the research files or weakening their checks.

Restored copies are ignored by Git and excluded from the distribution allowlist. They can appear locally after a researcher starts a workflow; GitHub continues to show the grouped canonical source tree. An existing source file with different bytes causes restoration to stop rather than overwrite it. Use a separate checkout instead of placing this package over the active research directory.

See [source layout and compatibility](../docs/SOURCE_LAYOUT.md) for direct-command preparation and verification limits. No actual checkpoint, patient input, prediction, or research result was read or changed for the reorganization. Static and synthetic checks do not establish historical prediction equivalence.

## Retained dependencies and language

Some older-looking Stage 1/2 modules are reused for outcome definitions, folds, and preprocessing. A date, `smoke`, or an earlier-stage name does not make a module safe to delete. The grouping describes each file's primary role, not an independent installable Python package or an instruction to retrain every model. Missing standalone extraction dependencies remain documented in the [release notes](../RELEASE_NOTES.md).

Navigation, examples, distribution tools, and figure explanations use English. Bound research files retain historical comments and docstrings because comment-only edits also change source identity. Korean registry/database column names remain input schema keys. Translating those keys would change extraction or preprocessing behavior.

The repository remains Private under [PolyForm Noncommercial 1.0.0](../LICENSE). Patient data and trained weights are excluded. See the [repository overview](../README.md) for the full scope.
