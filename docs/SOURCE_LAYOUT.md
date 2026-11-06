# Source layout and compatibility

## Tracked layout and researcher execution

The Git-tracked source tree is organized into `src/training`, `src/validation`, `src/evaluation`, `src/explainability`, `src/preparation`, `src/common`, and `src/figures`. This is a distribution-layout change, not a new model implementation. The 50 relocated non-figure Python files and one relocated training TOML retain their bytes from the preceding source distribution. The three configuration files under `configs/` are unchanged.

Several original modules derive project roots and imports from `__file__`. Checkpoint and evaluation bindings also read source files at their original relative locations. Simply executing the relocated files would change those assumptions. The distribution therefore separates the canonical browsing layout from the original execution layout.

- Canonical files: the grouped, Git-tracked source files listed in [SOURCE_MANIFEST.txt](../SOURCE_MANIFEST.txt).
- Execution copies: ordinary byte-identical source files restored at the original `src/...` paths, explicitly ignored by Git and omitted from the package allowlist.
- Mapping: [tools/legacy_source_layout.json](../tools/legacy_source_layout.json), containing source paths, legacy paths, and SHA-256 values for source files only.
- Preparation: [tools/restore_legacy_layout.py](../tools/restore_legacy_layout.py), a standard-library, source-only helper. It does not import research modules or read databases, checkpoints, predictions, or outputs.

No source-signature function, model class, preprocessing rule, threshold, or checkpoint guard is changed to accommodate the move. Ordinary copies are used instead of symlinks because the original runners resolve their physical file locations.

## Prepare a separate checkout

Keep this distribution separate from the active research project. Do not copy it over an existing server `src/` directory, and do not move patient data or weights into the code distribution. Historical inputs and artifacts remain under the researcher's control in their authorized locations.

From the distribution root, inspect the source layout without creating execution copies:

```bash
python -B tools/restore_legacy_layout.py --check-only
```

To create the original source paths:

```bash
python -B tools/restore_legacy_layout.py
```

The helper validates all manifest paths and source digests and checks existing target files before writing missing copies. An existing identical copy is retained. Different target contents, changed canonical source, unsafe paths, or linked paths cause the check to fail; the helper does not overwrite a conflict or modify a checkpoint to make it pass. A later I/O failure can leave some already-created source copies; rerunning is safe for unchanged, identical copies. Do not run concurrent source updates during preparation.

The workflow launcher performs this preparation before invoking a researcher-selected workflow. Its workflow names and forwarded arguments remain unchanged:

```bash
python -B tools/run_workflow.py --list
```

Top-level help and listing do not prepare sources or execute research workflows. Selecting a workflow may access research inputs through the unchanged original runner and must therefore be done by the researcher. Complete commands are in [RESEARCH_WORKFLOW.md](RESEARCH_WORKFLOW.md).

## Original direct commands and limited checkpoint checks

Original direct commands become available after restoration. For example, the resumable training source is browsed at `src/training/resumable/run.py` but executes from the restored `src/stage3_resumable_20261016/run.py`. Do not substitute the browsing path into an old research command. Figure 1-5 entry points remain under `src/figures/`.

Before running the existing limited checkpoint checker, explicitly prepare the source layout:

```bash
python -B tools/restore_legacy_layout.py
python -B tools/check_checkpoint_compatibility.py --checkpoint-dir "/absolute/path/to/existing/checkpoints"
```

The second command is for the researcher. It opens trusted existing checkpoint files but does not retrain or perform model inference. Its exact scope and interpretation are documented in [the research workflow](RESEARCH_WORKFLOW.md#limited-checkpoint-checks-without-retraining). Do not send checkpoint files or patient-level results outside the research environment.

## What this change establishes

The layout manifest and source-only tests check byte preservation, original path reconstruction, conflict handling, and synthetic source-signature behavior. They do not establish compatibility of every historical checkpoint, effective historical CLI settings, installed libraries, actual input binding, or prediction reproduction. Earlier distribution changes and environment differences still matter; the original checker reports those differences rather than hiding them.

Use the canonical source as the maintained distribution copy. Do not hand-edit restored copies: a mismatch will stop subsequent preparation. Changes to bound research code require a separate model/code version and researcher-run verification, not an update to stored digests merely to silence a mismatch.

## Distribution scope

Packaging uses only the canonical allowlist and does not include generated execution copies, patient inputs, trained weights, checkpoints, predictions, or real execution logs. The repository remains Private under PolyForm Noncommercial 1.0.0. Source organization does not authorize release of excluded material or change access permissions.
