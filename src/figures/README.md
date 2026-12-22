# Manuscript figures

See the [note-scope comparison](note_scope/README.md) for the physician-note comparator, secondary encoder and current figures. The list below describes the earlier workflows.

This folder groups the five figure entry points. Other modules are browsed in role-based folders and executed through the byte-identical legacy source layout described in [the compatibility guide](../../docs/SOURCE_LAYOUT.md).

| Figure | Source | Purpose |
|---|---|---|
| 1 | [p3_jamia_figure1.py](p3_jamia_figure1.py) | Study and model framework |
| 2 | [p3_jamia_figure2.py](p3_jamia_figure2.py) | POD-specific performance trajectories |
| 3 | [p3_jamia_figure3.py](p3_jamia_figure3.py) | ROC and precision-recall curves |
| 4 | [p3_jamia_figure4.py](p3_jamia_figure4.py) | Confusion matrices with validation-selected thresholds |
| 5 | [p3_jamia_figure5.py](p3_jamia_figure5.py) | Calibration curves |

Use the stable launcher from the repository root. The workflow name and original arguments are unchanged:

```bash
python -B tools/run_workflow.py --list
```

Researchers can inspect a plotting command's options with `python tools/run_workflow.py figure3 --help`. Selecting a workflow imports its dependencies; this is distinct from the launcher's standard-library-only `--list` and top-level `--help`.

For a direct command, first run `python -B tools/restore_legacy_layout.py` to make shared dependencies available, then use `src/figures/p3_jamia_figureN.py`. The launcher prepares dependencies automatically. Figure 3-5 still derive the same repository root by default. Figure 4 and Figure 5 continue to import the Figure 3 helper from this folder. These files are script entry points, not a new installable Python package.

The relocation changes paths and English explanatory text, not figure calculations, styles, data bindings, or thresholds. No research figures were regenerated during repository cleanup. Actual metrics and figures must be produced and checked by the researcher using existing authorized results; the source distribution contains no patient data, predictions, or trained weights.

See the [source map](../README.md) and [research workflow](../../docs/RESEARCH_WORKFLOW.md) for the preserved implementation and input requirements.
