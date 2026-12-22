# Study design and synthetic figures

Figure 1 uses only shapes and descriptions of the study design. Figures 2–5 use plotting functions separated from the institutional readers. The demo has no clinical input option. Each generated example carries a synthetic watermark. Each command needs a new destination for its files.

| Figure | Purpose | Implementation |
|---|---|---|
| 1 | Study design | [Schematic](joms_fig1_design.py) |
| 2 | Daily performance, including gaps | [Curves](joms_fig2.py) |
| 3 | Source masking, three landmarks × two cohorts | [Forest plot](joms_fig3.py) |
| 4 | Paired average-precision comparisons | [Paired estimates](joms_fig4.py) |
| 5 | Calibration by encoder and note scope | [Calibration panels](joms_fig5.py) |

From the repository root with Python 3.11+, install NumPy, Matplotlib and Pillow. Use an available Arial, Helvetica, Liberation Sans or compatible font. The scripts also accept `--font-file` for a locally installed font. No font files are included.

```bash
python -m pip install numpy matplotlib pillow
python -I -B src/figures/note_scope/joms_fig1_design.py demo-design
python -I -B src/figures/note_scope/demo.py 2 demo-curves
python -I -B src/figures/note_scope/demo.py 3 demo-masking
python -I -B src/figures/note_scope/demo.py 4 demo-comparison
python -I -B src/figures/note_scope/demo.py 5 demo-calibration
```

The figure audit checks plotted values before and after styling, panel lettering, type size, clipping and contrast. Exact rendering depends on installed fonts and plotting libraries. Keep image files and manifests out of version control. The private study pipeline separately checks the identity and disclosure status of its inputs. Those inputs and export tools are excluded here.
