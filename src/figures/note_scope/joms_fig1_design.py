"""Study schematic. Run joms_fig1_design.py OUT_DIR with no clinical inputs.


Content rules (2026-12-16 request)
  Stage 1  preoperative structured data, logistic regression
  Stage 2  structured time series through each POD, standalone GRU; no arrow into Stage 3 (its predictions and
           weights are not fusion inputs)
  Stage 3  one shared structured GRU score fused by logistic regression with a KLUE-BERT text score from physician
           notes (5 types) alone (paired comparator) or with nursing notes (focal model, teal outline)
  EXAONE   secondary analysis, shown apart from the primary lanes
  timing   end-of-day prediction on each POD; landmarks DG/PPG POD 2, TG/PG POD 3 and 4 (no 'real-time alert')
Printed at 6.8 in wide: box text 10 pt, stage headings 11 pt bold, lines >= 0.8 pt, no transparency.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import joms_figstyle as js  # noqa: E402

INK, EDGE, FILL, TEAL, MUTED = "#1A1A1A", "#4D4D4D", "#F0F2F3", "#087B77", "#5C5C5C"
W, H = js.WIDTH_IN, 5.55


def draw(font):
    import matplotlib
    matplotlib.use("Agg", force=True)
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    fig = Figure(figsize=(W, H), facecolor="white")
    FigureCanvasAgg(fig)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    def box(x, y, w, h, *, edge=EDGE, fill="white", lw=0.8, ls="-", r=0.06, z=2):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", linewidth=lw,
                                    edgecolor=edge, facecolor=fill, linestyle=ls, zorder=z))

    def text(x, y, s, *, size=10, weight="normal", color=INK, ha="center", va="center", style="normal"):
        ax.text(x, y, s, fontsize=size, fontweight=weight, color=color, ha=ha, va=va, fontstyle=style,
                linespacing=1.15, zorder=5)

    def label_box(x, y, w, h, s, **kw):
        box(x, y, w, h, **{k: v for k, v in kw.items() if k in ("edge", "fill", "lw", "ls")})
        text(x + w / 2, y + h / 2, s, color=kw.get("color", INK))

    def arrow(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9, linewidth=0.9,
                                     color=INK, shrinkA=0, shrinkB=0, zorder=4))

    # ---- cohorts and prediction timing
    text(0.05, 5.38, "Retrospective single-center cohorts", size=11, weight="bold", ha="left")
    for i, s in enumerate(("Development\n2016–2023", "Temporal validation\n2024–2025",
                           "Temporal test\nJanuary–July 2026")):
        label_box(0.05 + i * 2.25, 4.68, 2.15, 0.50, s)
    box(0.05, 4.02, 6.70, 0.50, fill=FILL)
    text(3.40, 4.37, "Predictions reconstructed at the end of each POD from inputs recorded through that day")
    text(3.40, 4.15, "Clinical landmarks: DG/PPG POD 2; TG/PG POD 3 and POD 4    Outcome: ERAS pathway failure")

    # ---- Stages 1 and 2: separate models, no arrows into Stage 3
    for x, head, body in ((0.05, "Stage 1  Logistic regression", "Preoperative structured data"),
                          (3.45, "Stage 2  Standalone GRU", "Structured time series through each POD")):
        box(x, 3.26, 3.30, 0.58, fill=FILL)
        text(x + 0.12, 3.66, head, size=11, weight="bold", ha="left")
        text(x + 0.12, 3.42, body, ha="left")

    # ---- Stage 3: one shared structured GRU score, two note scopes, logistic late fusion
    box(0.05, 0.52, 6.70, 2.58, fill=FILL)
    text(0.17, 2.95, "Stage 3  Logistic late fusion", size=11, weight="bold", ha="left")
    xs = {"in": (0.17, 1.80), "enc": (2.25, 1.10), "fuse": (3.83, 1.18), "out": (5.48, 1.15)}
    rows = {"cmp": 2.18, "gru": 1.52, "focal": 0.86}
    hh = 0.42
    text(0.17, rows["cmp"] + hh + 0.10, "Paired comparator", color=MUTED, ha="left", style="italic")
    label_box(xs["in"][0], rows["cmp"], xs["in"][1], hh, "Physician notes (5 types)")
    label_box(xs["in"][0], rows["gru"], xs["in"][1], hh, "Structured data\nthrough each POD")
    label_box(xs["in"][0], rows["focal"], xs["in"][1], hh, "Physician notes (5 types)\n+ nursing notes")
    for r in ("cmp", "focal"):
        label_box(xs["enc"][0], rows[r], xs["enc"][1], hh, "KLUE-BERT")
        label_box(xs["fuse"][0], rows[r], xs["fuse"][1], hh, "Logistic fusion")
        label_box(xs["out"][0], rows[r], xs["out"][1], hh, "Risk of ERAS\npathway failure")
    label_box(xs["enc"][0], rows["gru"], xs["enc"][1], hh, "Structured GRU\n(shared)")
    for r in ("cmp", "gru", "focal"):
        y = rows[r] + hh / 2
        arrow(xs["in"][0] + xs["in"][1], y, xs["enc"][0], y)
    for r in ("cmp", "focal"):
        y = rows[r] + hh / 2
        arrow(xs["enc"][0] + xs["enc"][1], y, xs["fuse"][0], y)
        arrow(xs["fuse"][0] + xs["fuse"][1], y, xs["out"][0], y)
    # the same structured GRU score enters both fusion boxes (T junction, no other connection)
    gy = rows["gru"] + hh / 2
    fx = xs["fuse"][0] + xs["fuse"][1] / 2
    ax.plot([xs["enc"][0] + xs["enc"][1], fx], [gy, gy], color=INK, linewidth=0.9, solid_capstyle="butt",
            zorder=4)
    arrow(fx, gy, fx, rows["cmp"])
    arrow(fx, gy, fx, rows["focal"] + hh)
    # focal model: teal outline around its whole lane
    box(0.11, rows["focal"] - 0.07, 6.58, hh + 0.14, edge=TEAL, fill="none", lw=1.8, r=0.08, z=6)
    text(6.66, rows["focal"] - 0.13, "Focal model", color=TEAL, ha="right", va="top", weight="bold")

    # ---- secondary analysis
    box(0.05, 0.05, 6.70, 0.38, edge=MUTED, fill="white", ls=(0, (4, 2)))
    text(3.40, 0.24, "Secondary analysis: EXAONE in place of KLUE-BERT, fused with the same structured "
                     "GRU score", color=INK)
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("out", type=Path)
    p.add_argument("--font-file", type=Path)
    a = p.parse_args()

    def body():
        import matplotlib
        font = js.resolve_font(a.font_file)
        out = js.new_figure_slot(a.out, "Fig1")
        with matplotlib.rc_context(js.rc(font)):
            fig = draw(font)
            js.set_family(fig, font)
            fp = js.data_fingerprint(fig)
            js.finish(fig, out, "Fig1", fp_before=fp, letters="",
                      extra={"source": "joms_fig1_design.py (shapes and text only; no image, no study values)",
                             "synthetic": False})
        return "NO_STUDY_INPUT"            # a design drawing: nothing to re-check after rendering

    return js.run_wrapper("joms_fig1_design", "Fig1", a.out, body)


if __name__ == "__main__":
    raise SystemExit(main())
