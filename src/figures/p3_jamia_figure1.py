"""Render Figure 1 from the fixed study design without reading data, models, or results.

This schematic contains only the investigator-approved architecture, periods, and
POD windows. PDF fonts are embedded; SVG text is outlined to avoid font substitution.
"""
from __future__ import annotations

import argparse
from pathlib import Path


def draw_framework(output_dir: Path, *, dpi: int = 400) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 9,
        "text.color": "black",
        "axes.edgecolor": "black",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "path",
    })
    fig = plt.figure(figsize=(7.2, 6.8))
    ax = fig.add_axes([0.015, 0.015, 0.97, 0.97])
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()
    blue, ochre, purple = "#0072B2", "#B47700", "#7655A5"

    def text(x, y, value, size=9, weight="normal", ha="center", va="center", color="black"):
        return ax.text(x, y, value, fontsize=size, fontweight=weight,
                       ha=ha, va=va, color=color, linespacing=1.35)

    def panel(letter, label, y):
        text(.015, y, letter, size=11, weight="bold", ha="left")
        text(.05, y, label, size=10, weight="bold", ha="left")

    def box(x, y, w, h):
        ax.add_patch(Rectangle((x, y), w, h, facecolor="white", edgecolor="black", linewidth=.7))

    def arrow(points):
        if len(points) > 2:
            ax.plot([p[0] for p in points[:-1]], [p[1] for p in points[:-1]],
                    color="black", linewidth=.75, solid_capstyle="butt")
        ax.annotate("", xy=points[-1], xytext=points[-2],
                    arrowprops={"arrowstyle": "-|>", "color": "black", "lw": .75,
                                "mutation_scale": 8, "shrinkA": 0, "shrinkB": 0})

    # A: Temporal order of the three cohorts; box width does not represent sample size.
    panel("A", "Temporal cohorts", .968)
    for x, title, period in [(.04, "Training", "2016–2023"),
                              (.37, "Temporal validation", "2024–2025"),
                              (.70, "Temporal test", "January–July 2026")]:
        box(x, .855, .26, .078)
        text(x+.13, .908, title, weight="bold")
        text(x+.13, .879, period)
    arrow([(.305, .894), (.362, .894)])
    arrow([(.635, .894), (.692, .894)])

    # B: Three development stages. Stage 1 uses preoperative inputs only.
    panel("B", "Staged model development", .805)
    for x, stage, body in [
        (.04, "Stage 1", "Preoperative structured data\nLogistic regression"),
        (.37, "Stage 2", "Baseline + serial POD values\nStructured GRU"),
        (.70, "Stage 3", "Structured + nursing text\nText and fusion candidates"),
    ]:
        box(x, .673, .26, .093)
        text(x+.13, .742, stage, weight="bold")
        text(x+.13, .703, body, size=8.2)

    # C: Independent branches, within-fold logit fusion, then equal-weight probability averaging.
    panel("C", "Stage 3 prediction at POD t", .623)
    box(.04, .502, .31, .078)
    text(.195, .555, "Structured GRU", weight="bold", color=blue)
    text(.195, .526, "Baseline + serial POD values", size=8.4)
    box(.04, .348, .31, .111)
    text(.195, .438, "Nursing Transformer", weight="bold", color=ochre)
    text(.195, .386, "Nursing notes → KLUE-BERT\nDaily attention pooling\nCausal POD Transformer", size=8.2)

    box(.44, .421, .22, .103)
    text(.55, .495, "Late-logistic fusion", weight="bold", color=purple)
    text(.55, .454, "Structured + text logits\nWithin each fold", size=8.4)
    arrow([(.35, .541), (.39, .541), (.39, .496), (.44, .496)])
    arrow([(.35, .403), (.39, .403), (.39, .449), (.44, .449)])

    box(.75, .421, .21, .103)
    text(.855, .495, "5-fold ensemble", weight="bold")
    text(.855, .454, "Equal-weight mean\nof 5 probabilities", size=8.4)
    arrow([(.66, .473), (.75, .473)])
    arrow([(.855, .421), (.855, .382)])
    text(.855, .361, "ERAS failure risk", size=9, weight="bold")
    text(.04, .310, "Inputs recorded through prediction day t", size=8.2, ha="left")

    # D: Both surgical groups use the same axis spacing; fill only priority POD markers.
    panel("D", "Postoperative prediction windows", .256)
    text(.965, .219, "Filled markers: clinical review points", size=7.8, ha="right")
    x0, step = .30, .10
    for y, group, last, selected in [(.158, "DG/PPG", 4, {2}), (.072, "TG/PG", 6, {3, 4})]:
        text(.04, y, group, weight="bold", ha="left")
        text(.245, y, "POD", size=8.3, ha="right")
        ax.plot([x0, x0+step*last], [y,y], color="black", linewidth=.7, zorder=1)
        for pod in range(last+1):
            highlighted = pod in selected
            ax.plot(x0+step*pod, y, marker="o", markersize=18,
                    markerfacecolor="black" if highlighted else "white",
                    markeredgecolor="black", markeredgewidth=.7, zorder=2)
            text(x0+step*pod, y, str(pod), size=8.5,
                 weight="bold" if highlighted else "normal",
                 color="white" if highlighted else "black")

    # Detect schematic text extending beyond the figure before saving.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bounds = fig.bbox
    for item in ax.texts:
        if not item.get_text():
            continue
        extent = item.get_window_extent(renderer)
        if extent.x0 < bounds.x0 or extent.x1 > bounds.x1 or extent.y0 < bounds.y0 or extent.y1 > bounds.y1:
            raise ValueError("SCHEMATIC_TEXT_OUTSIDE_FIGURE: " + item.get_text())

    output_dir.mkdir(parents=True, exist_ok=True)
    paths=[]
    for extension in ("pdf", "svg", "png"):
        destination=output_dir / ("Figure1_ERAS_framework."+extension)
        fig.savefig(destination, dpi=dpi, bbox_inches=None)
        paths.append(destination)
    plt.close(fig)
    return paths


def main():
    parser=argparse.ArgumentParser(description='Create a static ERAS framework diagram without reading patient data')
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/jamia_figures/figures_classic"))
    parser.add_argument("--dpi", type=int, default=400)
    args=parser.parse_args()
    if args.dpi < 150:
        parser.error('--dpi must be at least 150.')
    for path in draw_framework(args.output_dir, dpi=args.dpi):
        print("[figure1] output="+str(path))
    print("[figure1] status=SCHEMATIC_CREATED patient_data=NOT_READ results=NOT_READ")


if __name__ == "__main__":
    main()
