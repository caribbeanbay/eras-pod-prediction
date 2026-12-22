"""Apply final line weights and labels."""
from unittest.mock import patch

STEM = "Figure2_POD_performance_by_encoder"

MUTED_PURPLE = "#756785"
TEAL = "#006A70"
SCOPES = ("physician_only", "physician_plus_nursing")

def focus_layout(fig, scores, previous, renderer, daily, original_layout):
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import to_rgba
    from matplotlib.lines import Line2D

    daily.plot_daily(fig, scores, previous, renderer, original_layout)
    for ax in fig.axes[:4]:
        for collection in ax.collections:
            if isinstance(collection, PolyCollection):
                collection.set_alpha(.09)
        curves = [line for line in ax.lines if line.get_marker() not in (None, "None", "")]
        previous.need(len(curves) == 5, "FUSION_AXIS_LAYOUT_CHANGED")
        for line, color, physician in zip(curves[1:], (TEAL, TEAL, MUTED_PURPLE, MUTED_PURPLE),
                                          (True, False, True, False), strict=True):
            previous.need(to_rgba(line.get_color()) == to_rgba(color), "UNEXPECTED_FUSION_LINE_ORDER")
            line.set(linewidth=1.25, linestyle="--" if physician else "-", marker="o" if physician else "D",
                     markersize=3.65, markeredgewidth=.75, markeredgecolor=color,
                     markerfacecolor="white" if physician else color)
        # Draw both KLUE fusions above the EXAONE curves; equal-sized glyphs describe note scope.
        for line in curves[1:3]:
            line.set_zorder(6)

    fig.legends[0].remove()
    # Keep each legend next to its own four panels. Use the original fixed/variable N convention.
    variable_n = any(t.get_text() == "N" for ax in fig.axes[6:] for t in ax.texts)
    bottoms = (.785, .596, .309, .140 if variable_n else .111)
    for i, ax in enumerate(fig.axes):
        box = ax.get_position()
        ax.set_position((box.x0, bottoms[i // 2], box.width, .118))
    headings = {"Structured GRU and late-logistic fusion models": .934, "KLUE-BERT text models": .450}
    for item in fig.texts:
        if item.get_text() in headings:
            item.set_y(headings[item.get_text()])

    fusion_labels = ("Structured GRU", "GRU + KLUE-BERT · physician", "GRU + KLUE-BERT · physician + nursing",
                     "GRU + EXAONE · physician", "GRU + EXAONE · physician + nursing")
    base_lines = [line for line in fig.axes[0].lines if line.get_marker() not in (None, "None", "")]
    # Matplotlib fills columns first. Pair note scopes in columns, using one row per encoder.
    # Add an invisible cell for the second half of the GRU row so the two scopes align.
    by_column = (base_lines[0], base_lines[1], base_lines[3], Line2D([], [], linestyle="none", marker="none"),
                 base_lines[2], base_lines[4])
    labels = (fusion_labels[0], fusion_labels[1], fusion_labels[3], "", fusion_labels[2], fusion_labels[4])
    legend = fig.legend(by_column, labels, ncol=2, loc="center", bbox_to_anchor=(.5,.525),
                        frameon=False, fontsize=10, handlelength=1.8, columnspacing=1.1,
                        handletextpad=.5, labelspacing=.28)
    legend.get_texts()[4].set_fontweight("bold")
    fig.legend([Line2D([], [], **renderer._line_kwargs(k)) for k in ("P", "C")],
               ["KLUE-BERT · physician", "KLUE-BERT · physician + nursing"], ncol=2,
               loc="lower center", bbox_to_anchor=(.5, .004), frameon=False, fontsize=10,
               handlelength=1.8, handletextpad=.5, columnspacing=1.3)


def render(rows, scores, folder, font, previous, renderer, daily, legacy, synthetic=False):
    original = legacy.add_points
    def finish(fig, points, old, drawing):
        focus_layout(fig, points, old, drawing, daily, original)
    with patch.object(legacy, "add_points", finish), patch.object(legacy, "STEM", STEM), \
         patch.dict(legacy.COLORS, klue=TEAL), patch.object(daily, "COLOR", MUTED_PURPLE):
        return legacy.render(rows, scores, folder, font, previous, renderer, synthetic)
