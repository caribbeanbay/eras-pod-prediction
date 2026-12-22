"""Overlay styles and legend for the two encoders."""
import re
from unittest.mock import patch

STEM = "Figure2_POD_performance_by_encoder"
SCOPES = ("physician_only", "physician_plus_nursing")
COLORS = {"structured": "#52626B", "klue": "#006B73", "exaone": "#AC3C26"}

def add_points(fig, points, previous, renderer):
    from matplotlib.lines import Line2D
    axes = fig.axes
    previous.need(len(axes) == 8, "ORIGINAL_8_PANELS_REQUIRED")
    for (group, pod, metric, scope), item in points.items():
        col = tuple(previous.GROUPS).index(group)
        ax = axes[previous.METRICS.index(metric) * 2 + col]
        physician = scope == SCOPES[0]
        # Dodge only for readability; POD labels and calendar windows remain exact.
        x = pod + (-.065 if physician else .065)
        point = item["estimate"]
        color = COLORS["exaone"]
        if item["status"] == "ESTIMATED":
            low, high = item["low"], item["high"]
            ax.vlines(x, low, high, color=color, linewidth=1, zorder=4)
            ax.hlines([low, high], x - .045, x + .045, color=color, linewidth=1, zorder=4)
        else:
            ax.annotate("NE", (x, point), xytext=(-4 if physician else 4, -9 if point > .8 else 4),
                        ha="right" if physician else "left", textcoords="offset points",
                        color=color, fontsize=10, zorder=5)
        ax.plot(x, point, linestyle="none", color=color, marker="o" if physician else "D", markersize=4.0,
                markerfacecolor="white" if physician else color, markeredgecolor=color,
                markeredgewidth=.9, zorder=6)

    for old_legend in list(fig.legends):
        old_legend.remove()
    def handle(key, label):
        return Line2D([], [], label=label, **renderer._line_kwargs(key))
    def ex_handle(marker, label, hollow):
        return Line2D([], [], marker=marker, linestyle="none", markersize=4.5,
                      color=COLORS["exaone"], markerfacecolor="white" if hollow else COLORS["exaone"],
                      label=label)
    # Keep the line samples and note-scope markers alongside the model names.
    handles = [handle("G", "Structured GRU"), handle("P", "KLUE-BERT · physician"),
               handle("C", "KLUE-BERT · physician + nursing"),
               handle("G+P", "GRU + KLUE-BERT · physician"),
               handle("G+C", "GRU + KLUE-BERT · physician + nursing"),
               ex_handle("o", "GRU + EXAONE · physician", True),
               ex_handle("D", "GRU + EXAONE · physician + nursing", False)]
    # Two columns allow short labels to remain readable at full-page print width.
    variable_n = any(t.get_text() == "N" for a in axes[6:] for t in a.texts)
    fig.subplots_adjust(bottom=.235 if variable_n else .175)
    for ax in axes:
        ax.tick_params(axis="both", labelsize=10)
        if ax.get_ylabel().startswith("Average precision"):
            ax.set_ylabel("AP")
        ax.xaxis.label.set_fontsize(10)
        ax.yaxis.label.set_fontsize(10)
        for text in ax.texts:
            if text.get_text() in tuple("ABCDEFGH"):
                text.set_fontsize(11)
            elif text.get_text() != "NE":
                text.set_fontsize(10)
                if variable_n and (text.get_text() == "N" or re.fullmatch(r"\d+/\d+", text.get_text())):
                    text.set_y(-.33)
        if variable_n and ax.get_xlabel():
            ax.xaxis.labelpad = 37
    fig.legend(handles=handles, ncol=2, loc="lower center", bbox_to_anchor=(.5,.004),
               fontsize=10, frameon=False, columnspacing=1.35, handlelength=1.9, handletextpad=.55)
    # Changing subplot spacing also changes the fixed-position section headings.
    for title, row in (("Structured GRU and late-logistic fusion models", 0), ("KLUE-BERT text models", 2)):
        text = next(t for t in fig.texts if t.get_text() == title)
        text.set_fontsize(10)
        text.set_y(axes[row * 2].get_position().y1 + .028)


def render(rows, points, folder, font, previous, renderer, synthetic=False):
    previous.configure_series(renderer)
    renderer.STYLE["G"].update(color=COLORS["structured"])
    renderer.STYLE["G+P"].update(color=COLORS["klue"], linestyle="--", marker="o", hollow=True)
    renderer.STYLE["G+C"].update(color=COLORS["klue"], linestyle="-", marker="D", hollow=False)
    save = renderer._save
    def save_with_exaone(fig, directory, stem):
        add_points(fig, points, previous, renderer)
        import matplotlib
        with matplotlib.rc_context({"svg.fonttype": "none", "svg.hashsalt": "fig2-exaone-20261207"}):
            return save(fig, directory, STEM + ("_demo" if synthetic else ""))
    # plot_figure2 owns its figure and closes it after saving. Extend that final, in-memory step only.
    with patch.object(renderer, "_save", save_with_exaone):
        return previous.render(renderer, rows, folder, font, synthetic)
