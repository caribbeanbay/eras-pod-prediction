"""Final-size 3 × 2 display of the published KLUE input-masking estimates."""

from itertools import combinations

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.transforms import ScaledTranslation


WIDTH_IN = 7.25
HEIGHT_IN = 9.0
LABEL_PT = 10
TITLE_PT = 11
MODELS = ("klue_physician", "klue_mixed")
NOTE_LABELS = ("Physician notes only", "Physician and nursing notes")


def _onscreen_ticks(axis):
    low, high = sorted(axis.get_view_interval())
    return [tick.label1 for tick in axis.get_major_ticks()
            if low <= tick.get_loc() <= high and tick.label1.get_visible()]


def _shared_x_scale(fig):
    # All six axes use the same data limits. Use one scale annotation below them.
    axis = fig.axes[0].xaxis
    for bins in (4, 3, 2):
        for ax in fig.axes:
            ax.xaxis.get_major_locator().set_params(nbins=bins)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        boxes = sorted((tick.get_window_extent(renderer) for tick in _onscreen_ticks(axis)),
                       key=lambda b: b.x0)
        if all(b.x0 - a.x1 >= 2 * fig.dpi / 72 for a, b in zip(boxes, boxes[1:])):
            break
    exponent = axis.get_major_formatter().orderOfMagnitude
    for ax in fig.axes:
        ax.xaxis.get_offset_text().set_visible(False)
    if not exponent:
        return ""
    superscript = str(exponent).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
    return f"  (×10{superscript})"


def _check_print_layout(fig, titles, annotations, legend, xlabel, check):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    labels = [*titles, *annotations, *legend.get_texts(), xlabel]
    for ax in fig.axes:
        labels.extend(_onscreen_ticks(ax.xaxis))
        labels.extend(_onscreen_ticks(ax.yaxis))
        labels.append(ax.xaxis.get_offset_text())
    bounds = []
    for label in labels:
        if not label.get_visible() or not label.get_text().strip():
            continue
        check(label.get_fontsize() == (TITLE_PT if label in titles else LABEL_PT), "FIGURE3_FONT_SIZE")
        rect = label.get_window_extent(renderer)
        check(fig.bbox.contains(rect.x0, rect.y0) and fig.bbox.contains(rect.x1, rect.y1),
              "FIGURE3_TEXT_CLIPPED")
        bounds.append(rect)
    for a, b in combinations(bounds, 2):
        overlap = a.intersection(a, b)
        check(overlap is None or min(overlap.width, overlap.height) <= fig.dpi / 72 * 0.35,
              "FIGURE3_TEXT_OVERLAP")


def draw(data, figures):
    """Draw only Figure 3, using the paper's original release cells and plotting primitives."""
    f = figures
    cohorts = ("validation", "test")
    landmarks = (("DG_PPG", 2), ("TG_PG", 3), ("TG_PG", 4))
    f.check(tuple(f.COHORTS) == cohorts and tuple(map(tuple, f.LANDMARKS)) == landmarks,
            "FIGURE3_PANEL_CONTRACT_CHANGED")
    ylabels = ["Clinical records", *f.LABELS[:6], "Structured information", *f.LABELS[6:]]
    f.check(len(f.SOURCES) == len(f.ROWS) == 10 and len(f.STYLES) == 2, "FIGURE3_SOURCE_GRID_CHANGED")
    xlim = f.limits(x for k, v in data.cells.items() if k[3] in MODELS and isinstance(v, f.Interval)
                    for x in (v.low, v.estimate, v.high))

    fig = Figure(figsize=(WIDTH_IN, HEIGHT_IN), dpi=144, facecolor="white")
    FigureCanvasAgg(fig)
    width, height = WIDTH_IN * 72, HEIGHT_IN * 72
    left, middle, right = 144, 46, 41
    top, row_gap, bottom = 54, 40, 44
    plot_w = (width - left - middle - right) / 2
    plot_h = (height - top - bottom - 2 * row_gap) / 3
    titles, annotations, seen = [], [], set()
    for row, (group, pod) in enumerate(landmarks):
        for col, cohort in enumerate(cohorts):
            x = left + col * (plot_w + middle)
            y = height - top - plot_h - row * (row_gap + plot_h)
            ax = fig.add_axes([x / width, y / height, plot_w / width, plot_h / height])
            f.style_axis(ax, xlim)
            ax.set_ylim(11.65, -0.6)
            ax.set_yticks(range(len(ylabels)), ylabels)
            ax.tick_params(axis="x", labelsize=LABEL_PT, pad=3)
            ax.tick_params(axis="y", labelsize=LABEL_PT, labelleft=(col == 0), pad=5)
            ax.xaxis.get_offset_text().set_fontsize(LABEL_PT)
            if col == 0:
                for label_index in (0, 7):
                    ax.get_yticklabels()[label_index].set_weight("bold")
            title = f"{group.replace('_', '/')} POD {pod}  |  {cohort.title()}"
            titles.append(ax.set_title(title, loc="left", fontsize=TITLE_PT, fontweight="bold", color=f.INK, pad=6))

            for source, pos in zip(f.SOURCES, f.ROWS, strict=True):
                for index, (model, style) in enumerate(zip(MODELS, f.STYLES, strict=True)):
                    value = data.cells[cohort, group, pod, model, source]
                    ordinate = pos + style[2]
                    if isinstance(value, f.Interval):
                        f.point(ax, value.estimate, ordinate, style, value)
                        continue
                    before = len(ax.texts)
                    f.limitation(ax, ordinate, value, style, seen)
                    if value == "NA":
                        f.check(len(ax.texts) == before, "FIGURE3_NA_CHANGED")
                        continue
                    f.check(len(ax.texts) == before + 1 and ax.texts[-1].get_text() == value,
                            "FIGURE3_STATUS_CHANGED")
                    mark = ax.texts[-1]
                    # Two fixed-width status columns keep the two models' codes readable at 10 pt.
                    mark.set_position((1, ordinate))
                    mark.set_transform(ax.get_yaxis_transform() +
                                       ScaledTranslation((4 + 19 * index) / 72, 0, fig.dpi_scale_trans))
                    mark.set_fontsize(LABEL_PT)
                    annotations.append(mark)

    handles = [Line2D([], [], marker=style[0], color=style[1], linestyle="none", markersize=5,
                      label=label) for label, style in zip(NOTE_LABELS, f.STYLES, strict=True)]
    legend = fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .996),
                        ncol=2, frameon=False, fontsize=LABEL_PT, handletextpad=.3, columnspacing=1.6)
    scale = _shared_x_scale(fig)
    xlabel = fig.text(.5, 6 / height, "Change in average precision (full input minus masked input)" + scale,
                      ha="center", va="bottom", color=f.INK, fontsize=LABEL_PT)
    _check_print_layout(fig, titles, annotations, legend, xlabel, f.check)
    return fig
