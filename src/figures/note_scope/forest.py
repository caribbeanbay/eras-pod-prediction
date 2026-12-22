"""Plotting primitives and in-memory synthetic records for the forest plot."""
from dataclasses import dataclass
from types import SimpleNamespace

from matplotlib.ticker import MaxNLocator, ScalarFormatter

LABELS = ("Operative report", "Inpatient initial note", "Inpatient progress note",
          "Outpatient initial note", "Outpatient follow-up", "Nursing notes", "Preoperative",
          "Intraoperative", "Laboratory tests", "Vital signs / weight")
ROWS = (1, 2, 3, 4, 5, 6, 8, 9, 10, 11)
STYLES = (("o", "#126783", -0.17), ("D", "#A34420", 0.17))
STATUS = {"W": "withheld", "D": "direct suppression", "C": "complementary suppression",
          "NE": "not estimable", "NR": "no published estimate", "?": "review required"}
INK = "#20303B"


def landmark(group, pod):
    return f"{group.replace('_', '/')}  ·  POD {pod}"


def limits(values):
    all_values = [0, *values]
    lo, hi = min(all_values), max(all_values)
    pad = 0.075 * (hi - lo) if hi > lo else 0.01
    return lo - pad, hi + pad


def style_axis(ax, xlim):
    ax.set_xlim(*xlim)
    ax.axvline(0, color="#586773", lw=0.9, zorder=1)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=2))
    # Do not round small, released differences to an apparent zero on tick labels.
    formatter = ScalarFormatter(useOffset=False)
    formatter.set_powerlimits((-4, 4))
    ax.xaxis.set_major_formatter(formatter)
    ax.tick_params(axis="x", colors=INK, labelsize=8, length=3)
    ax.tick_params(axis="y", colors=INK, labelsize=9, length=0, pad=6)
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.spines["bottom"].set_color("#9BA6AB")


def point(ax, x, y, style, interval=None):
    marker, color, _ = style
    if interval is not None:
        a, b = interval.low, interval.high
        segment = ax.hlines(y, a, b, colors=color, linewidth=1.35, zorder=2)
        check(segment.get_segments()[0].tolist() == [[a, y], [b, y]], "RENDER_CI_MISMATCH")
        left, right = ax.get_xlim()
        check(left <= a <= b <= right, "RENDER_CLIPPED")
    check(ax.get_xlim()[0] <= x <= ax.get_xlim()[1], "RENDER_CLIPPED")
    dot, = ax.plot([x], [y], marker=marker, color=color, linestyle="none", ms=4.3, zorder=3)
    check(list(dot.get_xdata()) == [x] and list(dot.get_ydata()) == [y], "RENDER_POINT_MISMATCH")


def limitation(ax, y, status, style, seen):
    if status != "NA":
        seen.add(status)
        ax.text(1.012 if style[2] < 0 else 1.064, y, status, transform=ax.get_yaxis_transform(), va="center",
                fontsize=6.5, color=style[1], clip_on=False)

COHORTS = ("validation", "test")
LANDMARKS = (("DG_PPG", 2), ("TG_PG", 3), ("TG_PG", 4))
SOURCES = ("OPERATION", "INPATIENT_INITIAL", "INPATIENT_PROGRESS", "OUTPATIENT_INITIAL",
           "OUTPATIENT_PROGRESS", "NURSING", "PREOPERATIVE", "INTRAOPERATIVE", "LABS", "VITALS_WEIGHT")


@dataclass(frozen=True)
class Interval:
    estimate: float
    low: float
    high: float


def check(ok, code):
    if not ok:
        raise ValueError(code)


def synthetic_cells(scale, all_withheld=False):
    cells = {}
    for row, (group, pod) in enumerate(LANDMARKS):
        for col, cohort in enumerate(COHORTS):
            for j, model in enumerate(("klue_physician", "klue_mixed")):
                for i, source in enumerate(SOURCES):
                    if source == "NURSING" and model == "klue_physician":
                        value = "NA"
                    elif all_withheld or (i in (1, 3) and row == col):
                        value = "W"
                    elif i == 7 and j == 1:
                        value = "NE"
                    elif i == 0 and j == 0 and row == 2:
                        value = "D"
                    else:
                        point = scale * (-.22 + .1 * row + .024 * col + .015 * i + .002 * j)
                        value = Interval(point, point - .017 * scale, point + .039 * scale)
                    cells[cohort, group, pod, model, source] = value
    return SimpleNamespace(cells=cells)
