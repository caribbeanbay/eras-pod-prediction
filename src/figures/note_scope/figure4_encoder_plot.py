"""승인된 집계 행을 받아 KLUE-BERT와 EXAONE의 기록 범위 비교 그림을 구성한다."""

import math

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


WIDTH_PT = 522
HEIGHT_PT = 465
TEXT = "#233743"
MUTED = "#51616A"
GRID = "#D7DFDF"
LANDMARKS = (("DG_PPG", 2), ("TG_PG", 3), ("TG_PG", 4))
COHORTS = (("validation", "Validation", "#006C70"), ("test", "Test", "#A84413"))
ENCODERS = (("klue", "KLUE-BERT fusion", 255, "A", "B"),
            ("exaone", "EXAONE fusion (secondary analysis)", 55, "C", "D"))
LIMITED = "NONESTIMABLE_INSUFFICIENT_VALID_REPLICATES"


def _finite(value, lower, upper):
    return type(value) in (float, int) and math.isfinite(value) and lower <= value <= upper


def _comparison_limits(rows):
    expected = {(enc[0], cohort[0], group, pod) for enc in ENCODERS
                for cohort in COHORTS for group, pod in LANDMARKS}
    if set(rows) != expected:
        raise ValueError("EXPECTED_TWELVE_DISTINCT_ROWS")
    limits = [0.0]
    for row in rows.values():
        if row["status"] == "SUPPRESSED":
            continue
        if row["status"] != "AVAILABLE":
            raise ValueError("UNKNOWN_DISCLOSURE_STATUS")
        for kind in ("physician_only", "physician_plus_nursing", "difference"):
            item = row[kind]
            minimum = -1 if kind == "difference" else 0
            if not _finite(item["estimate"], minimum, 1):
                raise ValueError("INVALID_ESTIMATE")
            if item["status"] == LIMITED:
                if item["low"] is not None or item["high"] is not None:
                    raise ValueError("UNEXPECTED_ESTIMABLE_INTERVAL")
            elif item["status"] != "ESTIMATED" or not (
                    _finite(item["low"], minimum, 1) and _finite(item["high"], minimum, 1)
                    and item["low"] <= item["high"]):
                raise ValueError("INVALID_INTERVAL")
        difference = row["difference"]
        if difference["status"] == LIMITED:
            if difference["p_holm"] is not None:
                raise ValueError("UNEXPECTED_P_ON_LIMITED_INTERVAL")
        elif not _finite(difference["p_holm"], 0, 1):
            raise ValueError("INVALID_ADJUSTED_P")
        limits.extend(v for v in (difference["low"], difference["estimate"], difference["high"])
                      if v is not None)
    left, right = min(limits), max(limits)
    pad = max((right - left) * 0.075, 0.025)
    return left - pad, right + pad


def _text(fig, x, y, label, *, size=10, **style):
    return fig.text(x / WIDTH_PT, y / HEIGHT_PT, label, size=size, fontfamily="DejaVu Sans",
                    color=style.pop("color", TEXT), va="center", **style)


def _axes(fig, left, bottom, width):
    ax = fig.add_axes([left / WIDTH_PT, bottom / HEIGHT_PT, width / WIDTH_PT, 121 / HEIGHT_PT])
    ax.set_ylim(-0.65, 5.65)
    ax.set_yticks([])
    ax.tick_params(axis="x", labelsize=10, colors=MUTED, length=3, pad=3)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.grid(axis="x", color=GRID, linestyle=":", linewidth=0.65)
    ax.set_axisbelow(True)
    for y in (1.5, 3.5):
        ax.axhline(y, color=GRID, linewidth=0.6, zorder=0)
    return ax


def _symbol_legend(fig, x, marker, filled, label):
    fig.add_artist(Line2D([x / WIDTH_PT], [452 / HEIGHT_PT], marker=marker,
                          markersize=5.8, markerfacecolor=TEXT if filled else "white",
                          markeredgecolor=TEXT, markeredgewidth=1.35, linestyle="none",
                          transform=fig.transFigure))
    _text(fig, x + 9, 452, label)


def draw(rows):
    """반환값은 7.25인치 폭의 Figure. 입력 파일 조회, 추론, 통계 재계산은 수행하지 않는다."""
    diff_limits = _comparison_limits(rows)
    fig = Figure(figsize=(WIDTH_PT / 72, HEIGHT_PT / 72), facecolor="white")
    FigureCanvasAgg(fig)
    _symbol_legend(fig, 111, "o", False, "Physician notes only")
    _symbol_legend(fig, 270, "D", True, "Physician + nursing notes")
    had_withheld = had_limited_ci = False
    for encoder, title, bottom, panel_left, panel_right in ENCODERS:
        _text(fig, 4, bottom + 166, title, size=13, weight="bold")
        _text(fig, 146, bottom + 138, panel_left + "   Average precision", size=11, weight="bold")
        _text(fig, 325, bottom + 138, panel_right + "   Paired AP difference", size=11, weight="bold")
        ap = _axes(fig, 146, bottom, 142)
        delta = _axes(fig, 325, bottom, 168)
        ap.set_xlim(-0.045, 1.045)
        ap.set_xticks([0, .25, .5, .75, 1], ["0", "0.25", "0.50", "0.75", "1"])
        delta.set_xlim(diff_limits)
        ticks = MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]).tick_values(*diff_limits)
        delta.set_xticks([tick for tick in ticks if diff_limits[0] <= tick <= diff_limits[1]])
        delta.ticklabel_format(axis="x", style="plain", useOffset=False)
        delta.axvline(0, color=MUTED, linewidth=0.95, zorder=1)

        for idx, (group, pod) in enumerate(LANDMARKS):
            first_y = 5 - 2 * idx
            mid = bottom + (first_y - .5 + .65) / 6.3 * 121
            _text(fig, 4, mid, group.replace("_", "/") + " POD " + str(pod), weight="bold")
            for offset, (cohort, label, color) in enumerate(COHORTS):
                y = first_y - offset
                _text(fig, 89, bottom + (y + .65) / 6.3 * 121, label, color=color)
                row = rows[encoder, cohort, group, pod]
                if row["status"] == "SUPPRESSED":
                    had_withheld = True
                    for ax in (ap, delta):
                        ax.text(.5, y, "W", transform=ax.get_yaxis_transform(), va="center",
                                ha="center", fontsize=10, color=MUTED, zorder=5,
                                bbox=dict(fc="white", ec="none", pad=.5))
                    continue
                physician = row["physician_only"]["estimate"]
                combined = row["physician_plus_nursing"]["estimate"]
                # A small, fixed vertical dodge preserves the two symbols when the APs coincide.
                ap.plot([physician, combined], [y + .12, y - .12], color=color, linewidth=1.0)
                ap.plot(physician, y + .12, "o", markeredgecolor=color, markerfacecolor="white",
                        markersize=5.8, markeredgewidth=1.4)
                ap.plot(combined, y - .12, "D", color=color, markersize=4.8)
                pair = row["difference"]
                delta.plot(pair["estimate"], y, "o", color=color, markersize=4.8, zorder=4)
                note = ""
                if pair["status"] == LIMITED:
                    had_limited_ci = True
                    note = "NE"
                else:
                    # Plot stored endpoints directly, even if a percentile CI excludes its point.
                    delta.plot([pair["low"], pair["high"]], [y, y], color=color, linewidth=1.6)
                    if pair["p_holm"] < .05:
                        note = "*"
                if note:
                    delta.text(1.035, y, note, transform=delta.get_yaxis_transform(), va="center",
                               ha="left", clip_on=False, fontsize=10, weight="bold", color=TEXT)
    _text(fig, 4, 23, "Paired difference = AP with nursing notes − AP with physician notes only.")
    footer = "Bars show 95% CIs.   * Holm-adjusted P < 0.05."
    if had_withheld:
        footer += "   W = withheld."
    if had_limited_ci:
        footer += "   NE = CI not estimable."
    _text(fig, 4, 9, footer)
    return fig
