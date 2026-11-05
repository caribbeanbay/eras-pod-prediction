"""Publication figures from an in-memory aggregate clinical-metrics report.

Importing this module performs no file access or plotting.  The caller supplies
aggregate rows; this module never opens predictions, models, or patient data.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping


_PANELS = (("DG_PPG", 2, "DG/PPG"), ("TG_PG", 3, "TG/PG"), ("TG_PG", 4, "TG/PG"))
_MODELS = (
    ("structured_gru", "Structured GRU", "GRU", "#0072B2", "o"),
    ("nursing_transformer", "Nursing Transformer", "Text", "#E69F00", "s"),
    ("late_logistic", "Late-logistic fusion", "Fusion", "#8B5FBF", "^"),
)
_MIN_BIN_PATIENTS = 10


def _number(value: Any) -> float | None:
    """Accept finite numeric aggregate fields, including JSON nulls safely."""
    if isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return result if math.isfinite(result) else None


def _probability(value: Any) -> float | None:
    result = _number(value)
    return result if result is not None and 0.0 <= result <= 1.0 else None


def _count(value: Any) -> int | None:
    result = _number(value)
    if result is None or result < 0 or not result.is_integer():
        return None
    return int(result)


def _same_panel(row: Mapping[str, Any], group: str, pod: int, comparison: str) -> bool:
    return (
        row.get("group") == group
        and _count(row.get("pod")) == pod
        and row.get("comparison") == comparison
    )


def _sample_label(rows: list[Mapping[str, Any]], group: str, pod: int) -> str:
    """Expose differing scored populations instead of implying identical N."""
    samples = []
    for comparison, _, short, _, _ in _MODELS:
        matches = [row for row in rows if _same_panel(row, group, pod, comparison)]
        if len(matches) > 1:
            raise ValueError(f"DUPLICATE_SUMMARY_ROW: {group} POD{pod} {comparison}")
        if not matches:
            continue
        row = matches[0]
        patients = _count(row.get("scored_patients"))
        episodes = _count(row.get("scored_episodes"))
        failures = _count(row.get("failure_episodes"))
        eligible = _count(row.get("eligible_episodes"))
        if patients is None or episodes is None:
            continue
        samples.append((short, patients, episodes, failures, eligible))
    if not samples:
        return "Sample counts unavailable"
    if len(samples) == len(_MODELS) and len({item[1:] for item in samples}) == 1:
        _, patients, episodes, failures, eligible = samples[0]
        detail = f"{patients:,} patients; {episodes:,} episodes"
        if failures is not None:
            detail += f"; {failures:,} failures"
        if eligible is not None and eligible != episodes:
            detail += f"\n{episodes:,}/{eligible:,} eligible episodes scored"
        return detail
    lines = []
    for short, patients, episodes, failures, eligible in samples:
        detail = f"{short}: {patients:,} patients; {episodes:,} episodes"
        if failures is not None:
            detail += f"; {failures:,} failures"
        if eligible is not None and eligible != episodes:
            detail += f" ({eligible:,} eligible)"
        lines.append(detail)
    return "\n".join(lines)


def render_calibration(report: Mapping[str, Any], output_dir: str | Path) -> list[str]:
    """Write one three-panel figure as a 300-dpi PNG and vector PDF.

    ``report`` contains ``calibration_rows`` and ``summary_rows`` aggregates.
    Only AVAILABLE bins with at least ten distinct patients and finite [0, 1]
    coordinates are plotted.  Confidence intervals are pointwise patient-cluster
    bootstrap percentile intervals supplied by the caller; they are not computed
    or reconstructed here.  Missing intervals never become zero-width intervals.

    Returns the two output basenames, relative to ``output_dir``.
    """
    # Lazy imports keep importing this module free of backend initialization,
    # font-cache creation, and plotting or filesystem side effects.
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MultipleLocator, PercentFormatter

    calibration_rows = list(report.get("calibration_rows", []))
    summary_rows = list(report.get("summary_rows", []))
    if any(not isinstance(row, Mapping) for row in calibration_rows + summary_rows):
        raise ValueError("INVALID_AGGREGATE_ROW: expected mapping objects")

    filenames = ["clinical_priority_calibration.png", "clinical_priority_calibration.pdf"]
    output_path = Path(output_dir)
    style = {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
    with plt.rc_context(style):
        fig, axes = plt.subplots(1, 3, figsize=(14.0, 6.1), sharex=True, sharey=True)
        try:
            fig.subplots_adjust(left=0.065, right=0.985, bottom=0.25, top=0.75, wspace=0.21)
            fig.suptitle("Calibration at clinically prioritized postoperative days", y=0.965, fontsize=16)
            for ax, (group, pod, display_group) in zip(axes, _PANELS):
                ax.set_title(f"{display_group} | POD {pod}", pad=55, fontweight="bold")
                ax.text(
                    0.5, 1.035, _sample_label(summary_rows, group, pod),
                    transform=ax.transAxes, ha="center", va="bottom", fontsize=8.5,
                    linespacing=1.25,
                )
                ax.plot([0, 1], [0, 1], color="#808080", linestyle="--", linewidth=1.0, zorder=1)
                plotted = 0
                for comparison, _, _, color, marker in _MODELS:
                    matches = [row for row in calibration_rows if _same_panel(row, group, pod, comparison)]
                    seen = set()
                    points = []
                    for row in matches:
                        bin_index = _count(row.get("bin_index"))
                        if bin_index is not None:
                            if bin_index in seen:
                                raise ValueError(f"DUPLICATE_CALIBRATION_BIN: {group} POD{pod} {comparison}")
                            seen.add(bin_index)
                        patients = _count(row.get("patients"))
                        x = _probability(row.get("mean_predicted_probability"))
                        y = _probability(row.get("observed_failure_rate"))
                        if (
                            row.get("status") != "AVAILABLE"
                            or bin_index is None
                            or patients is None
                            or patients < _MIN_BIN_PATIENTS
                            or x is None
                            or y is None
                        ):
                            continue
                        points.append((bin_index, x, y, row))
                    points.sort(key=lambda item: item[0])
                    for previous, current in zip(points, points[1:]):
                        # Do not connect across omitted or unavailable bins.
                        if current[0] == previous[0] + 1:
                            ax.plot(
                                [previous[1], current[1]], [previous[2], current[2]],
                                color=color, linewidth=1.2, alpha=0.8, zorder=2,
                            )
                    for _, x, y, row in points:
                        low = _probability(row.get("ci_lower"))
                        high = _probability(row.get("ci_upper"))
                        if low is not None and high is not None and low <= high:
                            # A percentile CI need not contain the point estimate.
                            # Draw its actual endpoints instead of clipping or
                            # inventing non-negative errors relative to the point.
                            ax.vlines(x, low, high, color=color, linewidth=1.0, alpha=0.75, zorder=2)
                            ax.plot([x, x], [low, high], linestyle="none", marker="_", markersize=6,
                                    markeredgewidth=1.0, color=color, alpha=0.75, zorder=2)
                        ax.plot(x, y, linestyle="none", marker=marker, markersize=5.8,
                                markerfacecolor=color, markeredgecolor="white", markeredgewidth=0.45,
                                color=color, zorder=3)
                        plotted += 1
                if plotted == 0:
                    ax.text(0.5, 0.5, "No reportable calibration bins", transform=ax.transAxes,
                            ha="center", va="center", color="#555555", fontsize=10)
                ax.set_xlim(0, 1)
                ax.set_ylim(0, 1)
                ax.set_aspect("equal", adjustable="box")
                ax.xaxis.set_major_locator(MultipleLocator(0.2))
                ax.yaxis.set_major_locator(MultipleLocator(0.2))
                ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
                ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
                ax.grid(True, linewidth=0.5, alpha=0.20)
                ax.set_axisbelow(True)
                ax.set_xlabel("Predicted ERAS failure probability", labelpad=9)
            axes[0].set_ylabel("Observed ERAS failure proportion", labelpad=9)
            legend_handles = [
                Line2D([0], [0], color=color, marker=marker, linewidth=1.2, markersize=6, label=label)
                for _, label, _, color, marker in _MODELS
            ]
            legend_handles.append(Line2D([0], [0], color="#808080", linestyle="--", linewidth=1.0,
                                         label="Perfect calibration"))
            fig.legend(handles=legend_handles, loc="lower center", bbox_to_anchor=(0.5, 0.105),
                       ncol=4, frameon=False, fontsize=10, columnspacing=2.0, handlelength=2.4)
            fig.text(
                0.5, 0.047,
                "Five quantile bins; bins with fewer than 10 distinct patients are omitted.\n"
                "Error bars: pointwise 95% patient-cluster bootstrap percentile CIs; unavailable CIs are not shown.",
                ha="center", va="center", fontsize=9, color="#444444", linespacing=1.4,
            )
            output_path.mkdir(parents=True, exist_ok=True)
            fig.savefig(output_path / filenames[0], dpi=300, facecolor="white")
            fig.savefig(output_path / filenames[1], facecolor="white")
        finally:
            plt.close(fig)
    return filenames
