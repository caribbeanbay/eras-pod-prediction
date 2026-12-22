"""Two-column performance curves. The calling renderer supplies the export hook."""
from __future__ import annotations

ORIGINAL = {"structured_gru": "G", "nursing_transformer": "A", "late_logistic": "G+A"}
ALL_MODELS = ("G", "A", "C", "G+A", "G+C")
FOLLOWUP = ("C", "G+C")
GROUP_CUTOFFS = {"DG_PPG": 4, "TG_PG": 6}
LANDMARKS = (("DG_PPG", 2), ("TG_PG", 3), ("TG_PG", 4))
FIG2_METRICS = ("failure_auroc", "failure_average_precision")
SHORT = {"failure_auroc": "auroc", "failure_average_precision": "ap"}
TOLERANCE = 1e-10
BINDING_TOLERANCE = 1e-6      # 순서 결속 확인용(후속 파일이 float32로 저장되었을 수 있음). 그림은 기존 저장 확률을 쓴다.
FUSION_ROW = ("G", "G+A", "G+C")
TEXT_ROW = ("A", "C")
STYLE = {
    "G": {"label": "Structured GRU (G)", "color": "#0072B2", "linestyle": "-", "marker": "o", "hollow": False},
    "A": {"label": "KLUE-BERT, nursing notes (A)", "color": "#B47700", "linestyle": "--", "marker": "s",
          "hollow": False},
    "C": {"label": "KLUE-BERT, nursing + physician notes (C)", "color": "#D55E00",
          "linestyle": (0, (1, 1.3)), "marker": "D", "hollow": True},
    "G+A": {"label": "GRU + KLUE-BERT, nursing notes (G+A)", "color": "#7655A5", "linestyle": "-.",
            "marker": "^", "hollow": False},
    "G+C": {"label": "GRU + KLUE-BERT, nursing + physician notes (G+C)", "color": "#009E73",
            "linestyle": (0, (5, 1.5, 1, 1.5, 1, 1.5)), "marker": "v", "hollow": True},
}
GRID = {"color": "#D4D4D4", "linestyle": (0, (1, 2)), "linewidth": 0.6}
STEMS = {"figure2": "Figure2_POD_performance", "figure4": "Figure4_confusion_clinical_POD_youden",
         "figure5": "Figure5_calibration_clinical_POD"}


class FollowupError(ValueError):
    """환자 값을 포함하지 않는 고정 오류 코드."""


def need(condition, code):
    if not condition:
        raise FollowupError(code)


# ------------------------------------------------------------------------------------------------ modules

def _settings(font):
    return {"font.family": font, "font.size": 8.5, "text.color": "black", "axes.labelcolor": "black",
            "xtick.color": "black", "ytick.color": "black", "axes.edgecolor": "black", "axes.linewidth": 0.8,
            "axes.facecolor": "white", "figure.facecolor": "white", "axes.grid": False, "xtick.direction": "out",
            "ytick.direction": "out", "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "path",
            "savefig.facecolor": "white"}


def _line_kwargs(model):
    s = STYLE[model]
    return {"color": s["color"], "linewidth": 1.2, "linestyle": s["linestyle"], "marker": s["marker"],
            "markersize": 3.6 if s["hollow"] else 3.5,
            "markerfacecolor": "white" if s["hollow"] else s["color"],
            "markeredgecolor": s["color"] if s["hollow"] else "white",
            "markeredgewidth": 0.9 if s["hollow"] else 0.45}


def _handles(models, extra=None):
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], label=STYLE[m]["label"], **_line_kwargs(m)) for m in models]
    if extra:
        handles.append(extra)
    return handles


def _watermark(fig):
    fig.text(.5, .52, "SYNTHETIC DEMO", ha="center", va="center", fontsize=34, color="#B91C1C", alpha=.23,
             rotation=25, fontweight="bold", zorder=1000)
    fig.text(.5, .004, "SYNTHETIC DATA — NOT STUDY RESULTS", ha="center", va="bottom", fontsize=7,
             color="#B91C1C", fontweight="bold")

def plot_figure2(rows, outdir, font, synthetic=False):
    """2×4 → 4행×2열: 융합(G, G+A, G+C)과 텍스트(A, C) 모델의 POD별 AUROC·AP."""
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator
    import numpy as np
    layout = [(FUSION_ROW, "failure_auroc"), (FUSION_ROW, "failure_average_precision"),
              (TEXT_ROW, "failure_auroc"), (TEXT_ROW, "failure_average_precision")]
    fixed = all(len({rows[("G", g, p)]["scored_patients"] for p in range(last + 1)}) == 1
                for g, last in GROUP_CUTOFFS.items())
    with plt.rc_context(_settings(font)):
        fig, axes = plt.subplots(4, 2, figsize=(7.2, 9.0), sharey=True)
        try:
            fig.subplots_adjust(left=0.095, right=0.98, bottom=0.115 if fixed else 0.16, top=0.90,
                                wspace=0.19, hspace=0.62)
            for column, group in enumerate(GROUP_CUTOFFS):
                pods = np.arange(GROUP_CUTOFFS[group] + 1)
                highlights = (2,) if group == "DG_PPG" else (3, 4)
                counts = [rows[("G", group, int(p))]["scored_patients"] for p in pods]
                box = axes[0, column].get_position()
                label = "DG/PPG" if group == "DG_PPG" else "TG/PG"
                n = f" (n = {counts[0]})" if len(set(counts)) == 1 else ""
                fig.text((box.x0 + box.x1) / 2, 0.975, label + n, ha="center", va="center", fontsize=10)
                for r, (models, metric) in enumerate(layout):
                    ax = axes[r, column]
                    ax.set_xlim(-0.22, GROUP_CUTOFFS[group] + 0.22)
                    ax.set_ylim(0, 1)
                    ax.set_xticks(pods)
                    for tick, pod in zip(ax.get_xticklabels(), pods):
                        if pod in highlights:
                            tick.set_fontweight("bold")
                    ax.yaxis.set_major_locator(MultipleLocator(0.2))
                    ax.tick_params(axis="both", labelsize=7.8, length=3, width=0.8)
                    ax.spines[["top", "right"]].set_visible(False)
                    ax.set_axisbelow(True)
                    ax.grid(True, zorder=0, **GRID)
                    for pod in highlights:
                        ax.axvspan(pod - 0.20, pod + 0.20, color="#EEEEEE", alpha=0.7, linewidth=0, zorder=0.5)
                    if metric == "failure_auroc":
                        ax.axhline(0.5, color="#777777", linewidth=0.7, linestyle=(0, (4, 3)), zorder=1)
                    for model in models:
                        point, lower, upper = [], [], []
                        for pod in pods:
                            row = rows[(model, group, int(pod))]
                            score = row[SHORT[metric]]
                            ok = row["status"] == "AVAILABLE" and score["point"] is not None
                            point.append(score["point"] if ok else np.nan)
                            ci = ok and score["ci_status"] == "ESTIMATED"
                            lower.append(score["lower"] if ci else np.nan)
                            upper.append(score["upper"] if ci else np.nan)
                        # 결측·억제 POD에서 선과 band를 끊는다. 보간하지 않는다.
                        ax.fill_between(pods, lower, upper, color=STYLE[model]["color"], alpha=0.09, linewidth=0,
                                        interpolate=False, zorder=2)
                        ax.plot(pods, point, zorder=3, **_line_kwargs(model))
                    ax.text(-0.15, 1.07, "ABCDEFGH"[r * 2 + column], transform=ax.transAxes, fontsize=10.5,
                            fontweight="bold")
                    if column == 0:
                        # 4행 배치에서 축 높이가 낮아 AP 축 이름은 두 줄로 써 패널 글자와 겹치지 않게 한다(r2).
                        ax.set_ylabel("AUROC" if metric == "failure_auroc" else "Average precision\n(AP)",
                                      fontsize=8.8, labelpad=5, linespacing=1.15)
                    if r == 3:
                        ax.set_xlabel("Postoperative day", fontsize=9, labelpad=6 if fixed else 24)
                        if not fixed:
                            # 원본과 같이 POD별 평가/대상 환자 수를 축 아래에 적는다.
                            ax.text(-0.14, -0.2, "N", transform=ax.transAxes, fontsize=7, va="top")
                            for pod in pods:
                                c = rows[("G", group, int(pod))]
                                ax.text(pod, -0.2, f"{c['scored_patients']}/{c['eligible_patients']}",
                                        transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=7)
            for r, text in ((0, "Structured GRU and late-logistic fusion models"),
                            (2, "KLUE-BERT text models")):
                box = axes[r, 0].get_position()
                fig.text(0.5, box.y1 + 0.028, text, ha="center", va="bottom", fontsize=9.2, fontstyle="italic")
            fig.legend(handles=_handles(ALL_MODELS), loc="lower center", bbox_to_anchor=(0.5, 0.008), ncol=2,
                       frameon=False, fontsize=7.8, handlelength=2.4, columnspacing=1.6, handletextpad=0.6)
            if synthetic:
                _watermark(fig)
            return _save(fig, outdir, STEMS["figure2"] + ("_demo" if synthetic else ""))
        finally:
            plt.close(fig)

def _save(*args):
    raise RuntimeError("Use the figure wrapper to export the plot")
