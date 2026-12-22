"""Daily EXAONE series with gaps for unavailable observations."""


METRICS = ("failure_auroc", "failure_average_precision")
SCOPES = ("physician_only", "physician_plus_nursing")
COLOR = "#67428F"

def draw_series(ax, scores, group, metric, scope, days):
    import numpy as np
    # All nonreleased PODs remain NaN, even between two released dates.
    point, lower, upper = [np.full(len(days), np.nan) for _ in range(3)]
    for i, pod in enumerate(days):
        score = scores.get((group, pod, metric, scope))
        if score is None:
            continue
        point[i] = score["estimate"]
        if score["status"] == "ESTIMATED":
            lower[i], upper[i] = score["low"], score["high"]
        else:
            ax.annotate("NE", (pod, point[i]), xytext=(-2 if scope == SCOPES[0] else 2, 5),
                        textcoords="offset points", ha="right" if scope == SCOPES[0] else "left",
                        fontsize=10, color=COLOR)
    physician = scope == SCOPES[0]
    ax.fill_between(days, lower, upper, color=COLOR, alpha=.10, linewidth=0)
    # A band has zero width at an isolated day. Use a whisker there to preserve its CI.
    finite = np.isfinite(lower) & np.isfinite(upper)
    isolated = finite & ~np.r_[False, finite[:-1]] & ~np.r_[finite[1:], False]
    ax.vlines(np.array(days)[isolated], lower[isolated], upper[isolated], colors=COLOR,
              linewidth=1.1, zorder=4)
    ax.plot(days, point, color=COLOR, marker="o" if physician else "D",
            linestyle="--" if physician else "-", markerfacecolor="white" if physician else COLOR,
            markersize=4.2, linewidth=1.3, zorder=5, gid="exaone-daily-" + scope)


def plot_daily(fig, scores, previous, renderer, prior_layout):
    from matplotlib.lines import Line2D

    prior_layout(fig, {}, previous, renderer)
    for g, last in previous.GROUPS.items():
        for j, metric in enumerate(previous.METRICS):
            ax = fig.axes[j * 2 + tuple(previous.GROUPS).index(g)]
            for scope in SCOPES:
                draw_series(ax, scores, g, metric, scope, list(range(last + 1)))
    old = fig.legends[0]
    labels = [t.get_text() for t in old.get_texts()]
    old.remove()
    handles = [Line2D([], [], **renderer._line_kwargs(k)) for k in ("G", "P", "C", "G+P", "G+C")]
    for physician in (True, False):
        handles.append(Line2D([], [], color=COLOR, linestyle="--" if physician else "-",
                              marker="o" if physician else "D", markersize=4.2,
                              markerfacecolor="white" if physician else COLOR))
    fig.legend(handles=handles, labels=labels, ncol=2, loc="lower center", bbox_to_anchor=(.5,.004),
               fontsize=10, frameon=False, columnspacing=1.35, handlelength=1.9, handletextpad=.55)
