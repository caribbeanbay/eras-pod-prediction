"""Validate in-memory bin records and draw the calibration panels."""


import math

ENCODERS = {"klue": "KLUE-BERT", "exaone": "EXAONE"}
SCOPES = ("physician_only", "physician_plus_nursing")
LANDMARKS = (("DG_PPG", 2), ("TG_PG", 3), ("TG_PG", 4))
MARKS = {"WITHHELD": "W", "NOT_ESTIMABLE": "NE"}

def require(ok, message):
    if not ok:
        raise ValueError(message)


def number(value):
    require(type(value) in (float, int) and math.isfinite(value), "INVALID_PUBLIC_NUMBER")
    return value


def metric_cell(metric, lang):
    status = metric["status"]
    if status in MARKS:
        require(all(metric.get(k) is None for k in ("estimate", "lower", "upper")),
                "UNRELEASED_METRIC_HAS_VALUE")
        return MARKS[status]
    require(status == "PUBLISHED", "UNKNOWN_METRIC_STATUS")
    point, lower, upper = [number(metric[k]) for k in ("estimate", "lower", "upper")]
    require(lower <= upper, "REVERSED_INTERVAL")
    value = f"{point:.4f} ({lower:.4f} to {upper:.4f})" if lang == "EN" else (
        f"{point:.4f} ({lower:.4f}~{upper:.4f})")
    return value.replace("-", "−")


def ordered_keys():
    return [(e, g, p, s) for e in ENCODERS for g, p in LANDMARKS for s in SCOPES]


def read_rows(data):
    require(data["schema"] == "jamia_test_calibration_v1", "WRONG_RELEASE_SCHEMA")
    rows = {}
    keys = ordered_keys()
    for row in data["rows"]:
        key = tuple(row[k] for k in ("encoder", "group", "pod", "scope"))
        require(key in keys and key not in rows, "UNKNOWN_OR_DUPLICATE_MODEL_LANDMARK")
        for metric in ("intercept", "slope"):
            metric_cell(row[metric], "EN")
        bins = row["bins"]
        require(isinstance(bins, list) and len(bins) <= 5, "INVALID_QUANTILE_BINS")
        previous_index, previous_mean = -1, -1.
        for item in bins:
            idx = item["bin_index"]
            require(type(idx) is int and previous_index < idx < 5, "INVALID_BIN_ORDER")
            mean = number(item["mean_predicted"])
            observed = number(item["observed"])
            require(0 <= mean <= 1 and mean >= previous_mean and 0 <= observed <= 1,
                    "INVALID_PUBLIC_BIN")
            lower, upper = item["lower"], item["upper"]
            require((lower is None) == (upper is None), "INCOMPLETE_BIN_CI")
            if lower is not None:
                require(0 <= number(lower) <= number(upper) <= 1, "INVALID_BIN_CI")
            previous_index, previous_mean = idx, mean
        rows[key] = row
    require(set(rows) == set(keys), "INCOMPLETE_MODEL_LANDMARK_GRID")
    return rows

def figure(rows):
    """Draw square, equally scaled landmark panels at the final 7.2-inch insertion width."""
    import matplotlib
    matplotlib.use("Agg", force=True)
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter

    # The 2026-12-07 Figure 5 associated these colors and symbols with the two note scopes.
    colors = ("#7655A5", "#009E73")
    markers = ("^", "v")
    dashes = ("-.", (0, (5, 1.5, 1, 1.5, 1, 1.5)))
    labels = ("Physician notes only", "Physician + nursing notes")
    width, height = 7.2, 6.88
    left, gap, side = 0.76, 0.24, 1.92
    fig = plt.figure(figsize=(width, height))
    for row_num, (enc, enc_label) in enumerate(ENCODERS.items()):
        bottom = (4.06, 1.10)[row_num]
        fig.text(left / width, (bottom + side + .50) / height, enc_label + " fusion",
                 ha="left", va="center", weight="bold", fontsize=12)
        for col, (group, pod) in enumerate(LANDMARKS):
            x0 = left + col * (side + gap)
            ax = fig.add_axes([x0 / width, bottom / height, side / width, side / height])
            letter = "ABCDEF"[row_num * len(LANDMARKS) + col]
            ax.set_title(f"{letter}   {group.replace('_', '/')} · POD {pod}", loc="left",
                         fontsize=11, weight="bold", pad=7)
            ax.set(xlim=(0, 1), ylim=(0, 1))
            ticks = [0, .25, .5, .75, 1.]
            ax.set_xticks(ticks)
            ax.set_yticks(ticks)
            for axis in (ax.xaxis, ax.yaxis):
                axis.set_major_formatter(PercentFormatter(xmax=1, decimals=0, symbol=""))
            ax.tick_params(labelsize=10, length=3, width=.7, labelleft=(col == 0))
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(color="#d6dbdf", ls=":", linewidth=.5)
            ax.set_axisbelow(True)
            ax.plot((0, 1), (0, 1), color="#667078", linestyle="--", linewidth=.9, zorder=1)
            if col == 0:
                ax.set_ylabel("Observed ERAS failure (%)", fontsize=10)
            any_bins = False
            for s_idx, scope in enumerate(SCOPES):
                bins = rows[(enc, group, pod, scope)]["bins"]
                any_bins |= bool(bins)
                xs, ys = [], []
                previous = -1
                color = colors[s_idx]
                for b in bins:
                    if xs and b["bin_index"] != previous + 1:
                        xs.append(float("nan"))
                        ys.append(float("nan"))
                    x, y = b["mean_predicted"], b["observed"]
                    xs.append(x)
                    ys.append(y)
                    previous = b["bin_index"]
                    if b["lower"] is not None:
                        ax.vlines(x, b["lower"], b["upper"], color=color, linewidth=.85, zorder=2)
                        ax.hlines((b["lower"], b["upper"]), max(0, x-.012), min(1, x+.012),
                                  color=color, linewidth=.85, zorder=2)
                ax.plot(xs, ys, color=color, marker=markers[s_idx], ls=dashes[s_idx], lw=1.15,
                        ms=5.4, markerfacecolor=color if s_idx == 0 else "white",
                        markeredgewidth=1.0, zorder=3+s_idx, clip_on=False)
            if not any_bins:
                ax.text(.5, .5, "No reportable bins", transform=ax.transAxes, ha="center", va="center",
                        fontsize=10, bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    center = (left + 1.5 * side + gap) / width
    fig.text(center, .56 / height, "Mean predicted ERAS failure probability (%)",
             ha="center", va="center", fontsize=11)
    handles = [Line2D([0], [0], color=colors[i], ls=dashes[i], marker=markers[i],
                      markerfacecolor=colors[i] if i == 0 else "white", ms=5.4, label=labels[i])
               for i in range(2)]
    handles.append(Line2D([0], [0], color="#667078", ls="--", lw=.9, label="Perfect calibration"))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .03 / height),
               frameon=False, ncol=3, fontsize=10, columnspacing=1, handlelength=1.8)
    return fig
