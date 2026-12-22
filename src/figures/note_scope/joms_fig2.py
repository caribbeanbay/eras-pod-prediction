"""Figure 2 renderer and synthetic fixture."""
from unittest.mock import patch
import joms_figstyle as js

STEM = "Fig2"

EXAONE = {"exaone-daily-physician_only": ("s", True), "exaone-daily-physician_plus_nursing": ("^", False)}

def _style(line, marker, hollow):
    colour = line.get_color()
    line.set(marker=marker, markersize=4.2 if marker == "^" else 3.65, markeredgecolor=colour,
             markerfacecolor="white" if hollow else colour, markeredgewidth=.75)


def restyle_exaone(fig):
    n = 0
    for ax in fig.axes:
        for line in ax.lines:
            if line.get_gid() in EXAONE:
                _style(line, *EXAONE[line.get_gid()])
                n += 1
    js.need(n == 8, "EXAONE_SERIES_NOT_FOUND")             # 4 fusion panels x 2 note scopes
    m = 0
    for lg in fig.legends:
        handles = getattr(lg, "legend_handles", None) or getattr(lg, "legendHandles", [])
        for h, t in zip(handles, lg.get_texts()):
            if "EXAONE" in t.get_text():
                hollow = "nursing" not in t.get_text()
                for art in (h, getattr(h, "_legmarker", None)):
                    if art is not None:
                        _style(art, "s" if hollow else "^", hollow)
                m += 1
    js.need(m == 2, "EXAONE_LEGEND_ENTRIES_NOT_FOUND")


def render(rows, scores, mods, renderer, font, out, synthetic, source):
    final, previous, legacy, daily = (mods[k] for k in ("figure2_final", "make_figure2_eight_panel_20261207",
                                                         "make_figure2_exaone_20261207",
                                                         "make_figure2_exaone_daily_20261208"))
    result = {}

    def joms_save(fig, directory, stem):
        fp = js.data_fingerprint(fig)
        js.need(abs(fig.get_figwidth() - 7.2) < 1e-6, "APPROVED_FIGURE2_LAYOUT_CHANGED")
        fig.set_size_inches(js.WIDTH_IN, fig.get_figheight())
        js.set_family(fig, font)
        js.lowercase_panel_letters(fig, "ABCDEFGH")
        restyle_exaone(fig)
        result["m"] = js.finish(fig, out, STEM, fp_before=fp, letters="abcdefgh",
                                extra={"source": source, "synthetic": synthetic})
        return {}

    with patch.object(renderer, "_save", joms_save):
        final.render(rows, scores, out, font, previous, renderer, daily, legacy, synthetic=synthetic)
    js.need("m" in result, "FIGURE2_NOT_RENDERED")
    return result["m"]


def synthetic_inputs(previous, legacy, variable_n=False):
    """Rows in the shape legacy.read_legacy returns, and EXAONE scores in the shape approved_daily returns."""
    import random
    rng = random.Random(20261216)
    rows = {}
    for m in previous.SERIES:
        for g, p in previous.DAYS:
            if m in ("P", "G+P") and (g, p) == ("TG_PG", 0):
                rows[m, g, p] = {"status": "NOT_RELEASED", **{k: {"ci_status": "NOT_SHOWN", "point": None,
                                 "lower": None, "upper": None} for k in previous.SHORT.values()}}
                continue
            n = (180 - 9 * p if g == "DG_PPG" else 60 - 3 * p) if variable_n else (160 if g == "DG_PPG" else 80)
            def metric(base):
                v = min(.95, max(.05, base + rng.uniform(-.04, .04)))
                return {"point": v, "lower": max(0., v - .12), "upper": min(1., v + .1), "ci_status": "ESTIMATED"}
            rows[m, g, p] = {"model": m, "group": g, "pod": p, "status": "AVAILABLE",
                             "scored_episodes": n, "eligible_episodes": n + 3, "scored_patients": n,
                             "eligible_patients": n + 3, "auroc": metric(.6 + .04 * p), "ap": metric(.35 + .05 * p)}
    scores = {}
    for g, p in previous.DAYS:
        for metric in previous.METRICS:
            for scope in legacy.SCOPES:
                if (g, p) == ("TG_PG", 1):
                    continue                                  # an unreleased EXAONE day stays empty
                v = .5 + .03 * p - (.04 if scope == legacy.SCOPES[0] else 0)
                scores[g, p, metric, scope] = {"status": "ESTIMATED", "estimate": v, "low": v - .1, "high": v + .1}
    return rows, scores
