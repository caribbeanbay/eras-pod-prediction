"""Figure 5 renderer and synthetic fixture."""
import joms_figstyle as js

STEM = "Fig5"

def render(rows, cal, font, out, synthetic, source):
    import matplotlib
    matplotlib.use("Agg", force=True)
    from matplotlib import pyplot as plt
    with matplotlib.rc_context(js.rc(font)):
        fig = cal.figure(rows)
        try:
            js.need(abs(fig.get_figwidth() - 7.2) < 1e-6, "APPROVED_FIGURE5_LAYOUT_CHANGED")
            if synthetic:
                js.synthetic_watermark(fig)
            fp = js.data_fingerprint(fig)
            w, h = fig.get_size_inches()
            fig.set_size_inches(js.WIDTH_IN, h * js.WIDTH_IN / w)
            js.set_family(fig, font)
            js.lowercase_panel_letters(fig, "ABCDEF")
            return js.finish(fig, out, STEM, fp_before=fp, letters="abcdef",
                             extra={"source": source, "synthetic": synthetic})
        finally:
            plt.close(fig)


def synthetic_release():
    """Public-export schema with gaps: a withheld middle bin, bins without CI, one panel with no reportable bin."""
    rows = []
    for e, enc in enumerate(("klue", "exaone")):
        for k, (group, pod) in enumerate((("DG_PPG", 2), ("TG_PG", 3), ("TG_PG", 4))):
            for s, scope in enumerate(("physician_only", "physician_plus_nursing")):
                bins = []
                if not (enc == "exaone" and group == "TG_PG" and pod == 4):
                    for i in range(5):
                        if k == 1 and i == 2:
                            continue                       # withheld bin: absent, never drawn or joined
                        m = .05 + .17 * i + .01 * s
                        o = max(0., min(1., m - .04 + .02 * e))
                        ci = (max(0., o - .09), min(1., o + .11)) if i != 4 else (None, None)
                        bins.append({"bin_index": i, "mean_predicted": m, "observed": o,
                                     "lower": ci[0], "upper": ci[1]})
                metric = {"status": "PUBLISHED", "estimate": -.2 + .1 * s, "lower": -.6, "upper": .3}
                rows.append({"encoder": enc, "group": group, "pod": pod, "scope": scope, "bins": bins,
                             "intercept": metric, "slope": dict(metric, estimate=.9, lower=.5, upper=1.3)})
    return {"schema": "jamia_test_calibration_v1", "rows": rows}
