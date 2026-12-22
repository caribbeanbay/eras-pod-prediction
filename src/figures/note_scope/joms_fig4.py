"""Figure 4 renderer and synthetic fixture."""
import joms_figstyle as js

STEM = "Fig4"

def render(rows, draw, font, out, synthetic, source):
    import matplotlib
    matplotlib.use("Agg", force=True)
    with matplotlib.rc_context(js.rc(font)):
        fig = draw(rows)
        js.need(abs(fig.get_figwidth() - 7.25) < 1e-6, "APPROVED_FIGURE4_LAYOUT_CHANGED")
        if synthetic:
            js.synthetic_watermark(fig)
        fp = js.data_fingerprint(fig)
        w, h = fig.get_size_inches()
        fig.set_size_inches(js.WIDTH_IN, h * js.WIDTH_IN / w)
        js.set_family(fig, font)
        for t in fig.texts:
            if t.get_fontsize() > js.MAX_PT:
                t.set_fontsize(js.MAX_PT)          # 'KLUE-BERT fusion', 'EXAONE fusion (secondary analysis)'
        js.lowercase_panel_letters(fig, "ABCD")
        return js.finish(fig, out, STEM, fp_before=fp, letters="abcd",
                         extra={"source": source, "synthetic": synthetic})


def synthetic_rows():
    """Twelve rows in the approved schema; one withheld row, one non-estimable CI, one Holm P < 0.05."""
    limited = "NONESTIMABLE_INSUFFICIENT_VALID_REPLICATES"
    rows = {}
    for e, enc in enumerate(("klue", "exaone")):
        for c, cohort in enumerate(("validation", "test")):
            for k, (group, pod) in enumerate((("DG_PPG", 2), ("TG_PG", 3), ("TG_PG", 4))):
                key = (enc, cohort, group, pod)
                if key == ("exaone", "test", "TG_PG", 3):
                    rows[key] = {"status": "SUPPRESSED"}
                    continue
                phys = .30 + .1 * k + .03 * c
                mixed = phys + .06 - .04 * e + .01 * k
                d = mixed - phys
                diff = {"estimate": d, "low": d - .08, "high": d + .09, "status": "ESTIMATED", "p": .01,
                        "p_holm": .03 if key == ("klue", "validation", "TG_PG", 4) else .2}
                if key == ("exaone", "validation", "DG_PPG", 2):
                    diff.update(low=None, high=None, status=limited, p=None, p_holm=None)
                rows[key] = {"status": "AVAILABLE",
                             "physician_only": {"estimate": phys, "low": phys - .1, "high": phys + .1,
                                                "status": "ESTIMATED"},
                             "physician_plus_nursing": {"estimate": mixed, "low": mixed - .1, "high": mixed + .1,
                                                        "status": "ESTIMATED"},
                             "difference": diff}
    return rows
