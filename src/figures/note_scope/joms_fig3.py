"""Figure 3 renderer."""
from unittest.mock import patch
import joms_figstyle as js

STEM = "Fig3"

MODELS = {"klue_physician", "klue_mixed"}
PANELS = [(group, pod, cohort) for group, pod in (("DG_PPG", 2), ("TG_PG", 3), ("TG_PG", 4))
          for cohort in ("validation", "test")]

def add_panel_letters(fig):
    js.need(len(fig.axes) == len(PANELS), "FIGURE3_PANEL_COUNT_CHANGED")
    for letter, ax, (group, pod, cohort) in zip("abcdef", fig.axes, PANELS):
        title = ax._left_title
        expected = f"{group.replace('_', '/')} POD {pod}  |  {cohort.title()}"
        js.need(title.get_text() == expected, "FIGURE3_PANEL_ORDER_CHANGED")
        title.set_text(f"{letter}  {expected}")


def render(data, figures, layout, font, out, synthetic, source):
    import matplotlib
    matplotlib.use("Agg", force=True)
    with matplotlib.rc_context(js.rc(font)):
        js.need(abs(layout.WIDTH_IN - 7.25) < 1e-9, "APPROVED_FIGURE3_LAYOUT_CHANGED")
        reference = layout.draw(data, figures)
        fp_reference = js.data_fingerprint(reference)
        reference.clear()
        with patch.object(layout, "WIDTH_IN", js.WIDTH_IN):
            fig = layout.draw(data, figures)          # the layout's own clipping/overlap/size checks run at 6.8 in
        js.need(abs(fig.get_figwidth() - js.WIDTH_IN) < 1e-9, "FINAL_WIDTH_NOT_SET")
        js.need(js.data_fingerprint(fig) == fp_reference, "RESIZE_CHANGED_PLOTTED_DATA")
        rewritten = js.superscripts_to_mathtext(fig)       # 'x10^n' scale label only; lossless, checked
        if synthetic:
            js.synthetic_watermark(fig)
        fp = js.data_fingerprint(fig)
        add_panel_letters(fig)
        js.set_family(fig, font)
        return js.finish(fig, out, STEM, fp_before=fp, letters="abcdef",
                         extra={"source": source, "synthetic": synthetic, "scale_labels_as_mathtext": rewritten,
                                "note": "panel letters a-f are new in Fig. 3 (JAMIA Figure 3 had none)"})
