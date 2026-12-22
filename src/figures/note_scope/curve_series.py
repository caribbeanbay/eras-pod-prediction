"""Panel grid and series definitions."""
import os
from datetime import datetime, timezone

STEM = "Figure2_POD_performance_note_scope"

GROUPS = {"DG_PPG": 4, "TG_PG": 6}
DAYS = tuple((g, p) for g, last in GROUPS.items() for p in range(last + 1))
ANCHORS = (("DG_PPG", 2), ("TG_PG", 3), ("TG_PG", 4))
METRICS = ("failure_auroc", "failure_average_precision")
SHORT = {"failure_auroc": "auroc", "failure_average_precision": "ap"}
COUNT_FIELDS = ("scored_episodes", "eligible_episodes", "scored_patients", "eligible_patients")

KEPT = ("G", "C", "G+C")
SERIES = ("G", "P", "C", "G+P", "G+C")          # legend order of ver1.61 (G, A, C, G+A, G+C)
STYLE_FROM = {"G": "G", "P": "A", "C": "C", "G+P": "G+A", "G+C": "G+C"}
LABELS = {
    "G": "Structured GRU (fusion branch)",
    "P": "KLUE-BERT (physician notes only)",
    "C": "KLUE-BERT (physician and nursing notes)",
    "G+P": "GRU + KLUE-BERT (physician notes only)",
    "G+C": "GRU + KLUE-BERT (physician and nursing notes)",
}

SOURCE_DATE = str(int(datetime(2026, 12, 7, tzinfo=timezone.utc).timestamp()))


class StopFigure(ValueError):
    """Fixed error code without patient values."""


def need(ok, code):
    if not ok:
        raise StopFigure(code)

def configure_series(f245):
    """Replace only the series definitions of the ver1.61 renderer. Its drawing code is not modified."""
    old = f245.STYLE
    need(set(old) == {"G", "A", "C", "G+A", "G+C"}, "F245_STYLE_CHANGED")
    f245.STYLE = {m: {**old[STYLE_FROM[m]], "label": LABELS[m]} for m in SERIES}
    f245.ALL_MODELS = SERIES
    f245.FUSION_ROW = ("G", "G+P", "G+C")
    f245.TEXT_ROW = ("P", "C")
    f245.STEMS = {**f245.STEMS, "figure2": STEM}


# ---------------------------------------------------------------------------------------------- preserved series

def render(f245, rows, folder, font, synthetic=False):
    os.environ["SOURCE_DATE_EPOCH"] = SOURCE_DATE      # fixed PDF/SVG dates for identical reruns
    need(set(rows) == {(m, g, p) for m in SERIES for g, p in DAYS}, "FIGURE_ROWS_INCOMPLETE")
    return f245.plot_figure2(rows, folder, font, synthetic)
