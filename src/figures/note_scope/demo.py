"""Render one synthetic example in a new directory. There is no study-data input."""
from pathlib import Path
import argparse
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import joms_figstyle as js


def example(number, font, out):
    if number == 2:
        import joms_fig2 as plot
        import curve_focus
        import curve_overlay
        import curve_daily
        import curve_layout
        import curve_series

        modules = {
            "figure2_final": curve_focus,
            "make_figure2_eight_panel_20261207": curve_series,
            "make_figure2_exaone_20261207": curve_overlay,
            "make_figure2_exaone_daily_20261208": curve_daily,
        }
        rows, scores = plot.synthetic_inputs(curve_series, curve_overlay)
        return plot.render(rows, scores, modules, curve_layout, font, out, True, "synthetic curves")
    if number == 3:
        import joms_fig3 as plot
        import forest
        import figure3_print_layout as layout

        return plot.render(forest.synthetic_cells(.1), forest, layout, font, out, True, "synthetic intervals")
    if number == 4:
        import joms_fig4 as plot
        import figure4_encoder_plot

        return plot.render(plot.synthetic_rows(), figure4_encoder_plot.draw, font, out, True, "synthetic AP")
    if number == 5:
        import joms_fig5 as plot
        import calibration

        rows = calibration.read_rows(plot.synthetic_release())
        return plot.render(rows, calibration, font, out, True, "synthetic calibration")
    raise ValueError("Expected a figure number from 2 to 5")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("number", type=int, choices=(2, 3, 4, 5))
    parser.add_argument("out", type=Path, help="New output directory for this example")
    parser.add_argument("--font-file", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False)
    stem = f"Fig{args.number}"

    def render():
        example(args.number, js.resolve_font(args.font_file), args.out)
        return "SYNTHETIC_INPUT"

    return js.run_wrapper("synthetic", stem, args.out, render)


if __name__ == "__main__":
    raise SystemExit(main())
