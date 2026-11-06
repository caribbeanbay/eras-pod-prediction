"""Figure 5: reuse calibration aggregates from completed Stage 3 test predictions.

Researcher-run only; no data access on import. The default input is
outputs/stage3_clinical_metrics_20261022/clinical_metrics.json. Preserve existing
clinical-POD bin coordinates, CIs, and denominators and save PDF/SVG/PNG only.
This runner does not directly read models, patient-level predictions, or the DB,
and does not train, infer, recalibrate, recompute bootstrap estimates, or select
thresholds. Codex only prepares source and static/synthetic checks, without
executing this module on actual research material.
"""


from collections.abc import Mapping
from math import isfinite
from numbers import Integral, Real
from pathlib import Path


MODELS = ("structured_gru", "nursing_transformer", "late_logistic")
PANELS = (("DG_PPG", 2), ("TG_PG", 3), ("TG_PG", 4))
LABELS = {
    "structured_gru": "Structured GRU",
    "nursing_transformer": "Nursing Transformer",
    "late_logistic": "Late-logistic fusion",
}
COLORS = {
    "structured_gru": "#0072B2",
    "nursing_transformer": "#B47700",
    "late_logistic": "#7655A5",
}
MARKERS = {"structured_gru": "o", "nursing_transformer": "s", "late_logistic": "^"}
LINESTYLES = {"structured_gru": "-", "nursing_transformer": "--", "late_logistic": "-."}


def _calibration_rate(value, code):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(code)
    value = float(value)
    if not isfinite(value) or not 0 <= value <= 1:
        raise ValueError(code)
    return value


def validate_calibration_payload(payload):
    'Validate only structures and values needed for display; no aggregate computation or file I/O.'
    if not isinstance(payload, Mapping):
        raise ValueError("CALIBRATION_PAYLOAD_INVALID")
    raw_panels = payload.get("panels")
    if not isinstance(raw_panels, (list, tuple)) or len(raw_panels) != len(PANELS):
        raise ValueError("THREE_CALIBRATION_PANELS_REQUIRED")
    panels = []
    for raw, expected in zip(raw_panels, PANELS):
        if not isinstance(raw, Mapping) or (raw.get("group"), raw.get("pod")) != expected:
            raise ValueError("CALIBRATION_PANEL_ORDER_INVALID")
        raw_models = raw.get("models")
        if not isinstance(raw_models, Mapping) or set(raw_models) != set(MODELS):
            raise ValueError("THREE_CALIBRATION_MODELS_REQUIRED")
        models = {}
        for name in MODELS:
            raw_bins = raw_models[name]
            if not isinstance(raw_bins, (list, tuple)):
                raise ValueError("CALIBRATION_BINS_INVALID")
            bins, seen = [], set()
            for item in raw_bins:
                if not isinstance(item, Mapping):
                    raise ValueError("CALIBRATION_BIN_INVALID")
                index = item.get("bin_index")
                if isinstance(index, bool) or not isinstance(index, Integral) or index < 0:
                    raise ValueError("CALIBRATION_BIN_INDEX_INVALID")
                index = int(index)
                if index in seen:
                    raise ValueError("CALIBRATION_DUPLICATE_BIN")
                seen.add(index)
                status = item.get("status")
                ci_status = item.get("ci_status")
                if not isinstance(status, str) or not status or not isinstance(ci_status, str) or not ci_status:
                    raise ValueError("CALIBRATION_STATUS_REQUIRED")
                if status != "AVAILABLE":
                    # Omit numbers for small or empty bins and retain only gaps in the line.
                    bins.append({"bin_index": index, "status": status, "ci_status": ci_status,
                                 "mean_predicted_probability": None, "observed_failure_rate": None,
                                 "ci_lower": None, "ci_upper": None})
                    continue
                x = _calibration_rate(item.get("mean_predicted_probability"), "CALIBRATION_MEAN_INVALID")
                y = _calibration_rate(item.get("observed_failure_rate"), "CALIBRATION_OBSERVED_INVALID")
                lower = upper = None
                if ci_status == "AVAILABLE":
                    lower = _calibration_rate(item.get("ci_lower"), "CALIBRATION_CI_INVALID")
                    upper = _calibration_rate(item.get("ci_upper"), "CALIBRATION_CI_INVALID")
                    if lower > upper:
                        raise ValueError("CALIBRATION_CI_ORDER_INVALID")
                # Percentile CIs need not contain the point estimate; do not require containment.
                bins.append({"bin_index": index, "status": status, "ci_status": ci_status,
                             "mean_predicted_probability": x, "observed_failure_rate": y,
                             "ci_lower": lower, "ci_upper": upper})
            models[name] = sorted(bins, key=lambda item: item["bin_index"])
        panels.append({"group": expected[0], "pod": expected[1], "models": models})
    return {"panels": panels}


def plot_figure5(payload, outdir, font_family="Arial", synthetic=False):
    """Save three clinical-POD calibration plots as PDF, SVG, and 400-dpi PNG.

    Return a dict of paths. Small/empty bins and missing bin_index positions break
    lines and omit points. Keep point estimates for valid bins without CIs.
    Draw percentile CIs using absolute vertical coordinates and caps, avoiding
    negative yerr when an estimate lies outside its interval. Place explanations,
    statistics, and cohort text in the manuscript legend rather than the figure.
    """
    data = validate_calibration_payload(payload)
    if not isinstance(font_family, str) or not font_family.strip():
        raise ValueError("FONT_FAMILY_REQUIRED")
    if not isinstance(synthetic, bool):
        raise ValueError("SYNTHETIC_FLAG_INVALID")
    if outdir is None or not str(outdir).strip():
        raise ValueError("EXPLICIT_OUTPUT_DIRECTORY_REQUIRED")
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MultipleLocator, PercentFormatter
    import numpy as np

    settings = {
        "font.family": font_family, "font.size": 8.5, "text.color": "black",
        "axes.labelcolor": "black", "xtick.color": "black", "ytick.color": "black",
        "axes.edgecolor": "black", "axes.linewidth": 0.8, "pdf.fonttype": 42,
        "axes.facecolor": "white", "figure.facecolor": "white", "axes.grid": False,
        "xtick.direction": "out", "ytick.direction": "out",
        "ps.fonttype": 42, "svg.fonttype": "path", "savefig.facecolor": "white",
    }
    dest = Path(outdir)
    stem = "Figure5_calibration_clinical_POD" + ("_demo" if synthetic else "")
    paths = {extension: dest / (stem + "." + extension) for extension in ("pdf", "svg", "png")}
    with plt.rc_context(settings):
        try:
            import seaborn as sns
        except ImportError:
            pass
        else:
            sns.set_theme(context="paper", style="white", font=font_family, rc=settings)
        fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.15))
        try:
            fig.subplots_adjust(left=0.103, right=0.963, bottom=0.245, top=0.865,
                                wspace=0.33)
            for column, panel in enumerate(data["panels"]):
                ax = axes[column]
                ax.set_xlim(0, 1)
                ax.set_ylim(0, 1)
                ax.set_box_aspect(1)
                ax.xaxis.set_major_locator(MultipleLocator(.2))
                ax.yaxis.set_major_locator(MultipleLocator(.2))
                ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
                ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
                ax.tick_params(axis="both", labelsize=7.5, length=3, width=.8)
                ax.spines[["top", "right"]].set_visible(False)
                ax.set_axisbelow(True)
                ax.grid(False)
                ax.plot([0, 1], [0, 1], color="#777777", linewidth=.7,
                        linestyle=(0, (4, 3)), zorder=1)
                group = "DG/PPG" if panel["group"] == "DG_PPG" else "TG/PG"
                ax.set_title(f"{group} | POD {panel['pod']}", fontsize=10, fontweight="normal", pad=12)
                ax.text(-.17, 1.06, "ABC"[column], transform=ax.transAxes,
                        fontsize=10.5, fontweight="bold", color="black")
                if column == 0:
                    ax.set_ylabel("Observed ERAS failure proportion", fontsize=7.8, labelpad=7)
                plotted = 0
                for name in MODELS:
                    points_x, points_y = [], []
                    previous_index = None
                    for item in panel["models"][name]:
                        index = item["bin_index"]
                        if previous_index is not None and index != previous_index + 1:
                            # Do not connect across bins absent from the input list.
                            points_x.append(np.nan)
                            points_y.append(np.nan)
                        previous_index = index
                        if item["status"] != "AVAILABLE":
                            points_x.append(np.nan)
                            points_y.append(np.nan)
                            continue
                        x, y = item["mean_predicted_probability"], item["observed_failure_rate"]
                        plotted += 1
                        points_x.append(x)
                        points_y.append(y)
                        if item["ci_status"] == "AVAILABLE":
                            lower, upper = item["ci_lower"], item["ci_upper"]
                            ax.vlines(x, lower, upper, color=COLORS[name], linewidth=.7,
                                      alpha=.68, zorder=2)
                            ax.hlines([lower, upper], max(0., x-.012), min(1., x+.012),
                                      color=COLORS[name], linewidth=.7, alpha=.68, zorder=2)
                    ax.plot(points_x, points_y, color=COLORS[name], linewidth=1.2,
                            linestyle=LINESTYLES[name], marker=MARKERS[name], markersize=3.5, markeredgecolor="white",
                            markeredgewidth=.45, zorder=3)
                if plotted == 0:
                    ax.text(.5, .5, "No reportable bins", transform=ax.transAxes,
                            ha="center", va="center", fontsize=8, color="black")
            fig.text(.533, .17, "Predicted ERAS failure probability", ha="center", va="center", fontsize=8.5)
            handles = [Line2D([0], [0], color=COLORS[name], linewidth=1.2,
                              linestyle=LINESTYLES[name], marker=MARKERS[name], markersize=3.5, markeredgewidth=.45,
                              markeredgecolor="white", label=LABELS[name]) for name in MODELS]
            handles.append(Line2D([0], [0], color="#777777", linewidth=.7,
                                  linestyle=(0, (4, 3)), label="Perfect calibration"))
            fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .035),
                       ncol=4, frameon=False, fontsize=7.5, handlelength=1.9,
                       columnspacing=1.25, handletextpad=.55)
            if synthetic:
                fig.text(.5, .54, "SYNTHETIC DEMO", ha="center", va="center", fontsize=28,
                         color="#B91C1C", alpha=.24, rotation=18, fontweight="bold", zorder=1000)
                fig.text(.5, .004, "SYNTHETIC DATA — NOT STUDY RESULTS", ha="center", va="bottom",
                         fontsize=6.7, color="#B91C1C", fontweight="bold")
            dest.mkdir(parents=True, exist_ok=True)
            for path in paths.values():
                fig.savefig(path, dpi=400)
        finally:
            plt.close(fig)
    return paths

import argparse
import json
import math
import os
import re
import tempfile

DEFAULT_ROOT = str(Path(__file__).resolve().parents[2])
FIGURE5_STEM = "Figure5_calibration_clinical_POD"
FIGURE5_MODELS = ("structured_gru", "nursing_transformer", "late_logistic")
FIGURE5_PANELS = (("DG_PPG", 2), ("TG_PG", 3), ("TG_PG", 4))


class Figure5Error(ValueError):
    'Fixed error codes without patient values or input contents.'


def need(condition, code):
    if not condition:
        raise Figure5Error(code)


def count(value):
    need(type(value) is int and value >= 0, "AGGREGATE_COUNT_INVALID")
    return value


def probability(value):
    need(type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1,
         "AGGREGATE_PROBABILITY_INVALID")
    return float(value)


def extract_calibration(report):
    'Copy only aggregates from the existing clinical_metrics.build_report contract; no computation or I/O.'
    need(isinstance(report, dict), "CLINICAL_REPORT_INVALID")
    need(report.get("status") == "STAGE3_CLINICAL_METRICS_COMPLETE"
         and report.get("population") == "2026_0101_0731_temporal_test"
         and report.get("positive_class") == "ERAS_failure", "COMPLETED_TEST_CALIBRATION_REQUIRED")
    need(report.get("finalization") == "five_fold_equal_probability_mean"
         and report.get("primary_comparison") == "late_logistic"
         and all(report.get(k) == "NOT_RUN" for k in ("model_training", "model_inference", "recalibration")),
         "EXISTING_MODEL_PROTOCOL_MISMATCH")
    bootstrap = report.get("bootstrap", {})
    expected = {"unit": "patient_cluster", "estimand": "episode_weighted", "replicates": 2000,
                "seed": 20260830, "minimum_valid_replicates": 1900, "confidence_level": .95,
                "interval": "percentile", "same_draws_across_models_and_landmarks": True,
                "multiple_comparisons_adjusted": False}
    need(isinstance(bootstrap, dict) and all(bootstrap.get(k) == v for k, v in expected.items()),
         "EXISTING_BOOTSTRAP_PROTOCOL_MISMATCH")
    method = report.get("calibration_method", {})
    expected = {"bins_requested": 5, "strategy": "prediction_quantiles_without_splitting_ties",
                "edges_fixed_during_bootstrap": True, "interval_type": "pointwise_not_simultaneous_band",
                "minimum_distinct_patients_per_plotted_bin": 10,
                "smoothing_or_probability_adjustment": False}
    need(isinstance(method, dict) and all(method.get(k) == v for k, v in expected.items()),
         "EXISTING_CALIBRATION_PROTOCOL_MISMATCH")
    summaries, rows = report.get("summary_rows"), report.get("calibration_rows")
    need(isinstance(summaries, list) and isinstance(rows, list), "AGGREGATE_ROWS_REQUIRED")
    wanted = {(model, group, pod) for model in FIGURE5_MODELS for group, pod in FIGURE5_PANELS}
    indexed = {}
    bins = {key: [] for key in wanted}
    for row in summaries:
        need(isinstance(row, dict), "SUMMARY_ROW_INVALID")
        key = (row.get("comparison"), row.get("group"), row.get("pod"))
        need(type(row.get("pod")) is int and key in wanted and key not in indexed,
             "SUMMARY_KEYS_INVALID_OR_DUPLICATE")
        indexed[key] = row
    need(set(indexed) == wanted, "NINE_SUMMARY_ROWS_REQUIRED")
    for row in rows:
        need(isinstance(row, dict), "CALIBRATION_ROW_INVALID")
        key = (row.get("comparison"), row.get("group"), row.get("pod"))
        need(type(row.get("pod")) is int and key in wanted, "CALIBRATION_KEY_INVALID")
        bins[key].append(row)
    panels = []
    for group, pod in FIGURE5_PANELS:
        models, common = {}, None
        summary_output = None
        for model in FIGURE5_MODELS:
            key = (model, group, pod)
            s = indexed[key]
            n, eligible, patients = (count(s.get(k)) for k in
                                     ("scored_episodes", "eligible_episodes", "scored_patients"))
            need(patients <= n <= eligible and count(s.get("missing_prediction_episodes")) == eligible - n,
                 "SUMMARY_DENOMINATOR_MISMATCH")
            status = s.get("status")
            need(status in ("AVAILABLE", "SUPPRESSED_INSUFFICIENT_CLASS_SUPPORT"), "SUMMARY_STATUS_INVALID")
            failure = s.get("failure_episodes")
            if status == "AVAILABLE":
                failure = count(failure)
                need(n > 0 and failure <= n and count(s.get("success_episodes")) + failure == n,
                     "SUMMARY_OUTCOME_COUNTS_INVALID")
                need(math.isclose(probability(s.get("prevalence")), failure / n, rel_tol=0, abs_tol=1e-10),
                     "SUMMARY_PREVALENCE_MISMATCH")
            else:
                need(failure is None and s.get("success_episodes") is None and not bins[key],
                     "SUPPRESSED_SUMMARY_HAS_BIN_VALUES")
            signature = (n, eligible, patients, failure, status)
            need(common is None or signature == common, "COMPARISON_DENOMINATOR_MISMATCH")
            common = signature
            summary_output = {"episodes": n, "eligible_episodes": eligible, "patients": patients,
                              "failures": failure, "status": status}
            source_bins = sorted(bins[key], key=lambda r: count(r.get("bin_index")))
            if status == "AVAILABLE":
                need(1 <= len(source_bins) <= 5 and
                     [r["bin_index"] for r in source_bins] == list(range(len(source_bins))),
                     "BIN_INDICES_INVALID_OR_MISSING")
            normalized, total_n, visible_n, visible_failures = [], 0, 0, 0
            last_upper, previous_x = None, None
            for i, row in enumerate(source_bins):
                nb, npat = count(row.get("episodes")), count(row.get("patients"))
                need(npat <= nb and (nb == 0) == (npat == 0), "BIN_DENOMINATOR_INVALID")
                lower, upper = probability(row.get("bin_lower")), probability(row.get("bin_upper"))
                need(lower <= upper and (last_upper is None or lower == last_upper)
                     and row.get("last_bin_includes_upper") is (i == len(source_bins) - 1),
                     "BIN_EDGES_INVALID")
                last_upper = upper
                state = row.get("status")
                need(state == ("AVAILABLE" if npat >= 10 else "EMPTY_BIN" if nb == 0 else "SMALL_BIN"),
                     "EXISTING_BIN_SUPPORT_RULE_MISMATCH")
                ci_state = row.get("ci_status")
                valid = count(row.get("valid_replicates"))
                need(valid <= 2000, "CI_REPLICATE_COUNT_INVALID")
                point = {"bin_index": i, "status": state, "ci_status": ci_state,
                         "mean_predicted_probability": None, "observed_failure_rate": None,
                         "ci_lower": None, "ci_upper": None}
                if state == "AVAILABLE":
                    x, y = probability(row.get("mean_predicted_probability")), probability(row.get("observed_failure_rate"))
                    failures = count(row.get("failure_episodes"))
                    need(lower - 1e-12 <= x <= upper + 1e-12 and (previous_x is None or x >= previous_x - 1e-12)
                         and failures <= nb and math.isclose(y, failures / nb, rel_tol=0, abs_tol=1e-10),
                         "BIN_POINT_OR_OUTCOME_MISMATCH")
                    previous_x = x
                    point.update(mean_predicted_probability=x, observed_failure_rate=y)
                    if ci_state == "AVAILABLE":
                        lo, hi = probability(row.get("ci_lower")), probability(row.get("ci_upper"))
                        need(lo <= hi and valid >= 1900, "BIN_INTERVAL_INVALID")
                        point.update(ci_lower=lo, ci_upper=hi)
                    else:
                        need(row.get("ci_lower") is None and row.get("ci_upper") is None
                             and (ci_state == "BOUNDARY_DEGENERATE" and y in (0., 1.) and valid >= 1900
                                  or ci_state == "INSUFFICIENT_VALID_REPLICATES" and valid < 1900),
                             "BIN_INTERVAL_STATUS_INVALID")
                    visible_n += nb
                    visible_failures += failures
                else:
                    need(all(row.get(k) is None for k in ("mean_predicted_probability", "observed_failure_rate",
                                                         "failure_episodes", "ci_lower", "ci_upper"))
                         and valid == 0 and ci_state == "NOT_COMPUTED", "SUPPRESSED_BIN_VALUES_INVALID")
                total_n += nb
                normalized.append(point)
            if status == "AVAILABLE":
                need(total_n == n and visible_failures <= failure <= visible_failures + n - visible_n,
                     "BIN_TOTALS_MISMATCH")
            models[model] = normalized
        panels.append({"group": group, "pod": pod, **summary_output, "models": models})
    return {"panels": panels}


def load_calibration_report(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise Figure5Error("CALIBRATION_REPORT_UNREADABLE_USE_REPORT_ARGUMENT") from None


def check_destination(output, root, report_path, overwrite):
    protected = (root / "data", root / "src", root / "configs",
                 root / "outputs/stage3_test_20261017", root / "outputs/stage3_validation_20261017",
                 root / "outputs/stage3_fusion_resumable_v1", root / "outputs/stage3_clinical_metrics_20261022")
    for directory in protected:
        directory = directory.resolve()
        need(output != directory and directory not in output.parents and output not in directory.parents,
             "OUTPUT_OVERLAPS_EXISTING_ARTIFACTS")
    targets = {ext: output / (FIGURE5_STEM + "." + ext) for ext in ("pdf", "svg", "png")}
    need(all(path.resolve() != report_path for path in targets.values()), "REPORT_OVERLAPS_FIGURE_OUTPUT")
    need(overwrite or not any(path.exists() or path.is_symlink() for path in targets.values()), "FIGURE_EXISTS_USE_OVERWRITE")
    return targets


def run(args, *, report_loader=None, plotter=None):
    from p3_jamia_figure3 import resolve_font, project_path
    root = Path(args.root).resolve()
    report_path = project_path(args.report, root, "outputs/stage3_clinical_metrics_20261022/clinical_metrics.json")
    output = project_path(args.output_dir, root, "outputs/jamia_figures")
    targets = check_destination(output, root, report_path, args.overwrite)
    try:
        import matplotlib
        matplotlib.use("Agg", force=True)
        font = resolve_font(args.font_file)
    except ImportError:
        raise Figure5Error("MATPLOTLIB_REQUIRED") from None
    print("[figure5] stage=LOAD_EXISTING_CALIBRATION_AGGREGATES metrics_recomputed=NO", flush=True)
    payload = extract_calibration((report_loader or load_calibration_report)(report_path))
    targets = check_destination(output, root, report_path, args.overwrite)
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".figure5_", dir=output) as temp:
        files = (plotter or plot_figure5)(payload, Path(temp), font_family=font)
        need(set(files) == set(targets), "THREE_FIGURE_FORMATS_REQUIRED")
        for extension, path in files.items():
            if args.overwrite:
                os.replace(path, targets[extension])
            else:
                try:
                    os.link(path, targets[extension])
                except FileExistsError:
                    raise Figure5Error("FIGURE_EXISTS_USE_OVERWRITE") from None
                path.unlink()
    for panel in payload["panels"]:
        for model, bins in panel["models"].items():
            visible = sum(row["status"] == "AVAILABLE" for row in bins)
            ci = sum(row["ci_status"] == "AVAILABLE" for row in bins)
            print(f"[figure5.curve] group={panel['group']} POD={panel['pod']} model={model} "
                  f"N={panel['episodes']}/{panel['eligible_episodes']} bins={visible}/{len(bins)} CI={ci}", flush=True)
    print("[figure5] status=FIGURE_CREATED panels=3 files_written=3 metrics_recomputed=NO "
          "training=NOT_RUN inference=NOT_RUN recalibration=NOT_RUN", flush=True)
    print("[figure5] font=" + font + " arial_exact=" + str(font == "Arial").lower(), flush=True)
    for extension, path in targets.items():
        print("[figure5] " + extension + "=" + str(path), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description='Create Figure 5 from existing Stage 3 calibration aggregates; researcher-run only')
    parser.add_argument("--root", default=DEFAULT_ROOT)
    parser.add_argument("--report", default=None, help='Existing clinical_metrics.json; reuse bin aggregates from stored predictions')
    parser.add_argument("--output-dir", default=None, help='Default: outputs/jamia_figures')
    parser.add_argument("--font-file", type=Path, help='Font file matching Figures 1-4')
    parser.add_argument("--overwrite", action="store_true", help='Replace only the three Figure 5 files with the same names')
    args = parser.parse_args(argv)
    try:
        run(args)
        return 0
    except KeyboardInterrupt:
        print("[figure5] status=INTERRUPTED", flush=True)
        return 130
    except Exception as exc:
        code = (str(exc) if type(exc).__name__ in {"Figure5Error", "Figure5PlotError", "Figure3Error"}
                and re.fullmatch(r"[A-Z][A-Z0-9_]{1,100}", str(exc)) else "INPUT_OR_RENDER_ERROR")
        print("[figure5] status=INCOMPLETE code=" + code + " error_type=" + type(exc).__name__, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
