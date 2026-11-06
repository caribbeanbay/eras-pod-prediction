"""Researcher-run Figure 2 aggregate export and plotting; no file access on import.

Read only allowlisted numeric fields from the completed Stage 3 test aggregate JSON.
Do not open databases, patient-level predictions, models, or training code.
Codex must not execute this module on actual research results.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
import sys
from pathlib import Path

MODELS=('structured_gru','nursing_transformer','late_logistic')
GROUP_CUTOFFS={'DG_PPG':4,'TG_PG':6}
POPULATION='2026_0101_0731_temporal_test'
DEFAULT_REPORT='outputs/stage3_test_20261017/test.json'
CI_STATUSES={'ESTIMATED','NONESTIMABLE_INSUFFICIENT_VALID_REPLICATES','NOT_REPORTED'}
HEADER=('model','group','POD','n','eligible_n','patients','eligible_patients',
        'AUROC','AUROC_L95','AUROC_U95','AP','AP_L95','AP_U95',
        'status','AUROC_CI','AP_CI')

class Figure2Error(ValueError):
    pass

def need(ok,code):
    if not ok:raise Figure2Error(code)

def number(value,*,allow_missing=False):
    if value is None and allow_missing:return None
    need(isinstance(value,(float,int)) and not isinstance(value,bool),'NONNUMERIC_METRIC')
    value=float(value)
    need(math.isfinite(value) and 0<=value<=1,'METRIC_OUT_OF_RANGE')
    return value

def count(value):
    need(isinstance(value,int) and not isinstance(value,bool) and value>=0,'INVALID_DENOMINATOR')
    return value

def metric(row,key,available):
    if not available:return {'point':None,'lower':None,'upper':None,'ci_status':'SUPPRESSED'}
    performance=row.get('performance',{})
    need(isinstance(performance,dict),'METRIC_SCHEMA_INVALID')
    block=performance.get(key,{})
    need(isinstance(block,dict),'METRIC_SCHEMA_INVALID')
    point=number(block.get('point_estimate',row.get(key)))
    if row.get(key) is not None:
        need(abs(point-number(row[key]))<1e-8,'POINT_ESTIMATE_MISMATCH')
    status=block.get('ci_status','NOT_REPORTED')
    need(status in CI_STATUSES,'CI_STATUS_INVALID')
    lo=number(block.get('lower_95'),allow_missing=True)
    hi=number(block.get('upper_95'),allow_missing=True)
    if status=='ESTIMATED':
        need(lo is not None and hi is not None and lo<=hi,'CI_BOUNDS_INVALID')
    else:
        need(lo is None and hi is None,'UNEXPECTED_CI_BOUNDS')
    return {'point':point,'lower':lo,'upper':hi,'ci_status':status}

def extract_aggregates(report):
    need(isinstance(report,dict),'REPORT_SCHEMA_INVALID')
    need(report.get('status')=='STAGE3_TEMPORAL_TEST_COMPLETE','STAGE3_TEST_NOT_COMPLETE')
    need(report.get('population')==POPULATION,'WRONG_POPULATION')
    need(report.get('positive_class')=='ERAS_failure','WRONG_POSITIVE_CLASS')
    need(report.get('ensemble_members')==5 and report.get('fold_weights')==[0.2]*5,'WRONG_ENSEMBLE')
    bootstrap=report.get('bootstrap',{})
    need(isinstance(bootstrap,dict),'BOOTSTRAP_METADATA_MISSING')
    need(bootstrap.get('unit')=='patient_cluster'
         and bootstrap.get('replicates_requested')==2000
         and bootstrap.get('confidence_level')==0.95
         and bootstrap.get('interval')=='percentile','BOOTSTRAP_METADATA_MISMATCH')
    comparisons=report.get('comparisons')
    need(isinstance(comparisons,dict),'COMPARISONS_MISSING')
    rows=[]
    for model in MODELS:
        block=comparisons.get(model,{})
        need(isinstance(block,dict),'COMPARISON_SCHEMA_INVALID')
        candidates=block.get('pod_metrics')
        need(isinstance(candidates,list),'POD_METRICS_MISSING')
        lookup={}
        for row in candidates:
            need(isinstance(row,dict),'POD_SCHEMA_INVALID')
            group=row.get('group')
            if group=='overall':continue
            need(isinstance(group,str) and group in GROUP_CUTOFFS,'POD_GROUP_INVALID')
            pod=row.get('pod')
            need(isinstance(pod,int) and not isinstance(pod,bool) and 0<=pod<=GROUP_CUTOFFS[group],'POD_INVALID')
            key=(group,pod)
            need(key not in lookup,'DUPLICATE_MODEL_GROUP_POD')
            lookup[key]=row
        expected={(g,p) for g,last in GROUP_CUTOFFS.items() for p in range(last+1)}
        need(set(lookup)==expected,'POD_GRID_INCOMPLETE')
        for group,last in GROUP_CUTOFFS.items():
            for pod in range(last+1):
                row=lookup[(group,pod)]
                status=row.get('status')
                need(status in {'AVAILABLE','SUPPRESSED_INSUFFICIENT_CLASS_SUPPORT'},'POD_STATUS_INVALID')
                counts={k:count(row.get(k)) for k in ('scored_episodes','eligible_episodes','scored_patients','eligible_patients')}
                need(counts['scored_episodes']<=counts['eligible_episodes'] and counts['scored_patients']<=counts['eligible_patients'],'DENOMINATOR_ORDER_INVALID')
                need(counts['scored_patients']<=counts['scored_episodes'] and counts['eligible_patients']<=counts['eligible_episodes'],'PATIENT_EPISODE_COUNTS_INVALID')
                rows.append({'model':model,'group':group,'pod':pod,'status':status,**counts,
                             'auroc':metric(row,'failure_auroc',status=='AVAILABLE'),
                             'ap':metric(row,'failure_average_precision',status=='AVAILABLE')})
    for group,last in GROUP_CUTOFFS.items():
        for pod in range(last+1):
            group_rows=[r for r in rows if r['group']==group and r['pod']==pod]
            signature={tuple(r[k] for k in ('scored_episodes','eligible_episodes','scored_patients','eligible_patients','status')) for r in group_rows}
            need(len(signature)==1,'MODEL_DENOMINATOR_OR_STATUS_MISMATCH')
    return {'schema':'eras_figure2_aggregate_v1','population':POPULATION,'positive_class':'ERAS_failure','rows':rows}

def print_aggregates(payload,stream):
    writer=csv.writer(stream,lineterminator='\n')
    writer.writerow(HEADER)
    fmt=lambda x:'' if x is None else format(x,'.8f')
    for r in payload['rows']:
        a,b=r['auroc'],r['ap']
        writer.writerow((r['model'],r['group'],r['pod'],r['scored_episodes'],r['eligible_episodes'],r['scored_patients'],r['eligible_patients'],
                         fmt(a['point']),fmt(a['lower']),fmt(a['upper']),fmt(b['point']),fmt(b['lower']),fmt(b['upper']),
                         r['status'],a['ci_status'],b['ci_status']))
    print('[figure2] status=AGGREGATES_PRINTED rows='+str(len(payload['rows']))+' files_written=0 training=NOT_RUN inference=NOT_RUN',file=stream)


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
COUNT_FIELDS = (
    "scored_episodes", "eligible_episodes", "scored_patients", "eligible_patients"
)


def _number_or_missing(value, field):
    'Allow missing values and NaN; require finite metrics to be within [0, 1].'
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field}: a number or null is required.")
    if math.isnan(float(value)):
        return None
    if not math.isfinite(float(value)) or not 0 <= float(value) <= 1:
        raise ValueError(f"{field}: a finite value in [0, 1] is required.")
    return float(value)


def _validate_payload(payload):
    'Validate aggregate structure, comparison denominators, and POD range without external I/O.'
    if not isinstance(payload, dict):
        raise ValueError('payload must be a dict.')
    expected_meta = {
        "schema": "eras_figure2_aggregate_v1",
        "population": "2026_0101_0731_temporal_test",
        "positive_class": "ERAS_failure",
    }
    for key, expected in expected_meta.items():
        if payload.get(key) != expected:
            raise ValueError(f"{key}: the population or schema does not match the Figure 2 contract.")
    rows = payload.get("rows")
    if not isinstance(rows, list):
        raise ValueError('rows must be a list.')
    expected_keys = {
        (model, group, pod)
        for model in MODELS
        for group in GROUP_CUTOFFS
        for pod in range(GROUP_CUTOFFS[group] + 1)
    }
    indexed = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError('Each aggregate row must be a dict.')
        model, group, pod = row.get("model"), row.get("group"), row.get("pod")
        if not isinstance(model, str) or model not in MODELS:
            raise ValueError('model must identify one of the three allowed models.')
        if not isinstance(group, str) or group not in GROUP_CUTOFFS:
            raise ValueError('group must be DG_PPG or TG_PG.')
        if isinstance(pod, bool) or not isinstance(pod, int):
            raise ValueError('POD must be an integer.')
        key = (model, group, pod)
        if key not in expected_keys:
            raise ValueError('A row is outside the permitted model, surgical-group, or POD range.')
        if key in indexed:
            raise ValueError('Duplicate aggregate for the same model, surgical group, and POD.')
        status = row.get("status")
        if not isinstance(status, str) or not status.strip():
            raise ValueError('Each row requires a status.')
        counts = {}
        for field in COUNT_FIELDS:
            value = row.get(field)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{field}: a nonnegative integer is required.")
            counts[field] = value
        if counts["scored_episodes"] > counts["eligible_episodes"]:
            raise ValueError('Evaluated episodes exceed eligible episodes.')
        if counts["scored_patients"] > counts["eligible_patients"]:
            raise ValueError('Evaluated patients exceed eligible patients.')
        if counts["scored_patients"] > counts["scored_episodes"]:
            raise ValueError('Evaluated patients exceed evaluated episodes.')
        if counts["eligible_patients"] > counts["eligible_episodes"]:
            raise ValueError('Eligible patients exceed eligible episodes.')
        metrics = {}
        for metric in ("auroc", "ap"):
            item = row.get(metric)
            if not isinstance(item, dict):
                raise ValueError(f"{metric}: point-estimate and CI information are required.")
            ci_status = item.get("ci_status")
            if not isinstance(ci_status, str) or not ci_status.strip():
                raise ValueError(f"{metric}: ci_status is required.")
            values = {
                field: _number_or_missing(item.get(field), metric + "." + field)
                for field in ("point", "lower", "upper")
            }
            lower, upper = values["lower"], values["upper"]
            if lower is not None and upper is not None and lower > upper:
                raise ValueError(f"{metric}: the lower CI bound exceeds the upper bound.")
            if ci_status == "ESTIMATED" and (
                values["point"] is None or lower is None or upper is None
            ):
                raise ValueError(f"{metric}: required values for an ESTIMATED CI are missing.")
            if counts["scored_patients"] == 0 and values["point"] is not None:
                raise ValueError('A row with zero evaluated patients contains a metric.')
            values["ci_status"] = ci_status
            metrics[metric] = values
        indexed[key] = {"status": status, **counts, **metrics}
    if set(indexed) != expected_keys:
        raise ValueError('Require 36 rows: three models at DG/PPG POD0-4 and TG/PG POD0-6.')
    for group in GROUP_CUTOFFS:
        for pod in range(GROUP_CUTOFFS[group] + 1):
            reference = indexed[(MODELS[0], group, pod)]
            for model in MODELS[1:]:
                candidate = indexed[(model, group, pod)]
                if any(candidate[field] != reference[field] for field in COUNT_FIELDS):
                    raise ValueError('Comparison models have different evaluated or eligible denominators at the same group/POD.')
    return indexed


def plot_figure2(payload, outdir, synthetic=False, font_family="Arial"):
    """Save PDF, SVG, and 400-dpi PNG from explicitly supplied aggregates only.

    Return a dict of saved file paths. Suppressed rows and missing points break
    lines and confidence bands. synthetic=True enforces demo filenames and a
    synthetic-data watermark. This function has no patient-data/result-file
    reader and no default input path.
    """
    if not isinstance(synthetic, bool):
        raise ValueError('synthetic must be a bool.')
    if outdir is None or not str(outdir).strip():
        raise ValueError('An explicit figure output directory is required.')
    indexed = _validate_payload(payload)

    # Load plotting dependencies only when a plot is requested.
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MultipleLocator
    import numpy as np

    settings = {
        "font.family": font_family,
        "font.size": 8.5,
        "text.color": "black",
        "axes.labelcolor": "black",
        "xtick.color": "black",
        "ytick.color": "black",
        "axes.edgecolor": "black",
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "axes.linewidth": 0.8,
        "axes.grid": False,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "path",
        "savefig.facecolor": "white",
    }
    # Keep explanations in the manuscript legend; retain plots and model keys here.
    # Reserve space below only if changing POD denominators require a separate N row.
    varying_counts = any(
        len({indexed[(MODELS[0], group, pod)]["scored_patients"]
             for pod in range(GROUP_CUTOFFS[group] + 1)}) > 1
        for group in GROUP_CUTOFFS
    )
    with plt.rc_context(settings):
        # Use seaborn only for the theme; retain equivalent Matplotlib settings when unavailable.
        try:
            import seaborn as sns
        except ImportError:
            pass
        else:
            sns.set_theme(context="paper", style="white", font=font_family, rc=settings)
        fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.0 if varying_counts else 5.75), sharey=True)
        fig.subplots_adjust(left=0.095, right=0.98,
                            bottom=0.20 if varying_counts else 0.15, top=0.935,
                            wspace=0.19, hspace=0.29)
        for column, group in enumerate(GROUP_CUTOFFS):
            pods = np.arange(GROUP_CUTOFFS[group] + 1)
            highlights = (2,) if group == "DG_PPG" else (3, 4)
            patient_counts = [indexed[(MODELS[0], group, int(pod))]["scored_patients"]
                              for pod in pods]
            fixed_count = len(set(patient_counts)) == 1
            for row_index, metric in enumerate(("auroc", "ap")):
                ax = axes[row_index, column]
                ax.set_xlim(-0.22, GROUP_CUTOFFS[group] + 0.22)
                ax.set_ylim(0, 1)
                ax.set_xticks(pods)
                for tick, pod in zip(ax.get_xticklabels(), pods):
                    if pod in highlights:
                        tick.set_fontweight("bold")
                        tick.set_color("black")
                ax.yaxis.set_major_locator(MultipleLocator(0.2))
                ax.tick_params(axis="both", labelsize=8, length=3, width=0.8)
                ax.spines[["top", "right"]].set_visible(False)
                ax.set_axisbelow(True)
                ax.grid(False)
                for pod in highlights:
                    ax.axvspan(pod - 0.20, pod + 0.20, color="#EEEEEE", alpha=0.7,
                               linewidth=0, zorder=0)
                if metric == "auroc":
                    ax.axhline(0.5, color="#777777", linewidth=0.7,
                               linestyle=(0, (4, 3)), zorder=1)
                for model in MODELS:
                    point, lower, upper = [], [], []
                    for pod in pods:
                        item = indexed[(model, group, int(pod))]
                        score = item[metric]
                        available = item["status"] == "AVAILABLE" and score["point"] is not None
                        point.append(score["point"] if available else np.nan)
                        has_ci = available and score["ci_status"] == "ESTIMATED"
                        lower.append(score["lower"] if has_ci else np.nan)
                        upper.append(score["upper"] if has_ci else np.nan)
                    point = np.asarray(point, dtype=float)
                    lower = np.asarray(lower, dtype=float)
                    upper = np.asarray(upper, dtype=float)
                    # NaN breaks lines and bands; do not interpolate missing PODs.
                    ax.fill_between(pods, lower, upper, color=COLORS[model], alpha=0.09,
                                    linewidth=0, interpolate=False, zorder=2)
                    ax.plot(pods, point, color=COLORS[model], linewidth=1.2,
                            linestyle=LINESTYLES[model], marker=MARKERS[model], markersize=3.5,
                            markeredgecolor="white", markeredgewidth=0.45,
                            label=LABELS[model], zorder=3)
                letter = "ABCD"[row_index * 2 + column]
                ax.text(-0.14, 1.045, letter, transform=ax.transAxes,
                        fontsize=10.5, fontweight="bold", color="black")
                if row_index == 0:
                    group_label = "DG/PPG" if group == "DG_PPG" else "TG/PG"
                    count_label = f" (n = {patient_counts[0]})" if fixed_count else ""
                    ax.set_title(group_label + count_label,
                                 fontsize=10, fontweight="normal", pad=10)
                if column == 0:
                    ax.set_ylabel("AUROC" if metric == "auroc" else "Average precision (AP)",
                                  fontsize=9.5, labelpad=6)
                if row_index == 1:
                    ax.set_xlabel("Postoperative day", fontsize=9,
                                  labelpad=7 if fixed_count else 28)
                    if not fixed_count:
                        ax.text(-0.14, -0.17, "N", transform=ax.transAxes, fontsize=7.3,
                                va="top", color="black")
                        for pod in pods:
                            counts = indexed[(MODELS[0], group, int(pod))]
                            label = f'{counts["scored_patients"]}/{counts["eligible_patients"]}'
                            ax.text(pod, -0.17, label, transform=ax.get_xaxis_transform(),
                                    ha="center", va="top", fontsize=7.3, color="black")

        handles = [Line2D([0], [0], color=COLORS[model], linewidth=1.2,
                          linestyle=LINESTYLES[model], marker=MARKERS[model], markersize=3.5, markeredgewidth=0.5,
                          markeredgecolor="white", label=LABELS[model]) for model in MODELS]
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.018),
                   ncol=3, frameon=False, fontsize=8.2, handlelength=2.1,
                   columnspacing=1.8, handletextpad=0.6)
        if synthetic:
            fig.text(0.5, 0.53, "SYNTHETIC DEMO", ha="center", va="center",
                     fontsize=36, fontweight="bold", color="#B82727", alpha=0.24,
                     rotation=25, zorder=1000)
            fig.text(0.5, 0.004, "SYNTHETIC DATA — NOT STUDY RESULTS", ha="center", va="bottom",
                     fontsize=7, fontweight="bold", color="#A32323")
        dest = Path(outdir)
        dest.mkdir(parents=True, exist_ok=True)
        stem = "Figure2_POD_performance_demo" if synthetic else "Figure2_POD_performance"
        files = {}
        try:
            for extension in ("pdf", "svg", "png"):
                target = dest / (stem + "." + extension)
                fig.savefig(target, dpi=400)
                files[extension] = str(target)
        finally:
            plt.close(fig)
        return files


DEFAULT_OUTPUT='outputs/jamia_figures'

def resolve_font(font_file=None):
    from matplotlib import font_manager
    if font_file is not None:
        try:
            font_manager.fontManager.addfont(str(font_file))
            return font_manager.FontProperties(fname=str(font_file)).get_name()
        except (OSError,ValueError,RuntimeError):
            raise Figure2Error('FONT_FILE_UNREADABLE') from None
    for family in ('Arial','Liberation Sans','DejaVu Sans'):
        try:
            font_manager.findfont(font_manager.FontProperties(family=family),
                                  fallback_to_default=False)
            return family
        except ValueError:
            continue
    raise Figure2Error('FONT_NOT_AVAILABLE')

def run(args):
    import tempfile
    import os
    # Aggregate-printing mode does not import Matplotlib.
    if not args.print_aggregates:
        try:
            import matplotlib
            matplotlib.use('Agg',force=True)
            font_family=resolve_font(args.font_file)
        except ImportError:
            raise Figure2Error('MATPLOTLIB_REQUIRED') from None
    try:
        report=json.loads(args.report.read_text(encoding='utf-8'))
    except (OSError,ValueError):
        raise Figure2Error('REPORT_UNREADABLE_OR_INVALID_JSON') from None
    payload=extract_aggregates(report)
    if args.print_aggregates:
        print_aggregates(payload,sys.stdout)
        return
    destination=args.output_dir
    targets={ext:destination/f'Figure2_POD_performance.{ext}' for ext in ('pdf','svg','png')}
    need(args.overwrite or not any(p.exists() for p in targets.values()),'FIGURE_EXISTS_USE_OVERWRITE')
    destination.mkdir(parents=True,exist_ok=True)
    # Publish only the named figure files after all three formats have been written.
    with tempfile.TemporaryDirectory(prefix='.figure2_',dir=destination) as temp:
        files=plot_figure2(payload,Path(temp),font_family=font_family)
        for ext,path in files.items():
            os.replace(path,targets[ext])
    print('[figure2] status=FIGURE_CREATED rows=36 files_written=3 '
          'metrics_recomputed=NO training=NOT_RUN inference=NOT_RUN')
    print('[figure2] font='+font_family+' arial_exact='+str(font_family=='Arial').lower())
    for ext,path in targets.items():print('[figure2] '+ext+'='+str(path))

def main(argv=None):
    parser=argparse.ArgumentParser(description='Create Figure 2 from completed Stage 3 test aggregates; researcher-run only')
    parser.add_argument('--report',type=Path,default=Path(DEFAULT_REPORT))
    parser.add_argument('--output-dir',type=Path,default=Path(DEFAULT_OUTPUT))
    parser.add_argument('--font-file',type=Path,help='Explicit font file, such as Arial. Otherwise prefer Arial and report the available fallback.')
    parser.add_argument('--overwrite',action='store_true',help='Replace only the three Figure 2 files with the same names')
    parser.add_argument('--print-aggregates',action='store_true',help='Print aggregates to the terminal without creating files')
    args=parser.parse_args(argv)
    try:
        run(args)
    except Figure2Error as exc:
        print('[figure2] status=INCOMPLETE code='+str(exc),file=sys.stderr);return 2
    except (OSError,ValueError,TypeError,KeyError,RuntimeError):
        print('[figure2] status=INCOMPLETE code=INPUT_OR_RENDER_ERROR',file=sys.stderr);return 2
    return 0

if __name__=='__main__':raise SystemExit(main())
