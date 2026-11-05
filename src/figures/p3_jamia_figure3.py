"""Figure 3: 기존 Stage3 Test 예측으로 임상 POD별 ROC·PR 곡선 작성.

연구자 서버 실행 전용. import 시 자료 접근 없음.
기존 clinical_source.load_completed_test를 재사용한다. 저장 예측에 episode
키와 정답이 없어 기존 입력 로더와 signature로 원래 입력 연결을 확인한다.
연구자 실행 시 기존 DB/전처리 입력을 읽을 수 있지만 학습, 추론, tokenizer
실행, 보정 적합, 임계값 선택은 하지 않는다. 출력은 그림 3개와 집계 진행뿐이다.
Codex는 실제 자료에 이 코드를 실행하지 않는다.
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
LINESTYLES = {"structured_gru": "-", "nursing_transformer": "--", "late_logistic": "-."}


def _unit_number(value, code):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(code)
    value = float(value)
    if not isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(code)
    return value


def _count(value, code):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError(code)
    return int(value)


def _coordinate_pair(x, y, kind):
    try:
        x = tuple(_unit_number(v, "CURVE_COORDINATE_INVALID") for v in x)
        y = tuple(_unit_number(v, "CURVE_COORDINATE_INVALID") for v in y)
    except TypeError as exc:
        raise ValueError("CURVE_COORDINATES_NOT_SEQUENCES") from exc
    if len(x) < 2 or len(x) != len(y):
        raise ValueError("CURVE_COORDINATE_LENGTH_INVALID")
    ascending = all(a <= b for a, b in zip(x, x[1:]))
    descending = all(a >= b for a, b in zip(x, x[1:]))
    if kind == "roc":
        if not ascending or not all(a <= b for a, b in zip(y, y[1:])):
            raise ValueError("ROC_COORDINATES_NOT_MONOTONE")
        if (x[0], y[0], x[-1], y[-1]) != (0.0, 0.0, 1.0, 1.0):
            raise ValueError("ROC_ENDPOINTS_INVALID")
    else:
        # sklearn의 내림차순 recall도 허용하고, 정렬 없이 전체 배열만 뒤집는다.
        # 오름차순 recall에서 where='pre'를 사용하여 AP의 계단 적분을 보존한다.
        if not ascending and descending:
            x, y = x[::-1], y[::-1]
        elif not ascending:
            raise ValueError("PR_RECALL_NOT_MONOTONE")
        if x[0] != 0.0 or x[-1] != 1.0:
            raise ValueError("PR_RECALL_ENDPOINTS_INVALID")
    return x, y


def validate_curves(curves):
    """그림 입력을 검사하고 호출자 입력을 바꾸지 않은 정규화 payload를 반환한다."""
    if not isinstance(curves, Mapping):
        raise ValueError("CURVE_PAYLOAD_INVALID")
    raw_panels = curves.get("panels")
    if not isinstance(raw_panels, (list, tuple)) or len(raw_panels) != len(PANELS):
        raise ValueError("THREE_CLINICAL_PANELS_REQUIRED")
    panels = []
    for raw, expected in zip(raw_panels, PANELS):
        if not isinstance(raw, Mapping) or (raw.get("group"), raw.get("pod")) != expected:
            raise ValueError("CLINICAL_PANEL_ORDER_INVALID")
        patients = _count(raw.get("patients"), "PATIENT_COUNT_INVALID")
        episodes = _count(raw.get("episodes"), "EPISODE_COUNT_INVALID")
        failures = _count(raw.get("failures"), "FAILURE_COUNT_INVALID")
        if not 0 < patients <= episodes or not 0 < failures < episodes:
            raise ValueError("PANEL_CLASS_SUPPORT_INVALID")
        prevalence = _unit_number(raw.get("failure_rate"), "FAILURE_RATE_INVALID")
        if abs(prevalence - failures / episodes) > 1e-8:
            raise ValueError("FAILURE_RATE_DENOMINATOR_MISMATCH")
        raw_models = raw.get("models")
        if not isinstance(raw_models, Mapping) or set(raw_models) != set(MODELS):
            raise ValueError("THREE_FIXED_COMPARATORS_REQUIRED")
        models = {}
        for model in MODELS:
            values = raw_models[model]
            if not isinstance(values, Mapping):
                raise ValueError("MODEL_CURVE_INVALID")
            fpr, tpr = _coordinate_pair(values.get("fpr"), values.get("tpr"), "roc")
            recall, precision = _coordinate_pair(values.get("recall"), values.get("precision"), "pr")
            models[model] = {
                "fpr": fpr, "tpr": tpr, "recall": recall, "precision": precision,
                "auroc": _unit_number(values.get("auroc"), "AUROC_INVALID"),
                "ap": _unit_number(values.get("ap"), "AP_INVALID"),
            }
        panels.append({"group": expected[0], "pod": expected[1], "patients": patients,
                       "episodes": episodes, "failures": failures, "failure_rate": prevalence,
                       "models": models})
    return {"panels": panels}


def plot_figure3(curves, outdir, font_family="Arial", synthetic=False):
    """검사한 ROC/PR 좌표로 PDF·SVG·400 dpi PNG를 저장하고 경로 dict를 반환한다.

    curves는 지정된 세 임상 시점과 세 모델의 좌표·집계만 포함한다.
    ROC는 FPR/TPR 오름차순을 선형 연결하여 표준 사다리꼴 AUROC와 일치시킨다.
    PR은 recall 오름차순 또는 sklearn 내림차순이다.
    PR을 오름차순으로 정규화한 후 pre-step으로 표시하여 AP의 계단 정의를
    유지한다. 좌표를 보간하거나 곡선을 평활화하지 않으며 AUROC/AP도
    다시 계산하지 않는다. 실제 입력 경로의 기본값과 파일 읽기 기능은 없다.
    그림에는 축·패널·수술군/POD·범례·곡선만 남기고 표본수와 해석 설명은
    논문의 Figure legend에서 제시한다.
    synthetic=True이면 _demo 파일명 및 합성 자료 워터마크를 강제한다.
    """
    payload = validate_curves(curves)
    if not isinstance(font_family, str) or not font_family.strip():
        raise ValueError("FONT_FAMILY_REQUIRED")
    if not isinstance(synthetic, bool):
        raise ValueError("SYNTHETIC_FLAG_INVALID")
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MultipleLocator, FormatStrFormatter

    settings = {
        "font.family": font_family, "font.size": 8.5, "text.color": "black",
        "axes.labelcolor": "black", "xtick.color": "black", "ytick.color": "black",
        "axes.edgecolor": "black", "axes.linewidth": 0.8, "pdf.fonttype": 42,
        "axes.facecolor": "white", "figure.facecolor": "white", "axes.grid": False,
        "xtick.direction": "out", "ytick.direction": "out",
        "ps.fonttype": 42, "svg.fonttype": "path", "savefig.facecolor": "white",
    }
    outdir = Path(outdir)
    stem = "Figure3_ROC_PR_clinical_POD" + ("_demo" if synthetic else "")
    paths = {extension: outdir / (stem + "." + extension) for extension in ("pdf", "svg", "png")}
    with plt.rc_context(settings):
        try:
            import seaborn as sns
        except ImportError:
            pass
        else:
            sns.set_theme(context="paper", style="white", font=font_family, rc=settings)
        fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.55))
        try:
            fig.subplots_adjust(left=0.095, right=0.985, bottom=0.155, top=0.925,
                                wspace=0.27, hspace=0.36)
            for column, panel in enumerate(payload["panels"]):
                group = "DG/PPG" if panel["group"] == "DG_PPG" else "TG/PG"
                top = axes[0, column]
                top.set_title(f"{group} | POD {panel['pod']}", fontsize=10,
                              fontweight="normal", pad=10)
                for row in range(2):
                    ax = axes[row, column]
                    ax.set_xlim(0, 1)
                    ax.set_ylim(0, 1)
                    ax.xaxis.set_major_locator(MultipleLocator(0.2))
                    ax.yaxis.set_major_locator(MultipleLocator(0.2))
                    ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
                    ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
                    ax.tick_params(axis="both", labelsize=8, length=3, width=0.8)
                    ax.spines[["top", "right"]].set_visible(False)
                    ax.set_axisbelow(True)
                    ax.grid(False)
                    ax.text(-0.16, 1.045, "ABCDEF"[row * 3 + column], transform=ax.transAxes,
                            fontsize=10.5, fontweight="bold", color="black")
                    if row == 0:
                        ax.plot([0, 1], [0, 1], color="#777777", linewidth=0.7,
                                linestyle=(0, (4, 3)), zorder=1)
                        ax.set_xlabel("False-positive rate", fontsize=8.5)
                    else:
                        ax.axhline(panel["failure_rate"], color="#777777", linewidth=0.7,
                                   linestyle=(0, (4, 3)), zorder=1)
                        ax.set_xlabel("Recall (sensitivity)", fontsize=8.5)
                    for model in MODELS:
                        values = panel["models"][model]
                        x, y = ((values["fpr"], values["tpr"]) if row == 0
                                else (values["recall"], values["precision"]))
                        style = {"color": COLORS[model], "linestyle": LINESTYLES[model],
                                 "linewidth": 1.2, "zorder": 3, "label": LABELS[model]}
                        if row == 0:
                            ax.plot(x, y, **style)
                        else:
                            ax.step(x, y, where="pre", **style)
                axes[0, column].set_ylabel("True-positive rate" if column == 0 else "", fontsize=8.5)
                axes[1, column].set_ylabel("Precision (PPV)" if column == 0 else "", fontsize=8.5)
            handles = [Line2D([0], [0], color=COLORS[model], linestyle=LINESTYLES[model],
                              linewidth=1.2, label=LABELS[model]) for model in MODELS]
            fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.022),
                       ncol=3, frameon=False, fontsize=8.2, handlelength=2.6,
                       columnspacing=1.6, handletextpad=0.6)
            if synthetic:
                fig.text(0.5, 0.51, "SYNTHETIC DEMO", ha="center", va="center", fontsize=32,
                         color="#B91C1C", alpha=0.23, rotation=25, fontweight="bold")
                fig.text(0.5, 0.004, "SYNTHETIC DATA — NOT STUDY RESULTS", ha="center",
                         fontsize=8, color="#B91C1C", fontweight="bold")
            outdir.mkdir(parents=True, exist_ok=True)
            for path in paths.values():
                fig.savefig(path, dpi=400)
        finally:
            plt.close(fig)
    return paths

import argparse
import contextlib
import io
import json
import math
import os
import re
import sys
import tempfile
import time

DEFAULT_ROOT = str(Path(__file__).resolve().parents[2])
STEM = "Figure3_ROC_PR_clinical_POD"


class Figure3Error(ValueError):
    """환자 값이 없는 고정 오류 코드."""


def need(condition, code):
    if not condition:
        raise Figure3Error(code)


def _existing_point(row, key):
    block = row.get("performance", {}).get(key, {})
    value = block.get("point_estimate", row.get(key))
    need(type(value) in (float, int) and math.isfinite(value) and 0 <= value <= 1,
         "EXISTING_POINT_ESTIMATE_INVALID")
    if row.get(key) is not None:
        need(math.isclose(float(row[key]), value, abs_tol=1e-8, rel_tol=0),
             "EXISTING_POINT_ESTIMATE_CONFLICT")
    return float(value)


def build_curves(completed):
    """기존 검증·POD 마스크를 재사용하는 순수 함수. 원본 배열을 바꾸지 않는다."""
    import numpy as np
    from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score
    from clinical_metrics import _validate, _existing_row, MINIMUM_PATIENTS

    report = completed.existing_report
    need(report.get("status") == "STAGE3_TEMPORAL_TEST_COMPLETE"
         and report.get("positive_class") == "ERAS_failure", "COMPLETED_TEST_REPORT_REQUIRED")
    y, patients, groups, arrays = _validate(
        completed.episodes, completed.labels_failure, completed.predictions)
    panels = []
    for group, pod in PANELS:
        eligible = groups == group
        active = eligible & np.isfinite(arrays[MODELS[0]][:, pod])
        n, eligible_n = int(active.sum()), int(eligible.sum())
        n_patients = len(set(patients[active]))
        eligible_patients = len(set(patients[eligible]))
        support = [len(set(patients[active & (y == label)])) for label in (0, 1)]
        # 완료된 평가의 기존 소수 집단 표시 기준을 그대로 사용한다.
        need(min(support) >= MINIMUM_PATIENTS, "EXISTING_CLASS_SUPPORT_RULE_NOT_MET")
        models = {}
        for name in MODELS:
            row = _existing_row(report, name, group, pod)
            need(row.get("status") == "AVAILABLE", "EXISTING_POD_RESULT_NOT_AVAILABLE")
            expected = {"scored_episodes": n, "eligible_episodes": eligible_n,
                        "scored_patients": n_patients, "eligible_patients": eligible_patients}
            need(all(row.get(k) == v for k, v in expected.items()),
                 "EXISTING_POD_DENOMINATOR_MISMATCH")
            probability = arrays[name][active, pod]
            labels = y[active]
            auroc = float(roc_auc_score(labels, probability))
            ap = float(average_precision_score(labels, probability))
            for key, point in (("failure_auroc", auroc), ("failure_average_precision", ap)):
                need(math.isclose(_existing_point(row, key), point, rel_tol=0, abs_tol=1e-8),
                     "STORED_PREDICTION_METRIC_MISMATCH")
            fpr, tpr, _ = roc_curve(labels, probability, pos_label=1, drop_intermediate=False)
            # AP는 기존 average_precision_score 정의를 유지한다.
            precision, recall, _ = precision_recall_curve(labels, probability, pos_label=1)
            models[name] = {"fpr": fpr.tolist(), "tpr": tpr.tolist(),
                            "recall": recall.tolist(), "precision": precision.tolist(),
                            "auroc": auroc, "ap": ap}
        panels.append({"group": group, "pod": pod, "patients": n_patients,
                       "episodes": n, "eligible_episodes": eligible_n,
                       "eligible_patients": eligible_patients, "failures": int(y[active].sum()),
                       "failure_rate": float(y[active].mean()), "models": models})
    # 그림 입력에는 식별자, 시각, 임계값, 환자별 예측 행을 포함하지 않는다.
    return {"panels": panels}


def resolve_font(font_file=None):
    from matplotlib import font_manager
    if font_file is not None:
        try:
            font_manager.fontManager.addfont(str(font_file))
            return font_manager.FontProperties(fname=str(font_file)).get_name()
        except (OSError, ValueError, RuntimeError):
            raise Figure3Error("FONT_FILE_UNREADABLE") from None
    for family in ("Arial", "Liberation Sans", "DejaVu Sans"):
        try:
            font_manager.findfont(font_manager.FontProperties(family=family), fallback_to_default=False)
            return family
        except ValueError:
            continue
    raise Figure3Error("FONT_NOT_AVAILABLE")


def set_code_paths(root):
    paths = [root / "src/stage3_clinical_metrics_20261022", root / "src/stage3_test_20261017",
             root / "src/stage3_validation_20261017", root / "src/stage3_resumable_20261016",
             root / "src"]
    for path in paths:
        while str(path) in sys.path:
            sys.path.remove(str(path))
    sys.path[:0] = [str(path) for path in paths]


def project_path(value, root, default):
    path = Path(default if value is None else value)
    return (path if path.is_absolute() else root / path).resolve()


def check_destination(output, root, test_dir, overwrite):
    # 기존 결과 폴더나 원자료 아래에는 그림도 쓰지 않는다.
    protected = (test_dir, root / "data", root / "src", root / "configs",
                 root / "outputs/stage3_validation_20261017",
                 root / "outputs/stage3_fusion_resumable_v1")
    for path in protected:
        path = path.resolve()
        need(output != path and path not in output.parents and output not in path.parents,
             "OUTPUT_OVERLAPS_EXISTING_ARTIFACTS")
    targets = {ext: output / (STEM + "." + ext) for ext in ("pdf", "svg", "png")}
    need(overwrite or not any(p.exists() for p in targets.values()), "FIGURE_EXISTS_USE_OVERWRITE")
    return targets


class _DiscardText(io.TextIOBase):
    """기존 로더의 일반 출력을 보관하거나 전송하지 않는다."""
    def write(self, value):
        return len(value)

    def flush(self):
        pass


def run(args, *, loader=None, plotter=None):
    root = Path(args.root).resolve()
    test_dir = project_path(args.test_dir, root, "outputs/stage3_test_20261017")
    output = project_path(args.output_dir, root, "outputs/jamia_figures")
    targets = check_destination(output, root, test_dir, args.overwrite)
    try:
        import matplotlib
        matplotlib.use("Agg", force=True)
        import sklearn.metrics  # noqa: F401
        font = resolve_font(args.font_file)
    except ImportError:
        raise Figure3Error("MATPLOTLIB_AND_SCIKIT_LEARN_REQUIRED") from None
    started = time.monotonic()
    terminal = sys.stdout

    def progress(value):
        # 기존 콜백의 고정된 진행 키만 표시한다. 원문은 출력하지 않는다.
        allowed = {"stage", "folds", "episodes", "training", "inference", "tokenizer"}
        clean = {k: v for k, v in value.items() if k in allowed and type(v) in (str, int, bool)}
        clean["elapsed_seconds"] = round(time.monotonic() - started, 1)
        print("[figure3.progress] " + json.dumps(clean, ensure_ascii=False), file=terminal, flush=True)

    if loader is None:
        set_code_paths(root)
        from clinical_source import load_completed_test
        loader = load_completed_test
    print("[figure3] stage=LOAD_COMPLETED_TEST training=NOT_RUN inference=NOT_RUN", flush=True)
    # 기존 signature 연결 확인을 위해 원래 입력을 읽지만 재추론·학습에는 사용하지 않는다.
    # 일반 출력은 버리고 위의 고정된 집계 진행만 출력한다.
    with contextlib.redirect_stdout(_DiscardText()), contextlib.redirect_stderr(_DiscardText()):
        completed = loader(root, test_dir, progress=progress)
    curves = build_curves(completed)
    del completed
    targets = check_destination(output, root, test_dir, args.overwrite)
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".figure3_", dir=output) as temp:
        files = (plotter or plot_figure3)(curves, Path(temp), font_family=font)
        need(set(files) == set(targets), "THREE_FIGURE_FORMATS_REQUIRED")
        for extension, path in files.items():
            os.replace(path, targets[extension])
    for panel in curves["panels"]:
        for name in MODELS:
            values = panel["models"][name]
            print(f"[figure3.curve] group={panel['group']} POD={panel['pod']} model={name} "
                  f"N={panel['episodes']}/{panel['eligible_episodes']} "
                  f"AUROC={values['auroc']:.4f} AP={values['ap']:.4f}", flush=True)
    print("[figure3] status=FIGURE_CREATED panels=6 files_written=3 "
          "existing_metric_check=PASS training=NOT_RUN inference=NOT_RUN calibration_refit=NO", flush=True)
    print("[figure3] font=" + font + " arial_exact=" + str(font == "Arial").lower(), flush=True)
    for extension, path in targets.items():
        print("[figure3] " + extension + "=" + str(path), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description="기존 Stage3 Test 예측으로 Figure 3 ROC·PR 작성 — 연구자 실행 전용")
    parser.add_argument("--root", default=DEFAULT_ROOT)
    parser.add_argument("--test-dir", default=None, help="완료된 test.json과 inference_state.pt가 있는 기존 폴더")
    parser.add_argument("--output-dir", default=None, help="기본 outputs/jamia_figures")
    parser.add_argument("--font-file", type=Path, help="Figure 2와 같은 Arial 등의 글꼴 파일")
    parser.add_argument("--overwrite", action="store_true", help="동일 이름의 Figure 3 PDF·SVG·PNG만 교체")
    args = parser.parse_args(argv)
    try:
        run(args)
        return 0
    except KeyboardInterrupt:
        print("[figure3] status=INTERRUPTED", flush=True)
        return 130
    except Exception as exc:
        known = {"Figure3Error", "ClinicalSourceError", "ClinicalMetricsError", "TestSourceError",
                 "TestEnsembleError", "ValidationError", "ExistingTrainSourceError", "PreparationBlocked",
                 "RunCheckpointError", "CheckpointContractError", "TrainingContractError",
                 "Stage2TemporalBlocked", "AdmissionWindowError", "ContractError"}
        code = str(exc) if type(exc).__name__ in known and re.fullmatch(r"[A-Z][A-Z0-9_]{1,100}", str(exc)) else "INPUT_OR_RENDER_ERROR"
        print("[figure3] status=INCOMPLETE code=" + code + " error_type=" + type(exc).__name__, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
