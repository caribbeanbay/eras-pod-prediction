"""Figure 4: 기존 Stage3 Test 예측으로 핵심 POD의 혼동행렬 작성.

연구자 서버 실행 전용. import 시 파일/자료 접근 없음.
Validation 전용 단계에서 모델별·임상 POD별 Youden 임계값 9개를 저장한다.
Test 적용 단계는 고정 JSON만 사용하며 임계값을 재선택하지 않는다.
기존 수동 공통 임계값 CLI도 유지한다.
clinical_source의 기존 입력 연결과 5개 fold 평균, clinical_metrics의 실패 양성
및 p>=threshold 규칙을 재사용한다. 연구자 실행 시 기존 입력자료를 읽어
저장 예측과의 연결을 확인하지만 새 학습/추론/보정은 실행하지 않는다.
PDF/SVG/PNG와 환자정보 없는 집계만 출력한다.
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


def _figure4_count(value, code):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError(code)
    return int(value)


def _figure4_rate(value, code, *, missing=False):
    if value is None and missing:
        return None
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(code)
    value = float(value)
    if not isfinite(value) or not 0 <= value <= 1:
        raise ValueError(code)
    return value


def validate_confusion_payload(payload):
    """혼동행렬 합계·행 분모·공통 평가 대상을 검사한다. 입력 변경과 I/O 없음."""
    if not isinstance(payload, Mapping):
        raise ValueError("CONFUSION_PAYLOAD_INVALID")
    role = payload.get("threshold_role")
    if not isinstance(role, str) or role not in ("exploratory", "previously_fixed", "validation_youden_locked"):
        raise ValueError("THRESHOLD_ROLE_REQUIRED")
    locked = role == "validation_youden_locked"
    if locked:
        if "threshold" not in payload or payload["threshold"] is not None:
            raise ValueError("LOCKED_THRESHOLDS_MUST_BE_PER_PANEL")
        threshold = None
    else:
        threshold = _figure4_rate(payload.get("threshold"), "THRESHOLD_INVALID")
        if not 0 < threshold < 1:
            raise ValueError("THRESHOLD_INVALID")
    raw_panels = payload.get("panels")
    expected = [(model, group, pod) for model in MODELS for group, pod in PANELS]
    if not isinstance(raw_panels, (list, tuple)) or len(raw_panels) != len(expected):
        raise ValueError("NINE_CONFUSION_PANELS_REQUIRED")
    panels = []
    denominators = {}
    for raw, key in zip(raw_panels, expected):
        if not isinstance(raw, Mapping) or (raw.get("model"), raw.get("group"), raw.get("pod")) != key:
            raise ValueError("CONFUSION_PANEL_ORDER_INVALID")
        if locked:
            panel_threshold = _figure4_rate(raw.get("threshold"), "PANEL_THRESHOLD_INVALID")
            rule = raw.get("threshold_rule")
            if not isinstance(rule, str) or rule != "failure_probability_ge_threshold":
                raise ValueError("LOCKED_THRESHOLD_RULE_INVALID")
        else:
            panel_threshold = threshold
            rule = "failure_probability_ge_threshold"
            if "threshold" in raw and _figure4_rate(raw["threshold"], "PANEL_THRESHOLD_INVALID") != threshold:
                raise ValueError("MANUAL_COMMON_THRESHOLD_MISMATCH")
            if "threshold_rule" in raw and raw["threshold_rule"] != rule:
                raise ValueError("MANUAL_THRESHOLD_RULE_INVALID")
        counts = {field: _figure4_count(raw.get(field), "CONFUSION_COUNT_INVALID")
                  for field in ("patients", "episodes", "eligible_episodes", "tn", "fp", "fn", "tp")}
        patients, episodes, eligible = counts["patients"], counts["episodes"], counts["eligible_episodes"]
        if not 0 < patients <= episodes <= eligible:
            raise ValueError("CONFUSION_DENOMINATOR_INVALID")
        if sum(counts[field] for field in ("tn", "fp", "fn", "tp")) != episodes:
            raise ValueError("CONFUSION_CELL_SUM_MISMATCH")
        negative, positive = counts["tn"] + counts["fp"], counts["fn"] + counts["tp"]
        if negative == 0 or positive == 0:
            raise ValueError("CONFUSION_BOTH_CLASSES_REQUIRED")
        signature = (patients, episodes, eligible, negative, positive)
        if key[1:] in denominators and denominators[key[1:]] != signature:
            raise ValueError("CONFUSION_MODEL_DENOMINATOR_MISMATCH")
        denominators[key[1:]] = signature
        rates = {}
        fractions = {"sensitivity": (counts["tp"], positive),
                     "specificity": (counts["tn"], negative),
                     "ppv": (counts["tp"], counts["tp"] + counts["fp"]),
                     "npv": (counts["tn"], counts["tn"] + counts["fn"])}
        for field, (numerator, denominator) in fractions.items():
            value = _figure4_rate(raw.get(field), "CONFUSION_RATE_INVALID", missing=True)
            if denominator == 0:
                if value is not None:
                    raise ValueError("CONFUSION_UNDEFINED_RATE_NOT_NULL")
            elif value is None or abs(value - numerator / denominator) > 1e-8:
                raise ValueError("CONFUSION_RATE_COUNT_MISMATCH")
            rates[field] = value
        panels.append({"model": key[0], "group": key[1], "pod": key[2],
                       "threshold": panel_threshold, "threshold_rule": rule, **counts, **rates})
    return {"threshold": threshold, "threshold_role": role, "panels": panels}


def plot_figure4(payload, outdir, font_family="Arial", synthetic=False):
    """9개 혼동행렬을 PDF·SVG·400 dpi PNG로 저장하고 경로 dict를 반환한다.

    행은 실제 결과(성공/실패), 열은 예측 결과(성공/실패)이며 셀 배열은
    [[TN, FP], [FN, TP]]이다. 셀은 수술건수와 실제 결과 행의 분모로 계산한
    백분율을 표시한다. 색은 공통 Blues 색조, 강도는 모든 패널에서 0~100% 공통.
    임계값은 패널에 간략하게 표시하며 선정 방법·분모·분석 설명은 논문
    Figure legend에서 기술한다. 임계값 계산·선택을 하지 않으며 수치의
    반올림은 그림 표시 문자열에만 적용한다.
    synthetic=True이면 demo 파일명과 합성 워터마크를 강제한다.
    """
    data = validate_confusion_payload(payload)
    if not isinstance(font_family, str) or not font_family.strip():
        raise ValueError("FONT_FAMILY_REQUIRED")
    if not isinstance(synthetic, bool):
        raise ValueError("SYNTHETIC_FLAG_INVALID")
    if outdir is None or not str(outdir).strip():
        raise ValueError("EXPLICIT_OUTPUT_DIRECTORY_REQUIRED")
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    import numpy as np

    settings = {
        "font.family": font_family, "font.size": 8.5, "text.color": "black",
        "axes.labelcolor": "black", "xtick.color": "black", "ytick.color": "black",
        "axes.edgecolor": "black", "axes.linewidth": 0.7, "pdf.fonttype": 42,
        "axes.facecolor": "white", "figure.facecolor": "white", "axes.grid": False,
        "ps.fonttype": 42, "svg.fonttype": "path", "savefig.facecolor": "white",
    }
    dest = Path(outdir)
    locked = data["threshold_role"] == "validation_youden_locked"
    stem = "Figure4_confusion_clinical_POD" + ("_youden" if locked else "") + ("_demo" if synthetic else "")
    paths = {extension: dest / (stem + "." + extension) for extension in ("pdf", "svg", "png")}
    with plt.rc_context(settings):
        try:
            import seaborn as sns
        except ImportError:
            pass
        else:
            sns.set_theme(context="paper", style="white", font=font_family, rc=settings)
        fig, axes = plt.subplots(3, 3, figsize=(7.2, 7.2))
        try:
            fig.subplots_adjust(left=0.115, right=0.985, bottom=0.085, top=0.88,
                                wspace=0.27, hspace=0.36)
            for column, (group, pod) in enumerate(PANELS):
                box = axes[0, column].get_position()
                group_label = "DG/PPG" if group == "DG_PPG" else "TG/PG"
                fig.text((box.x0 + box.x1) / 2, 0.985, f"{group_label} | POD {pod}",
                         ha="center", va="center", fontsize=10, fontweight="normal")
            for row, model in enumerate(MODELS):
                box = axes[row, 0].get_position()
                fig.text(0.55, box.y1 + 0.035, LABELS[model], ha="center", va="bottom",
                         fontsize=9.5, fontweight="normal", color="black")
            for index, panel in enumerate(data["panels"]):
                row, column = divmod(index, 3)
                ax = axes[row, column]
                model = panel["model"]
                matrix = np.array([[panel["tn"], panel["fp"]], [panel["fn"], panel["tp"]]], dtype=int)
                normalized = matrix / matrix.sum(axis=1, keepdims=True)
                cmap = plt.get_cmap("Blues")
                # 네 셀을 벡터로 보존한다. 행 순서·정규화·공통 색척도는 그대로다.
                edges = np.array([-.5, .5, 1.5])
                ax.pcolormesh(edges, edges, normalized, cmap=cmap, vmin=0, vmax=1,
                              shading="flat", rasterized=False, antialiased=False)
                ax.set_xlim(-.5, 1.5)
                ax.set_ylim(1.5, -.5)
                ax.set_aspect("equal")
                ax.set_xticks([0, 1], ["Success", "Failure"])
                ax.set_yticks([0, 1], ["Success", "Failure"])
                ax.tick_params(axis="both", length=0, labelsize=8, pad=4)
                ax.tick_params(axis="x", labelbottom=(row == 2))
                ax.tick_params(axis="y", labelleft=(column == 0))
                ax.set_xticks([-.5, .5, 1.5], minor=True)
                ax.set_yticks([-.5, .5, 1.5], minor=True)
                ax.grid(which="minor", color="white", linewidth=0.8)
                ax.tick_params(which="minor", length=0)
                ax.text(-0.05, 1.035, "ABCDEFGHI"[index], transform=ax.transAxes,
                        fontsize=10.5, fontweight="bold", va="bottom", color="black")
                ax.text(0.65, 1.035, f"t = {panel['threshold']:.3f}", transform=ax.transAxes,
                        fontsize=8, ha="center", va="bottom", color="black")
                for actual in range(2):
                    for predicted in range(2):
                        value = normalized[actual, predicted]
                        color = cmap(value)
                        # sRGB를 선형화한 상대휘도로 검정/흰색 중 대비가 높은 쪽을 쓴다.
                        rgb_linear = [c / 12.92 if c <= .04045 else ((c + .055) / 1.055) ** 2.4
                                      for c in color[:3]]
                        luminance = sum(c * weight for c, weight in zip(rgb_linear, (.2126, .7152, .0722)))
                        black_contrast = (luminance + .05) / .05
                        white_contrast = 1.05 / (luminance + .05)
                        text_color = "white" if white_contrast > black_contrast else "black"
                        ax.text(predicted, actual,
                                f"{matrix[actual, predicted]}\n({100 * value:.1f}%)",
                                ha="center", va="center", fontsize=10, linespacing=1.45,
                                color=text_color, fontweight="normal")
            fig.text(0.55, 0.025, "Predicted outcome", ha="center", fontsize=9)
            fig.text(0.015, 0.48, "Observed outcome", ha="center", va="center",
                     rotation=90, fontsize=9)
            if synthetic:
                fig.text(.5, .51, "SYNTHETIC DEMO", ha="center", va="center", fontsize=34,
                         color="#B91C1C", alpha=.23, rotation=25, fontweight="bold", zorder=1000)
                fig.text(.5, .006, "SYNTHETIC DATA — NOT STUDY RESULTS", ha="center", fontsize=7.3,
                         color="#B91C1C", fontweight="bold")
            dest.mkdir(parents=True, exist_ok=True)
            for path in paths.values():
                fig.savefig(path, dpi=400)
        finally:
            plt.close(fig)
    return paths

import json
from pathlib import Path
from types import SimpleNamespace


FIGURE4_VALIDATION_POPULATION = "2024_2025_existing_temporal_validation"
FIGURE4_VALIDATION_FINALIZATION = "five_fold_equal_probability_mean"
FIGURE4_VALIDATION_MODELS = ("structured_gru", "nursing_transformer", "late_logistic")


class Figure4ValidationSourceError(ValueError):
    """환자정보 대신 고정 오류 코드만 노출한다."""


def _vrequire(condition, code):
    if not condition:
        raise Figure4ValidationSourceError(code)


def _validation_selected_epochs(value):
    _vrequire(isinstance(value, list) and len(value) == 5
              and all(isinstance(item, dict) for item in value),
              "VALIDATION_SELECTED_EPOCHS_INVALID")
    folds = [item.get("fold") for item in value]
    _vrequire(all(type(fold) is int for fold in folds) and set(folds) == set(range(5)),
              "VALIDATION_SELECTED_EPOCHS_INVALID")
    for item in value:
        _vrequire(all(type(item.get(name)) is int and item[name] >= 1
                      for name in ("structured_gru", "nursing_transformer")),
                  "VALIDATION_SELECTED_EPOCHS_INVALID")
    return sorted(value, key=lambda item: item["fold"])


def validate_completed_validation_contract(report, state):
    """메모리의 보고서/상태 계약만 확인하는 순수 함수."""
    _vrequire(isinstance(report, dict), "VALIDATION_REPORT_INVALID")
    _vrequire(report.get("status") == "STAGE3_TEMPORAL_VALIDATION_COMPLETE",
              "VALIDATION_NOT_COMPLETE")
    _vrequire(report.get("population") == FIGURE4_VALIDATION_POPULATION
              and report.get("positive_class") == "ERAS_failure",
              "VALIDATION_POPULATION_OR_LABEL_CHANGED")
    _vrequire(report.get("finalization") == FIGURE4_VALIDATION_FINALIZATION
              and report.get("primary_comparison") == "late_logistic"
              and type(report.get("ensemble_members")) is int
              and report["ensemble_members"] == 5
              and report.get("fold_weights") == [0.2] * 5,
              "VALIDATION_ENSEMBLE_CONTRACT_CHANGED")
    _vrequire(report.get("training") == "NOT_RUN" and report.get("retuning") is False
              and report.get("test_2026") == "NOT_RUN",
              "VALIDATION_FIXED_MODEL_CONTRACT_CHANGED")
    _vrequire(isinstance(report.get("comparisons"), dict)
              and set(report["comparisons"]) == set(FIGURE4_VALIDATION_MODELS),
              "VALIDATION_COMPARISON_SET_CHANGED")
    _vrequire(isinstance(state, dict) and isinstance(state.get("binding"), dict),
              "VALIDATION_STATE_INVALID")
    binding = state["binding"]
    _vrequire(type(binding.get("version")) is int and binding["version"] == 1
              and binding.get("finalization") == FIGURE4_VALIDATION_FINALIZATION
              and binding.get("primary") == "late_logistic"
              and "test_digest" not in binding,
              "VALIDATION_STATE_CONTRACT_CHANGED")
    training = binding.get("training_binding")
    _vrequire(isinstance(training, dict) and training.get("schema") == "stage3_run_v1"
              and training.get("folds") == list(range(5))
              and isinstance(training.get("config"), dict),
              "VALIDATION_TRAINING_BINDING_INVALID")
    digest = binding.get("validation_digest")
    _vrequire(isinstance(digest, str) and len(digest) == 64
              and all(char in "0123456789abcdef" for char in digest),
              "VALIDATION_INPUT_BINDING_INVALID")
    own_source = binding.get("inference_source")
    expected_sources = {"p3_stage3_validate_ensemble.py", "p3_stage3_validation_source.py",
                        "p3_stage3_validation_metrics.py"}
    _vrequire(isinstance(own_source, dict) and set(own_source) == expected_sources
              and all(isinstance(value, str) and value for value in own_source.values()),
              "VALIDATION_INFERENCE_SOURCE_BINDING_INVALID")
    folds = state.get("fold_predictions")
    _vrequire(isinstance(folds, dict) and all(type(key) is int for key in folds)
              and set(folds) == set(range(5)), "VALIDATION_FIVE_COMPLETED_FOLDS_REQUIRED")
    _vrequire(all(isinstance(value, dict) and set(value) == set(FIGURE4_VALIDATION_MODELS)
                  for value in folds.values()), "VALIDATION_COMPARISON_SET_CHANGED")
    _vrequire(_validation_selected_epochs(report.get("selected_epochs"))
              == _validation_selected_epochs(state.get("selected_epochs")),
              "VALIDATION_REPORT_STATE_SELECTION_MISMATCH")
    return binding


def _read_completed_validation_report(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise Figure4ValidationSourceError("VALIDATION_REPORT_LOAD_FAILED") from None


def load_completed_validation(root, validation_dir, *, progress=None,
                              report_loader=None, state_loader=None, input_loader=None,
                              signature=None, probability_mean=None):
    """기존 Validation 저장 확률과 같은 episode/정답만 연결한다.

    실제 I/O는 연구자가 호출할 때만 발생한다. 합성 검사에서는 모든 I/O를
    주입할 수 있다. 기존 load_validation_inputs는 root 인수가 없으며 원래
    strict.PROJECT_ROOT와 config 경로를 사용하므로 임의 경로 재작성은 없다.
    원문·Registry는 결속 확인 후 반환하지 않는다.
    """
    import numpy as np
    root, validation_dir = Path(root), Path(validation_dir)
    _vrequire(root.is_absolute() and validation_dir.is_absolute(), "SOURCE_PATH_MUST_BE_ABSOLUTE")
    report = (report_loader or _read_completed_validation_report)(validation_dir / "validation.json")
    if state_loader is None:
        from p3_stage3_training_checkpoint import load_checkpoint_payload
        state_loader = load_checkpoint_payload
    state = state_loader(validation_dir / "inference_state.pt")
    binding = validate_completed_validation_contract(report, state)
    if probability_mean is None:
        from p3_stage3_validate_ensemble import equal_probability_mean
        probability_mean = equal_probability_mean
    # 기존 함수가 fold별 확률 shape/유한값/동일 마스크와 동일 가중 평균을 확인한다.
    predictions = probability_mean(state["fold_predictions"])
    _vrequire(isinstance(predictions, dict) and set(predictions) == set(FIGURE4_VALIDATION_MODELS),
              "VALIDATION_COMPARISON_SET_CHANGED")
    if progress:
        progress({"stage": "COMPLETED_VALIDATION_CONTRACT_CONFIRMED", "folds": 5})
    if input_loader is None:
        from p3_stage3_validation_source import load_validation_inputs
        input_loader = load_validation_inputs
    if signature is None:
        from p3_stage3_run_checkpoint import input_signature
        signature = input_signature
    if progress:
        progress({"stage": "VERIFY_ORIGINAL_VALIDATION_INPUT_BINDING", "inference": "NOT_RUN"})
    inputs = input_loader(binding["training_binding"]["config"])
    _vrequire(signature(inputs, inputs.registry) == binding["validation_digest"],
              "VALIDATION_CURRENT_INPUT_BINDING_CHANGED")
    episodes = tuple(inputs.episodes)
    count = len(episodes)
    _vrequire(count > 0 and all(np.asarray(p).shape == (count, 7) for p in predictions.values()),
              "VALIDATION_CURRENT_EPISODE_COUNT_CHANGED")
    canonical = np.asarray([episode.canonical_label for episode in episodes])
    _vrequire(canonical.shape == (count,) and np.isin(canonical, [0, 1]).all(),
              "VALIDATION_CANONICAL_LABEL_INVALID")
    labels = 1 - canonical.astype(np.int64)
    # 기존 임상 집계 계약으로 키 중복, 모델별 공통 POD 마스크와 군별 cutoff를 대조한다.
    from clinical_metrics import _validate
    _validate(episodes, labels, predictions)
    result = SimpleNamespace(
        episodes=episodes, labels_failure=labels, predictions=predictions, existing_report=report,
        training_binding=binding["training_binding"],
        selected_epochs=_validation_selected_epochs(state["selected_epochs"]),
        source_binding={"population": FIGURE4_VALIDATION_POPULATION,
                        "validation_digest": binding["validation_digest"],
                        "finalization": FIGURE4_VALIDATION_FINALIZATION},
    )
    del inputs, state
    if progress:
        progress({"stage": "STORED_VALIDATION_FIVE_FOLD_PROBABILITIES_READY", "episodes": count,
                  "training": "NOT_RUN", "inference": "NOT_RUN", "tokenizer": "NOT_LOADED"})
    return result

import hashlib
import json
import math
from datetime import datetime, timezone

YOUDEN_SCHEMA = "eras_figure4_validation_youden_v1"
VALIDATION_POPULATION = "2024_2025_existing_temporal_validation"
YOUDEN_RULE = "failure_probability_ge_threshold"
YOUDEN_TIE_RULE = "max_sensitivity_then_lowest_threshold"


class Figure4YoudenError(ValueError):
    """고정 오류 코드만 반환한다."""


def youden_need(condition, code):
    if not condition:
        raise Figure4YoudenError(code)


def _json_digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def ensemble_signature(training_binding, selected_epochs):
    """검증/검사 예측의 기존 Train 설정·입력/소스 binding 및 선택 epoch를 비교한다."""
    youden_need(isinstance(training_binding, dict) and training_binding.get("schema") == "stage3_run_v1"
                and training_binding.get("folds") == list(range(5)), "ENSEMBLE_TRAINING_BINDING_INVALID")
    youden_need(isinstance(selected_epochs, list) and len(selected_epochs) == 5
                and all(isinstance(row, dict) and type(row.get("fold")) is int for row in selected_epochs),
                "ENSEMBLE_SELECTED_EPOCHS_INVALID")
    youden_need({row["fold"] for row in selected_epochs} == set(range(5)), "ENSEMBLE_SELECTED_EPOCHS_INVALID")
    return _json_digest({"training_binding": training_binding,
                         "selected_epochs": sorted(selected_epochs, key=lambda x: x["fold"]),
                         "finalization": "five_fold_equal_probability_mean"})


def select_youden(y, probabilities):
    """모든 관측 확률의 >= 기준을 검사한다. 점수 계산/동점 비교는 정수식이다.

    J=TP/P-FP/N. J의 공통 분모 P*N을 제거한 정수 TP*N-FP*P로 비교하여
    부동소수점 동점 오차를 피한다. 최대 J가 같으면 민감도 높은 순, 낮은 임계값 순.
    관측된 최소 확률은 전체양성(J=0)을 포함한다. 전체음성 ROC 원점(J=0)은
    이 동점 규칙에서 전체양성을 이길 수 없으므로 무한대 sentinel을 저장하지 않는다.
    """
    import numpy as np
    y = np.asarray(y)
    p = np.asarray(probabilities, dtype=float)
    youden_need(y.ndim == 1 and p.shape == y.shape and len(y) > 0
                and np.isin(y, [0, 1]).all(), "YOUDEN_LABELS_INVALID")
    youden_need(np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all(), "YOUDEN_PROBABILITIES_INVALID")
    positives, negatives = int(np.sum(y == 1)), int(np.sum(y == 0))
    youden_need(positives > 0 and negatives > 0, "YOUDEN_BOTH_CLASSES_REQUIRED")
    order = np.argsort(p, kind="stable")[::-1]
    ordered_p, ordered_y = p[order], y[order].astype(np.int64)
    ends = np.r_[np.flatnonzero(ordered_p[:-1] != ordered_p[1:]), len(p) - 1]
    tp = np.cumsum(ordered_y, dtype=np.int64)[ends]
    fp = ends + 1 - tp
    thresholds = ordered_p[ends]
    integer_j = [int(t) * negatives - int(f) * positives for t, f in zip(tp, fp)]
    maximum = max(integer_j)
    ties = [i for i, value in enumerate(integer_j) if value == maximum]
    best = max(ties, key=lambda i: (int(tp[i]), -float(thresholds[i])))
    t, f = int(tp[best]), int(fp[best])
    return {"threshold": float(thresholds[best]), "threshold_rule": YOUDEN_RULE,
            "youden_j": maximum / (positives * negatives),
            "validation_sensitivity": t / positives, "validation_specificity": (negatives - f) / negatives,
            "tn": negatives - f, "fp": f, "fn": positives - t, "tp": t,
            "candidate_thresholds": len(thresholds), "tied_maxima": len(ties),
            "tie_rule": YOUDEN_TIE_RULE}


def select_validation_lock(completed):
    """Validation 객체만 받아 9개 기준을 계산한다. Test 객체는 즉시 거절한다."""
    import numpy as np
    from clinical_metrics import _validate, _existing_row, MINIMUM_PATIENTS
    report = completed.existing_report
    youden_need(report.get("status") == "STAGE3_TEMPORAL_VALIDATION_COMPLETE"
                and report.get("population") == VALIDATION_POPULATION
                and report.get("positive_class") == "ERAS_failure", "VALIDATION_ONLY_SELECTION_REQUIRED")
    y, patients, groups, arrays = _validate(completed.episodes, completed.labels_failure, completed.predictions)
    rows = []
    for name in MODELS:
        for group, pod in PANELS:
            eligible = groups == group
            active = eligible & np.isfinite(arrays[name][:, pod])
            support = [len(set(patients[active & (y == label)])) for label in (0, 1)]
            youden_need(min(support) >= MINIMUM_PATIENTS, "VALIDATION_CLASS_SUPPORT_RULE_NOT_MET")
            original = _existing_row(report, name, group, pod)
            counts = {"scored_episodes": int(active.sum()), "eligible_episodes": int(eligible.sum()),
                      "scored_patients": len(set(patients[active])), "eligible_patients": len(set(patients[eligible]))}
            youden_need(original.get("status") == "AVAILABLE"
                        and all(original.get(k) == value for k, value in counts.items()),
                        "VALIDATION_REPORT_DENOMINATOR_MISMATCH")
            rows.append({"model": name, "group": group, "pod": pod,
                         **counts, **select_youden(y[active], arrays[name][active, pod])})
    lock = {"schema": YOUDEN_SCHEMA, "status": "VALIDATION_THRESHOLDS_LOCKED",
            "selection_population": VALIDATION_POPULATION, "positive_class": "ERAS_failure",
            "selection_method": "maximize_sensitivity_plus_specificity_minus_one",
            "tie_rule": YOUDEN_TIE_RULE, "decision_rule": YOUDEN_RULE,
            "analysis_role": "post_hoc_exploratory", "test_used_for_selection": False,
            "ensemble_members": 5, "fold_weights": [.2] * 5,
            "ensemble_binding_sha256": ensemble_signature(completed.training_binding, completed.selected_epochs),
            "validation_input_digest": completed.source_binding["validation_digest"],
            "created_at_utc": datetime.now(timezone.utc).isoformat(), "rows": rows}
    lock["content_sha256"] = _json_digest(lock)
    validate_threshold_lock(lock)
    return lock


def validate_threshold_lock(lock):
    """메모리의 고정 파일 계약과 일관성을 검사하고 9개 기준 조회표를 반환한다."""
    youden_need(isinstance(lock, dict) and lock.get("schema") == YOUDEN_SCHEMA
                and lock.get("status") == "VALIDATION_THRESHOLDS_LOCKED", "THRESHOLD_LOCK_SCHEMA_INVALID")
    youden_need(lock.get("selection_population") == VALIDATION_POPULATION
                and lock.get("positive_class") == "ERAS_failure"
                and lock.get("test_used_for_selection") is False
                and lock.get("analysis_role") == "post_hoc_exploratory", "THRESHOLD_LOCK_SELECTION_INVALID")
    youden_need(lock.get("selection_method") == "maximize_sensitivity_plus_specificity_minus_one"
                and lock.get("tie_rule") == YOUDEN_TIE_RULE and lock.get("decision_rule") == YOUDEN_RULE,
                "THRESHOLD_LOCK_METHOD_CHANGED")
    youden_need(lock.get("ensemble_members") == 5 and lock.get("fold_weights") == [.2] * 5,
                "THRESHOLD_LOCK_ENSEMBLE_CHANGED")
    for field in ("ensemble_binding_sha256", "validation_input_digest", "content_sha256"):
        value = lock.get(field)
        youden_need(isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value),
                    "THRESHOLD_LOCK_DIGEST_INVALID")
    youden_need(lock["content_sha256"] == _json_digest({k: v for k, v in lock.items() if k != "content_sha256"}),
                "THRESHOLD_LOCK_CONTENT_CHANGED")
    rows, lookup = lock.get("rows"), {}
    youden_need(isinstance(rows, list) and len(rows) == 9, "NINE_LOCKED_THRESHOLDS_REQUIRED")
    for row in rows:
        youden_need(isinstance(row, dict), "THRESHOLD_ROW_INVALID")
        key = (row.get("model"), row.get("group"), row.get("pod"))
        youden_need(key not in lookup and key in {(m, g, p) for m in MODELS for g, p in PANELS},
                    "THRESHOLD_MODEL_POD_KEYS_INVALID")
        value = row.get("threshold")
        youden_need(type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1,
                    "LOCKED_THRESHOLD_INVALID")
        youden_need(row.get("threshold_rule") == YOUDEN_RULE and row.get("tie_rule") == YOUDEN_TIE_RULE,
                    "THRESHOLD_ROW_RULE_CHANGED")
        for field in ("scored_episodes", "eligible_episodes", "scored_patients", "eligible_patients", "tn", "fp", "fn", "tp"):
            youden_need(type(row.get(field)) is int and row[field] >= 0, "THRESHOLD_ROW_COUNTS_INVALID")
        n, npat = row["scored_episodes"], row["scored_patients"]
        youden_need(0 < npat <= n <= row["eligible_episodes"]
                    and npat <= row["eligible_patients"] <= row["eligible_episodes"]
                    and sum(row[k] for k in ("tn", "fp", "fn", "tp")) == n,
                    "THRESHOLD_ROW_DENOMINATOR_INVALID")
        positives, negatives = row["tp"] + row["fn"], row["tn"] + row["fp"]
        youden_need(positives > 0 and negatives > 0, "THRESHOLD_ROW_CLASS_SUPPORT_INVALID")
        expected = {"validation_sensitivity": row["tp"] / positives,
                    "validation_specificity": row["tn"] / negatives,
                    "youden_j": row["tp"] / positives + row["tn"] / negatives - 1}
        for field, expected_value in expected.items():
            actual = row.get(field)
            youden_need(type(actual) in (int, float) and math.isfinite(actual)
                        and math.isclose(actual, expected_value, rel_tol=0, abs_tol=1e-12),
                        "THRESHOLD_ROW_METRIC_INCONSISTENT")
        lookup[key] = row
    return lookup

import argparse
import contextlib
import json
import math
import os
import re
import sys
import tempfile
import time

DEFAULT_ROOT = str(Path(__file__).resolve().parents[1])
FIGURE4_STEM = "Figure4_confusion_clinical_POD"


class Figure4Error(ValueError):
    """환자정보를 포함하지 않는 고정 오류 코드."""


def need(condition, code):
    if not condition:
        raise Figure4Error(code)


def validate_threshold(threshold, role):
    need(type(threshold) in (int, float) and math.isfinite(threshold) and 0 < threshold < 1,
         "THRESHOLD_MUST_BE_BETWEEN_ZERO_AND_ONE")
    need(role in ("exploratory", "previously_fixed"), "THRESHOLD_ROLE_REQUIRED")
    return float(threshold)


def build_confusions(completed, threshold=None, threshold_role=None, *, threshold_lock=None):
    """기존 operating_metrics와 공통 POD 마스크로 9개 혼동행렬을 계산한다.

    임계값은 호출자가 제공한다. Test에서 탐색/최적화하거나 자동 조정하지 않는다.
    실제 자료 I/O 없이 메모리 입력만 처리하며 원본 배열을 변경하지 않는다.
    """
    import numpy as np
    from clinical_metrics import _validate, _existing_row, operating_metrics, MINIMUM_PATIENTS
    if threshold_lock is None:
        threshold = validate_threshold(threshold, threshold_role)
        locked = None
    else:
        need(threshold is None and threshold_role is None, "MANUAL_AND_LOCKED_THRESHOLDS_CONFLICT")
        locked = validate_threshold_lock(threshold_lock)
        threshold_role = "validation_youden_locked"
    report = completed.existing_report
    need(report.get("status") == "STAGE3_TEMPORAL_TEST_COMPLETE"
         and report.get("positive_class") == "ERAS_failure", "COMPLETED_TEST_REPORT_REQUIRED")
    y, patients, groups, arrays = _validate(
        completed.episodes, completed.labels_failure, completed.predictions)
    panels = []
    for name in MODELS:
        for group, pod in PANELS:
            eligible = groups == group
            active = eligible & np.isfinite(arrays[name][:, pod])
            n, eligible_n = int(active.sum()), int(eligible.sum())
            n_patients, eligible_patients = len(set(patients[active])), len(set(patients[eligible]))
            support = [len(set(patients[active & (y == label)])) for label in (0, 1)]
            # 기존 지표 코드의 환자 단위 표시 기준을 그대로 적용한다.
            need(min(support) >= MINIMUM_PATIENTS, "EXISTING_CLASS_SUPPORT_RULE_NOT_MET")
            row = _existing_row(report, name, group, pod)
            need(row.get("status") == "AVAILABLE", "EXISTING_POD_RESULT_NOT_AVAILABLE")
            expected = {"scored_episodes": n, "eligible_episodes": eligible_n,
                        "scored_patients": n_patients, "eligible_patients": eligible_patients}
            need(all(row.get(k) == v for k, v in expected.items()),
                 "EXISTING_POD_DENOMINATOR_MISMATCH")
            current_threshold = threshold if locked is None else locked[(name, group, pod)]["threshold"]
            scores = operating_metrics(y[active], arrays[name][active, pod], current_threshold)
            counts = {k: int(scores[k]) for k in ("tn", "fp", "fn", "tp")}
            need(sum(counts.values()) == n, "CONFUSION_DENOMINATOR_MISMATCH")
            metrics = {k: float(scores[k]) if math.isfinite(scores[k]) else None
                       for k in ("sensitivity", "specificity", "ppv", "npv")}
            panels.append({"model": name, "group": group, "pod": pod,
                           "patients": n_patients, "episodes": n, "eligible_episodes": eligible_n,
                           "eligible_patients": eligible_patients,
                           "threshold": current_threshold, "threshold_rule": "failure_probability_ge_threshold",
                           **counts, **metrics})
    return {"threshold": threshold, "threshold_role": threshold_role, "panels": panels}


def check_output(output, root, test_dir, overwrite, *, locked=False, validation_dir=None):
    protected = (test_dir, root / "data", root / "src", root / "configs",
                 root / "outputs/stage3_validation_20261017",
                 root / "outputs/stage3_fusion_resumable_v1",
                 validation_dir or root / "outputs/stage3_validation_20261017")
    for path in protected:
        path = path.resolve()
        need(output != path and path not in output.parents and output not in path.parents,
             "OUTPUT_OVERLAPS_EXISTING_ARTIFACTS")
    stem = FIGURE4_STEM + ("_youden" if locked else "")
    targets = {ext: output / (stem + "." + ext) for ext in ("pdf", "svg", "png")}
    need(overwrite or not any(p.exists() for p in targets.values()), "FIGURE_EXISTS_USE_OVERWRITE")
    return targets


def print_summary(payload):
    threshold_text = "PER_MODEL_POD" if payload['threshold'] is None else format(payload['threshold'], '.17g')
    print(f"[figure4] threshold={threshold_text} role={payload['threshold_role']} "
          "positive=ERAS_failure rule=failure_probability_ge_threshold threshold_selection=NOT_PERFORMED", flush=True)
    def fmt(value):
        return "NA" if value is None else f"{value:.4f}"
    for row in payload['panels']:
        print(f"[figure4.matrix] model={row['model']} group={row['group']} POD={row['pod']} "
              f"N={row['episodes']}/{row['eligible_episodes']} patients={row['patients']} "
              f"threshold={row['threshold']:.17g} "
              f"TN={row['tn']} FP={row['fp']} FN={row['fn']} TP={row['tp']} "
              f"sensitivity={fmt(row['sensitivity'])} specificity={fmt(row['specificity'])} "
              f"PPV={fmt(row['ppv'])} NPV={fmt(row['npv'])}", flush=True)


def read_threshold_lock(path):
    try:
        lock = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise Figure4Error("THRESHOLD_LOCK_UNREADABLE_RUN_SELECTION_FIRST") from None
    validate_threshold_lock(lock)
    return lock


def write_threshold_lock(path, lock):
    """완성된 JSON을 원자적으로 새 이름에 연결하며 기존 고정 파일을 덮어쓰지 않는다."""
    validate_threshold_lock(lock)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=".figure4_lock_", suffix=".tmp", delete=False) as file:
            temporary = Path(file.name)
            json.dump(lock, file, ensure_ascii=False, indent=2, allow_nan=False)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        # link는 목적지가 이미 있으면 실패하므로 경합 중에도 기존 lock을 보존한다.
        os.link(temporary, path)
    except FileExistsError:
        raise Figure4Error("THRESHOLD_LOCK_EXISTS_USE_APPLY") from None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def load_test_for_youden(root, test_dir, *, expected_signature, progress=None,
                         completed_loader=None, state_loader=None):
    """기존 Test 연결 함수에 같은 앙상블 binding 검사만 추가한다."""
    if completed_loader is None:
        from clinical_source import load_completed_test
        completed_loader = load_completed_test
    if state_loader is None:
        from p3_stage3_training_checkpoint import load_checkpoint_payload
        state_loader = load_checkpoint_payload
    verified = []

    def checked_state(path):
        state = state_loader(path)
        need(isinstance(state, dict) and isinstance(state.get("binding"), dict), "TEST_STATE_INVALID")
        signature = ensemble_signature(state["binding"].get("training_binding"), state.get("selected_epochs"))
        need(signature == expected_signature, "VALIDATION_TEST_ENSEMBLE_BINDING_MISMATCH")
        verified.append(signature)
        return state

    completed = completed_loader(root, test_dir, state_loader=checked_state, progress=progress)
    need(verified == [expected_signature], "TEST_ENSEMBLE_BINDING_NOT_VERIFIED")
    completed.ensemble_binding_sha256 = expected_signature
    return completed


def run(args, *, loader=None, plotter=None, validation_loader=None, test_loader=None):
    select_mode = bool(getattr(args, "select_validation_thresholds", False))
    apply_mode = bool(getattr(args, "apply_validation_thresholds", False))
    need(not (select_mode and apply_mode), "SELECT_AND_APPLY_MODES_CONFLICT")
    if select_mode or apply_mode:
        need(args.threshold is None and args.threshold_role is None, "MANUAL_AND_LOCKED_THRESHOLDS_CONFLICT")
    else:
        validate_threshold(args.threshold, args.threshold_role)
    # Figure 3의 경로·글꼴·출력 차단 도구를 그대로 재사용한다(import I/O 없음).
    from p3_jamia_figure3 import resolve_font, project_path, set_code_paths, _DiscardText
    root = Path(args.root).resolve()
    test_dir = project_path(args.test_dir, root, "outputs/stage3_test_20261017")
    output = project_path(args.output_dir, root, "outputs/jamia_figures")
    validation_dir = project_path(getattr(args, "validation_dir", None), root, "outputs/stage3_validation_20261017")
    lock_path = project_path(getattr(args, "thresholds_file", None), root,
                             "outputs/jamia_figures/Figure4_youden_thresholds_validation.json")
    if select_mode:
        need(args.test_dir is None, "VALIDATION_SELECTION_DOES_NOT_ACCEPT_TEST_INPUT")
        need(not args.overwrite, "THRESHOLD_LOCK_CANNOT_BE_OVERWRITTEN")
        check_output(lock_path.parent, root, test_dir, True, validation_dir=validation_dir)
        need(not lock_path.exists(), "THRESHOLD_LOCK_EXISTS_USE_APPLY")
    else:
        targets = check_output(output, root, test_dir, args.overwrite,
                               locked=apply_mode, validation_dir=validation_dir)
        if apply_mode:
            need(all(lock_path != path.resolve() for path in targets.values()),
                 "THRESHOLD_LOCK_OVERLAPS_FIGURE_OUTPUT")
        try:
            import matplotlib
            matplotlib.use("Agg", force=True)
            font = resolve_font(args.font_file)
        except ImportError:
            raise Figure4Error("MATPLOTLIB_REQUIRED") from None
    started, terminal = time.monotonic(), sys.stdout

    def progress(value):
        allowed = {"stage", "folds", "episodes", "training", "inference", "tokenizer"}
        clean = {k: v for k, v in value.items() if k in allowed and type(v) in (str, int, bool)}
        clean["elapsed_seconds"] = round(time.monotonic() - started, 1)
        print("[figure4.progress] " + json.dumps(clean, ensure_ascii=False), file=terminal, flush=True)

    if select_mode:
        if validation_loader is None:
            set_code_paths(root)
            validation_loader = load_completed_validation
        print("[figure4] stage=SELECT_VALIDATION_THRESHOLDS test=NOT_OPENED", flush=True)
        with contextlib.redirect_stdout(_DiscardText()), contextlib.redirect_stderr(_DiscardText()):
            completed = validation_loader(root, validation_dir, progress=progress)
        lock = select_validation_lock(completed)
        del completed
        write_threshold_lock(lock_path, lock)
        for row in lock["rows"]:
            print(f"[figure4.threshold] model={row['model']} group={row['group']} POD={row['pod']} "
                  f"threshold={row['threshold']:.17g} Youden={row['youden_j']:.4f} "
                  f"Val_sensitivity={row['validation_sensitivity']:.4f} "
                  f"Val_specificity={row['validation_specificity']:.4f} tied_maxima={row['tied_maxima']}", flush=True)
        print("[figure4] status=VALIDATION_THRESHOLDS_LOCKED thresholds=9 files_written=1 "
              "test=NOT_OPENED training=NOT_RUN inference=NOT_RUN", flush=True)
        print("[figure4] thresholds_file=" + str(lock_path), flush=True)
        return
    lock = read_threshold_lock(lock_path) if apply_mode else None
    if apply_mode:
        if test_loader is None:
            set_code_paths(root)
            test_loader = load_test_for_youden
        print("[figure4] stage=APPLY_LOCKED_THRESHOLDS validation=NOT_OPENED threshold_selection=NOT_PERFORMED", flush=True)
        with contextlib.redirect_stdout(_DiscardText()), contextlib.redirect_stderr(_DiscardText()):
            completed = test_loader(root, test_dir, expected_signature=lock["ensemble_binding_sha256"], progress=progress)
        need(getattr(completed, "ensemble_binding_sha256", None) == lock["ensemble_binding_sha256"],
             "VALIDATION_TEST_ENSEMBLE_BINDING_MISMATCH")
        payload = build_confusions(completed, threshold_lock=lock)
        del completed
    else:
        if loader is None:
            set_code_paths(root)
            from clinical_source import load_completed_test
            loader = load_completed_test
        print("[figure4] stage=LOAD_COMPLETED_TEST training=NOT_RUN inference=NOT_RUN", flush=True)
        with contextlib.redirect_stdout(_DiscardText()), contextlib.redirect_stderr(_DiscardText()):
            completed = loader(root, test_dir, progress=progress)
        payload = build_confusions(completed, args.threshold, args.threshold_role)
        del completed
    targets = check_output(output, root, test_dir, args.overwrite,
                           locked=apply_mode, validation_dir=validation_dir)
    if apply_mode:
        need(all(lock_path != path.resolve() for path in targets.values()),
             "THRESHOLD_LOCK_OVERLAPS_FIGURE_OUTPUT")
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".figure4_", dir=output) as temp:
        files = (plotter or plot_figure4)(payload, Path(temp), font_family=font)
        need(set(files) == set(targets), "THREE_FIGURE_FORMATS_REQUIRED")
        for ext, path in files.items():
            os.replace(path, targets[ext])
    print_summary(payload)
    print("[figure4] status=FIGURE_CREATED matrices=9 files_written=3 "
          "existing_denominator_check=PASS training=NOT_RUN inference=NOT_RUN calibration_refit=NO", flush=True)
    print("[figure4] font=" + font + " arial_exact=" + str(font == "Arial").lower(), flush=True)
    for ext, path in targets.items():
        print("[figure4] " + ext + "=" + str(path), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description="기존 Stage3 Test 예측으로 Figure 4 혼동행렬 작성 — 연구자 실행 전용")
    parser.add_argument("--root", default=DEFAULT_ROOT)
    parser.add_argument("--test-dir", default=None)
    parser.add_argument("--validation-dir", default=None, help="완료된 Validation 보고서와 저장 예측 폴더")
    parser.add_argument("--output-dir", default=None, help="기본 outputs/jamia_figures")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--select-validation-thresholds", action="store_true", help="Validation에서 9개 Youden 임계값을 선택해 새 고정 JSON 저장")
    mode.add_argument("--apply-validation-thresholds", action="store_true", help="고정 JSON을 그대로 Test에 적용하여 그림 생성")
    mode.add_argument("--threshold", type=float, help="기존 수동 공통 임계값 방식")
    parser.add_argument("--thresholds-file", default=None, help="기본 outputs/jamia_figures/Figure4_youden_thresholds_validation.json")
    parser.add_argument("--threshold-role", choices=("exploratory", "previously_fixed"),
                        help="현재 추가하는 탐색적 기준은 exploratory. previously_fixed는 기존 확정 근거가 있을 때만 사용")
    parser.add_argument("--font-file", type=Path, help="Figure 1·2·3과 같은 글꼴 파일")
    parser.add_argument("--overwrite", action="store_true", help="동일 이름의 Figure 4 그림 3개만 교체")
    args = parser.parse_args(argv)
    try:
        run(args)
        return 0
    except KeyboardInterrupt:
        print("[figure4] status=INTERRUPTED", flush=True)
        return 130
    except Exception as exc:
        known = {"Figure4Error", "Figure4YoudenError", "Figure4ValidationSourceError", "Figure3Error", "ClinicalSourceError", "ClinicalMetricsError", "TestSourceError",
                 "TestEnsembleError", "ValidationError", "ExistingTrainSourceError", "PreparationBlocked",
                 "RunCheckpointError", "CheckpointContractError", "TrainingContractError",
                 "Stage2TemporalBlocked", "AdmissionWindowError", "ContractError"}
        code = str(exc) if type(exc).__name__ in known and re.fullmatch(r"[A-Z][A-Z0-9_]{1,100}", str(exc)) else "INPUT_OR_RENDER_ERROR"
        print("[figure4] status=INCOMPLETE code=" + code + " error_type=" + type(exc).__name__, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
