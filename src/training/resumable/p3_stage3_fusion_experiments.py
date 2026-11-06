"""연구자 실행용 Stage3 네 비교군. import는 실제 자료/모델에 접근하지 않는다.

기존 환자별 5개 fold를 재배정하지 않고 3 학습 / 1 선택·결합 / 1 평가로 순환한다.
집계 JSON과 중단·재개용 checkpoint를 연구자의 서버 내부에 저장한다.
checkpoint에는 가중치·optimizer 및 완료 fold 예측이 포함되며 원문/토큰은 저장하지 않는다.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import importlib
import json
from pathlib import Path
import re
import time
import tomllib

import numpy as np

from p3_newdb_preparation_v3_1 import PreparationBlocked, require
from p3_stage3_existing_train_source import ExistingTrainSourceError
from p3_stage3_gru_klue_development import (
    FIRST_NURSING_COMPARISONS, aligned_registry, aggregate_pod_metrics,
    load_nursing_training_inputs, prepare_fold, validate_development_plan,
    validate_training_identity,
)
from p3_stage3_gru_klue_model import Stage3ModelConfig, load_klue_encoder
from p3_stage3_gru_klue_training import TrainingContractError, TrainingSettings, _check_settings
from p3_stage3_pod_text import DailyNoteTokenizer, diagnose_daily_note_input
from p3_stage3_transformer_model import Stage3TransformerConfig
from p3_stage3_transformer_development import TEXT_POLICY, GROUP_CUTOFFS
from p3_stage3_fusion_models import StructuredGRUWrapper, NursingOnlyTransformer
from p3_stage3_fusion_training import FusionSettings, run_experiment_fold, validate_fusion_settings
from p3_stage3_fusion_training import ExperimentFoldResult
from p3_stage3_run_checkpoint import (
    RunCheckpointStore, RunCheckpointError, input_signature, atomic_json_save,
)
from p3_stage3_training_checkpoint import CheckpointContractError


COMPARISONS = ("structured_gru", "nursing_transformer", "late_logistic", "gated_fusion")
DESIGN = {
    "partition": "existing_five_folds_rotating_3_train_1_selection_fusion_1_evaluation",
    "calibration_offset": 1,
    "preprocessing_fit": "three_base_training_folds_only",
    "base_epoch_selection": "calibration_group_cutoff_failure_average_precision",
    "fusion_fit": "calibration_fold_only_frozen_base_models_fixed_optimizer_budgets",
    "evaluation": "untouched_outer_fold",
    "common_pod_mask": "existing_structured_event_available_by_pod",
}


def make_progress_reporter(*, clock=None):
    """매 epoch/단계 집계를 즉시 출력한다. 학습 상태와 반환 보고서는 수정하지 않는다.

    경과시간은 reporter 생성 이후 누적 시간이며, 단일 epoch 소요시간이 아니다.
    """
    clock = time.monotonic if clock is None else clock
    started = clock()

    def progress(info):
        payload = dict(info)
        if "epoch" in payload:
            payload.setdefault(
                "stage", "OPTIMIZER_COMPLETE"
                if payload.get("solver") == "LBFGS_strong_wolfe" else "EPOCH_COMPLETE")
        payload["run_elapsed_seconds"] = round(clock() - started, 1)
        print("[stage3.experiments.progress] " + json.dumps(payload, ensure_ascii=False),
              flush=True)

    return progress


def source_config(config):
    result = deepcopy(config)
    result["comparison"]["comparisons"] = list(FIRST_NURSING_COMPARISONS)
    return result


def validate_config(config):
    require(config.get("comparison", {}).get("comparisons") == list(COMPARISONS),
            "EXPERIMENT_COMPARISONS_CHANGED")
    validate_development_plan(source_config(config))
    require(config.get("experiment") == DESIGN, "EXPERIMENT_PARTITION_CHANGED")
    require(config.get("text_policy") == TEXT_POLICY, "TEXT_POLICY_CHANGED")
    enc = config.get("encoder", {})
    require(enc.get("model_name") == "klue/bert-base" and
            bool(re.fullmatch(r"[0-9a-f]{40}", str(enc.get("revision", "")))),
            "IMMUTABLE_KLUE_REVISION_REQUIRED")
    require(type(enc.get("max_length")) is int and 4 <= enc["max_length"] <= 512,
            "CHUNK_LENGTH_INVALID")
    require(type(enc.get("cache_episodes")) is int and enc["cache_episodes"] >= 0,
            "TOKEN_CACHE_SIZE_INVALID")
    Stage3ModelConfig(ablation="structured_only", **config["structured_model"])
    Stage3TransformerConfig(ablation="structured_nursing_transformer", **config["text_model"])
    _check_settings(TrainingSettings(**config["structured_training"]))
    _check_settings(TrainingSettings(**config["text_training"]))
    validate_fusion_settings(FusionSettings(**config["fusion_training"]))
    runtime = config.get("runtime", {})
    require(type(runtime.get("accumulation_steps")) is int and runtime["accumulation_steps"] > 0,
            "ACCUMULATION_STEPS_INVALID")
    require(runtime.get("precision") in ("float32", "bfloat16"), "PRECISION_INVALID")
    report = config.get("reporting", {})
    require(type(report.get("paired_bootstrap_replicates")) is int and
            report["paired_bootstrap_replicates"] >= 100, "BOOTSTRAP_COUNT_INVALID")
    require(type(report.get("seed")) is int and report["seed"] >= 0, "BOOTSTRAP_SEED_INVALID")


def partitions(folds, held_fold):
    folds = np.asarray(folds)
    require(type(held_fold) is int and held_fold in range(5), "EVALUATION_FOLD_INVALID")
    require(folds.ndim == 1 and np.issubdtype(folds.dtype, np.integer) and
            set(folds.tolist()) == set(range(5)), "LOCKED_FOLDS_INVALID")
    calibration_fold = (held_fold + 1) % 5
    return (np.flatnonzero((folds != held_fold) & (folds != calibration_fold)),
            np.flatnonzero(folds == calibration_fold), np.flatnonzero(folds == held_fold))


def inspect_text_input(inputs):
    """이미 메모리에 연결된 입력의 집계. 모델/tokenizer/추가 DB IO가 없다."""
    validate_training_identity(inputs)
    return {"source": getattr(inputs, "nursing_source_summary", None),
            "pod_filter": diagnose_daily_note_input(inputs.episodes, inputs.notes)}


def safe_error_location(exc):
    """값·원문·locals·예외 메시지 없이 마지막 자체 소스 위치만 반환한다."""
    allowed = {
        "p3_stage3_fusion_experiments.py", "p3_stage3_pod_text.py",
        "p3_stage3_gru_klue_development.py", "p3_stage3_nursing_note_source.py",
        "p3_stage3_existing_train_source.py", "p3_stage3_fusion_models.py",
        "p3_stage3_fusion_training.py", "p3_stage3_transformer_model.py",
        "p3_stage3_transformer_training.py", "p3_stage3_gru_klue_model.py",
        "p3_stage3_gru_klue_training.py",
    }
    location = " source=UNAVAILABLE"
    trace = exc.__traceback__
    while trace is not None:
        code = trace.tb_frame.f_code
        filename = Path(code.co_filename).name
        if filename in allowed:
            function = code.co_name
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*|<module>", function):
                function = "UNAVAILABLE"
            location = f" source={filename} line={trace.tb_lineno} function={function}"
        trace = trace.tb_next
    return location


def safe_error_code(exc):
    """내부 고정코드 전용 예외만 메시지를 사용한다. 일반 예외 원문은 숨긴다."""
    if isinstance(exc, MemoryError) or type(exc).__name__ == "OutOfMemoryError":
        return "MEMORY_EXHAUSTED_NO_TEXT_WAS_TRUNCATED"
    if isinstance(exc, (PreparationBlocked, ExistingTrainSourceError, TrainingContractError,
                        CheckpointContractError, RunCheckpointError)):
        code = str(exc)
        if re.fullmatch(r"[A-Z][A-Z0-9_]{1,100}", code):
            return code
    return "UNEXPECTED_ERROR"


class CoverageProvider:
    """입력 청크의 집계만 기록한다. 원문/토큰/개별 집계는 보고서에 넣지 않는다."""
    def __init__(self, provider, episodes):
        self.provider = provider
        self.seen = np.zeros(len(episodes), dtype=bool)
        self.chunks = np.zeros((len(episodes), 7), dtype=np.int64)
        self.tokens = np.zeros_like(self.chunks)
        self.groups = np.asarray([e.surgery_group for e in episodes])

    def __call__(self, indices):
        result = self.provider(indices)
        episode = result["episode_index"].detach().cpu().numpy()
        pod = result["pod_index"].detach().cpu().numpy()
        token_counts = result["attention_mask"].sum(1).detach().cpu().numpy()
        for local, global_index in enumerate(indices):
            if self.seen[global_index]:
                continue
            chosen = episode == local
            np.add.at(self.chunks[global_index], pod[chosen], 1)
            np.add.at(self.tokens[global_index], pod[chosen], token_counts[chosen])
            self.seen[global_index] = True
        return result

    def summary(self):
        rows = []
        for group, last in GROUP_CUTOFFS.items():
            included = self.seen & (self.groups == group)
            for pod in range(last + 1):
                present = included & (self.chunks[:, pod] > 0)
                rows.append({"group": group, "pod": pod,
                    "episodes_checked": int(included.sum()),
                    "episodes_with_text": int(present.sum()),
                    "episodes_without_text": int((included & ~present).sum()),
                    "total_chunks": int(self.chunks[included, pod].sum()),
                    "total_tokens_including_special_tokens": int(self.tokens[included, pod].sum())})
        return rows


def paired_delta(y, baseline, candidate, patients, *, replicates, seed):
    """같은 환자를 cluster로 재표집한 차이. Train 개발 결과의 불확실성 참고치."""
    from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
    y, a, b, ids = (np.asarray(v) for v in (y, baseline, candidate, patients))
    require(y.ndim == 1 and a.shape == b.shape == ids.shape == y.shape,
            "PAIRED_ARRAY_SHAPE_INVALID")
    require(np.isfinite(a).all() and np.isfinite(b).all(), "PAIRED_PREDICTION_INVALID")
    unique, inverse = np.unique(ids, return_inverse=True)
    if min(len(set(ids[y == c])) for c in (0, 1)) < 10:
        return {"status": "SUPPRESSED_INSUFFICIENT_CLASS_SUPPORT"}
    scorers = {"failure_auroc": roc_auc_score,
               "failure_average_precision": average_precision_score,
               "brier_score": brier_score_loss}
    differences = {name: [] for name in scorers}
    rng = np.random.default_rng(seed)
    for _ in range(replicates):
        weights = np.bincount(rng.integers(0, len(unique), len(unique)), minlength=len(unique))[inverse]
        if not all(weights[y == c].sum() > 0 for c in (0, 1)):
            continue
        for name, score in scorers.items():
            differences[name].append(float(score(y, b, sample_weight=weights) -
                                           score(y, a, sample_weight=weights)))
    if len(differences["failure_auroc"]) < replicates * 0.9:
        return {"status": "INSUFFICIENT_BOOTSTRAP_REPLICATES"}
    return {"status": "AVAILABLE", "patients": len(unique), "episodes": len(y),
            "valid_replicates": len(differences["failure_auroc"]),
            "difference_direction": "candidate_minus_matched_gru",
            "metrics": {name: {"delta": float(score(y, b) - score(y, a)),
                         "ci95": np.quantile(differences[name], [.025, .975]).tolist()}
                        for name, score in scorers.items()}}


def run_experiments(inputs, config, *, fold=None, tokenizer=None,
                    structured_factory=None, text_factory=None,
                    strict=None, features=None, stage2=None,
                    progress_callback=None, fold_runner=None,
                    checkpoint_dir=None, resume=False):
    validate_config(config)
    validate_training_identity(inputs)
    text_diagnostic = inspect_text_input(inputs)
    if progress_callback:
        progress_callback({"stage": "TEXT_INPUT_PREFLIGHT", **text_diagnostic})
    require(text_diagnostic["pod_filter"]["eligible_pod_note_rows"] > 0,
            "TEXT_INPUT_EMPTY_BEFORE_TRAINING")
    frame = aligned_registry(inputs)
    selected_folds = list(range(5)) if fold is None else [fold]
    require(all(type(k) is int and k in range(5) for k in selected_folds), "EVALUATION_FOLD_INVALID")
    store = None
    if checkpoint_dir is not None:
        if progress_callback:
            progress_callback({"stage": "CHECKPOINT_INPUT_BINDING_STARTED"})
        store = RunCheckpointStore(checkpoint_dir, config=config, selected_folds=selected_folds,
                                   input_digest=input_signature(inputs, frame), resume=resume)
        if progress_callback:
            progress_callback({"stage": "CHECKPOINT_STORE_READY", "resume": resume})
    elif resume:
        raise RunCheckpointError("RESUME_CHECKPOINT_DIRECTORY_REQUIRED")
    strict = strict or importlib.import_module("p3_stage1_logistic_strict")
    features = features or importlib.import_module("p3_stage2_feature_contract_v3_1")
    stage2 = stage2 or importlib.import_module("p3_stage2_structured_dynamic_development_v3_1")
    enc = config["encoder"]
    if tokenizer is None:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(enc["model_name"], revision=enc["revision"],
            local_files_only=True, trust_remote_code=False)
    provider = CoverageProvider(DailyNoteTokenizer(inputs.episodes, inputs.notes, tokenizer,
        max_length=enc["max_length"], cache_episodes=enc["cache_episodes"]), inputs.episodes)
    # 먼저 CPU에서 실제 토큰 존재를 점검한다. BERT/GRU 생성이나 학습 전에 수행.
    # 개별 결측 episode는 유지하며 전체 또는 학습 partition의 텍스트 0건만 차단한다.
    if progress_callback:
        progress_callback({"stage": "TEXT_TOKENS_PREFLIGHT_STARTED"})
    for start in range(0, len(inputs.episodes), config["text_training"]["batch_size"]):
        provider(np.arange(start, min(start + config["text_training"]["batch_size"], len(inputs.episodes))))
    require(provider.chunks.sum() > 0, "TEXT_TOKENS_EMPTY_BEFORE_TRAINING")
    groups = np.asarray([e.surgery_group for e in inputs.episodes])
    patients = np.asarray([e.patient for e in inputs.episodes])
    folds = np.asarray([e.inner_fold for e in inputs.episodes])
    y = 1 - np.asarray([e.canonical_label for e in inputs.episodes], dtype=np.int64)
    cutoffs = np.asarray([GROUP_CUTOFFS[g] for g in groups])
    for k in selected_folds:
        train, _, _ = partitions(folds, k)
        require(provider.chunks[train].sum() > 0, "TRAIN_PARTITION_TEXT_EMPTY_BEFORE_TRAINING")
    if progress_callback:
        progress_callback({"stage": "TEXT_TOKENS_PREFLIGHT", "status": "NONEMPTY",
                           "total_chunks": int(provider.chunks.sum()),
                           "total_tokens_including_special_tokens": int(provider.tokens.sum())})
    structured_config = Stage3ModelConfig(ablation="structured_only", **config["structured_model"])
    text_config = Stage3TransformerConfig(ablation="structured_nursing_transformer", **config["text_model"])

    def build_structured():
        return (structured_factory(structured_config) if structured_factory else
                StructuredGRUWrapper(structured_config))

    def build_text():
        if text_factory:
            return text_factory(text_config)
        return NursingOnlyTransformer(text_config, bert=load_klue_encoder(
            enc["model_name"], revision=enc["revision"], local_files_only=True))

    oof = {c: np.full((len(y), 7), np.nan) for c in COMPARISONS}
    summaries = {c: [] for c in COMPARISONS}
    completed = np.zeros(len(y), dtype=bool)
    for k in selected_folds:
        train, calibration, held = partitions(folds, k)
        saved = store.load_fold(k) if store else None
        if saved is not None:
            result = ExperimentFoldResult(saved["probabilities"], saved["summaries"])
            if progress_callback:
                progress_callback({"stage": "FOLD_CHECKPOINT_REUSED", "fold": k})
        else:
            if progress_callback:
                progress_callback({"stage": "FOLD_PREPROCESSING_STARTED", "fold": k})
            prepared = prepare_fold(frame, groups, train, strict=strict, features=features, stage2=stage2)
            checkpoint_options = ({"checkpoint_dir": store.fold_directory(k),
                                   "resume": resume, "checkpoint_context": store.binding}
                                  if store else {})
            result = (fold_runner or run_experiment_fold)(
                prepared=prepared, y=y, groups=groups, patients=patients, train_index=train,
                calibration_index=calibration, evaluation_index=held, token_provider=provider,
                structured_factory=build_structured, text_factory=build_text,
                structured_settings=TrainingSettings(**config["structured_training"]),
                text_settings=TrainingSettings(**config["text_training"]),
                fusion_settings=FusionSettings(**config["fusion_training"]),
                fold=k, stage2=stage2, progress_callback=progress_callback, runtime=config["runtime"],
                **checkpoint_options)
        require(set(result.probabilities) == set(COMPARISONS), "COMPARISON_OUTPUT_MISSING")
        common = None
        for name in COMPARISONS:
            prediction = np.asarray(result.probabilities[name])
            require(prediction.shape == (len(held), 7), "FOLD_OUTPUT_SHAPE_INVALID")
            mask = np.isfinite(prediction)
            if common is None:
                common = mask
            require(np.array_equal(mask, common), "COMPARISON_POD_POPULATION_MISMATCH")
            require(np.isfinite(prediction[np.arange(len(held)), cutoffs[held]]).all(),
                    "GROUP_CUTOFF_PREDICTION_MISSING")
            oof[name][held] = prediction
            summaries[name].append({"fold": k, "selection_fusion_fold": (k + 1) % 5,
                "base_train_episodes": len(train), "selection_fusion_episodes": len(calibration),
                "evaluation_episodes": len(held), **result.summaries[name]})
        completed[held] = True
        if store and saved is None:
            store.save_fold(k, result)
        if progress_callback:
            progress_callback({"stage": "FOLD_COMPLETE", "fold": k})
    comparisons = {}
    subset = np.flatnonzero(completed)
    for name in COMPARISONS:
        if progress_callback:
            progress_callback({"stage": "POD_METRICS_STARTED", "comparison": name})
        pred = oof[name]
        rows = aggregate_pod_metrics(inputs.episodes, y, pred, stage2=stage2)
        # 각 POD의 공통 분모를 공개하되 식별자는 저장하지 않는다.
        for row in rows:
            target = completed & ((groups == row["group"]) if row["group"] != "overall" else True)
            if row["pod"] > 4:
                target &= groups == "TG_PG"
            row["eligible_episodes"] = int(target.sum())
            row["scored_episodes"] = int((target & np.isfinite(pred[:, row["pod"]])).sum())
        comparisons[name] = {"folds": summaries[name],
            "group_cutoff_oof": stage2._metrics(y[subset], pred[subset, cutoffs[subset]]),
            "pod_metrics": rows}
    paired = []
    for group, pod in (("overall", None), ("DG_PPG", 2), ("TG_PG", 3), ("TG_PG", 4)):
        target = completed & ((groups == group) if group != "overall" else True)
        base = oof["structured_gru"][np.arange(len(y)), cutoffs] if pod is None else oof["structured_gru"][:, pod]
        target &= np.isfinite(base)
        for name in COMPARISONS[1:]:
            if progress_callback:
                progress_callback({"stage": "PAIRED_BOOTSTRAP_STARTED",
                                   "comparison": name, "group": group, "pod": pod})
            candidate = oof[name][np.arange(len(y)), cutoffs] if pod is None else oof[name][:, pod]
            paired.append({"comparison": name, "group": group, "pod": pod,
                **paired_delta(y[target], base[target], candidate[target], patients[target],
                    replicates=config["reporting"]["paired_bootstrap_replicates"], seed=config["reporting"]["seed"])})
            if progress_callback:
                progress_callback({"stage": "PAIRED_BOOTSTRAP_COMPLETE",
                                   "comparison": name, "group": group, "pod": pod})
    full = len(selected_folds) == 5
    selected = (max(COMPARISONS, key=lambda c: comparisons[c]["group_cutoff_oof"]["failure_average_precision"])
                if full else None)
    return {"status": "TRAIN_EXPERIMENTS_COMPLETE" if full else "ONE_FOLD_DIAGNOSTIC_COMPLETE",
        "architecture": "separate_gru_and_text_transformer_fusion_experiments_v1",
        "population": "2016_2023_train_only", "positive_class": "ERAS_failure",
        "design": DESIGN, "comparisons": comparisons, "paired_deltas": paired,
        "text_coverage": provider.summary(), "selected_comparison": selected,
        "text_input_diagnostic": text_diagnostic,
        "selection_metric": "pooled_inner_oof_average_precision_failure",
        "evaluation_kind": "development_comparison_not_external_validation",
        "calibration_reused_for_epoch_selection_and_fusion_fit": True,
        "historical_v1_v2_direct_comparison_valid": False,
        "reason": "historical_base_training_used_four_folds_this_suite_uses_three",
        "evaluated_folds": selected_folds, "config": config,
        "validation": "NOT_RUN", "test": "NOT_RUN", "final_refit": "NOT_RUN",
        "admission_window_summary": inputs.admission_window_summary}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Stage3 GRU·텍스트·융합 네 실험 — 연구자 실행")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", help="학습 시 필수. 집계 JSON 한 개. 기존 파일은 덮어쓰지 않음")
    parser.add_argument("--fold", type=int, choices=range(5), help="선택한 한 fold만 진단. 기본은 5개 전체")
    parser.add_argument("--encoder-batch-size", type=int,
                        help="BERT 청크 묶음 수만 덮어씀. 환자 배치·누적 횟수는 유지. 기본은 TOML 값")
    parser.add_argument("--checkpoint-dir", help="기본: output과 같은 폴더의 checkpoints")
    parser.add_argument("--resume", action="store_true", help="동일 설정·입력의 저장된 실행을 이어감")
    parser.add_argument("--text-patience", type=int, help="텍스트 AP 연속 미개선 epoch 수")
    parser.add_argument("--precision", choices=("float32", "bfloat16"), help="기본 TOML 정밀도")
    parser.add_argument("--bert-checkpointing", choices=("on", "off"),
                        help="BERT activation 재계산만 제어. 중단·재개 저장과 별개")
    parser.add_argument("--check-text-only", action="store_true",
                        help="연구자용 입력 연결 집계만 출력. tokenizer/모델/학습/파일 저장 없음")
    args = parser.parse_args(argv)
    if not args.check_text_only and args.output is None:
        parser.error("학습 실행에는 --output이 필요합니다.")
    if args.encoder_batch_size is not None and args.encoder_batch_size < 1:
        parser.error("--encoder-batch-size는 1 이상의 정수여야 합니다.")
    stage = "CONFIG"
    checkpoint_dir = None
    try:
        config = tomllib.loads(Path(args.config).read_text(encoding="utf-8"))
        if args.encoder_batch_size is not None:
            config["text_model"]["encoder_batch_size"] = args.encoder_batch_size
        if args.text_patience is not None:
            config["text_training"]["early_stopping_patience"] = args.text_patience
        if args.precision is not None:
            config["runtime"]["precision"] = args.precision
        if args.bert_checkpointing is not None:
            config["text_model"]["bert_checkpointing"] = args.bert_checkpointing == "on"
        validate_config(config)
        output = Path(args.output) if args.output is not None else None
        checkpoint_dir = (Path(args.checkpoint_dir) if args.checkpoint_dir else
                          output.parent / "checkpoints" if output is not None else None)
        if not args.check_text_only and output.exists():
            print("[stage3.experiments] status=NOT_STARTED code=OUTPUT_EXISTS")
            return 2
        if not args.check_text_only:
            print("[stage3.experiments.runtime] " + json.dumps({
                "encoder_batch_size": config["text_model"]["encoder_batch_size"],
                "text_episode_batch_size": config["text_training"]["batch_size"],
                "accumulation_steps": config["runtime"]["accumulation_steps"],
                "effective_episode_batch_size": (config["text_training"]["batch_size"] *
                                                 config["runtime"]["accumulation_steps"]),
                "precision": config["runtime"]["precision"],
                "bert_checkpointing": config["text_model"]["bert_checkpointing"],
                "text_early_stopping_patience": config["text_training"]["early_stopping_patience"],
                "structured_early_stopping_patience": config["structured_training"]["early_stopping_patience"],
                "token_cache_episodes": config["encoder"]["cache_episodes"],
                "checkpoint_dir": str(checkpoint_dir), "resume": args.resume,
            }), flush=True)
        stage = "EXISTING_TRAIN_INPUT"
        progress = make_progress_reporter()
        if not args.check_text_only:
            progress({"stage": "INPUT_LOADING_STARTED"})
        inputs = load_nursing_training_inputs(source_config(config))
        if args.check_text_only:
            stage = "CHECK_TEXT_INPUT"
            diagnostic = inspect_text_input(inputs)
            print("[stage3.text.source] " + json.dumps(diagnostic["source"], ensure_ascii=False))
            print("[stage3.text.pod] " + json.dumps(diagnostic["pod_filter"], ensure_ascii=False))
            available = diagnostic["pod_filter"]["eligible_pod_note_rows"] > 0
            status = "INPUT_AVAILABLE_TOKENIZATION_NOT_CHECKED" if available else "EMPTY_TEXT_INPUT"
            print(f"[stage3.text] status={status} tokenizer=NOT_LOADED encoder=NOT_LOADED training=NOT_RUN files_written=0")
            return 0 if available else 2
        stage = "TRAIN_EXPERIMENTS"
        report = run_experiments(inputs, config, fold=args.fold, progress_callback=progress,
                                 checkpoint_dir=checkpoint_dir, resume=args.resume)
        stage = "WRITE_AGGREGATE"
        progress({"stage": "WRITE_AGGREGATE_STARTED"})
        output.parent.mkdir(parents=True, exist_ok=True)
        if output.exists():
            raise RunCheckpointError("OUTPUT_EXISTS")
        atomic_json_save(report, output, overwrite=False)
        for name, result in report["comparisons"].items():
            print(f"[stage3.experiments] comparison={name} overall_oof=" + json.dumps(result["group_cutoff_oof"]))
            for row in result["pod_metrics"]:
                if row["clinical_priority"]:
                    print(f"[stage3.experiments.pod] comparison={name} " + json.dumps(row))
        print(f"[stage3.experiments] selected={report['selected_comparison']} output={output}")
        print(f"[stage3.experiments] status={report['status']} validation=NOT_RUN test=NOT_RUN")
        return 0
    except KeyboardInterrupt:
        ready = checkpoint_dir is not None and (checkpoint_dir / "run.json").exists()
        print("[stage3.experiments] status=INTERRUPTED "
              + ("resume=LAST_COMPLETED_EPOCH next=RERUN_SAME_COMMAND_WITH_RESUME"
                 if ready else "resume=NOT_CREATED next=RERUN_SAME_COMMAND"), flush=True)
        return 130
    except Exception as exc:
        code = safe_error_code(exc)
        print(f"[stage3.experiments] status=INCOMPLETE stage={stage} code={code} "
              f"error_type={type(exc).__name__}" + safe_error_location(exc))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
