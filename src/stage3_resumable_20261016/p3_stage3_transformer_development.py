"""연구자 실행용 POD별 간호일지 중심 Transformer Train 개발 v2.

기존 Train 선택/환자별 fold/outcome/정형 전처리를 호출해 재사용한다.
import는 DB, CSV, 모델, 결과에 접근하지 않는다. Codex 검사는 합성 입력만 쓴다.
실행 산출물은 집계 JSON 한 개이며 환자별 예측/원문/토큰은 저장하지 않는다.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from copy import deepcopy
import importlib
import json
import math
from pathlib import Path
import re
import time
import tomllib
from typing import Any, Callable

import numpy as np

from p3_newdb_preparation_v3_1 import PreparationBlocked, require
from p3_stage3_gru_klue_development import (
    FIRST_NURSING_COMPARISONS, TrainingInput, aggregate_pod_metrics,
    aligned_registry, load_nursing_training_inputs, prepare_fold,
    validate_development_plan, validate_training_identity,
)
from p3_stage3_gru_klue_model import load_klue_encoder
from p3_stage3_gru_klue_training import (
    FoldResult, TrainingContractError, TrainingSettings, _check_settings, _validate_arrays,
)
from p3_stage3_pod_text import DailyNoteTokenizer
from p3_stage3_transformer_model import Stage3PODTransformer, Stage3TransformerConfig
from p3_stage3_training_checkpoint import TrainingCheckpoint, training_binding


COMPARISONS = ("structured_transformer", "structured_nursing_transformer")
GROUP_CUTOFFS = {"DG_PPG": 4, "TG_PG": 6}
TEXT_POLICY = {
    "snapshot": "same_pod_only",
    "preoperative_notes": "not_used_in_pod0_6_tokens",
    "long_text": "all_nonoverlapping_chunks_no_token_or_chunk_cap",
    "chunk_pooling": "learned_attention_with_chunk_positions",
    "prediction_grid": "each_calendar_pod_in_group_window",
    "temporal_attention": "causal_past_and_current_pod_only",
    "loss": "episode_mean_over_group_valid_calendar_pods",
}


def source_config(config: dict) -> dict:
    """기존 입력 adapter에 필요한 계약만 투영한다. 원본 설정은 수정하지 않는다."""
    source = deepcopy(config)
    source["comparison"]["comparisons"] = list(FIRST_NURSING_COMPARISONS)
    return source


def validate_v2_config(config: dict) -> None:
    require(config.get("comparison", {}).get("comparisons") == list(COMPARISONS),
            "V2_COMPARISONS_CHANGED")
    validate_development_plan(source_config(config))
    require(config.get("text_policy") == TEXT_POLICY, "V2_TEXT_POLICY_CHANGED")
    encoder = config.get("encoder", {})
    require(encoder.get("model_name") == "klue/bert-base"
            and bool(re.fullmatch(r"[0-9a-f]{40}", str(encoder.get("revision", "")))),
            "IMMUTABLE_KLUE_REVISION_REQUIRED")
    require(type(encoder.get("max_length")) is int and 4 <= encoder["max_length"] <= 512,
            "CHUNK_LENGTH_INVALID")
    require(type(encoder.get("cache_episodes")) is int and encoder["cache_episodes"] >= 0,
            "TOKEN_CACHE_SIZE_INVALID")
    _check_settings(TrainingSettings(**config["training"]))
    runtime = config.get("runtime", {})
    require(type(runtime.get("accumulation_steps")) is int and runtime["accumulation_steps"] > 0,
            "ACCUMULATION_STEPS_INVALID")
    require(runtime.get("precision") in ("float32", "bfloat16"), "PRECISION_INVALID")
    for comparison in COMPARISONS:
        Stage3TransformerConfig(ablation=comparison, **config["model"])


def fit_transformer_fold(*, prepared: Any, labels_failure: Any, groups: Any,
                         patient_ids: Any, train_index: Any, validation_index: Any,
                         token_provider: Callable | None, model_factory: Callable,
                         settings: TrainingSettings, fold: int, stage2: Any,
                         accumulation_steps: int = 1, precision: str = "float32",
                         progress_callback: Callable | None = None,
                         checkpoint_path: Path | None = None,
                         resume: bool = False,
                         checkpoint_context: dict | None = None) -> FoldResult:
    """합성 입력으로도 호출 가능한 학습. 새 fold 생성/대상 제외 없음.

    v2 손실은 각 episode의 수술군별 유효 POD 평균 후 episode 평균이다.
    GRU event 수가 아니라 매 POD 예측을 학습한다는 변경을 명시한다.
    epoch 선택은 기존 Stage3와 같이 수술군 마지막 POD의 held-fold 실패 AP다.
    checkpoint_path 지정 시 연구자 실행에서 완료 epoch 상태를 저장·복원한다.
    진행 중 epoch의 부분 업데이트는 저장하지 않는다.
    """
    import torch

    _check_settings(settings)
    if (type(fold) is not int or fold not in range(5) or type(accumulation_steps) is not int
            or accumulation_steps < 1 or precision not in ("float32", "bfloat16")):
        raise TrainingContractError("V2_RUNTIME_INVALID")
    static, dynamic, pods, lengths, y, group_array, train, held = _validate_arrays(
        prepared.x_static, prepared.event_values, prepared.event_pod_indices,
        prepared.event_lengths, labels_failure, groups, patient_ids,
        train_index, validation_index, GROUP_CUTOFFS)
    if settings.require_cuda and not torch.cuda.is_available():
        raise TrainingContractError("CUDA_REQUIRED")
    device = torch.device("cuda" if settings.require_cuda else "cpu")
    if settings.require_cuda and settings.expected_device_contains:
        if settings.expected_device_contains not in torch.cuda.get_device_name(0):
            raise TrainingContractError("CUDA_DEVICE_MISMATCH")
    if precision == "bfloat16" and (device.type != "cuda" or not torch.cuda.is_bf16_supported()):
        raise TrainingContractError("BFLOAT16_CUDA_REQUIRED")
    stage2._set_determinism(settings.seed + fold, torch)
    model = model_factory().to(device)
    bert = getattr(model, "bert", None)
    bert_ids = {id(p) for p in bert.parameters()} if bert is not None else set()
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise TrainingContractError("NO_TRAINABLE_PARAMETERS")
    groups_optimizer = []
    for params, lr in (
        ([p for p in trainable if id(p) not in bert_ids], settings.learning_rate),
        ([p for p in trainable if id(p) in bert_ids], settings.bert_learning_rate),
    ):
        if params:
            groups_optimizer.append({"params": params, "lr": lr})
    optimizer = torch.optim.Adam(groups_optimizer, weight_decay=settings.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=settings.scheduler_factor,
        patience=settings.scheduler_patience)
    cutoffs = np.asarray([GROUP_CUTOFFS[str(g)] for g in group_array], dtype=np.int64)
    generator = torch.Generator().manual_seed(settings.seed + fold)

    def autocast():
        return (torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                if precision == "bfloat16" else nullcontext())

    def forward(indices):
        text = None if token_provider is None else token_provider(indices.copy())
        if text is not None:
            if not isinstance(text, dict) or not all(isinstance(t, torch.Tensor) for t in text.values()):
                raise TrainingContractError("DAILY_TOKEN_PROVIDER_INVALID")
            # 긴 전체 토큰 배열은 CPU에 유지한다. 모델이 BERT 청크 묶음만 전송한다.
        with autocast():
            logits = model(
                torch.from_numpy(static[indices]).to(device),
                torch.from_numpy(dynamic[indices]).to(device),
                torch.from_numpy(lengths[indices]).to(device),
                torch.from_numpy(pods[indices]).to(device), text_batch=text)
        if logits.shape != (len(indices), 7) or not bool(torch.isfinite(logits).all()):
            raise TrainingContractError("MODEL_OUTPUT_INVALID")
        return logits.float()

    def predict():
        pred = np.full((len(held), 7), np.nan)
        model.eval()
        with torch.no_grad():
            for offset in range(0, len(held), settings.batch_size):
                selected = held[offset:offset + settings.batch_size]
                pred[offset:offset + len(selected)] = torch.sigmoid(forward(selected)).cpu().numpy()
        pred[np.arange(7)[None, :] > cutoffs[held, None]] = np.nan
        final = pred[np.arange(len(held)), cutoffs[held]]
        metrics = stage2._metrics(y[held], final)
        if not np.isfinite(final).all() or not all(math.isfinite(v) for v in metrics.values()):
            raise TrainingContractError("HELD_FOLD_PREDICTION_UNAVAILABLE")
        return pred, metrics

    best_state, best_metrics = None, None
    best_score, best_epoch, stale = -math.inf, 0, 0
    epoch, curve = 0, []
    checkpoint = TrainingCheckpoint(
        path=checkpoint_path, resume=resume, torch=torch, model=model,
        optimizer=optimizer, scheduler=scheduler, shuffle_generator=generator,
        binding=training_binding(
            engine="transformer_calendar_pod_v1", settings=settings, fold=fold,
            train_index=train, validation_index=held,
            array_shapes={"static": static.shape, "dynamic": dynamic.shape},
            runtime={"device_type": device.type, "text_enabled": token_provider is not None,
                     "accumulation_steps": accumulation_steps, "precision": precision},
            context=checkpoint_context))
    restored = checkpoint.restore()
    completed = False
    if restored is not None:
        epoch = restored["last_completed_epoch"]
        best_state, best_score = restored["best_state"], restored["best_score"]
        best_epoch, stale = restored["best_epoch"], restored["stale_count"]
        best_metrics, curve = restored["best_metrics"], restored["curve"]
        completed = restored["completed"]
        if progress_callback:
            progress_callback({
                "stage": "CHECKPOINT_COMPLETED_REUSED" if completed else "CHECKPOINT_RESUMED",
                "fold": fold, "epoch": epoch, "best_epoch": best_epoch,
                "next_epoch": None if completed else epoch + 1,
                "early_stopping_patience": settings.early_stopping_patience,
                "stale_epochs": stale,
            })
    else:
        checkpoint.save_initial()
    effective_batch = settings.batch_size * accumulation_steps
    for epoch in range(epoch + 1, settings.max_epochs + 1) if not completed else ():
        epoch_started = time.monotonic()
        model.train()
        order = train[torch.randperm(len(train), generator=generator).numpy()]
        for start in range(0, len(order), effective_batch):
            block = order[start:start + effective_batch]
            optimizer.zero_grad(set_to_none=True)
            for offset in range(0, len(block), settings.batch_size):
                selected = block[offset:offset + settings.batch_size]
                logits = forward(selected)
                target = torch.from_numpy(y[selected]).to(device)[:, None].expand_as(logits)
                valid = torch.arange(7, device=device)[None, :] <= torch.from_numpy(cutoffs[selected]).to(device)[:, None]
                raw = torch.nn.functional.binary_cross_entropy_with_logits(logits, target, reduction="none")
                episode_loss = (raw * valid).sum(1) / valid.sum(1)
                loss = episode_loss.sum() / len(block)
                if not bool(torch.isfinite(loss)):
                    raise TrainingContractError("TRAINING_LOSS_NONFINITE")
                loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, settings.gradient_clip_norm, error_if_nonfinite=True)
            optimizer.step()
        _, metrics = predict()
        score = metrics[settings.selection_metric]
        scheduler.step(score)
        if score > best_score + 1e-7:
            best_score, best_epoch, stale = score, epoch, 0
            best_metrics = dict(metrics)
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            stale += 1
        early_stopped = stale >= settings.early_stopping_patience
        completed = early_stopped or epoch == settings.max_epochs
        stop_reason = "EARLY_STOPPED" if early_stopped else (
            "MAX_EPOCHS_REACHED" if completed else None)
        entry = {"stage": stop_reason or "EPOCH_COMPLETE", "fold": fold,
                 "epoch": epoch, "best_epoch": best_epoch,
                 "selection_metric": settings.selection_metric,
                 "selection_score": float(score), **metrics,
                 "early_stopping_patience": settings.early_stopping_patience,
                 "stale_epochs": stale,
                 "patience_remaining": max(0, settings.early_stopping_patience - stale),
                 "epoch_duration_seconds": round(time.monotonic() - epoch_started, 3)}
        curve.append(entry)
        checkpoint.save_epoch(
            last_completed_epoch=epoch, best_state=best_state, best_score=best_score,
            best_epoch=best_epoch, stale_count=stale, curve=curve,
            completed=completed, stop_reason=stop_reason, best_metrics=best_metrics)
        if progress_callback:
            progress_callback({**entry, "checkpoint_saved": checkpoint_path is not None})
        if early_stopped:
            break
    if best_state is None or best_metrics is None:
        raise TrainingContractError("TRAINING_FAILED")
    model.load_state_dict(best_state)
    pred, metrics = predict()
    return FoldResult(pred, held.copy(), best_state, best_epoch, metrics, epoch,
                      len(held), len(train), training_curve=curve)


def run_development(inputs: TrainingInput, config: dict, *, tokenizer: Any = None,
                    model_factory: Callable | None = None, strict: Any = None,
                    features: Any = None, stage2: Any = None,
                    progress_callback: Callable | None = None) -> dict:
    """호출자가 제공한 기존 Train만 학습하며 집계 dict만 반환한다."""
    validate_v2_config(config)
    validate_training_identity(inputs)
    frame = aligned_registry(inputs)
    strict = strict or importlib.import_module("p3_stage1_logistic_strict")
    features = features or importlib.import_module("p3_stage2_feature_contract_v3_1")
    stage2 = stage2 or importlib.import_module("p3_stage2_structured_dynamic_development_v3_1")
    encoder = config["encoder"]
    if tokenizer is None:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            encoder["model_name"], revision=encoder["revision"],
            local_files_only=True, trust_remote_code=False)
    provider = DailyNoteTokenizer(inputs.episodes, inputs.notes, tokenizer,
                                  max_length=encoder["max_length"], cache_episodes=encoder["cache_episodes"])
    groups = np.array([e.surgery_group for e in inputs.episodes])
    patients = np.array([e.patient for e in inputs.episodes])
    folds = np.array([e.inner_fold for e in inputs.episodes])
    y = 1 - np.array([e.canonical_label for e in inputs.episodes], dtype=np.int64)
    settings = TrainingSettings(**config["training"])
    results = {name: {"oof": np.full((len(y), 7), np.nan), "folds": []} for name in COMPARISONS}
    for fold in range(5):
        train, held = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        prepared = prepare_fold(frame, groups, train, strict=strict, features=features, stage2=stage2)
        for comparison in COMPARISONS:
            model_config = Stage3TransformerConfig(ablation=comparison, **config["model"])

            def factory():
                if model_factory is not None:
                    return model_factory(model_config)
                bert = (load_klue_encoder(encoder["model_name"], revision=encoder["revision"], local_files_only=True)
                        if comparison == "structured_nursing_transformer" else None)
                return Stage3PODTransformer(model_config, bert=bert)

            def progress(info):
                if progress_callback:
                    progress_callback({"comparison": comparison, **info})

            fitted = fit_transformer_fold(
                prepared=prepared, labels_failure=y, groups=groups, patient_ids=patients,
                train_index=train, validation_index=held,
                token_provider=provider if comparison == "structured_nursing_transformer" else None,
                model_factory=factory, settings=settings, fold=fold, stage2=stage2,
                progress_callback=progress, **config["runtime"])
            results[comparison]["oof"][held] = fitted.dense_probability
            results[comparison]["folds"].append({"fold": fold, "best_epoch": fitted.best_epoch,
                "epochs_completed": fitted.epochs_completed, "metrics": fitted.metrics})
            del fitted
    cutoffs = np.array([GROUP_CUTOFFS[str(g)] for g in groups])
    comparisons = {}
    for name, result in results.items():
        pred = result["oof"]
        valid = np.arange(7)[None, :] <= cutoffs[:, None]
        require(np.isfinite(pred[valid]).all(), "OOF_INCOMPLETE")
        comparisons[name] = {
            "folds": result["folds"],
            "group_cutoff_oof": stage2._metrics(y, pred[np.arange(len(y)), cutoffs]),
            "pod_metrics": aggregate_pod_metrics(inputs.episodes, y, pred, stage2=stage2),
        }
    selected = max(COMPARISONS, key=lambda name: comparisons[name]["group_cutoff_oof"]["failure_average_precision"])
    return {"status": "TRAIN_INNER5_COMPLETE", "architecture": "pod_text_causal_transformer_v2",
            "population": "2016_2023_train_only", "positive_class": "ERAS_failure",
            "evaluation_kind": "inner_oof_development_selection_not_external_validation",
            "comparisons": comparisons, "selected_comparison": selected,
            "selection_metric": "pooled_inner_oof_average_precision_failure",
            "config": config, "validation": "NOT_RUN", "test": "NOT_RUN",
            "final_refit": "NOT_RUN", "version_history_verified": False,
            "admission_window_summary": inputs.admission_window_summary}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="POD별 간호일지 중심 Transformer Train 개발 v2 — 연구자 실행")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True, help="집계 JSON 한 개. 기존 산출물 덮어쓰기 금지")
    args = parser.parse_args(argv)
    stage = "CONFIG"
    try:
        config = tomllib.loads(Path(args.config).read_text(encoding="utf-8"))
        validate_v2_config(config)
        output = Path(args.output)
        if output.exists():
            print("[stage3.v2] status=NOT_STARTED code=OUTPUT_EXISTS")
            return 2
        stage = "EXISTING_TRAIN_INPUT"
        inputs = load_nursing_training_inputs(source_config(config))
        stage = "TRAIN_INNER5"

        def progress(info):
            if info["epoch"] == 1 or info["epoch"] % 5 == 0:
                print(f"[stage3.v2] comparison={info['comparison']} fold={info['fold']} "
                      f"epoch={info['epoch']} inner_ap={info['selection_score']:.6f}", flush=True)

        report = run_development(inputs, config, progress_callback=progress)
        stage = "WRITE_AGGREGATE"
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
        for name, result in report["comparisons"].items():
            print(f"[stage3.v2] comparison={name} overall_oof=" + json.dumps(result["group_cutoff_oof"]))
            for row in result["pod_metrics"]:
                if row["clinical_priority"]:
                    print("[stage3.v2.pod] comparison=" + name + " " + json.dumps(row))
        print("[stage3.v2] selected=" + report["selected_comparison"])
        print("[stage3.v2] status=TRAIN_INNER5_COMPLETE validation=NOT_RUN test=NOT_RUN")
        return 0
    except Exception as exc:
        # 환자 값이 담길 수 있는 예외 메시지/stacktrace는 출력하지 않는다.
        code = "UNEXPECTED_ERROR"
        if isinstance(exc, (PreparationBlocked, TrainingContractError, ValueError)):
            if re.fullmatch(r"[A-Z][A-Z0-9_]{1,100}", str(exc)):
                code = str(exc)
        if isinstance(exc, MemoryError) or type(exc).__name__ == "OutOfMemoryError":
            code = "MEMORY_EXHAUSTED_NO_TEXT_WAS_TRUNCATED"
        print(f"[stage3.v2] status=INCOMPLETE stage={stage} code={code} error_type={type(exc).__name__}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
