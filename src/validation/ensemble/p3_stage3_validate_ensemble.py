"""연구자 실행 전용: 저장된 Stage3 5-fold 모델의 시간적 Validation 추론.

원 학습 코드/체크포인트는 변경하지 않는다. import 시 실제 자료 접근은 없다.
모든 fit은 기존 Train subset의 전처리 상태 재구성에만 사용한다.
모델 학습·epoch 선택·확률 보정·Validation 기반 선택은 수행하지 않는다.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import importlib
import json
from pathlib import Path
import re
import time
from types import SimpleNamespace

import numpy as np


COMPARISONS = ("structured_gru", "nursing_transformer", "late_logistic")
GROUP_CUTOFFS = {"DG_PPG": 4, "TG_PG": 6}
FINALIZATION = "five_fold_equal_probability_mean"


class ValidationError(ValueError):
    """환자 값이 없는 고정 코드만 전달한다."""


def require(condition, code):
    if not condition:
        raise ValidationError(code)


def transform_validation(train_frame, train_groups, val_frame, val_groups, train_index,
                         *, strict, features, stage2, prepare_fold):
    """기존 fold의 3개 Train subset에만 fit한 상태로 별도 Val을 transform."""
    fitted = prepare_fold(train_frame, train_groups, train_index,
                          strict=strict, features=features, stage2=stage2)
    preop = strict.strict_numeric_features(val_frame)
    intraop = features.parse_intraoperative(val_frame)
    raw = features.build_dynamic_raw(val_frame)
    static = stage2.transform_static(preop, intraop, val_groups, fitted.static_state)
    events = features.transform_dynamic_events(raw, fitted.dynamic_state, val_groups)
    prepared = SimpleNamespace(x_static=static, event_values=events.values,
                               event_pod_indices=events.pod_indices,
                               event_lengths=events.lengths)
    return fitted, prepared


def equal_probability_mean(fold_predictions):
    """정확히 5개 모델의 확률을 평균한다. 빠진 fold/POD를 묵시적으로 제외하지 않는다."""
    require(set(fold_predictions) == set(range(5)), "FIVE_FOLDS_REQUIRED")
    result, common = {}, None
    for k in range(5):
        require(set(fold_predictions[k]) == set(COMPARISONS), "COMPARISON_SET_INVALID")
    for name in COMPARISONS:
        values = [np.asarray(fold_predictions[k][name], dtype=float) for k in range(5)]
        shape = values[0].shape
        require(len(shape) == 2 and shape[0] > 0 and shape[1] == 7,
                "PREDICTION_SHAPE_INVALID")
        mask = np.isfinite(values[0])
        for value in values:
            require(value.shape == shape and np.array_equal(np.isfinite(value), mask),
                    "FOLD_POD_MASK_CHANGED")
            require(not np.isinf(value).any() and
                    ((value[mask] >= 0) & (value[mask] <= 1)).all(),
                    "PROBABILITY_INVALID")
        if common is None:
            common = mask
        require(np.array_equal(common, mask), "COMPARISON_POD_MASK_CHANGED")
        result[name] = np.mean(np.stack(values), axis=0)
    return result


def phase_binding(phase, fold, config, run_binding, train, calibration, held,
                  prepared_train, *, binding_factory, settings_factory,
                  fusion_settings_factory, model=None):
    """기존 학습 helper로 저장 당시의 결속 정보를 동일하게 재구성한다."""
    static_shape = prepared_train.x_static.shape
    dynamic_shape = prepared_train.event_values.shape
    if phase in ("structured_gru", "nursing_transformer"):
        text = phase == "nursing_transformer"
        runtime = {"device_type": "cuda" if config["text_training"]["require_cuda"] else "cpu",
                   "text_enabled": text}
        if text:
            runtime.update(config["runtime"])
        binding = binding_factory(
            engine="transformer_calendar_pod_v1" if text else "gru_event_v1",
            settings=settings_factory(**config["text_training" if text else "structured_training"]),
            fold=fold, train_index=train, validation_index=calibration,
            array_shapes={"static": static_shape, "dynamic": dynamic_shape},
            runtime=runtime, context={"run": run_binding, "phase": phase, "fold": fold})
        require(model is not None, "MODEL_SCHEMA_REQUIRED")
        binding["model_state_schema"] = {
            key: {"shape": list(value.shape), "dtype": str(value.dtype)}
            for key, value in model.state_dict().items()}
        return binding
    require(phase == "late_logistic", "PHASE_INVALID")
    selected_count = len(calibration) + len(held)
    return binding_factory(
        engine=phase, settings=fusion_settings_factory(**config["fusion_training"]),
        fold=fold, train_index=calibration, validation_index=held,
        array_shapes={"static": static_shape, "dynamic": dynamic_shape,
                      "structured_features": (selected_count, 7,
                          config["structured_model"]["gru_hidden"] + config["structured_model"]["static_hidden_2"]),
                      "text_features": (selected_count, 7, config["text_model"]["d_model"])},
        runtime={**config["runtime"],
                 "structured_training": asdict(settings_factory(**config["structured_training"])),
                 "text_training": asdict(settings_factory(**config["text_training"]))},
        context=run_binding)


def restore_completed_model(model, payload, expected_binding, *, phase):
    """마지막 epoch 대신 선택된 best_state를 복원한다. 반환은 집계만이다."""
    require(isinstance(payload, dict) and payload.get("completed") is True,
            "TRAIN_PHASE_NOT_COMPLETE")
    require(payload.get("binding") == expected_binding, "TRAIN_PHASE_BINDING_MISMATCH")
    if phase == "late_logistic":
        state, best_epoch = payload.get("model"), None
    else:
        best_epoch = payload.get("best_epoch")
        require(type(best_epoch) is int and 1 <= best_epoch <= payload.get("last_completed_epoch", -1),
                "BEST_EPOCH_INVALID")
        state = payload.get("best_state")
    require(isinstance(state, dict) and bool(state), "TRAIN_MODEL_STATE_MISSING")
    try:
        model.load_state_dict(state, strict=True)
    except Exception:
        raise ValidationError("TRAIN_MODEL_STATE_INCOMPATIBLE") from None
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return best_epoch


def predict_fold(prepared, groups, *, structured_model, text_model, head,
                 token_provider, extract, device, structured_batch_size,
                 text_batch_size, precision, progress=None, progress_every=50):
    """기존 _extract와 두 raw logit의 결합을 사용한다. 정답 인수를 받지 않는다."""
    import torch
    arrays = (prepared.x_static, prepared.event_values, prepared.event_pod_indices,
              prepared.event_lengths)
    n = len(groups)
    require(n > 0 and len(arrays[0]) == n, "VALIDATION_ARRAY_SHAPE_INVALID")

    def extract_with_progress(model, kind, batch_size):
        pieces = {key: [] for key in ("logits", "features", "availability")}
        for start in range(0, n, batch_size):
            stop = min(n, start + batch_size)
            result = extract(model, kind=kind, arrays=arrays,
                indices=np.arange(start, stop), batch_size=batch_size, device=device,
                token_provider=token_provider,
                precision=precision if kind == "text" else "float32")
            for key in pieces:
                pieces[key].append(result[key])
            batch = start // batch_size + 1
            if progress and (batch == 1 or batch % progress_every == 0 or stop == n):
                progress({"stage": "PREDICTION_PROGRESS", "branch": kind,
                          "completed_episodes": stop, "total_episodes": n})
        return {key: np.concatenate(value, axis=0) for key, value in pieces.items()}

    structured = extract_with_progress(structured_model, "structured", structured_batch_size)
    text = extract_with_progress(text_model, "text", text_batch_size)
    cutoffs = np.asarray([GROUP_CUTOFFS[g] for g in groups])
    valid = structured["availability"] & (np.arange(7)[None, :] <= cutoffs[:, None])
    require(valid.shape == (n, 7) and valid[np.arange(n), cutoffs].all(),
            "VALIDATION_NO_UPDATE_EVENT_AT_GROUP_CUTOFF")
    require(np.isfinite(structured["logits"][valid]).all() and np.isfinite(text["logits"]).all(),
            "AVAILABLE_LOGIT_NOT_FINITE")
    base = np.stack([structured["logits"], text["logits"]], axis=-1)
    base = np.where(np.isfinite(base), base, 0).astype(np.float32)
    head.eval()
    with torch.no_grad():
        combined = head(torch.from_numpy(base).to(device))
        require(combined.shape == (n, 7) and bool(torch.isfinite(combined).all()),
                "FUSION_PREDICTION_INVALID")
        predictions = {
            "structured_gru": torch.sigmoid(torch.from_numpy(base[:, :, 0])).numpy().astype(float),
            "nursing_transformer": torch.sigmoid(torch.from_numpy(base[:, :, 1])).numpy().astype(float),
            "late_logistic": torch.sigmoid(combined).cpu().numpy().astype(float)}
    for value in predictions.values():
        value[~valid] = np.nan
    return predictions


def progress_reporter():
    started = time.monotonic()
    def report(value):
        print("[stage3.validation.progress] " + json.dumps(
            {**value, "elapsed_seconds": round(time.monotonic() - started, 1)},
            ensure_ascii=False), flush=True)
    return report


def _read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (ValueError, OSError):
        raise ValidationError("REQUIRED_JSON_UNAVAILABLE") from None


def validate_training_report(report, binding):
    require(report.get("status") == "TRAIN_EXPERIMENTS_COMPLETE"
            and report.get("evaluated_folds") == list(range(5)), "TRAIN_EXPERIMENTS_NOT_COMPLETE")
    require(report.get("selected_comparison") == "late_logistic", "TRAIN_SELECTED_MODEL_CHANGED")
    require(report.get("config") == binding.get("config"), "TRAIN_REPORT_CONFIG_MISMATCH")
    require(binding.get("folds") == list(range(5)), "TRAIN_FIVE_FOLDS_REQUIRED")


def run_validation(args, *, progress):
    """실제 자료/모델 접근은 연구자가 이 함수를 실행할 때만 일어난다."""
    import torch
    from transformers import AutoTokenizer
    from p3_stage3_fusion_experiments import (
        validate_config, source_config, load_nursing_training_inputs, aligned_registry,
        partitions, prepare_fold, CoverageProvider)
    from p3_stage3_gru_klue_model import Stage3ModelConfig, load_klue_encoder
    from p3_stage3_transformer_model import Stage3TransformerConfig
    from p3_stage3_fusion_models import StructuredGRUWrapper, NursingOnlyTransformer, LogisticFusion
    from p3_stage3_fusion_training import _extract, FusionSettings
    from p3_stage3_gru_klue_training import TrainingSettings
    from p3_stage3_training_checkpoint import load_checkpoint_payload, training_binding, atomic_torch_save
    from p3_stage3_run_checkpoint import RunCheckpointStore, input_signature, atomic_json_save
    from p3_stage3_pod_text import DailyNoteTokenizer, diagnose_daily_note_input
    from p3_stage3_validation_source import load_validation_inputs
    from p3_stage3_validation_metrics import build_validation_report

    output = Path(args.output).absolute()
    require(not output.exists(), "VALIDATION_OUTPUT_ALREADY_EXISTS")
    checkpoint_dir = Path(args.checkpoint_dir).absolute()
    require(checkpoint_dir != output.parent and checkpoint_dir not in output.parents,
            "VALIDATION_OUTPUT_INSIDE_TRAIN_CHECKPOINTS")
    manifest = _read_json(checkpoint_dir / "run.json")
    report = _read_json(args.training_report)
    validate_training_report(report, manifest)
    config = manifest["config"]
    validate_config(config)
    progress({"stage": "LOAD_ORIGINAL_TRAIN_FOR_PREPROCESSING_BINDING", "model_training": "NOT_RUN"})
    train_inputs = load_nursing_training_inputs(source_config(config))
    train_frame = aligned_registry(train_inputs)
    # 같은 입력/코드/config/version을 확인하고 원 training run의 동시 쓰기를 막는다.
    store = RunCheckpointStore(checkpoint_dir, config=config, selected_folds=list(range(5)),
        input_digest=input_signature(train_inputs, train_frame), resume=True)
    try:
        train_groups = np.asarray([e.surgery_group for e in train_inputs.episodes])
        folds = np.asarray([e.inner_fold for e in train_inputs.episodes])
        train_patients = {e.patient for e in train_inputs.episodes}
        train_inputs.notes = []  # Train text는 무결성 대조 후 해제하며 다시 인코딩하지 않는다.
        strict = importlib.import_module("p3_stage1_logistic_strict")
        features = importlib.import_module("p3_stage2_feature_contract_v3_1")
        stage2 = importlib.import_module("p3_stage2_structured_dynamic_development_v3_1")
        temporal = importlib.import_module("p3_stage2_structured_dynamic_temporal_validation_v3_1")
        progress({"stage": "LOAD_EXISTING_TEMPORAL_VALIDATION"})
        val_inputs = load_validation_inputs(config, strict=strict, stage2=stage2,
                                            temporal=temporal, features=features)
        require(not train_patients.intersection(e.patient for e in val_inputs.episodes),
                "TRAIN_VALIDATION_PATIENT_OVERLAP")
        val_groups = np.asarray([e.surgery_group for e in val_inputs.episodes])
        diagnosis = diagnose_daily_note_input(val_inputs.episodes, val_inputs.notes)
        require(diagnosis["eligible_pod_note_rows"] > 0, "VALIDATION_TEXT_INPUT_EMPTY")
        progress({"stage": "VALIDATION_INPUT_READY", "episodes": len(val_inputs.episodes),
                  "episodes_with_text": diagnosis["episodes_with_eligible_pod_text"]})
        # 검증 자체의 재개에만 사용하며 원 Train checkpoint의 binding은 바꾸지 않는다.
        own_source = {name: (Path(__file__).parent / name).read_text(encoding="utf-8")
                      for name in ("p3_stage3_validate_ensemble.py", "p3_stage3_validation_source.py",
                                   "p3_stage3_validation_metrics.py")}
        inference_binding = {"version": 1, "finalization": FINALIZATION,
            "training_binding": store.binding, "primary": "late_logistic",
            "validation_digest": input_signature(val_inputs, val_inputs.registry),
            "inference_source": own_source}
        state_path = output.parent / "inference_state.pt"
        complete, selections = {}, []
        if args.resume:
            require(state_path.exists(), "VALIDATION_RESUME_STATE_MISSING")
            state = load_checkpoint_payload(state_path)
            require(state.get("binding") == inference_binding, "VALIDATION_RESUME_BINDING_CHANGED")
            complete, selections = state["fold_predictions"], state["selected_epochs"]
            require(set(complete).issubset(set(range(5))), "VALIDATION_RESUME_FOLDS_INVALID")
        else:
            require(not state_path.exists(), "VALIDATION_STATE_EXISTS_USE_RESUME")
        output.parent.mkdir(parents=True, exist_ok=True)
        if not args.resume:
            atomic_torch_save({"binding": inference_binding, "fold_predictions": complete,
                               "selected_epochs": selections}, state_path)
        device = torch.device("cuda" if config["text_training"]["require_cuda"] else "cpu")
        require(device.type != "cuda" or torch.cuda.is_available(), "CUDA_REQUIRED")
        if device.type == "cuda":
            expected = config["text_training"]["expected_device_contains"]
            require(expected in torch.cuda.get_device_name(device), "TRAIN_GPU_POLICY_MISMATCH")
        stage2._set_determinism(config["text_training"]["seed"], torch)
        enc = config["encoder"]
        tokenizer = AutoTokenizer.from_pretrained(enc["model_name"], revision=enc["revision"],
            local_files_only=True, trust_remote_code=False)
        provider = CoverageProvider(DailyNoteTokenizer(val_inputs.episodes, val_inputs.notes,
            tokenizer, max_length=enc["max_length"], cache_episodes=enc["cache_episodes"]), val_inputs.episodes)
        for k in range(5):
            if k in complete:
                progress({"stage": "VALIDATION_FOLD_REUSED", "fold": k})
                continue
            require(store.load_fold(k) is not None, "TRAIN_FOLD_NOT_COMPLETE")
            train, calibration, held = partitions(folds, k)
            progress({"stage": "RESTORE_TRAIN_PREPROCESSING", "fold": k})
            prepared_train, prepared_val = transform_validation(
                train_frame, train_groups, val_inputs.registry, val_groups, train,
                strict=strict, features=features, stage2=stage2, prepare_fold=prepare_fold)
            structured = StructuredGRUWrapper(Stage3ModelConfig(
                ablation="structured_only", **config["structured_model"]))
            text = NursingOnlyTransformer(Stage3TransformerConfig(
                ablation="structured_nursing_transformer", **config["text_model"]),
                bert=load_klue_encoder(enc["model_name"], revision=enc["revision"], local_files_only=True))
            head = LogisticFusion()
            epochs = {"fold": k}
            for phase, model in (("structured_gru", structured), ("nursing_transformer", text),
                                 ("late_logistic", head)):
                binding = phase_binding(phase, k, config, store.binding, train, calibration,
                    held, prepared_train, binding_factory=training_binding,
                    settings_factory=TrainingSettings, fusion_settings_factory=FusionSettings, model=model)
                payload = load_checkpoint_payload(store.fold_directory(k) / (phase + ".pt"))
                best_epoch = restore_completed_model(model, payload, binding, phase=phase)
                del payload
                if best_epoch is not None:
                    epochs[phase] = best_epoch
                model.to(device)
            progress({"stage": "FROZEN_MODELS_READY", **epochs})
            current = predict_fold(prepared_val, val_groups, structured_model=structured,
                text_model=text, head=head, token_provider=provider, extract=_extract, device=device,
                structured_batch_size=config["structured_training"]["batch_size"],
                text_batch_size=config["text_training"]["batch_size"], precision=config["runtime"]["precision"],
                progress=lambda value: progress({"fold": k, **value}))
            complete[k] = current
            selections.append(epochs)
            atomic_torch_save({"binding": inference_binding, "fold_predictions": complete,
                               "selected_epochs": selections}, state_path)
            del structured, text, head, prepared_val, prepared_train
            if device.type == "cuda":
                torch.cuda.empty_cache()
            progress({"stage": "VALIDATION_FOLD_COMPLETE", "fold": k, "checkpoint": "SAVED"})
        probabilities = equal_probability_mean(complete)
        progress({"stage": "EVALUATE_FROZEN_ENSEMBLE", "retuning": False})
        labels = 1 - np.asarray([e.canonical_label for e in val_inputs.episodes], dtype=np.int64)
        metrics = build_validation_report(val_inputs.episodes, labels, probabilities,
            stage2=stage2, temporal=temporal, metric_backend=stage2._shared_modules()[1], progress=progress)
        result = {**metrics, "status": "STAGE3_TEMPORAL_VALIDATION_COMPLETE",
            "population": "2024_2025_existing_temporal_validation", "positive_class": "ERAS_failure",
            "primary_comparison": "late_logistic", "finalization": FINALIZATION,
            "ensemble_members": 5, "fold_weights": [0.2] * 5, "selected_epochs": selections,
            "training": "NOT_RUN", "retuning": False, "test_2026": "NOT_RUN",
            "oof_is_single_held_fold_not_final_ensemble": True,
            "admission_window_summary": val_inputs.admission_window_summary,
            "text_input_summary": diagnosis}
        atomic_json_save(result, output, overwrite=False)
        print("[stage3.validation] output=" + str(output), flush=True)
        for name, value in result.get("comparisons", {}).items():
            overall = value["group_cutoff_performance"]["overall"]
            print("[stage3.validation] comparison=" + name + " overall="
                  + json.dumps(overall, ensure_ascii=False), flush=True)
            for row in value["pod_metrics"]:
                if row.get("clinical_priority"):
                    print("[stage3.validation.pod] comparison=" + name + " "
                          + json.dumps(row, ensure_ascii=False), flush=True)
        for row in result.get("paired_deltas", []):
            print("[stage3.validation.delta] " + json.dumps(row, ensure_ascii=False), flush=True)
        print("[stage3.validation] status=STAGE3_TEMPORAL_VALIDATION_COMPLETE training=NOT_RUN test=NOT_RUN", flush=True)
        return 0
    finally:
        store.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Stage3 고정 5-fold 확률 평균 Validation — 연구자 실행 전용")
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--training-report", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    try:
        return run_validation(args, progress=progress_reporter())
    except KeyboardInterrupt:
        ready = (Path(args.output).absolute().parent / "inference_state.pt").exists()
        print("[stage3.validation] status=INTERRUPTED "
              + ("resume=LAST_COMPLETED_FOLD next=RERUN_WITH_RESUME" if ready
                 else "resume=NOT_CREATED next=RERUN_SAME_COMMAND"), flush=True)
        return 130
    except Exception as exc:
        # 환자정보를 포함할 수 있는 일반 예외 원문/stacktrace는 출력하지 않는다.
        known = {"ValidationError", "ValidationSourceError", "ExistingTrainSourceError", "PreparationBlocked",
                 "RunCheckpointError", "CheckpointContractError", "TrainingContractError",
                 "ValidationMetricsError", "Stage2TemporalBlocked", "AdmissionWindowError"}
        code = str(exc) if type(exc).__name__ in known and re.fullmatch(r"[A-Z][A-Z0-9_]{1,100}", str(exc)) else "UNEXPECTED_ERROR"
        if type(exc).__name__ == "OutOfMemoryError":
            code = "MEMORY_EXHAUSTED"
        location = ""
        trace = exc.__traceback__
        while trace:
            path = Path(trace.tb_frame.f_code.co_filename)
            if path.name.startswith("p3_stage3_") and path.suffix == ".py":
                location = " source=" + path.name + " line=" + str(trace.tb_lineno)
            trace = trace.tb_next
        print(f"[stage3.validation] status=INCOMPLETE code={code} error_type={type(exc).__name__}{location}", flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
