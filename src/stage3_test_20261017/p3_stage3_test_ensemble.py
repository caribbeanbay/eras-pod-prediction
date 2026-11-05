"""연구자 실행 전용: Validation과 동일한 고정 5-fold 앙상블의 2026 Test.

모델 복원·전처리 적용·확률 평균·평가는 이미 검증한 Validation helper를
그대로 재사용한다. import 시 실제 자료 접근은 없으며 모델 적합은 없다.
"""
from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
import re
import time

import numpy as np

import p3_stage3_validate_ensemble as shared


COMPARISONS = shared.COMPARISONS
FINALIZATION = shared.FINALIZATION
DEFAULT_ROOT = str(Path(__file__).resolve().parents[2])
DEFAULT_RUN_NAME = "test294_original_20261013"
DEFAULT_DATA_AS_OF = "2026-09-15"


class TestEnsembleError(ValueError):
    """환자 값 없이 고정된 오류 코드만 전달한다."""


def require(condition, code):
    if not condition:
        raise TestEnsembleError(code)


def progress_reporter():
    started = time.monotonic()
    def report(value):
        value = dict(value)
        if isinstance(value.get("stage"), str):
            value["stage"] = value["stage"].replace("VALIDATION_", "TEST_")
        print("[stage3.test.progress] " + json.dumps(
            {**value, "elapsed_seconds": round(time.monotonic() - started, 1)},
            ensure_ascii=False), flush=True)
    return report


def make_inference_binding(*, training_binding, test_digest, test_metadata,
                           run_name, data_as_of, source):
    return {"version": 1, "population": "2026_0101_0731_temporal_test",
            "finalization": FINALIZATION, "training_binding": training_binding,
            "primary": "late_logistic", "test_digest": test_digest,
            "test_metadata": test_metadata, "run_name": run_name,
            "data_as_of": data_as_of, "inference_source": source}


def protect_output_location(output, *, checkpoint_dir, training_report, root):
    """Test 산출물을 기존 학습·Validation 산출물 폴더와 섞지 않는다."""
    protected = (checkpoint_dir, training_report.parent,
                 root / "outputs/stage3_validation_20261017")
    for directory in protected:
        require(output.parent != directory and directory not in output.parents,
                "TEST_OUTPUT_INSIDE_EXISTING_ARTIFACTS")


def validate_resume_state(state, binding, episode_count):
    """완료된 fold만 재사용하며 부분/변경된 예측은 허용하지 않는다."""
    require(isinstance(state, dict) and state.get("binding") == binding,
            "TEST_RESUME_BINDING_CHANGED")
    complete, selections = state.get("fold_predictions"), state.get("selected_epochs")
    require(isinstance(complete, dict) and all(type(k) is int for k in complete)
            and set(complete).issubset(range(5)), "TEST_RESUME_FOLDS_INVALID")
    require(isinstance(selections, list) and all(isinstance(s, dict) for s in selections),
            "TEST_RESUME_SELECTIONS_INVALID")
    selection_folds = [s.get("fold") for s in selections]
    require(all(type(k) is int for k in selection_folds)
            and len(set(selection_folds)) == len(selection_folds)
            and set(selection_folds) == set(complete), "TEST_RESUME_SELECTIONS_INVALID")
    for predictions in complete.values():
        # 기존 확률·POD mask 검사를 그대로 사용한다. 실제 평균은 다섯 fold 완료 후 한 번만 수행.
        checked = shared.equal_probability_mean({k: predictions for k in range(5)})
        require(all(v.shape == (episode_count, 7) for v in checked.values()),
                "TEST_RESUME_PREDICTION_SHAPE_INVALID")
    return complete, selections


def build_result(metrics, *, selected_epochs, admission_summary, diagnosis, test_metadata):
    return {**metrics, "status": "STAGE3_TEMPORAL_TEST_COMPLETE",
            "population": "2026_0101_0731_temporal_test", "positive_class": "ERAS_failure",
            "primary_comparison": "late_logistic", "finalization": FINALIZATION,
            "ensemble_members": 5, "fold_weights": [0.2] * 5,
            "selected_epochs": sorted(selected_epochs, key=lambda x: x["fold"]),
            "training": "NOT_RUN", "retuning": False, "validation": "NOT_RUN",
            "test_2026": "COMPLETE", "calibration_refit": False,
            "oof_is_single_held_fold_not_final_ensemble": True,
            "admission_window_summary": admission_summary,
            "text_input_summary": diagnosis, "test_metadata": test_metadata}


def print_summary(result, output):
    print("[stage3.test] output=" + str(output), flush=True)
    for name, value in result.get("comparisons", {}).items():
        print("[stage3.test] comparison=" + name + " overall=" + json.dumps(
            value["group_cutoff_performance"]["overall"], ensure_ascii=False), flush=True)
        for row in value["pod_metrics"]:
            if row.get("clinical_priority"):
                print("[stage3.test.pod] comparison=" + name + " "
                      + json.dumps(row, ensure_ascii=False), flush=True)
    for row in result.get("paired_deltas", []):
        print("[stage3.test.delta] " + json.dumps(row, ensure_ascii=False), flush=True)
    print("[stage3.test] status=STAGE3_TEMPORAL_TEST_COMPLETE training=NOT_RUN validation=NOT_RUN", flush=True)


def run_test(args, *, progress):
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
    from p3_stage3_test_source import load_test_inputs
    import p3_stage3_validation_metrics as metrics_module
    import p3_stage3_validation_source as source_module
    import p3_stage3_test_source as test_source_module

    output = Path(args.output).resolve()
    require(not output.exists(), "TEST_OUTPUT_ALREADY_EXISTS")
    checkpoint_dir = Path(args.checkpoint_dir).resolve()
    protect_output_location(output, checkpoint_dir=checkpoint_dir,
        training_report=Path(args.training_report).resolve(), root=Path(args.root).resolve())
    manifest = shared._read_json(checkpoint_dir / "run.json")
    report = shared._read_json(args.training_report)
    shared.validate_training_report(report, manifest)
    config = manifest["config"]
    validate_config(config)
    progress({"stage": "LOAD_ORIGINAL_TRAIN_FOR_PREPROCESSING_BINDING", "model_training": "NOT_RUN"})
    train_inputs = load_nursing_training_inputs(source_config(config))
    train_frame = aligned_registry(train_inputs)
    store = RunCheckpointStore(checkpoint_dir, config=config, selected_folds=list(range(5)),
        input_digest=input_signature(train_inputs, train_frame), resume=True)
    try:
        train_groups = np.asarray([e.surgery_group for e in train_inputs.episodes])
        folds = np.asarray([e.inner_fold for e in train_inputs.episodes])
        train_patients = {e.patient for e in train_inputs.episodes}
        train_inputs.notes = []
        strict = importlib.import_module("p3_stage1_logistic_strict")
        features = importlib.import_module("p3_stage2_feature_contract_v3_1")
        stage2 = importlib.import_module("p3_stage2_structured_dynamic_development_v3_1")
        temporal = importlib.import_module("p3_stage2_structured_dynamic_temporal_validation_v3_1")
        progress({"stage": "LOAD_EXISTING_2026_TEST", "run_name": args.run_name})
        test_inputs = load_test_inputs(config, root=args.root, run_name=args.run_name,
            data_as_of=args.data_as_of, strict=strict, stage2=stage2, temporal=temporal, features=features)
        require(not train_patients.intersection(e.patient for e in test_inputs.episodes),
                "TRAIN_TEST_PATIENT_OVERLAP")
        test_groups = np.asarray([e.surgery_group for e in test_inputs.episodes])
        diagnosis = diagnose_daily_note_input(test_inputs.episodes, test_inputs.notes)
        require(diagnosis["eligible_pod_note_rows"] > 0, "TEST_TEXT_INPUT_EMPTY")
        progress({"stage": "TEST_INPUT_READY", "episodes": len(test_inputs.episodes),
                  "episodes_with_text": diagnosis["episodes_with_eligible_pod_text"]})
        # 기존 Validation helper까지 결속해 중단 후 코드·입력 변경을 묵시적으로 섞지 않는다.
        source_paths = [Path(__file__), Path(__file__).with_name("run.py"),
                        Path(test_source_module.__file__), Path(shared.__file__),
                        Path(metrics_module.__file__), Path(source_module.__file__)]
        source = {p.name: p.read_text(encoding="utf-8") for p in source_paths}
        binding = make_inference_binding(training_binding=store.binding,
            test_digest=input_signature(test_inputs, test_inputs.registry),
            test_metadata=test_inputs.test_metadata, run_name=args.run_name,
            data_as_of=args.data_as_of, source=source)
        state_path = output.parent / "inference_state.pt"
        complete, selections = {}, []
        if args.resume:
            require(state_path.exists(), "TEST_RESUME_STATE_MISSING")
            complete, selections = validate_resume_state(
                load_checkpoint_payload(state_path), binding, len(test_inputs.episodes))
        else:
            require(not state_path.exists(), "TEST_STATE_EXISTS_USE_RESUME")
        output.parent.mkdir(parents=True, exist_ok=True)
        if not args.resume:
            atomic_torch_save({"binding": binding, "fold_predictions": complete,
                               "selected_epochs": selections}, state_path)
        pending = [k for k in range(5) if k not in complete]
        if pending:
            device = torch.device("cuda" if config["text_training"]["require_cuda"] else "cpu")
            require(device.type != "cuda" or torch.cuda.is_available(), "CUDA_REQUIRED")
            if device.type == "cuda":
                expected = config["text_training"]["expected_device_contains"]
                require(expected in torch.cuda.get_device_name(device), "TRAIN_GPU_POLICY_MISMATCH")
            stage2._set_determinism(config["text_training"]["seed"], torch)
            enc = config["encoder"]
            progress({"stage": "LOAD_LOCAL_TOKENIZER", "pending_folds": len(pending)})
            tokenizer = AutoTokenizer.from_pretrained(enc["model_name"], revision=enc["revision"],
                local_files_only=True, trust_remote_code=False)
            provider = CoverageProvider(DailyNoteTokenizer(test_inputs.episodes, test_inputs.notes,
                tokenizer, max_length=enc["max_length"], cache_episodes=enc["cache_episodes"]), test_inputs.episodes)
        for k in range(5):
            if k in complete:
                progress({"stage": "TEST_FOLD_REUSED", "fold": k})
                continue
            require(store.load_fold(k) is not None, "TRAIN_FOLD_NOT_COMPLETE")
            train, calibration, held = partitions(folds, k)
            progress({"stage": "RESTORE_TRAIN_PREPROCESSING", "fold": k})
            prepared_train, prepared_test = shared.transform_validation(
                train_frame, train_groups, test_inputs.registry, test_groups, train,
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
                phase_context = shared.phase_binding(phase, k, config, store.binding, train, calibration,
                    held, prepared_train, binding_factory=training_binding,
                    settings_factory=TrainingSettings, fusion_settings_factory=FusionSettings, model=model)
                payload = load_checkpoint_payload(store.fold_directory(k) / (phase + ".pt"))
                best_epoch = shared.restore_completed_model(model, payload, phase_context, phase=phase)
                del payload
                if best_epoch is not None:
                    epochs[phase] = best_epoch
                model.to(device)
            progress({"stage": "FROZEN_MODELS_READY", **epochs})
            complete[k] = shared.predict_fold(prepared_test, test_groups, structured_model=structured,
                text_model=text, head=head, token_provider=provider, extract=_extract, device=device,
                structured_batch_size=config["structured_training"]["batch_size"],
                text_batch_size=config["text_training"]["batch_size"], precision=config["runtime"]["precision"],
                progress=lambda value: progress({"fold": k, **value}), progress_every=1)
            selections.append(epochs)
            atomic_torch_save({"binding": binding, "fold_predictions": complete,
                               "selected_epochs": selections}, state_path)
            del structured, text, head, prepared_test, prepared_train
            if device.type == "cuda":
                torch.cuda.empty_cache()
            progress({"stage": "TEST_FOLD_COMPLETE", "fold": k, "checkpoint": "SAVED"})
        probabilities = shared.equal_probability_mean(complete)
        progress({"stage": "EVALUATE_FROZEN_ENSEMBLE", "retuning": False})
        labels = 1 - np.asarray([e.canonical_label for e in test_inputs.episodes], dtype=np.int64)
        metrics = metrics_module.build_validation_report(test_inputs.episodes, labels, probabilities,
            stage2=stage2, temporal=temporal, metric_backend=stage2._shared_modules()[1], progress=progress)
        result = build_result(metrics, selected_epochs=selections,
            admission_summary=test_inputs.admission_window_summary, diagnosis=diagnosis,
            test_metadata=test_inputs.test_metadata)
        atomic_json_save(result, output, overwrite=False)
        print_summary(result, output)
        return 0
    finally:
        store.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Stage3 고정 5-fold 확률 평균 Test — 연구자 실행 전용")
    parser.add_argument("--root", default=DEFAULT_ROOT)
    parser.add_argument("--run-name", default=DEFAULT_RUN_NAME)
    parser.add_argument("--data-as-of", default=DEFAULT_DATA_AS_OF)
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--training-report", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    try:
        return run_test(args, progress=progress_reporter())
    except KeyboardInterrupt:
        ready = (Path(args.output).absolute().parent / "inference_state.pt").exists()
        print("[stage3.test] status=INTERRUPTED "
              + ("resume=LAST_COMPLETED_FOLD next=RERUN_WITH_RESUME" if ready
                 else "resume=NOT_CREATED next=RERUN_SAME_COMMAND"), flush=True)
        return 130
    except Exception as exc:
        known = {"TestEnsembleError", "TestSourceError", "ValidationError", "ValidationSourceError",
                 "ExistingTrainSourceError", "PreparationBlocked", "RunCheckpointError",
                 "CheckpointContractError", "TrainingContractError", "ValidationMetricsError",
                 "Stage2TemporalBlocked", "AdmissionWindowError", "ContractError"}
        code = str(exc) if type(exc).__name__ in known and re.fullmatch(r"[A-Z][A-Z0-9_]{1,100}", str(exc)) else "UNEXPECTED_ERROR"
        code = code.replace("VALIDATION_", "TEST_")
        if type(exc).__name__ == "OutOfMemoryError":
            code = "MEMORY_EXHAUSTED"
        location = ""
        trace = exc.__traceback__
        while trace:
            path = Path(trace.tb_frame.f_code.co_filename)
            if path.name.startswith("p3_stage3_") and path.suffix == ".py":
                location = " source=" + path.name + " line=" + str(trace.tb_lineno)
            trace = trace.tb_next
        print(f"[stage3.test] status=INCOMPLETE code={code} error_type={type(exc).__name__}{location}", flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
