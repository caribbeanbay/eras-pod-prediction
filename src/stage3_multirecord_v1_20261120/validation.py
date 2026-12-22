"""고정한 다중 기록 Transformer의 시간적 Validation과 이미 평가한 2026 Test 추가 비교. 연구자 서버 실행 전용."""
from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
import json
import os
from pathlib import Path
import sys
import tempfile


LANDMARKS = (("DG_PPG", 2), ("TG_PG", 3), ("TG_PG", 4))


class ValidationError(ValueError):
    """서버 콘솔에 표시 가능한 고정 코드만 사용한다."""


def check(ok, code):
    if not ok:
        raise ValidationError(code)


def read_only_path(directory, name):
    path = directory / name
    check(path == path.resolve() and path.is_file(), "TRAIN_ARTIFACT_MISSING_OR_REDIRECTED")
    return path


def ensemble(probabilities):
    import numpy as np

    check(len(probabilities) == 5, "FIVE_CHECKPOINTS_REQUIRED")
    stacked = np.stack(probabilities)
    check(stacked.ndim == 3 and stacked.shape[-1] == 7, "FOLD_PREDICTION_SHAPE_INVALID")
    valid = np.isfinite(stacked)
    check(not np.isinf(stacked).any() and (valid == valid[0]).all(), "FOLD_POD_MASK_CHANGED")
    check(((stacked[valid] >= 0) & (stacked[valid] <= 1)).all(), "FOLD_PROBABILITY_INVALID")
    return stacked.astype(float).mean(axis=0)


def landmark_report(episodes, scores, temporal, backend, *, nursing=None, paired_delta=None):
    import numpy as np

    check((temporal.N_BOOTSTRAP, temporal.BOOTSTRAP_SEED, temporal.MIN_VALID_BOOTSTRAP,
           temporal.MIN_CELL_COUNT) == (2000, 20260830, 1900, 10), "METRIC_POLICY_CHANGED")
    labels = 1 - np.asarray([e.canonical_label for e in episodes])
    patients = np.asarray([e.patient for e in episodes], dtype=object)
    groups = np.asarray([e.surgery_group for e in episodes])
    check(scores.shape == (len(episodes), 7) and np.isin(labels, (0, 1)).all(),
          "VALIDATION_LABEL_OR_SCORE_SHAPE_INVALID")
    if nursing is not None:
        check(nursing.shape == scores.shape and
              np.array_equal(np.isfinite(nursing), np.isfinite(scores)), "BASELINE_POD_MASK_CHANGED")
    estimands, rows = {}, {}
    for group, pod in LANDMARKS:
        key = f"{group}_POD{pod}"
        prob = scores[:, pod]
        active = (groups == group) & np.isfinite(prob)
        support = [len(set(patients[active & (labels == label)])) for label in (0, 1)]
        if min(support) < temporal.MIN_CELL_COUNT:
            rows[key] = {"status": "SUPPRESSED"}
            continue
        estimands[key] = {"mask": active, "probability": prob}
        if nursing is not None:
            estimands[key + "_nursing"] = {"mask": active, "probability": nursing[:, pod]}
    if estimands:
        performance = temporal.patient_cluster_bootstrap_suite(
            labels, patients, estimands, temporal=backend, replicates=temporal.N_BOOTSTRAP,
            seed=temporal.BOOTSTRAP_SEED, minimum_valid=temporal.MIN_VALID_BOOTSTRAP,
        )
        check(set(performance) == set(estimands), "VALIDATION_BOOTSTRAP_OUTPUT_INVALID")
        for group, pod in LANDMARKS:
            key = f"{group}_POD{pod}"
            if key not in performance:
                continue
            rows[key] = {"status": "AVAILABLE", "performance": performance[key]}
            if nursing is not None:
                reference = performance[key + "_nursing"]
                metrics = ("failure_auroc", "failure_average_precision", "brier_score")
                rows[key]["nursing_only"] = {m: reference[m] for m in metrics}
                rows[key]["augmented_minus_nursing"] = {
                    m: performance[key][m]["point_estimate"] - reference[m]["point_estimate"]
                    for m in metrics}
                rows[key]["performance"] = {m: performance[key][m] for m in metrics}
                if paired_delta is None:
                    from p3_stage3_fusion_experiments import paired_delta
                mask = estimands[key]["mask"]
                pair = paired_delta(labels[mask], nursing[mask, pod], scores[mask, pod],
                                    patients[mask], replicates=temporal.N_BOOTSTRAP,
                                    seed=temporal.BOOTSTRAP_SEED)
                # 기존 함수의 후보-minus-참조 정의를 유지하고 두 모델 이름을 명시한다.
                rows[key]["paired_bootstrap"] = {
                    **pair, "difference_direction": "augmented_minus_nursing"}

    return rows


def publish_new_json(path, report):
    from catalog import write_private_new
    write_private_new(path, report)


def run(args, progress):
    import train
    from catalog import load_final

    project = args.root.resolve()
    reference_dir = (args.baseline_train or train.baseline_directory(project)).resolve()
    train.configure_runtime(project)
    import numpy as np
    import torch
    import p3_stage1_logistic_strict as strict
    import p3_stage2_feature_contract_v3_1 as features
    import p3_stage2_structured_dynamic_development_v3_1 as stage2
    import p3_stage2_structured_dynamic_temporal_validation_v3_1 as temporal
    from p3_stage3_fusion_experiments import partitions, prepare_fold
    from p3_stage3_validate_ensemble import transform_validation, FINALIZATION
    from p3_stage3_training_checkpoint import load_checkpoint_payload
    from p3_stage3_run_checkpoint import input_signature
    from evaluation_contract import checkpoint_digest, pod_mask, reference_folds, save_predictions

    from documents import NURSING, RECORD_TYPES, klue_input_scope
    from records import DOCUMENT_GROUPING, FAMILY_LABELS
    import record_xai

    cohort = args.cohort
    from text_estimators import FoldText, load_fold
    check(not args.xai or (args.learner, args.input_mode) == ("klue","both"), "XAI_REQUIRES_COMBINED_KLUE")
    directory = train.experiment_directory(args)
    destination = directory / cohort
    if args.xai:
        xai_path = destination / "record_type_xai.json"
        check(not xai_path.exists() and not xai_path.is_symlink(), "XAI_OUTPUT_ALREADY_EXISTS")
        evaluated = json.loads(read_only_path(directory, f"{cohort}/aggregate.json").read_text(encoding="utf-8"))
        check(evaluated["status"] == cohort.upper() + "_COMPLETE" and evaluated["cohort"] == cohort,
              "XAI_REQUIRES_COMPLETED_EVALUATION")
    else:
        check(not destination.exists() and not destination.is_symlink(), "EVALUATION_OUTPUT_ALREADY_EXISTS")
    snapshot = json.loads(read_only_path(directory, "training_complete.json").read_text(encoding="utf-8"))
    check(snapshot["status"] == "TRAIN_COMPLETE" and snapshot["model_version"] == train.MODEL_VERSION
          and snapshot["folds"] == list(range(5)), "FIVE_COMPLETED_TRAIN_FOLDS_REQUIRED")
    progress("VERIFY_TRAIN_BINDING")
    config, baseline = train.load_baseline(project, reference_dir)
    allowlist, approval_digest = load_final(args.allowlist)
    binding = snapshot["binding"]
    check(train.make_binding(baseline, approval_digest, binding["form_digest"], args.learner, args.input_mode) == binding,
          "FROZEN_CONFIGURATION_OR_ALLOWLIST_CHANGED")
    filename = "best.pt" if args.learner == "klue" else "classifier.joblib"
    hashes = [checkpoint_digest(read_only_path(directory, f"fold_{k}/{filename}")) for k in range(5)]
    check(hashes == snapshot["checkpoint_sha256"], "LOCKED_WEIGHTS_CHANGED")
    lock = {"training_binding": binding, "checkpoint_sha256": hashes,
            "selected_epochs": snapshot["selected_epochs"],
            "nursing_selected_epochs": snapshot["nursing_selected_epochs"],
            "landmarks": [list(v) for v in LANDMARKS]}
    if args.xai:
        check(evaluated["model_lock"] == lock, "XAI_MODEL_LOCK_CHANGED")
    if cohort == "test":
        prior = json.loads(read_only_path(directory, "validation/aggregate.json").read_text(encoding="utf-8"))
        check(prior["status"] == "VALIDATION_COMPLETE" and prior["model_lock"] == lock,
              "VALIDATION_AND_TEST_LOCK_MISMATCH")
    dev, frame = train.load_development(config, baseline)
    dev_groups = np.asarray([e.surgery_group for e in dev.episodes])
    folds = np.asarray([e.inner_fold for e in dev.episodes])
    dev_patients = {e.patient for e in dev.episodes}
    del dev
    progress("LOAD_LOCKED_" + cohort.upper())
    reference_state = load_checkpoint_payload(args.baseline_state)
    historical = reference_state["binding"]
    check(historical["training_binding"] == baseline and historical["finalization"] == FINALIZATION
          and historical["version"] == 1 and cohort + "_digest" in historical,
          "WRONG_HISTORICAL_EVALUATION")
    selections = sorted(reference_state["selected_epochs"], key=lambda item: item["fold"])
    check([item["fold"] for item in selections] == list(range(5)) and
          [item["nursing_transformer"] for item in selections] == lock["nursing_selected_epochs"],
          "HISTORICAL_NURSING_EPOCHS_CHANGED")
    if cohort == "test":
        from p3_stage3_test_source import load_test_inputs
        val = load_test_inputs(config, root=project, run_name=historical["run_name"],
                               data_as_of=historical["data_as_of"], strict=strict, stage2=stage2,
                               features=features, temporal=temporal)
        count, start, end = 256, "2026-01-01", "2026-07-31"
    else:
        from p3_stage3_validation_source import load_validation_inputs
        val = load_validation_inputs(config, strict=strict, stage2=stage2,
                                     features=features, temporal=temporal)
        count, start, end = 941, "2024-01-01", "2025-12-31"
    keys = [e.key for e in val.episodes]
    check(len(keys) == len(set(keys)) == count and
          all(start <= e.surgery_date.isoformat() <= end and e.canonical_label in (0, 1)
              for e in val.episodes), "EVALUATION_COHORT_CHANGED")
    check(not dev_patients.intersection(e.patient for e in val.episodes), "COHORT_PATIENT_OVERLAP")
    check(list(val.registry["episode_key"]) == keys, "EVALUATION_ORDER_CHANGED")
    cohort_digest = input_signature(val, val.registry)
    reference = reference_folds(reference_state, cohort, val, baseline, cohort_digest)
    del reference_state
    groups = np.asarray([e.surgery_group for e in val.episodes])
    coverage = {}
    documents = train.load_documents(val, config, allowlist, coverage=coverage, require_any=False)
    evaluation_inputs = {"historical_input_sha256": cohort_digest, "documents_sha256": documents.digest()}
    if args.xai:
        check(evaluated["evaluation_inputs"] == evaluation_inputs, "XAI_DOCUMENTS_CHANGED")
        path = read_only_path(directory, f"{cohort}/predictions.npz")
        check(checkpoint_digest(path) == evaluated["predictions_sha256"], "XAI_PREDICTION_ARCHIVE_CHANGED")
        saved = record_xai.evaluated_full(path, val.episodes)
        masked_folds = {family: [] for family in RECORD_TYPES}
    provider = documents.token_provider(mode=args.input_mode)
    alternate = None if args.learner == "klue" else FoldText(args.learner, provider._daily_texts, groups)
    cache = directory / ("." + cohort + ("_xai_folds" if args.xai else "_folds"))
    cache.mkdir(exist_ok=True)
    from text_estimators import save_fold
    import joblib
    cache_key = (lock, evaluation_inputs)
    indices = np.arange(len(groups))
    predictions = []
    for fold in range(5):
        progress(f"APPLY_FROZEN_FOLD_{fold}")
        cache_file = cache / f"fold_{fold}.joblib"
        if cache_file.exists():
            item = joblib.load(cache_file)
            check(item["key"] == cache_key and item["fold"] == fold, "EVAL_CACHE_CHANGED")
            check(np.array_equal(np.isfinite(item["full"]), np.isfinite(reference[fold])), "EVAL_CACHE_SUPPORT_CHANGED")
            predictions.append(item["full"])
            if args.xai:
                for family in RECORD_TYPES:
                    masked_folds[family].append(item["masked"][family])
            continue
        base_train, _, _ = partitions(folds, fold)
        fitted, prepared = transform_validation(frame, dev_groups, val.registry, groups, base_train,
                                           strict=strict, features=features, stage2=stage2,
                                           prepare_fold=prepare_fold)
        del fitted
        check(np.array_equal(pod_mask(prepared, groups, indices), np.isfinite(reference[fold])),
              "HISTORICAL_FOLD_POD_MASK_CHANGED")
        if alternate is not None:
            fitted = load_fold(read_only_path(directory, f"fold_{fold}/{filename}"), binding, fold)
            full = alternate.predict(fitted, indices, np.isfinite(reference[fold]))
            predictions.append(full)
            save_fold(cache_file, {"key":cache_key,"fold":fold,"full":full})
            continue
        state = torch.load(read_only_path(directory, f"fold_{fold}/best.pt"),
                           map_location="cpu", weights_only=True)
        check(state["model_version"] == train.MODEL_VERSION and state["fold"] == fold
              and state["binding"] == binding and state["best_epoch"] == snapshot["selected_epochs"][fold],
              "FOLD_CHECKPOINT_BINDING_CHANGED")
        model = train.build_model(config)
        model.load_state_dict(state["state_dict"], strict=True)
        del state
        predictions.append(train.predict_text_fold(model, prepared, groups, indices, provider, config))
        check(np.array_equal(np.isfinite(predictions[-1]), np.isfinite(reference[fold])),
              "HISTORICAL_FOLD_POD_MASK_CHANGED")
        if args.xai:
            for family in RECORD_TYPES:
                progress(f"MASK_{family}_FOLD_{fold}")
                variant = documents.token_provider(omit=family)
                masked = train.predict_text_fold(model, prepared, groups, indices, variant, config)
                check(np.array_equal(np.isfinite(masked), np.isfinite(predictions[-1])), "XAI_FOLD_MASK_CHANGED")
                masked_folds[family].append(masked)
                del variant
        save_fold(cache_file, {"key":cache_key,"fold":fold,"full":predictions[-1],
                               "masked": {f: values[-1] for f, values in masked_folds.items()} if args.xai else {}})
        del model, prepared
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    augmented = ensemble(predictions)
    if args.xai:
        record_xai.check_full(augmented, saved)
        masked = {family: ensemble(values) for family, values in masked_folds.items()}
        rows = record_xai.summarize(val.episodes, augmented, masked, documents.presence(provider),
                                    LANDMARKS, temporal.MIN_CELL_COUNT)
        publish_new_json(xai_path, {
            "status": "XAI_COMPLETE", "cohort": cohort, "model_version": train.MODEL_VERSION,
            "positive_class": "ERAS_failure", "difference": "full_probability_minus_masked_probability",
            "folds": 5, "fold_weights": [0.2] * 5, "mean_unit": "surgical_episode",
            "presence": "body_payload_token_in_combined_input_on_or_before_landmark_pod",
            "physician_document_grouping": DOCUMENT_GROUPING,
            "time_basis": "document_date_proxy_for_physician_forms_actual_availability_unverified",
            "record_types": {NURSING: "간호일지", **FAMILY_LABELS},
            "minimum_patients_per_outcome_class": temporal.MIN_CELL_COUNT,
            "test_role": evaluated["test_role"], "landmarks": rows,
        })
        return
    progress("BOOTSTRAP_THREE_LANDMARKS")
    nursing = ensemble(reference)
    result = landmark_report(val.episodes, augmented, temporal, stage2._shared_modules()[1], nursing=nursing)
    report = {
        "status": cohort.upper() + "_COMPLETE", "model_lock": lock, "evaluation_inputs": evaluation_inputs, "model_version": train.MODEL_VERSION,
        "cohort": cohort, "surgery_period": [start, end], "episode_count": count,
        "positive_class": "ERAS_failure", "folds": 5,
        "learner": args.learner, "input_mode": args.input_mode,
        "input_scope": alternate.report if alternate is not None else klue_input_scope(provider),
        "development_epoch_selection": snapshot["epoch_selection"],
        "development_epoch_selection_pods": train.CUTOFFS,
        "averaging": "probability", "patient_cluster_replicates": 2000,
        "form_family_coverage_internal": coverage,
        "physician_document_grouping": DOCUMENT_GROUPING,
        "form_timing": "DOCUMENT_DATE_PROXY", "actual_availability": "UNVERIFIED",
        "selection": "NOT_RUN",
        "test_role": ("ADDITIONAL_COMPARISON_ON_PREVIOUSLY_EVALUATED_TEMPORAL_TEST"
                      if cohort == "test" else "NOT_RUN"),
        "landmarks": result,
    }
    # 같은 파일시스템에서 완성된 확률·집계를 한 디렉터리로 게시한다.
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        pending = Path(tmp) / cohort
        pending.mkdir(mode=0o700)
        save_predictions(pending / "predictions.npz", val.episodes, augmented, nursing)
        report["predictions_sha256"] = checkpoint_digest(pending / "predictions.npz")
        publish_new_json(pending / "aggregate.json", report)
        pending.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=("validation", "test"), default="validation")
    parser.add_argument("--xai", action="store_true", help="완료된 같은 코호트 평가 뒤 기록 종류별 제외 실험")
    parser.add_argument("--baseline-state", required=True, type=Path,
                        help="해당 코호트의 기존 주분석 inference_state.pt (원내 읽기 전용)")
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--baseline-train", type=Path, help="학습에 사용한 동일 주분석 디렉터리")
    parser.add_argument("--allowlist", required=True, type=Path)
    from train import experiment_options
    experiment_options(parser)
    args = parser.parse_args()
    from evaluation_contract import EvaluationContractError
    from train import TrainError
    args.allowlist = args.allowlist.resolve()
    args.baseline_state = args.baseline_state.resolve()
    os.umask(0o077)
    output = sys.stdout
    prefix = f"[multirecord.{args.cohort}] "
    def progress(stage):
        print(prefix + json.dumps({"stage": stage}), file=output, flush=True)
    try:
        with open(os.devnull, "w", encoding="utf-8") as quiet, redirect_stdout(quiet), redirect_stderr(quiet):
            run(args, progress)
    except Exception as error:
        code = str(error) if isinstance(error, (ValidationError, EvaluationContractError, TrainError)) else type(error).__name__
        print(prefix + json.dumps({"status": "INCOMPLETE", "code": code}), file=output)
        return 2
    progress("XAI_COMPLETE" if args.xai else args.cohort.upper() + "_COMPLETE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
