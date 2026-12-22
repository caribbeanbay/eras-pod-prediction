"""C 한 단계만 실행한다. 단계 경계와 공개 완료 신호는 pipeline.py가 관리한다."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from c_only.inputs import c_provider
from c_only.pipeline import METRICS, RULE, STAGES, bind, lock_path, publish, read, require, safe_error
from catalog import load_final
from evaluation_contract import baseline_grid, checkpoint_digest, pod_mask, reference_folds, save_predictions
import train
from validation import LANDMARKS, ensemble


def development(directory, plan, config, manifest, dev, frame, rules, progress):
    import numpy as np
    import torch
    import p3_stage1_logistic_strict as strict
    import p3_stage2_feature_contract_v3_1 as features
    import p3_stage2_structured_dynamic_development_v3_1 as stage2
    from p3_stage3_fusion_experiments import partitions, prepare_fold
    from p3_stage3_gru_klue_training import TrainingSettings
    from p3_stage3_transformer_development import fit_transformer_fold
    from p3_stage3_training_checkpoint import atomic_torch_save

    docs = train.load_documents(dev, config, rules)
    digest = docs.digest()
    if plan["review_binding"]:
        require(plan["review_binding"] == [plan["approval_digest"], manifest["input_digest"], digest],
                "REVIEWED_DOCUMENTS_CHANGED")
    binding = dict(protocol=plan["protocol"], c_source=plan["code"], run=plan["run"],
                   nursing="historical_daily_text", physician_clock_features=False, documents=digest,
                   approved=plan["approval_digest"], development=manifest["input_digest"],
                   baseline_source=manifest["source_digest"], packages=plan["packages"],
                   config_sha256=sha256(json.dumps(config, sort_keys=True).encode()).hexdigest())
    bind(directory/"development_binding.json", binding)
    folder = directory/"train"
    folder.mkdir(exist_ok=True)
    if (folder/"complete.json").is_file():
        return
    provider = c_provider(docs)
    del docs
    folds = np.asarray([e.inner_fold for e in dev.episodes])
    groups = np.asarray([e.surgery_group for e in dev.episodes])
    patients = np.asarray([e.patient for e in dev.episodes])
    labels = 1 - np.asarray([e.canonical_label for e in dev.episodes], dtype=int)
    require(config["experiment"]["base_epoch_selection"] == RULE and train.CUTOFFS == {"DG_PPG":4,"TG_PG":6},
            "EPOCH_SELECTION_CHANGED")
    epochs, weights = [], []
    for k in range(5):
        progress("FOLD", fold=k)
        fit, cal, held = partitions(folds, k)
        parts = [set(patients[ix]) for ix in (fit, cal, held)]
        require(all(parts[i].isdisjoint(parts[j]) for i,j in ((0,1),(0,2),(1,2))), "PATIENT_FOLD_OVERLAP")
        fold_dir = folder/f"fold_{k}"
        fold_dir.mkdir(exist_ok=True)
        best, epoch_file = fold_dir/"best.pt", fold_dir/"epoch.pt"
        if best.is_file():
            state = torch.load(best, map_location="cpu", weights_only=True)
            require(state["binding"] == binding and state["fold"] == k and state["state_dict"], "WRONG_BEST_FOLD")
            epoch = state["epoch"]
            del state
        else:
            prepared = prepare_fold(frame, groups, fit, strict=strict, features=features, stage2=stage2)
            def epoch_progress(info):
                if "epoch" in info:
                    progress("EPOCH", fold=k, epoch=int(info["epoch"]))
            result = fit_transformer_fold(prepared=prepared, labels_failure=labels, groups=groups,
                patient_ids=patients, train_index=fit, validation_index=cal, token_provider=provider,
                model_factory=lambda: train.build_model(config), settings=TrainingSettings(**config["text_training"]),
                fold=k, stage2=stage2, checkpoint_path=epoch_file, checkpoint_context=binding,
                resume=epoch_file.is_file(), progress_callback=epoch_progress, **config["runtime"])
            epoch = int(result.best_epoch)
            atomic_torch_save(dict(binding=binding, fold=k, epoch=epoch, state_dict=result.best_state), best)
            del result, prepared
        require(type(epoch) is int and epoch >= 1, "BEST_EPOCH_MISSING")
        epochs.append(epoch)
        weights.append(checkpoint_digest(best))
        progress("FOLD_COMPLETE", fold=k, epoch=epoch)
    publish(folder/"complete.json", dict(status="TRAIN_COMPLETE", code=plan["code"], run=plan["run"],
            binding=binding, folds=list(range(5)), epochs=epochs, weights=weights,
            epoch_selection=RULE, calibration_pods=train.CUTOFFS, positive_class="ERAS_failure"))


def paired_landmarks(episodes, nursing, candidate, policy, backend):
    import numpy as np

    require((policy.N_BOOTSTRAP, policy.BOOTSTRAP_SEED, policy.MIN_VALID_BOOTSTRAP, policy.MIN_CELL_COUNT)
            == (2000, 20260830, 1900, 10), "BOOTSTRAP_POLICY_CHANGED")
    labels = 1 - np.asarray([e.canonical_label for e in episodes])
    groups = np.asarray([e.surgery_group for e in episodes])
    patients = np.asarray([e.patient for e in episodes])
    require(nursing.shape == candidate.shape == (len(episodes), 7)
            and np.array_equal(np.isfinite(nursing), np.isfinite(candidate)), "PAIR_MASK_CHANGED")
    class Draws:
        # 기존 평가기의 세 확률 지표와 재표집 순서를 사용한다. CI 축약 직전의 대응 값을 받는다.
        def _single_metric(self, name, y, p):
            return backend._single_metric(name, y, p) if name in METRICS else np.nan

        def _metric_values(self, y, p):
            return {name:self._single_metric(name, y, p) for name in policy.METRIC_NAMES}

        def _ci(self, point, values, minimum):
            return point, np.asarray(values, dtype=float)

    rows, estimands = {}, {}
    for group, pod in LANDMARKS:
        name = f"{group}_POD{pod}"
        mask = (groups == group) & np.isfinite(nursing[:, pod])
        if min(len(set(patients[mask & (labels == y)])) for y in (0, 1)) < policy.MIN_CELL_COUNT:
            rows[name] = {"status":"SUPPRESSED"}
            continue
        for model, scores in (("A",nursing), ("C",candidate)):
            estimands[name,model] = {"mask":mask, "probability":scores[:,pod]}
    if not estimands:
        return rows
    draws = policy.patient_cluster_bootstrap_suite(labels, patients, estimands, temporal=Draws(),
            replicates=policy.N_BOOTSTRAP, seed=policy.BOOTSTRAP_SEED, minimum_valid=policy.MIN_VALID_BOOTSTRAP)
    for group, pod in LANDMARKS:
        name = f"{group}_POD{pod}"
        if name in rows:
            continue
        row = {"status":"AVAILABLE", "A":{}, "C":{}, "C_minus_A":{}}
        for metric in sorted(METRICS):
            a, a_samples = draws[name,"A"][metric]
            c, c_samples = draws[name,"C"][metric]
            for model, point, samples in (("A",a,a_samples), ("C",c,c_samples), ("C_minus_A",c-a,c_samples-a_samples)):
                ci = backend._ci(point, samples, policy.MIN_VALID_BOOTSTRAP)
                row[model][metric] = dict(estimate=ci["point_estimate"], lower_95=ci["lower_95"],
                                         upper_95=ci["upper_95"], ci_status=ci["ci_status"])
        rows[name] = row
    return rows


def temporal_evaluation(directory, stage, plan, config, manifest, dev_episodes, frame, rules, progress):
    import numpy as np
    import torch
    import p3_stage1_logistic_strict as strict
    import p3_stage2_feature_contract_v3_1 as features
    import p3_stage2_structured_dynamic_development_v3_1 as stage2
    import p3_stage2_structured_dynamic_temporal_validation_v3_1 as temporal
    from p3_stage3_fusion_experiments import partitions, prepare_fold
    from p3_stage3_validate_ensemble import transform_validation, FINALIZATION
    from p3_stage3_training_checkpoint import atomic_torch_save, load_checkpoint_payload
    from p3_stage3_run_checkpoint import input_signature

    training = read(directory/"train"/"complete.json")
    locked = training["binding"]
    require(locked["development"] == manifest["input_digest"] and locked["baseline_source"] == manifest["source_digest"]
            and locked["approved"] == plan["approval_digest"] and locked["c_source"] == plan["code"]
            and locked["config_sha256"] == sha256(json.dumps(config,sort_keys=True).encode()).hexdigest(),
            "TRAIN_EVALUATION_CONFIGURATION_CHANGED")
    reference_path = Path(plan[stage])
    require(reference_path.is_file(), "SAVED_A_" + stage.upper() + "_PREDICTIONS_MISSING")
    reference = load_checkpoint_payload(reference_path)
    historical = reference["binding"]
    require(historical.get("version") == 1 and historical["finalization"] == FINALIZATION
            and historical["training_binding"] == manifest and stage+"_digest" in historical,
            "HISTORICAL_RUN_MISMATCH")
    selections = sorted(reference["selected_epochs"], key=lambda r:r["fold"])
    require([r["fold"] for r in selections] == list(range(5)), "INCOMPLETE_HISTORICAL_FOLDS")
    a_epochs = [r["nursing_transformer"] for r in selections]
    require(all(type(e) is int and e > 0 for e in a_epochs), "INVALID_NURSING_EPOCHS")
    if stage == "test":
        prior = read(directory/"validation"/"aggregate.json")
        require(prior["binding"]["training_sha256"] == checkpoint_digest(directory/"train"/"complete.json")
                and prior["binding"]["A_epochs"] == a_epochs, "VALIDATION_LOCK_CHANGED")
        from p3_stage3_test_source import load_test_inputs
        inputs = load_test_inputs(config, root=Path(plan["root"]), run_name=historical["run_name"],
            data_as_of=historical["data_as_of"], strict=strict, stage2=stage2, temporal=temporal, features=features)
        count, start, end = 256, "2026-01-01", "2026-07-31"
    else:
        from p3_stage3_validation_source import load_validation_inputs
        inputs = load_validation_inputs(config, strict=strict, stage2=stage2, temporal=temporal, features=features)
        count, start, end = 941, "2024-01-01", "2025-12-31"
    episodes = inputs.episodes
    keys = [e.key for e in episodes]
    require(len(keys) == len(set(keys)) == count and keys == list(inputs.registry["episode_key"])
            and all(start <= e.surgery_date.isoformat() <= end and e.canonical_label in (0,1) for e in episodes),
            "COHORT_KEYS_OR_LABELS_CHANGED")
    require({e.patient for e in episodes}.isdisjoint(e.patient for e in dev_episodes), "COHORT_PATIENT_OVERLAP")
    identity = input_signature(inputs, inputs.registry)
    ref = reference_folds(reference, stage, inputs, manifest, identity)
    del reference, historical
    nursing = ensemble(ref)
    docs = train.load_documents(inputs, config, rules, require_any=False)
    binding = dict(training_sha256=checkpoint_digest(directory/"train"/"complete.json"), historical_input=identity,
                   documents=docs.digest(), A_epochs=a_epochs,
                   A_fold_sha256=[sha256(np.ascontiguousarray(p).tobytes()).hexdigest() for p in ref])
    bind(directory/(stage+"_binding.json"), binding)
    dest = directory/stage
    if dest.exists():
        require((dest/"aggregate.json").is_file(), "INCOMPLETE_EVALUATION_FOLDER")
        return
    provider = c_provider(docs)
    del docs
    groups = np.asarray([e.surgery_group for e in episodes])
    indices = np.arange(len(groups))
    dev_groups = np.asarray([e.surgery_group for e in dev_episodes])
    folds = np.asarray([e.inner_fold for e in dev_episodes])
    cache = directory/("."+stage+"_folds")
    cache.mkdir(exist_ok=True)
    scores = []
    for k in range(5):
        progress("APPLY_FIXED_FOLD", fold=k)
        path = cache/f"fold_{k}.pt"
        if path.is_file():
            cached = torch.load(path, map_location="cpu", weights_only=True)
            require(cached["binding"] == binding and cached["fold"] == k, "CACHED_PREDICTION_CHANGED")
            score = cached["probability"].numpy()
        else:
            fit, _, _ = partitions(folds, k)
            fitted, prepared = transform_validation(frame, dev_groups, inputs.registry, groups, fit,
                                  strict=strict, features=features, stage2=stage2, prepare_fold=prepare_fold)
            del fitted
            require(np.array_equal(pod_mask(prepared, groups, indices), np.isfinite(ref[k])), "POD_SUPPORT_CHANGED")
            best = directory/"train"/f"fold_{k}"/"best.pt"
            require(checkpoint_digest(best) == training["weights"][k], "FROZEN_WEIGHTS_CHANGED")
            state = torch.load(best, map_location="cpu", weights_only=True)
            require(state["binding"] == training["binding"] and state["fold"] == k
                    and state["epoch"] == training["epochs"][k], "WRONG_BEST_FOLD")
            model = train.build_model(config)
            model.load_state_dict(state["state_dict"], strict=True)
            del state
            score = train.predict_text_fold(model, prepared, groups, indices, provider, config)
            del model, prepared
        score = baseline_grid(score, groups)
        require(np.array_equal(np.isfinite(score), np.isfinite(ref[k])), "PAIRED_EPISODE_POD_CHANGED")
        if not path.exists():
            atomic_torch_save(dict(binding=binding, fold=k, probability=torch.from_numpy(score)), path)
        scores.append(score)
    candidate = ensemble(scores)
    progress("PAIRED_BOOTSTRAP")
    rows = paired_landmarks(episodes, nursing, candidate, temporal, stage2._shared_modules()[1])
    with tempfile.TemporaryDirectory(dir=directory) as work:
        pending = Path(work)/stage
        pending.mkdir(mode=0o700)
        archive = pending/"predictions.npz"
        save_predictions(archive, episodes, candidate, nursing)
        publish(pending/"aggregate.json", dict(status=stage.upper()+"_COMPLETE", cohort=stage,
                run=plan["run"], code=plan["code"], binding=binding, epochs=training["epochs"],
                positive_class="ERAS_failure", fold_weights=[0.2]*5, bootstrap=2000, ci="patient_cluster_percentile_95",
                difference="C_minus_A", A="stored_nursing_transformer", C="klue_nursing_and_approved_forms",
                period=[start,end], minimum_patients_per_class=10, time_basis="document_date_proxy",
                role="previously_evaluated_temporal_test" if stage=="test" else "temporal_validation",
                predictions_sha256=checkpoint_digest(archive), landmarks=rows))
        pending.rename(dest)


def run(directory, stage, progress):
    require(stage in STAGES, "UNKNOWN_STAGE")
    plan = read(directory/"plan.json")
    train.configure_runtime(Path(plan["root"]))
    rules, digest = load_final(Path(plan["approved"]))
    require(digest == plan["approval_digest"] and rules, "APPROVED_FIELDS_CHANGED")
    baseline = Path(plan["baseline"])
    require((baseline/"checkpoints"/"run.json").is_file() and (baseline/"experiments.json").is_file(),
            "BASELINE_TRAIN_MANIFEST_OR_REPORT_MISSING")
    config, manifest = train.load_baseline(Path(plan["root"]), baseline)
    progress("VERIFY_DEVELOPMENT")
    dev, frame = train.load_development(config, manifest)
    if stage == "train":
        development(directory, plan, config, manifest, dev, frame, rules, progress)
    else:
        dev_episodes = dev.episodes
        del dev
        temporal_evaluation(directory, stage, plan, config, manifest, dev_episodes, frame, rules, progress)


def main(directory, stage):
    # 라이브러리의 stdout/stderr(네이티브 포함)는 감추고 사전에 정한 진행 항목만 출력한다.
    with os.fdopen(os.dup(1), "w", buffering=1) as log, open(os.devnull, "w") as quiet:
        os.dup2(quiet.fileno(), 1)
        os.dup2(quiet.fileno(), 2)
        def progress(action, **counts):
            state = dict(status="RUNNING", stage=stage, action=action, **counts)
            publish(directory/"state.json", state)
            print(json.dumps(state), file=log)
        try:
            run(directory, stage, progress)
            return 0
        except Exception as exc:
            state = read(directory/"state.json")
            state.update(status="FAILED", code=safe_error(exc))
            publish(directory/"state.json", state)
            print(json.dumps(state), file=log)
            return 2


if __name__ == "__main__":
    import fcntl
    if len(sys.argv) != 4 or not sys.argv[3].isdecimal():
        raise SystemExit("RUN_C_CONTROLLER_REQUIRED")
    lock_fd = int(sys.argv[3])
    if not os.path.samestat(os.fstat(lock_fd), lock_path(Path(sys.argv[1])).stat()):
        raise SystemExit("WRONG_RUN_LOCK")
    fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    raise SystemExit(main(Path(sys.argv[1]), sys.argv[2]))
