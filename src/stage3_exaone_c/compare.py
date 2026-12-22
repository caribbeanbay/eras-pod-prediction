"""기존 C와 동일한 POD별 입력으로 EXAONE-4.0-32B-AWQ와 고정 C를 비교한다."""
import argparse
from hashlib import sha256
from importlib.metadata import version
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile

COHORTS = ("validation", "test")
LANDMARKS = ("DG_PPG_POD2", "TG_PG_POD3", "TG_PG_POD4")
METRICS = ("failure_auroc", "failure_average_precision", "brier_score")


class CheckError(ValueError):
    pass


def require(value, code):
    if not value:
        raise CheckError(code)


def safe_directory(root, group, name):
    require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,50}", name), "INVALID_RUN_NAME")
    path = root / "outputs" / group / name
    require(path.resolve() == path, "OUTPUT_PATH_REDIRECTED")
    return path


def check_episodes(episodes, archive, nursing):
    import numpy as np

    fields = {"patient": [e.patient for e in episodes], "episode_key": [e.key for e in episodes],
              "group": [e.surgery_group for e in episodes], "failure": [1-e.canonical_label for e in episodes],
              "pod": np.arange(7), "evaluable": np.isfinite(nursing)}
    require(len(fields["episode_key"]) == len(set(fields["episode_key"])), "DUPLICATE_EPISODE")
    require(all(np.array_equal(archive[k], v) for k, v in fields.items()), "REFERENCE_AXIS_CHANGED")
    require(np.array_equal(archive["nursing_probability"], nursing, equal_nan=True), "REFERENCE_NURSING_CHANGED")
    c = archive["augmented_probability"]
    require(c.shape == nursing.shape and np.array_equal(np.isfinite(c), np.isfinite(nursing))
            and not np.isinf(c).any() and ((c[np.isfinite(c)] >= 0) & (c[np.isfinite(c)] <= 1)).all(),
            "REFERENCE_C_GRID_CHANGED")
    return c


def public_rows(rows):
    require(set(rows) == set(LANDMARKS), "LANDMARK_SET_CHANGED")
    out = {}
    for landmark in LANDMARKS:
        row = rows[landmark]
        if row == {"status": "SUPPRESSED"}:
            out[landmark] = {"status": "SUPPRESSED"}
            continue
        require(row["status"] == "AVAILABLE", "UNKNOWN_DISCLOSURE")
        out[landmark] = {"status": "AVAILABLE"}
        for old, new in (("A", "C"), ("C", "EXAONE"), ("C_minus_A", "EXAONE_minus_C")):
            entry = {}
            require(set(row[old]) == set(METRICS), "METRIC_SET_CHANGED")
            for metric in METRICS:
                values = row[old][metric]
                keys = ("estimate", "lower_95", "upper_95")
                ci = values["ci_status"]
                require(isinstance(values["estimate"], (int, float)) and math.isfinite(values["estimate"]),
                        "INVALID_ESTIMATE")
                if ci == "ESTIMATED":
                    require(all(isinstance(values[k], (int, float)) and math.isfinite(values[k])
                                for k in keys[1:]) and values["lower_95"] <= values["upper_95"], "INVALID_CI")
                else:
                    require(ci == "NONESTIMABLE_INSUFFICIENT_VALID_REPLICATES" and
                            all(values[k] is None for k in keys[1:]), "INVALID_CI")
                entry[metric] = {k: values[k] for k in (*keys, "ci_status")}
            out[landmark][new] = entry
    return out


def get_days(inputs, config, rules, expected_digest, *, development):
    import train
    from c_only.inputs import c_provider

    docs = train.load_documents(inputs, config, rules, require_any=development)
    require(docs.digest() == expected_digest, "PHYSICIAN_DOCUMENTS_CHANGED")
    return c_provider(docs)._daily_texts


def benchmark_contract(path, encoder):
    """실험 전 실제 장치·체크포인트·커널이 합성 시험을 통과한 구성인지 대조한다."""
    require(path is not None and path.is_file(), "BENCHMARK_REQUIRED")
    with path.open(encoding="utf-8") as file:
        receipt = json.load(file)
    workloads = receipt.get("workloads")
    require(receipt.get("status") == "PASS" and isinstance(workloads, dict)
            and all(isinstance(workloads.get(k), dict) and workloads[k] for k in ("short", "long")),
            "BENCHMARK_NOT_PASSED")
    for name in ("short", "long"):
        summary = workloads[name]
        for key in ("tokens", "chunks", "seconds", "tokens_per_second", "peak_allocated_bytes",
                    "peak_reserved_bytes"):
            value = summary.get(key)
            require(type(value) in (int, float) and math.isfinite(value) and value > 0,
                    "BENCHMARK_MEASUREMENTS_MISSING")
    require(type(workloads["long"].get("full_chunks")) is int and workloads["long"]["full_chunks"] >= 7
            and workloads["long"]["tokens"] > workloads["short"]["tokens"], "BENCHMARK_LONG_PROBE_INVALID")
    contract = encoder.runtime_contract()
    require(contract == receipt.get("contract") and contract["encoder_sha256"]
            == sha256(Path(encoder.__file__).read_bytes()).hexdigest(), "BENCHMARK_RUNTIME_CHANGED")
    return contract


class EpisodeFeatures:
    """가중치를 고정한 누적 임베딩과 POD 지표로 에피소드당 학습 가중치 합을 1로 유지한다."""
    def __init__(self, vectors, groups):
        import numpy as np
        from form_episodes import LAST_POD

        self.vectors = vectors
        self.cutoffs = np.asarray([LAST_POD[g] for g in groups], dtype=int)
        require(self.vectors.shape[:2] == (len(self.cutoffs), 7), "EMBEDDING_GRID_CHANGED")

    def matrix(self, indices):
        import numpy as np

        durations = self.cutoffs[indices] + 1
        episode = np.repeat(indices, durations)
        pod = np.concatenate([np.arange(n) for n in durations])
        x = np.column_stack((self.vectors[episode, pod], np.eye(7, dtype=np.float32)[pod]))
        return x, episode, pod

    def fit(self, indices, labels):
        from sklearn.linear_model import LogisticRegression

        x, episode, _ = self.matrix(indices)
        model = LogisticRegression(C=1.0, solver="liblinear", max_iter=1000, random_state=17)
        model.fit(x, labels[episode], sample_weight=1.0 / (self.cutoffs[episode] + 1))
        require(list(model.classes_) == [0, 1], "FAILURE_LABEL_CHANGED")
        return model

    def predict(self, model, indices, mask):
        import numpy as np

        require(list(model.classes_) == [0, 1], "FAILURE_LABEL_CHANGED")
        x, _, pod = self.matrix(indices)
        local = np.repeat(np.arange(len(indices)), self.cutoffs[indices] + 1)
        output = np.full((len(indices), 7), np.nan)
        output[local, pod] = model.predict_proba(x)[:, 1]
        output[~mask] = np.nan
        require(np.array_equal(np.isfinite(output), mask), "TEMPORAL_MASK_CHANGED")
        return output


def embedded_features(out, cohort, days, groups, axis, encoder_factory, width, emit, block_size=16):
    """서버 내부 전용 블록. 중단된 경우 완료·검증된 블록을 재사용한다."""
    import numpy as np
    from c_only.pipeline import bind, publish, read
    from evaluation_contract import checkpoint_digest

    size = len(groups)
    require(size > 0 and len(days) == size and width > 0 and block_size > 0, "EMBEDDING_INPUT_INVALID")
    folder = out / "internal_embeddings" / cohort
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    bind(folder / "binding.json", dict(axis=axis, rows=size, width=width, block=block_size,
                                        experiment=checkpoint_digest(out / "plan.json")))
    vectors = np.empty((size, 7, width), dtype=np.float32)
    advertised = -1
    for start in range(0, size, block_size):
        stop = min(size, start + block_size)
        block = folder / f"block_{start:06d}"
        if not block.exists():
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                pending = Path(tmp) / "block"
                pending.mkdir(mode=0o700)
                value = encoder_factory().embed_days(days[start:stop])
                require(value.dtype == np.float32 and value.shape == (stop-start, 7, width)
                        and np.isfinite(value).all(), "INVALID_EXAONE_EMBEDDING")
                path = pending / "vectors.npy"
                np.save(path, value, allow_pickle=False)
                publish(pending / "complete.json", {"start":start, "stop":stop, "sha256":checkpoint_digest(path)})
                pending.rename(block)
        path = block / "vectors.npy"
        marker = read(block / "complete.json")
        require(marker == {"start":start, "stop":stop, "sha256":checkpoint_digest(path)}, "EMBEDDING_BLOCK_CHANGED")
        value = np.load(path, allow_pickle=False)
        require(value.dtype == np.float32 and value.shape == (stop-start, 7, width)
                and np.isfinite(value).all(), "INVALID_SAVED_EMBEDDING")
        vectors[start:stop] = value
        progress = 100 * stop // size
        if progress > advertised:
            emit("EMBED_" + cohort.upper(), percent=progress)
            advertised = progress
    return EpisodeFeatures(vectors, groups)


def fit_folds(out, dev, config, rules, dev_binding, experiment, emit, encoder_factory, width):
    import numpy as np
    from c_only.pipeline import bind, read
    from evaluation_contract import checkpoint_digest
    from p3_stage3_fusion_experiments import partitions
    from text_estimators import load_fold, save_fold

    training = out / "train"
    training.mkdir(exist_ok=True)
    complete = training / "complete.json"
    if complete.exists():
        previous = read(complete)
        require(previous["experiment"] == experiment and len(previous["weights"]) == 5
                and previous["weights"] == [checkpoint_digest(training/f"fold_{k}.joblib") for k in range(5)],
                "TRAIN_LOCK_CHANGED")
        return previous
    days = get_days(dev, config, rules, dev_binding["documents"], development=True)
    groups = np.asarray([e.surgery_group for e in dev.episodes])
    folds = np.asarray([e.inner_fold for e in dev.episodes])
    patients = np.asarray([e.patient for e in dev.episodes])
    y = 1 - np.asarray([e.canonical_label for e in dev.episodes], dtype=int)
    require(set(folds) == set(range(5)) and set(y) == {0, 1}, "DEVELOPMENT_AXES_CHANGED")
    emit("EMBED_DEVELOPMENT")
    backend = embedded_features(out, "development", days, groups, dev_binding["development"],
                                encoder_factory, width, emit)
    del days
    weights = []
    for k in range(5):
        fit, calibration, held = partitions(folds, k)
        sets = [set(patients[ix]) for ix in (fit, calibration, held)]
        require(all(sets[a].isdisjoint(sets[b]) for a,b in ((0,1),(0,2),(1,2))), "PATIENT_FOLD_OVERLAP")
        file = training / f"fold_{k}.joblib"
        emit("FIT_OR_REUSE_FOLD", fold=k)
        if file.exists():
            load_fold(file, experiment, k)
        else:
            fitted = backend.fit(fit, y)
            save_fold(file, {"binding": experiment, "fold": k, "fitted": fitted})
        weights.append(checkpoint_digest(file))
    record = {"experiment": experiment, "weights": weights}
    bind(complete, record)
    return record


def evaluate(out, refdir, plan, config, manifest, rules, training, cohort, emit, encoder_factory, width):
    import numpy as np
    import p3_stage1_logistic_strict as strict
    import p3_stage2_feature_contract_v3_1 as features
    import p3_stage2_structured_dynamic_development_v3_1 as stage2
    import p3_stage2_structured_dynamic_temporal_validation_v3_1 as policy
    from c_only.pipeline import publish, read, verify_stage
    from c_only.worker import paired_landmarks
    from evaluation_contract import checkpoint_digest, reference_folds
    from p3_stage3_run_checkpoint import input_signature
    from p3_stage3_training_checkpoint import load_checkpoint_payload
    from text_estimators import load_fold
    from validation import ensemble

    verify_stage(refdir, cohort, plan)
    ref_report = refdir / cohort / "aggregate.json"
    dest = out / cohort
    bound = {"training": checkpoint_digest(out/"train"/"complete.json"),
             "c_evaluation": checkpoint_digest(ref_report)}
    if dest.exists():
        done = read(dest/"complete.json")
        require(done["binding"] == bound and done["aggregate"] == checkpoint_digest(dest/"aggregate.json")
                and done["predictions"] == checkpoint_digest(dest/"predictions.npz"), "EVALUATION_LOCK_CHANGED")
        return
    historical = load_checkpoint_payload(Path(plan[cohort]))
    if cohort == "validation":
        from p3_stage3_validation_source import load_validation_inputs
        inputs = load_validation_inputs(config, strict=strict, stage2=stage2, temporal=policy, features=features)
    else:
        from p3_stage3_test_source import load_test_inputs
        h = historical["binding"]
        inputs = load_test_inputs(config, root=Path(plan["root"]), run_name=h["run_name"],
                                 data_as_of=h["data_as_of"], strict=strict, stage2=stage2,
                                 temporal=policy, features=features)
    binding = read(ref_report)["binding"]
    identity = input_signature(inputs, inputs.registry)
    require(identity == binding["historical_input"], "EVALUATION_INPUT_CHANGED")
    folds = reference_folds(historical, cohort, inputs, manifest, identity)
    del historical
    require(binding["A_fold_sha256"] == [sha256(np.ascontiguousarray(p).tobytes()).hexdigest() for p in folds],
            "EVALUATION_MASK_OR_FOLD_CHANGED")
    episodes = inputs.episodes
    with np.load(refdir/cohort/"predictions.npz", allow_pickle=False) as archive:
        c_scores = check_episodes(episodes, archive, ensemble(folds))
    days = get_days(inputs, config, rules, binding["documents"], development=False)
    emit("EMBED_" + cohort.upper())
    groups = np.asarray([e.surgery_group for e in episodes])
    backend = embedded_features(out, cohort, days, groups, dict(input=identity, documents=binding["documents"]),
                                encoder_factory, width, emit)
    del days
    indices = np.arange(len(episodes))
    candidate_scores = []
    for k in range(5):
        file = out / "train" / f"fold_{k}.joblib"
        require(checkpoint_digest(file) == training["weights"][k], "EXAONE_HEAD_CHANGED")
        fitted = load_fold(file, training["experiment"], k)
        candidate_scores.append(backend.predict(fitted, indices, np.isfinite(folds[k])))
    exaone = ensemble(candidate_scores)
    emit("PAIRED_BOOTSTRAP_" + cohort.upper())
    rows = public_rows(paired_landmarks(episodes, c_scores, exaone, policy, stage2._shared_modules()[1]))
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        pending = Path(tmp) / cohort
        pending.mkdir(mode=0o700)
        # 행별 파일은 서버에만 보존한다. 참조 C 파일의 해시와 행 순서로 원래 축에 결속한다.
        np.savez_compressed(pending/"predictions.npz", exaone_probability=exaone)
        publish(pending/"aggregate.json", {"cohort": cohort, "landmarks": rows})
        publish(pending/"complete.json", {"binding": bound,
                "aggregate": checkpoint_digest(pending/"aggregate.json"),
                "predictions": checkpoint_digest(pending/"predictions.npz")})
        pending.rename(dest)


def run(args, root, out, emit):
    import encoder_exaone as encoder

    contract = benchmark_contract(args.benchmark, encoder)
    @lru_cache(maxsize=1)
    def encoder_factory():
        return encoder.Embedder()

    app = root / "src" / "stage3_multirecord_v1_20261120"
    sys.path.insert(0, str(app))
    import train
    train.configure_runtime(root)
    from c_only.pipeline import bind, publish, read, signature, verify_stage
    from catalog import load_final
    from evaluation_contract import checkpoint_digest
    from matrix_run import claim
    from text_estimators import __file__ as estimator_source

    reference = safe_directory(root, "stage3_pod_c", args.reference_run)
    plan = read(reference/"plan.json")
    require(plan["root"] == str(root) and plan["run"] == args.reference_run and plan["protocol"] == "pod_c_v1"
            and plan["code"] == signature(root) and plan["nursing"] == "historical_daily_text"
            and plan["clock_features"] is False, "C_SOURCE_OR_PLAN_CHANGED")
    rules, digest = load_final(Path(plan["approved"]))
    require(rules and digest == plan["approval_digest"], "C_APPROVED_FIELDS_CHANGED")
    verify_stage(reference, "train", plan)
    config, manifest = train.load_baseline(root, Path(plan["baseline"]))
    b = read(reference/"development_binding.json")
    require(b["c_source"] == plan["code"] and b["development"] == manifest["input_digest"]
            and b["baseline_source"] == manifest["source_digest"] and b["approved"] == digest
            and b["config_sha256"] == sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
            "C_DEVELOPMENT_BINDING_CHANGED")
    exp = {"reference_run": args.reference_run, "c_training": checkpoint_digest(reference/"train"/"complete.json"),
           "c_plan": checkpoint_digest(reference/"plan.json"), "model": encoder.MODEL_ID, "revision": encoder.REVISION,
           "encoder_contract": contract, "learner": "frozen_cumulative_embeddings_pod_logistic",
           "estimator_source": checkpoint_digest(Path(estimator_source)), "runner": checkpoint_digest(Path(__file__)),
           "versions": {p: version(p) for p in ("numpy","torch","transformers","huggingface-hub","scikit-learn",
                                                 "tokenizers","joblib","scipy","safetensors")}}
    out.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    gpu_lock = root/"outputs"/"stage3_multirecord_matrix_v6"/"matrix-gpu.lock"
    gpu_lock.parent.mkdir(exist_ok=True, mode=0o700)
    with claim(gpu_lock), claim(out.parent/("."+args.run_name+".lock")):
        out.mkdir(exist_ok=True, mode=0o700)
        bind(out/"plan.json", exp)
        emit("VERIFY_DEVELOPMENT")
        dev, frame = train.load_development(config, manifest)
        del frame
        completed = fit_folds(out, dev, config, rules, b, exp, emit, encoder_factory, encoder.HIDDEN_SIZE)
        del dev
        for cohort in COHORTS:
            emit("VERIFY_" + cohort.upper())
            evaluate(out, reference, plan, config, manifest, rules, completed, cohort, emit, encoder_factory, encoder.HIDDEN_SIZE)
        publish(out/"complete.json", {"status":"COMPLETE", "cohorts":list(COHORTS)})
        emit("COMPLETE")


def safe_error(exc):
    if isinstance(exc, CheckError):
        return str(exc)
    code = getattr(exc, "code", None)
    if type(exc).__module__ == "encoder_exaone" and isinstance(code, str) and re.fullmatch(r"[A-Z][A-Z0-9_]{0,80}", code):
        return code
    return type(exc).__name__


def report(out):
    require((out/"complete.json").is_file(), "RUN_NOT_COMPLETE")
    for cohort in COHORTS:
        path = out/cohort/"aggregate.json"
        marker = json.loads((out/cohort/"complete.json").read_text())
        require(marker["aggregate"] == sha256(path.read_bytes()).hexdigest(), "AGGREGATE_CHANGED")
        rows = json.loads(path.read_text())
        require(rows["cohort"] == cohort, "WRONG_COHORT")
        # 다시 명시적인 공개 필드만 통과시킨다.
        old = {}
        for key, value in rows["landmarks"].items():
            if value == {"status":"SUPPRESSED"}:
                old[key] = value
            else:
                old[key] = {"status": value["status"], "A": value["C"], "C": value["EXAONE"],
                            "C_minus_A": value["EXAONE_minus_C"]}
        for landmark, row in public_rows(old).items():
            print(json.dumps({"cohort":cohort, "landmark":landmark, **row}, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "report"))
    parser.add_argument("--reference-run", default="ac_pod01")
    parser.add_argument("--run-name", default="exaone32_c01")
    parser.add_argument("--benchmark", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    root = Path.cwd().resolve()
    out = safe_directory(root, "stage3_exaone_c", args.run_name)
    if args.action == "report":
        report(out)
        return
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    with os.fdopen(os.dup(1), "w", buffering=1) as log, open(os.devnull, "w") as quiet:
        os.dup2(quiet.fileno(), 1)
        os.dup2(quiet.fileno(), 2)
        def emit(stage, **info):
            print(json.dumps({"stage":stage, **info}), file=log, flush=True)
        try:
            run(args, root, out, emit)
        except Exception as exc:
            code = safe_error(exc)
            emit("FAILED", code=code)
            return 2
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(json.dumps({"stage":"INCOMPLETE", "code":safe_error(exc)}))
        sys.exit(2)
