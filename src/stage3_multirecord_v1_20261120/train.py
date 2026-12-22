"""기존 간호일지 Transformer의 고정 학습 계약에 승인된 진료서식 텍스트를 추가한다.

실제 호출은 연구 서버에서 연구자가 수행한다. 모듈 import에는 프로젝트나 자료 접근이 없다.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from hashlib import sha256
import importlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import sys
import tempfile

from form_episodes import LAST_POD as CUTOFFS

MODEL_VERSION = "stage3_multirecord_matrix_v6"


class TrainError(ValueError):
    pass


def require(ok, code):
    if not ok:
        raise TrainError(code)


def run_directory(root, run_name):
    require(isinstance(run_name, str) and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,50}", run_name),
            "INVALID_RUN_NAME")
    directory = Path(root).resolve() / "outputs" / MODEL_VERSION / run_name
    require(directory == directory.resolve(), "REDIRECTED_OUTPUT_PATH")
    return directory


def experiment_directory(args):
    return run_directory(args.root, args.run_name) / (args.learner + "-" + args.input_mode)


def experiment_options(parser):
    from text_estimators import LEARNERS
    from documents import MODES
    parser.add_argument("--learner", choices=LEARNERS, default="klue")
    parser.add_argument("--input-mode", choices=MODES, default="both")


def configure_runtime(root):
    root = Path(root).resolve()
    sources = root / "src"
    original = sources / "stage3_resumable_20261016"
    locations = (Path(__file__).resolve().parent, original, sources / "stage3_validation_20261017",
                 sources / "stage3_test_20261017", sources)
    require((original / "p3_stage3_fusion_experiments.py").is_file(), "MAIN_TRAINING_SOURCE_REQUIRED")
    for location in reversed(locations):
        value = str(location)
        if value in sys.path:
            sys.path.remove(value)
        sys.path.insert(0, value)
    os.chdir(root)


def baseline_directory(root):
    return Path(root) / "outputs" / "stage3_fusion_resumable_v1"


def load_baseline(root, directory=None):
    from p3_stage3_fusion_experiments import GROUP_CUTOFFS, validate_config
    from p3_stage3_run_checkpoint import source_signature

    directory = directory or baseline_directory(root)
    manifest = json.loads((directory / "checkpoints" / "run.json").read_text(encoding="utf-8"))
    require(manifest.get("schema") == "stage3_run_v1", "PRIMARY_BASELINE_REQUIRED")
    report = json.loads((directory / "experiments.json").read_text(encoding="utf-8"))
    config = manifest["config"]
    require(manifest.get("folds") == list(range(5))
            and report.get("status") == "TRAIN_EXPERIMENTS_COMPLETE"
            and report.get("evaluated_folds") == list(range(5)) and report.get("config") == config
            and "nursing_transformer" in report.get("comparisons", {}), "BASELINE_RUN_MISMATCH")
    # fit_transformer_fold에 calibration 인덱스를 전달한다. 기존 구현은 각 episode의
    # 수술군 마지막 POD 확률을 모은 한 벡터에서 실패 AP를 한 번 계산한다.
    require(GROUP_CUTOFFS == CUTOFFS
            and config["experiment"]["base_epoch_selection"] == "calibration_group_cutoff_failure_average_precision"
            and config["text_training"]["selection_metric"] == "failure_average_precision",
            "BASELINE_SELECTION_MISMATCH")
    validate_config(config)
    require(config["encoder"]["model_name"] == "klue/bert-base" and
            config["encoder"]["max_length"] == 512, "KLUE_512_BASELINE_REQUIRED")
    require(source_signature() == manifest["source_digest"], "BASELINE_SOURCE_CHANGED")
    return config, manifest


def load_development(config, baseline_manifest):
    from p3_stage3_fusion_experiments import aligned_registry, load_nursing_training_inputs, source_config
    from p3_stage3_gru_klue_development import validate_training_identity
    from p3_stage3_run_checkpoint import input_signature

    inputs = load_nursing_training_inputs(source_config(config))
    validate_training_identity(inputs)
    require(len(inputs.episodes) == 5424 and all(2016 <= e.surgery_date.year <= 2023 for e in inputs.episodes),
            "DEVELOPMENT_COHORT_INVALID")
    registry = aligned_registry(inputs)
    require(input_signature(inputs, registry) == baseline_manifest["input_digest"], "BASELINE_INPUT_CHANGED")
    return inputs, registry


def attach_forms(provider, episodes, form_days, *, require_any=True):
    """토큰화 전 기존 간호일지의 POD별 원문과 순서를 보존하고 그날의 서식을 뒤에 붙인다."""
    from documents import combine_days
    require(not provider._cache and len(provider._daily_texts) == len(episodes), "TOKEN_PROVIDER_ALREADY_USED")
    require(set(form_days) == {episode.key for episode in episodes}, "FORM_EPISODE_SET_MISMATCH")
    digest = sha256()
    combined = []
    form_present = []
    for episode, notes in zip(episodes, provider._daily_texts):
        forms = form_days[episode.key]
        require(len(notes) == len(forms) == 7 and all(isinstance(text, str) for text in forms)
                and not any(forms[CUTOFFS[episode.surgery_group] + 1:]), "FORM_POD_GRID_INVALID")
        form_present.append(any(forms))
        for form in forms:
            raw = form.encode("utf-8")
            digest.update(len(raw).to_bytes(8, "big"))
            digest.update(raw)
        combined.append(combine_days(notes, forms))
    if require_any:
        require(any(form_present), "NO_ELIGIBLE_FORM_TEXT_IN_COHORT")
    provider._daily_texts = tuple(combined)
    provider.form_present = tuple(form_present)
    return digest.hexdigest()


def load_tokenizer(config):
    from transformers import AutoTokenizer

    enc = config["encoder"]
    return AutoTokenizer.from_pretrained(enc["model_name"], revision=enc["revision"],
                                              local_files_only=True, trust_remote_code=False)


def load_documents(inputs, config, allowlist, *, coverage=None, require_any=True):
    from catalog import readonly_database
    from documents import DocumentInputs
    from records import build_form_documents
    enc = config["encoder"]
    tokenizer = load_tokenizer(config)
    with readonly_database(Path(config["source"]["database"])) as conn:
        try:
            if allowlist:
                docs = build_form_documents(conn, inputs.episodes, allowlist, coverage=coverage, require_any=require_any)
            else:
                from records import FAMILY_LABELS
                docs = {e.key: () for e in inputs.episodes}
                if coverage is not None:
                    coverage.update(dict.fromkeys(FAMILY_LABELS, "NOT_MAPPED"))
        except ValueError as error:
            if error.args == ("FORM_DEPARTMENT_COLUMN_REQUIRED",):
                raise TrainError("FORM_DEPARTMENT_COLUMN_REQUIRED") from None
            raise
    return DocumentInputs(inputs.episodes, inputs.notes, docs, tokenizer,
                          max_length=enc["max_length"], cache_episodes=enc["cache_episodes"])


def make_provider(inputs, config, allowlist, *, coverage=None, require_any=True):
    docs = load_documents(inputs, config, allowlist, coverage=coverage, require_any=require_any)
    return docs.token_provider(), docs.digest()


def build_model(config):
    from p3_stage3_fusion_models import NursingOnlyTransformer
    from p3_stage3_gru_klue_model import load_klue_encoder
    from p3_stage3_transformer_model import Stage3TransformerConfig

    enc = config["encoder"]
    return NursingOnlyTransformer(Stage3TransformerConfig(
        ablation="structured_nursing_transformer", **config["text_model"]),
        bert=load_klue_encoder(enc["model_name"], revision=enc["revision"], local_files_only=True))


def make_binding(baseline_manifest, approval_digest, form_digest, learner="klue", mode="both"):
    from text_estimators import QWEN_REVISION
    here = Path(__file__).resolve().parent
    adapter = sha256()
    for name in ("catalog.py", "field_review.py", "records.py", "documents.py", "train.py",
                 "evaluation_contract.py", "validation.py", "record_xai.py", "text_estimators.py"):
        adapter.update((here / name).read_bytes())
    for name in ("form_catalog", "form_episodes"):
        module = importlib.import_module(name)
        adapter.update(Path(module.__file__).read_bytes())
    return {
        "model_version": MODEL_VERSION,
        "learner": learner, "input_mode":mode, "qwen_revision":QWEN_REVISION if learner=="qwen" else None,
        "baseline_input_digest": baseline_manifest["input_digest"],
        "baseline_source_digest": baseline_manifest["source_digest"],
        "config_digest": sha256(json.dumps(baseline_manifest["config"], sort_keys=True).encode()).hexdigest(),
        "allowlist_digest": approval_digest,
        "form_digest": form_digest,
        "adapter_digest": adapter.hexdigest(),
        "runtime": {"python": sys.version.split()[0], **{p: version(p) for p in ("numpy", "torch", "transformers", "scikit-learn", "scipy")}},
    }


def save_coverage(directory, coverage):
    """서버 내부에 고정된 5개 서식군 상태만 저장한다. 개별 값이나 건수는 없다."""
    from records import FAMILY_LABELS
    require(set(coverage) == set(FAMILY_LABELS) and
            set(coverage.values()) <= {"LINKED", "NOT_MAPPED", "NO_ELIGIBLE_TEXT"}, "COVERAGE_SCHEMA_CHANGED")
    path = directory.with_name(directory.name + ".coverage.json")
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
        try:
            json.dump({"cohort":"Development", "form_status":coverage}, tmp, indent=2)
            tmp.flush()
            os.fsync(tmp.fileno())
        except BaseException:
            Path(tmp.name).unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def predict_text_fold(model, prepared, groups, indices, provider, config):
    """기존 Nursing 평가의 sigmoid와 첫 정형 관측 이후 공통 POD 마스크를 적용한다."""
    import numpy as np
    import torch
    from p3_stage3_fusion_training import _extract

    indices = np.asarray(indices, dtype=np.int64)
    groups = np.asarray(groups)
    arrays = (prepared.x_static, prepared.event_values, prepared.event_pod_indices, prepared.event_lengths)
    device = torch.device("cuda" if config["text_training"]["require_cuda"] else "cpu")
    extracted = _extract(model.to(device), kind="text", arrays=arrays, indices=indices,
                         batch_size=config["text_training"]["batch_size"], device=device,
                         token_provider=provider, precision=config["runtime"]["precision"])
    prob = torch.sigmoid(torch.from_numpy(extracted["logits"])).numpy().astype(float)
    from evaluation_contract import pod_mask
    require(prob.shape == (len(indices), 7) and np.isfinite(prob).all(), "PREDICTION_GRID_INVALID")
    prob[~pod_mask(prepared, groups, indices)] = np.nan
    return prob


@contextmanager
def exclusive_run(directory, resume):
    import fcntl
    directory.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if resume:
        require(directory.is_dir(), "NEW_RUN_TO_RESUME_NOT_FOUND")
    else:
        require(not directory.exists(), "NEW_RUN_NAME_REQUIRED_OR_USE_RESUME")
        directory.mkdir(mode=0o700)
    with (directory / "training.lock").open("a+b") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise TrainError("TRAINING_ALREADY_RUNNING") from None
        yield


def execute(args, progress):
    import numpy as np
    from catalog import load_final
    from records import DOCUMENT_GROUPING
    from evaluation_contract import baseline_grid, checkpoint_digest, pod_mask, save_predictions
    from p3_stage3_fusion_experiments import partitions, prepare_fold
    from p3_stage3_gru_klue_training import TrainingSettings
    from p3_stage3_transformer_development import fit_transformer_fold
    from p3_stage3_run_checkpoint import atomic_json_save
    from p3_stage3_training_checkpoint import atomic_torch_save, load_checkpoint_payload
    from p3_stage3_gru_klue_development import aggregate_pod_metrics

    from documents import klue_input_scope
    from text_estimators import FoldText, load_fold, save_fold
    require((args.learner, args.input_mode) != ("klue", "nursing"), "USE_STORED_NURSING_PREDICTIONS")
    directory = experiment_directory(args)
    allowlist, approval_digest = load_final(args.allowlist)
    progress("VERIFY_FROZEN_BASELINE")
    config, manifest = load_baseline(args.root, args.baseline_train)
    inputs, frame = load_development(config, manifest)
    progress("BUILD_DEVELOPMENT_INPUTS")
    coverage = {}
    try:
        docs = load_documents(inputs, config, allowlist, coverage=coverage, require_any=False)
        provider = docs.token_provider(mode=args.input_mode)
        digest = docs.digest()
        del docs
    except ValueError as exc:
        if str(exc) == "NO_ELIGIBLE_FORM_TEXT_IN_COHORT":
            raise TrainError("DEVELOPMENT_HAS_NO_ELIGIBLE_APPROVED_FIELDS") from None
        raise
    finally:
        if coverage:
            save_coverage(directory, coverage)
    binding = make_binding(manifest, approval_digest, digest, args.learner, args.input_mode)
    reviewed = os.environ.get("ERAS_MATRIX_REVIEW_BINDING")
    if reviewed:
        expected = json.loads(reviewed)
        require([approval_digest, manifest["input_digest"], digest] == expected, "PREVIEW_AND_TRAIN_INPUTS_DIFFER")
    folds = np.asarray([e.inner_fold for e in inputs.episodes])
    groups = np.asarray([e.surgery_group for e in inputs.episodes])
    y = 1 - np.asarray([e.canonical_label for e in inputs.episodes], dtype=np.int64)
    patients = np.asarray([e.patient for e in inputs.episodes])
    strict = importlib.import_module("p3_stage1_logistic_strict")
    features = importlib.import_module("p3_stage2_feature_contract_v3_1")
    stage2 = importlib.import_module("p3_stage2_structured_dynamic_development_v3_1")
    baseline_oof = np.full((len(y), 7), np.nan)
    nursing_epochs = []
    for k in range(5):
        train, calibration, held = partitions(folds, k)
        parts = [set(patients[ix]) for ix in (train, calibration, held)]
        require(all(parts[i].isdisjoint(parts[j]) for i,j in ((0,1),(0,2),(1,2))), "PATIENT_PARTITIONS_OVERLAP")
        payload = load_checkpoint_payload(args.baseline_train / "checkpoints" / f"fold_{k}" / "complete.pt")
        require(payload["binding"] == manifest and payload["fold"] == k, "BASELINE_OOF_BINDING_CHANGED")
        reference = baseline_grid(payload["probabilities"]["nursing_transformer"], groups[held])
        best = payload["summaries"]["nursing_transformer"]["best_epoch"]
        require(type(best) is int and best >= 1, "BASELINE_BEST_EPOCH_INVALID")
        nursing_epochs.append(best)
        baseline_oof[held] = reference
        if args.mode == "preflight":
            prepared = prepare_fold(frame, groups, train, strict=strict, features=features, stage2=stage2)
            require(np.array_equal(pod_mask(prepared, groups, held), np.isfinite(reference)),
                    "BASELINE_OOF_POD_MASK_CHANGED")
            del prepared
    if args.mode == "preflight":
        progress("DEVELOPMENT_PREFLIGHT_COMPLETE")
        return

    alternate = None if args.learner == "klue" else FoldText(args.learner, provider._daily_texts, groups)
    settings = TrainingSettings(**config["text_training"])
    oof = np.full((len(y), 7), np.nan)
    epochs = []
    with exclusive_run(directory, args.resume and directory.exists()):
        final = directory / "training_complete.json"
        require(not final.exists(), "TRAINING_ALREADY_COMPLETE")
        binding_path = directory / "binding.json"
        if args.resume and binding_path.is_file():
            require(json.loads(binding_path.read_text(encoding="utf-8")) == binding, "TRAIN_INPUT_OR_SETTINGS_CHANGED")
        elif args.resume:
            require(not any(p.name != "training.lock" for p in directory.iterdir()), "RUN_BINDING_MISSING")
            atomic_json_save(binding, binding_path, overwrite=False)
        else:
            atomic_json_save(binding, binding_path, overwrite=False)
        for k in range(5):
            train, calibration, held = partitions(folds, k)
            fold_dir = directory / f"fold_{k}"
            require(fold_dir.resolve() == fold_dir, "REDIRECTED_OUTPUT_PATH")
            fold_dir.mkdir(mode=0o700, exist_ok=True)
            prepared = prepare_fold(frame, groups, train, strict=strict, features=features, stage2=stage2)
            require(np.array_equal(pod_mask(prepared, groups, held), np.isfinite(baseline_oof[held])),
                    "BASELINE_OOF_POD_MASK_CHANGED")
            if alternate is not None:
                best_file = fold_dir / "classifier.joblib"
                if args.resume and best_file.exists():
                    fitted = load_fold(best_file, binding, k)
                else:
                    progress("FITTING_CLASSIFIER", fold=k)
                    fitted = alternate.fit(train, y)
                    save_fold(best_file, {"binding":binding, "fold":k, "fitted":fitted})
                oof[held] = alternate.predict(fitted, held, np.isfinite(baseline_oof[held]))
                epochs.append(None)
                del fitted, prepared
                progress("HELD_FOLD_COMPLETE", fold=k)
                continue
            best_file = fold_dir / "best.pt"
            require(best_file.resolve() == best_file, "REDIRECTED_OUTPUT_PATH")
            if args.resume and best_file.exists():
                saved = load_checkpoint_payload(best_file)
                require(saved["binding"] == binding and saved["fold"] == k
                        and saved["model_version"] == MODEL_VERSION, "FOLD_BINDING_CHANGED")
                best_state, best_epoch = saved["state_dict"], saved["best_epoch"]
                del saved
            else:
                progress("TRAINING_FOLD", fold=k)
                checkpoint = fold_dir / "epoch.pt"
                require(checkpoint.resolve() == checkpoint, "REDIRECTED_OUTPUT_PATH")
                def epoch_progress(info):
                    if "epoch" in info:
                        progress("EPOCH", fold=k, epoch=int(info["epoch"]))
                result = fit_transformer_fold(prepared=prepared, labels_failure=y, groups=groups, patient_ids=patients,
                    train_index=train, validation_index=calibration, token_provider=provider,
                    model_factory=lambda: build_model(config), settings=settings, fold=k, stage2=stage2,
                    checkpoint_path=checkpoint, checkpoint_context=binding,
                    resume=args.resume and checkpoint.is_file(), progress_callback=epoch_progress, **config["runtime"])
                best_state, best_epoch = result.best_state, int(result.best_epoch)
                del result
                atomic_torch_save({"model_version": MODEL_VERSION, "fold": k, "binding": binding,
                                   "best_epoch": best_epoch, "state_dict": best_state}, best_file)
            model = build_model(config)
            model.load_state_dict(best_state, strict=True)
            oof[held] = predict_text_fold(model, prepared, groups, held, provider, config)
            epochs.append(best_epoch)
            del model, best_state, prepared
            progress("HELD_FOLD_COMPLETE", fold=k)
        require(np.isfinite(oof[np.arange(len(y)), [CUTOFFS[g] for g in groups]]).all(), "OOF_INCOMPLETE")
        require(np.array_equal(np.isfinite(oof), np.isfinite(baseline_oof)), "BASELINE_OOF_POD_MASK_CHANGED")
        save_predictions(directory / "development_oof.npz", inputs.episodes, oof, baseline_oof)
        metrics = aggregate_pod_metrics(inputs.episodes, y, oof, stage2=stage2)
        atomic_json_save({"status":"TRAIN_COMPLETE", "model_version":MODEL_VERSION, "binding":binding,
            "folds": list(range(5)), "checkpoint_sha256":[
                checkpoint_digest(directory / f"fold_{k}" / ("best.pt" if alternate is None else "classifier.joblib")) for k in range(5)],
            "selected_epochs":epochs, "nursing_selected_epochs":nursing_epochs,
            "development_oof_pod_metrics":metrics,
            "input_scope":alternate.report if alternate is not None else klue_input_scope(provider),
            "epoch_selection":config["experiment"]["base_epoch_selection"] if alternate is None else "fixed_logistic_regression", "epoch_selection_pods":CUTOFFS,
            "population":"DEVELOPMENT_2016_2023", "positive_class":"ERAS_FAILURE",
            "physician_document_grouping": DOCUMENT_GROUPING,
            "forms_time":"FORM_DATE_PROXY", "actual_availability":"UNVERIFIED",
            "validation":"NOT_RUN", "test":"NOT_RUN"}, final, overwrite=False)
        progress("TRAIN_COMPLETE")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("preflight","train"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--baseline-train", type=Path, help="주분석 Nursing 학습 manifest와 보고서의 디렉터리")
    parser.add_argument("--allowlist", type=Path, required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--resume", action="store_true")
    experiment_options(parser)
    args = parser.parse_args(argv)
    args.root = args.root.resolve()
    args.baseline_train = (args.baseline_train or baseline_directory(args.root)).resolve()
    args.allowlist = args.allowlist.resolve()
    out = sys.stdout
    current = "START"
    def progress(stage, **info):
        nonlocal current
        current = stage
        print("[multirecord.train] " + json.dumps({"stage":stage, **info}), file=out, flush=True)

    previous = os.umask(0o077)
    try:
        configure_runtime(args.root)
        with open(os.devnull,"w") as silence, redirect_stdout(silence), redirect_stderr(silence):
            execute(args, progress)
        return 0
    except KeyboardInterrupt:
        progress("INTERRUPTED")
        return 130
    except Exception as exc:
        from evaluation_contract import EvaluationContractError
        code = str(exc) if isinstance(exc, (TrainError, EvaluationContractError)) else "CHECK_FAILED"
        progress("INCOMPLETE", last_stage=current, code=code, error_type=type(exc).__name__)
        return 2
    finally:
        os.umask(previous)


if __name__ == "__main__":
    raise SystemExit(main())
