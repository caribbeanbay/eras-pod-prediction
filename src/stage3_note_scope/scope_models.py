"""Train only the two new text branches and their calibration heads."""
from contextlib import ExitStack

from types import SimpleNamespace

import numpy as np
import torch

from archive import fold_grid, neutral
from comparison import prepared, split
from driver import digest, read, save
from frozen import extract, fit_head, probabilities
from stats import check


def klue_train(dest, study, provider, axis, store, k, fit, cal, prep, emit):
    import train
    import p3_stage2_structured_dynamic_development_v3_1 as stage2
    from p3_stage3_gru_klue_training import TrainingSettings
    from p3_stage3_transformer_development import fit_transformer_fold

    folder = store.path / "klue_epoch"
    folder.mkdir(exist_ok=True, mode=0o700)
    epoch_file = folder / f"fold_{k}.pt"
    binding = {"plan_sha256": store.plan_digest, "fold": k, "mode": "physician"}
    def progress(info):
        if "epoch" in info:
            emit("KLUE_EPOCH", fold=k, epoch=int(info["epoch"]))
    result = fit_transformer_fold(
        prepared=prep, labels_failure=axis["failure"], groups=axis["group"], patient_ids=axis["patient"],
        train_index=fit, validation_index=cal, token_provider=provider,
        model_factory=lambda: train.build_model(study.cfg),
        settings=TrainingSettings(**study.cfg["text_training"]), fold=k, stage2=stage2,
        checkpoint_path=epoch_file, checkpoint_context=binding, resume=epoch_file.is_file(),
        progress_callback=progress, **study.cfg["runtime"])
    check(int(result.best_epoch) >= 1 and result.best_state, "KLUE_EPOCH_SELECTION_FAILED")
    torch.save(dict(fold=k, plan=store.plan_digest, epoch=int(result.best_epoch),
                    state_dict=result.best_state), dest / "best.pt")


def klue_logits(study, store, k, prep, provider, ix):
    import train
    payload = torch.load(store.file(f"klue_text_{k}", "best.pt"), weights_only=True, map_location="cpu")
    check(payload["plan"] == store.plan_digest and payload["fold"] == k, "KLUE_WEIGHT_BINDING_CHANGED")
    model = train.build_model(study.cfg)
    model.load_state_dict(payload["state_dict"], strict=True)
    del payload
    fold = SimpleNamespace(current=prep, models={"C": model.to(study.device).eval().requires_grad_(False)})
    return extract(study, fold, "C", provider, ix)


def exaone_features(study, store, stage, cohort, contract, emit):
    from stage3_exaone_c.compare import embedded_features
    from stage3_exaone_c.encoder_pipe import EncoderPipe
    # Blocks may resume only in this physician-run namespace. Never open mixed vectors.
    binding = {"text": cohort.text_hash, "axis": cohort.axis_hash, "scope": "five_physician_types"}
    folder = store.path / "internal_embeddings" / stage
    receipt_unit = "embeddings_" + stage
    def receipts():
        expected = {f"block_{i:06d}" for i in range(0, len(cohort.axis["patient"]), 16)}
        check({p.name for p in folder.glob("block_*")} == expected, "EMBEDDING_BLOCK_SET_CHANGED")
        return {name: digest(folder / name / "complete.json") for name in sorted(expected)}
    if (store.path / receipt_unit).exists():
        known = read(store.file(receipt_unit, "blocks.json"))
        check(known == receipts(), "COMPLETED_EMBEDDING_CACHE_CHANGED")
    with ExitStack() as stack:
        worker = None
        def encoder():
            nonlocal worker
            if worker is None:
                python = study.root / ".venv-exaone-awq-cu128/bin/python"
                torch.cuda.empty_cache()
                worker = stack.enter_context(EncoderPipe(python))
                check(worker.runtime_contract() == contract, "AWQ_RUNTIME_DIFFERS_FROM_MIXED_RUN")
            return worker
        features = embedded_features(store.path, stage, cohort.provider._daily_texts, cohort.axis["group"],
                                     binding, encoder, contract["embedding_dim"], emit, block_size=16)
    store.unit(receipt_unit, lambda dest: save(dest / "blocks.json", receipts()))
    return features


def fit_branch(study, store, encoder, dev, g_cal, features, emit):
    from text_estimators import load_fold, save_fold
    labels = dev.axis["failure"]
    for k in range(5):
        fit, cal, _ = split(study, k)
        unit = f"{encoder}_text_{k}"
        prep, mask = prepared(study, k)
        check(np.array_equal(mask, dev.axis["evaluable"][cal]), "DEV_FOLD_MASK_CHANGED")
        def text(dest):
            if encoder == "klue":
                klue_train(dest, study, dev.provider, dev.axis, store, k, fit, cal, prep, emit)
            else:
                clf = features.fit(fit, labels)
                save_fold(dest / "classifier.joblib", {"binding": store.plan_digest, "fold": k, "fitted": clf})
        store.unit(unit, text, ["embeddings_development"] if encoder == "exaone" else [])

        def fusion(dest):
            if encoder == "klue":
                logits = klue_logits(study, store, k, prep, dev.provider, cal)
            else:
                clf = load_fold(store.file(unit, "classifier.joblib"), store.plan_digest, k)
                logits = fold_grid(features, clf, cal)[cal]
            head = fit_head(g_cal[k], neutral(logits, mask), mask, labels[cal], study.cfg, k, study.device)
            torch.save(dict(fold=k, calibration=(k+1)%5, plan=store.plan_digest,
                            model=head.cpu().state_dict()), dest / "head.pt")
        store.unit(f"{encoder}_fusion_{k}", fusion, [unit, f"g_calibration_{k}"])


def temporal_prep(study, cohort, k):
    import p3_stage1_logistic_strict as strict
    import p3_stage2_feature_contract_v3_1 as features
    import p3_stage2_structured_dynamic_development_v3_1 as stage2
    from p3_stage3_fusion_experiments import prepare_fold
    from p3_stage3_validate_ensemble import transform_validation
    from evaluation_contract import pod_mask

    fit, _, _ = split(study, k)
    groups = cohort.axis["group"]
    _, prep = transform_validation(study.frame, study.groups, cohort.frame, groups, fit,
                                   strict=strict, features=features, stage2=stage2, prepare_fold=prepare_fold)
    check(np.array_equal(pod_mask(prep, groups, np.arange(len(groups))), cohort.axis["evaluable"]),
          "PHYSICIAN_TEMPORAL_MASK_CHANGED")
    return prep


def apply_folds(study, store, encoder, stage, cohort, features):
    from validation import ensemble
    from text_estimators import load_fold
    from p3_stage3_fusion_models import LogisticFusion
    from comparison import same_axis
    ix = np.arange(len(cohort.axis["group"]))
    mask = cohort.axis["evaluable"]
    folds = []
    for k in range(5):
        def predict(dest):
            if encoder == "klue":
                logits = klue_logits(study, store, k, temporal_prep(study, cohort, k), cohort.provider, ix)
            else:
                path = store.file(f"exaone_text_{k}", "classifier.joblib")
                logits = fold_grid(features, load_fold(path, store.plan_digest, k), ix)
            payload = torch.load(store.file(f"{encoder}_fusion_{k}", "head.pt"), weights_only=True, map_location="cpu")
            check((payload["fold"], payload["calibration"], payload["plan"]) == (k, (k+1)%5, store.plan_digest),
                  "FUSION_FOLD_CHANGED")
            head = LogisticFusion()
            head.load_state_dict(payload["model"], strict=True)
            prob = probabilities(cohort.g[k], neutral(logits, mask), mask, head.to(study.device).eval(), study.device)
            np.savez_compressed(dest / "prediction.npz", **cohort.axis, fold_index=k, probability=prob)
        unit = f"{encoder}_{stage}_{k}"
        deps = [f"{encoder}_text_{k}", f"{encoder}_fusion_{k}"]
        if encoder == "exaone":
            deps.append("embeddings_" + stage)
        store.unit(unit, predict, deps)
        with np.load(store.file(unit, "prediction.npz"), allow_pickle=False) as saved:
            same_axis(saved, cohort.axis)
            check(saved["fold_index"].item() == k, "PREDICTION_FOLD_CHANGED")
            folds.append(saved["probability"])
    return ensemble(folds)
