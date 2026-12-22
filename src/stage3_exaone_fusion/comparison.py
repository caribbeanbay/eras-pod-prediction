"""Stage 3 결속, 동일 calibration fold의 융합부 적합 및 대응 집계."""
from hashlib import sha256
from types import SimpleNamespace as NS

import numpy as np
import torch
from scipy.special import expit

import stats
from analysis_steps import head_for
from archive import ENSEMBLE_ATOL, REPLAY_ATOL, embedded_logits, neutral
from driver import digest, read, save
from frozen import extract, fit_head, identity, match, probabilities
from stats import check

AXIS = ("episode_key","patient","group","failure","fold","pod","evaluable")
OLD, NEW = "G+C", "G+EXAONE"


def split(study, k):
    from p3_stage3_fusion_experiments import partitions
    fit, cal, held = partitions(study.folds,k)
    ids = np.asarray([e.patient for e in study.dev.episodes])
    check(all(np.array_equal(a,b) for a,b in zip((fit,cal,held), (
        np.flatnonzero(~np.isin(study.folds,[k,(k+1)%5])),
        np.flatnonzero(study.folds == (k+1)%5), np.flatnonzero(study.folds == k)))),
        "DEVELOPMENT_ROTATION_CHANGED")
    sets = [set(ids[i]) for i in (fit,cal,held)]
    check(all(sets) and all(sets[a].isdisjoint(sets[b]) for a,b in ((0,1),(0,2),(1,2))),
          "CALIBRATION_PATIENT_OVERLAP")
    return fit,cal,held


def axes(episodes, frame):
    keys = [e.patient+"|"+e.surgery_date.isoformat() for e in episodes]
    check(keys == list(frame["episode_key"]) == [e.key for e in episodes] and len(set(keys)) == len(keys),
          "ORDERED_EPISODE_IDENTITY_CHANGED")
    values = dict(episode_key=np.asarray(keys), patient=np.array([e.patient for e in episodes]),
                  group=np.array([e.surgery_group for e in episodes]),
                  failure=1-np.array([e.canonical_label for e in episodes]),
                  fold=np.array([e.inner_fold for e in episodes]), pod=np.arange(7))
    check(set(values["failure"]) == {0,1} and set(values["group"]) == {"DG_PPG","TG_PG"},
          "TARGET_OR_GROUP_CHANGED")
    return values


def same_axis(saved, axis):
    for name in AXIS:
        check(np.array_equal(saved[name],axis[name]), "PAIRED_AXIS_CHANGED_"+name.upper())


def temporal(study, stage):
    import p3_stage1_logistic_strict as strict
    import p3_stage2_feature_contract_v3_1 as features
    import p3_stage2_structured_dynamic_development_v3_1 as stage2
    import p3_stage2_structured_dynamic_temporal_validation_v3_1 as policy
    from evaluation_contract import reference_folds
    from p3_stage3_training_checkpoint import load_checkpoint_payload
    from p3_stage3_run_checkpoint import input_signature
    from p3_stage3_validation_source import load_validation_inputs
    from p3_stage3_test_source import load_test_inputs
    from pathlib import Path
    from validation import ensemble

    path = Path(study.plan[stage])
    state = load_checkpoint_payload(path)
    bind = state["binding"]
    historic_report = read(path.with_name(stage+".json"))
    selected = sorted(state["selected_epochs"],key=lambda r:r["fold"])
    check([r["fold"] for r in selected] == list(range(5))
          and selected == sorted(historic_report["selected_epochs"],key=lambda r:r["fold"])
          and historic_report["status"] == "STAGE3_TEMPORAL_"+stage.upper()+"_COMPLETE"
          and historic_report["positive_class"] == "ERAS_failure"
          and historic_report["fold_weights"] == [0.2]*5
          and historic_report["finalization"] == bind["finalization"] == "five_fold_equal_probability_mean"
          and historic_report["primary_comparison"] == bind["primary"] == "late_logistic", "G_REFERENCE_CHANGED")
    kwargs = dict(strict=strict,features=features,stage2=stage2,temporal=policy)
    if stage == "validation":
        inputs = load_validation_inputs(study.cfg,**kwargs)
    else:
        from clinical_source import validate_completed_contract
        validate_completed_contract(historic_report,state)
        inputs = load_test_inputs(study.cfg,root=study.root,run_name=bind["run_name"],
                                  data_as_of=bind["data_as_of"],**kwargs)
    cb = read(study.cdir/stage/"aggregate.json")["binding"]
    signature = input_signature(inputs,inputs.registry)
    check(signature == cb["historical_input"],"TEMPORAL_ORDER_OR_INPUT_CHANGED")
    historic_a = reference_folds(state,stage,inputs,study.manifest,signature)
    check(cb["A_fold_sha256"] == [sha256(np.ascontiguousarray(a).tobytes()).hexdigest() for a in historic_a],
          "TEMPORAL_FOLD_ORDER_CHANGED")
    axis = axes(inputs.episodes,inputs.registry)
    with np.load(study.cdir/stage/"predictions.npz",allow_pickle=False) as original:
        identity(inputs.episodes,inputs.registry,original)
        axis["evaluable"] = np.isfinite(ensemble(historic_a))
        same_axis(original,axis)
        archived_c = original["augmented_probability"]
    folds_c = []
    for k in range(5):
        f = torch.load(study.cdir/("."+stage+"_folds")/f"fold_{k}.pt",map_location="cpu",weights_only=True)
        check(f["binding"] == cb and f["fold"] == k, "C_TEMPORAL_FOLD_CHANGED")
        folds_c.append(f["probability"].numpy())
    match(ensemble(folds_c),archived_c,"C_ENSEMBLE_CHANGED",ENSEMBLE_ATOL)
    return NS(axis=axis, inputs=dict(input=signature,documents=cb["documents"]), c=folds_c,
              g=[state["fold_predictions"][k]["structured_gru"] for k in range(5)],
              epochs=[v["structured_gru"] for v in selected])


def verify_g_mask(g, mask):
    check(g.shape == mask.shape and mask.dtype == bool and mask.ndim == 2 and mask.shape[1] == 7
          and mask.any(axis=1).all() and not np.isinf(g).any(),"G_POD_MASK_INVALID")
    days = np.arange(7)
    last = np.where(mask,days,-1).max(1)
    check(np.array_equal(np.isfinite(g) & (days <= last[:,None]),mask),"G_SOURCE_AVAILABILITY_CHANGED")


def replay_fold(g,c,mask,g_reference,c_reference,head,device):
    check(g.shape == c.shape == mask.shape and mask.dtype == bool and
          np.array_equal(np.isfinite(g_reference),mask) and np.array_equal(np.isfinite(c_reference),mask),
          "GC_FOLD_POD_MASK_CHANGED")
    verify_g_mask(g,mask)
    # Historical G may remain finite beyond the group's last eligible POD.
    gp = torch.from_numpy(g).sigmoid().numpy().astype(float)
    gp[~mask] = np.nan
    match(gp,g_reference,"G_FOLD_ROW_OR_CHECKPOINT_MISMATCH",REPLAY_ATOL)
    match(probabilities(g,c,mask,None,device),c_reference,"C_FOLD_ROW_OR_CHECKPOINT_MISMATCH",REPLAY_ATOL)
    return probabilities(g,c,mask,head,device)


def audit_temporal(dest,study,gc,source,stage,data,blocks,classifiers):
    from validation import ensemble
    mask = data.axis["evaluable"]
    e = embedded_logits(blocks,data.axis["group"],classifiers)
    candidate = ensemble([np.where(mask,expit(v),np.nan) for v in e])
    check(np.array_equal(np.isfinite(candidate),mask),"EXAONE_FOLD_POD_MASK_CHANGED")
    with np.load(source/stage/"predictions.npz",allow_pickle=False) as saved:
        match(candidate,saved["exaone_probability"],"EXAONE_ARCHIVED_ENSEMBLE_CHANGED",ENSEMBLE_ATOL)
    reconstructed = []
    for k in range(5):
        with np.load(gc.file(f"replay_{stage}_{k}","raw.npz"),allow_pickle=False) as raw:
            reconstructed.append(replay_fold(raw["G"],raw["C"],mask,data.g[k],data.c[k],
                                              head_for(study,gc,k),study.device))
    with np.load(gc.file(stage,"scores.npz"),allow_pickle=False) as saved:
        match(ensemble(reconstructed),saved[OLD],"GC_ARCHIVED_ENSEMBLE_CHANGED",REPLAY_ATOL)
        reference = saved[OLD]
    # Comparison uses the originally stored G+C ensemble to retain its exact ranking.
    old_metrics = read(gc.file(stage,"metrics.json"))
    old_ex = read(source/stage/"aggregate.json")
    check(old_ex["cohort"] == stage, "EXAONE_REPORT_COHORT_CHANGED")
    public = []
    for group,pod in stats.PANELS:
        previous = [r for r in old_metrics if (r["group"],r["pod"],r["model"],r["reference"])
                    == (group,pod,OLD,None)]
        check(len(previous) == 3 and {r["metric"] for r in previous} == set(stats.METRICS),
              "GC_HISTORICAL_PANEL_CHANGED")
        ex_status = old_ex["landmarks"][f"{group}_POD{pod}"]["status"]
        check(ex_status in ("AVAILABLE","SUPPRESSED"),"EXAONE_PANEL_STATUS_CHANGED")
        public.append(ex_status == "AVAILABLE" and all(r["status"] != "SUPPRESSED" for r in previous))
    np.savez_compressed(dest/"inputs.npz",**data.axis,E=e,GC=reference,public=public)


def prepared(study, k):
    import p3_stage1_logistic_strict as strict
    import p3_stage2_feature_contract_v3_1 as features
    import p3_stage2_structured_dynamic_development_v3_1 as stage2
    from p3_stage3_fusion_experiments import prepare_fold
    from evaluation_contract import pod_mask
    fit,cal,held = split(study,k)
    prep = prepare_fold(study.frame,study.groups,fit,strict=strict,features=features,stage2=stage2)
    return prep,pod_mask(prep,study.groups,cal)


def audit_development(dest,study,axis,blocks,classifiers):
    masks = np.zeros((len(study.folds),7),dtype=bool)
    for k in range(5):
        _,cal,_ = split(study,k)
        _,mask = prepared(study,k)
        masks[cal] = mask
    values = embedded_logits(blocks,axis["group"],classifiers,study.folds)[0]
    neutral(values,masks)
    np.savez_compressed(dest/"inputs.npz",**axis,evaluable=masks,E=values)


def calibration_binding(study,k,epoch,dev_hash):
    original = study.baseline/"checkpoints"/f"fold_{k}"
    return dict(protocol="stage3_G_calibration_v1",fold=k,calibration_fold=(k+1)%5,
                axis=study.manifest["input_digest"], source=study.manifest["source_digest"],
                config=study.lock["binding"]["config_sha256"],epoch=epoch,
                checkpoint=digest(original/"structured_gru.pt"),run_fold=digest(original/"complete.pt"),
                # Bind the same development split and original ordered registry.
                development=dev_hash)


def calibration_g(study,k,cal,prep,expected_epoch):
    import p3_stage3_validate_ensemble as shared
    from p3_stage3_training_checkpoint import load_checkpoint_payload, training_binding
    from p3_stage3_fusion_training import FusionSettings
    from p3_stage3_gru_klue_training import TrainingSettings
    from p3_stage3_fusion_models import StructuredGRUWrapper
    from p3_stage3_gru_klue_model import Stage3ModelConfig
    fit,calculated,held = split(study,k)
    check(np.array_equal(cal,calculated),"CALIBRATION_ROW_ORDER_CHANGED")
    folder = study.baseline/"checkpoints"/f"fold_{k}"
    record = load_checkpoint_payload(folder/"complete.pt")
    check(record["binding"] == study.manifest and record["fold"] == k,"G_COMPLETE_BINDING_CHANGED")
    model = StructuredGRUWrapper(Stage3ModelConfig(ablation="structured_only",**study.cfg["structured_model"]))
    binding = shared.phase_binding("structured_gru",k,study.cfg,study.manifest,fit,cal,held,prep,
            binding_factory=training_binding, settings_factory=TrainingSettings,
            fusion_settings_factory=FusionSettings, model=model)
    epoch = shared.restore_completed_model(model,load_checkpoint_payload(folder/"structured_gru.pt"),
                                          binding,phase="structured_gru")
    check(epoch == expected_epoch,"SELECTED_G_EPOCH_CHANGED")
    fold = NS(current=prep,models={"G":model.to(study.device).eval().requires_grad_(False)})
    return extract(study,fold,"G",None,cal)


def cal_axis(dev,cal):
    return {k:dev[k] if k == "pod" else dev[k][cal] for k in AXIS}


def cached_calibration(cache,k,binding,axis):
    unit = f"calibration_{k}"
    check(read(cache.file(unit,"binding.json")) == binding,"CALIBRATION_CACHE_BINDING_CHANGED")
    with np.load(cache.file(unit,"G.npz"),allow_pickle=False) as saved:
        same_axis(saved,axis)
        g = saved["G"]
    verify_g_mask(g,axis["evaluable"])
    return g


def collect_g(dest,study,k,dev,cache,binding):
    _,cal,_ = split(study,k)
    axis = cal_axis(dev,cal)
    unit = f"calibration_{k}"
    if cache is not None and f"{unit}/G.npz" in cache.hashes:
        g = cached_calibration(cache,k,binding,axis)
    else:
        prep,mask = prepared(study,k)
        check(np.array_equal(mask,axis["evaluable"]), "CALIBRATION_POD_MASK_CHANGED")
        g = calibration_g(study,k,cal,prep,binding["epoch"])
    verify_g_mask(g,axis["evaluable"])
    np.savez_compressed(dest/"G.npz",**axis,G=g)
    save(dest/"binding.json",binding)


def train_head(dest,study,k,dev,store,binding):
    _,cal,_ = split(study,k)
    axis = cal_axis(dev,cal)
    unit = f"calibration_{k}"
    check(read(store.file(unit,"binding.json")) == binding,"CALIBRATION_HEAD_BINDING_CHANGED")
    with np.load(store.file(unit,"G.npz"),allow_pickle=False) as saved:
        same_axis(saved,axis)
        g = saved["G"]
    mask = axis["evaluable"]
    e = neutral(dev["E"][cal],mask)
    head = fit_head(g,e,mask,axis["failure"],study.cfg,k,study.device)
    torch.save(dict(fold=k,calibration_fold=(k+1)%5,model=head.cpu().state_dict()),dest/"head.pt")


def evaluate(dest,study,gc,store,stage):
    from validation import ensemble
    with np.load(store.file("verify_"+stage,"inputs.npz"),allow_pickle=False) as saved:
        axis = {k:saved[k] for k in AXIS}
        e,ref,public = saved["E"],saved["GC"],saved["public"]
    mask = axis["evaluable"]
    fold_probs = []
    for k in range(5):
        with np.load(gc.file(f"replay_{stage}_{k}","raw.npz"),allow_pickle=False) as raw:
            fold_probs.append(probabilities(raw["G"],neutral(e[k],mask),mask,head_for(study,store,k),study.device))
    scores = ensemble(fold_probs)
    np.savez_compressed(dest/"predictions.npz",**axis,**{OLD:ref,NEW:scores},candidate_folds=fold_probs)
    save(dest/"metrics.json",performance(stage,axis,ref,scores,public))


def performance(stage,axis,ref,new,public):
    import p3_stage1_temporal_validation_v2 as backend
    import p3_stage2_structured_dynamic_temporal_validation_v3_1 as policy
    y,ids,mask = axis["failure"],axis["patient"],axis["evaluable"]
    check(np.array_equal(mask,np.isfinite(ref)) and np.array_equal(mask,np.isfinite(new)), "UNPAIRED_POD")
    estimands = {}
    for (group,pod),publishable in zip(stats.PANELS,public,strict=True):
        use = (axis["group"] == group) & mask[:,pod]
        if publishable and stats.support(ids,y,use):
            for model,values in ((OLD,ref),(NEW,new)):
                estimands[group,pod,model] = dict(mask=use,probability=values[:,pod])
    samples = stats.draws(y,ids,estimands,stats.METRICS,policy,backend)
    rows = []
    for group,pod in stats.PANELS:
        for metric in stats.METRICS:
            r = dict(cohort=stage,group=group,pod=pod,metric=metric,status="SUPPRESSED")
            if (group,pod,OLD) in samples:
                a,sa = samples[group,pod,OLD][metric]
                b,sb = samples[group,pod,NEW][metric]
                r.update(status="AVAILABLE")
                r[OLD] = stats.interval(a,sa,backend)
                r[NEW] = stats.interval(b,sb,backend)
                delta = stats.interval(b-a,sb-sa,backend,test=metric==stats.AP)
                r["difference"] = delta
            rows.append(r)
    return rows


def adjust(rows):
    family = [r for r in rows if r["metric"] == stats.AP]
    expected = {(stage,g,p) for stage in stats.COHORTS for g,p in stats.PANELS}
    check(len(family) == 6 and {(r["cohort"],r["group"],r["pod"]) for r in family} == expected,
          "AP_FAMILY_INCOMPLETE")
    stats.holm([r.get("difference",{}) for r in family],6)
    for row in family:
        if "difference" in row:
            row["difference"].setdefault("p_holm",None)
    return rows
