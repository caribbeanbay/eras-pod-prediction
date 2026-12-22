"""사전 재현 → 개발 calibration 융합 → 고정 평가 → 가림. 실제 호출은 연구자 전용."""
import numpy as np
import torch

from frozen import HIST, extract, fit_head, match, probabilities
from stats import COHORTS, check, contributions, performance


def assessment(y,ids,groups,scores,cohort):
    import p3_stage2_structured_dynamic_temporal_validation_v3_1 as policy
    import p3_stage1_temporal_validation_v2 as backend
    return performance(cohort,y,ids,groups,scores,policy,backend)


def reproduce(rows,data):
    for r in rows:
        m,a,metric = r["model"],r["reference"],r["metric"]
        checks = []
        if m in ("A","C"):
            item = data.c_report["landmarks"][f"{r['group']}_POD{r['pod']}"]
            value = None if item["status"] == "SUPPRESSED" else item["C_minus_A" if a else m][metric]
            checks.append((value,"estimate","AC_AGGREGATE_CHANGED"))
        if m in HIST and not a:
            hist = data.report["comparisons"][HIST[m]]["pod_metrics"]
            found = [h for h in hist if (h["group"],h["pod"]) == (r["group"],r["pod"])]
            check(len(found) == 1,"HISTORICAL_LANDMARK_MISSING")
            item = found[0]
            check(item["scored_episodes"] == int(((data.groups==r["group"]) & data.mask[:,r["pod"]]).sum()),
                  "HISTORICAL_DENOMINATOR_CHANGED")
            check(item["status"] in ("AVAILABLE","SUPPRESSED_INSUFFICIENT_CLASS_SUPPORT"),
                  "HISTORICAL_METRIC_STATUS_CHANGED")
            value = item["performance"][metric] if item["status"] == "AVAILABLE" else None
            checks.append((value,"point_estimate","HISTORICAL_PERFORMANCE_CHANGED"))
        for ref,point_key,code in checks:
            check((ref is None) == (r["status"] == "SUPPRESSED"),code)
            if ref is not None:
                for current,old in (("estimate",point_key),("low","lower_95"),("high","upper_95")):
                    new,prior = r[current],ref[old]
                    check((new is None and prior is None) or
                          (new is not None and prior is not None and abs(new-prior) <= 1e-9),code)


def archive_raw(path,study,cohort,k):
    from evaluation_contract import pod_mask
    fold = study.restore(k,cohort)
    ix = np.arange(len(cohort.y))
    mask = pod_mask(fold.current,cohort.groups,ix)
    check(np.array_equal(mask,cohort.mask),"COMMON_G_POD_MISMATCH")
    g = extract(study,fold,"G",None,ix)
    a = extract(study,fold,"A",cohort.a_provider,ix)
    c = extract(study,fold,"C",cohort.c_provider,ix)
    g_score = torch.from_numpy(g).sigmoid().numpy().astype(float)
    g_score[~mask] = np.nan
    current = {"G":g_score,"A":probabilities(g,a,mask,None,study.device),
               "G+A":probabilities(g,a,mask,fold.models["G+A"],study.device)}
    for model in HIST:
        match(current[model],cohort.historical[k][HIST[model]],"BASE_REPLAY_MISMATCH_"+model,2e-5)
    match(probabilities(g,c,mask,None,study.device),cohort.c_folds[k],"BASE_REPLAY_MISMATCH_C",2e-5)
    np.savez_compressed(path/"raw.npz",G=g,A=a,C=c)


def preflight(study,store,out):
    # 양 코호트의 기존 집계만 재현한다. G+C 적합 함수에 temporal 자료를 전달하지 않는다.
    for stage in COHORTS:
        cohort = study.cohort(stage)
        def verify_metrics(dest):
            rows = assessment(cohort.y,cohort.ids,cohort.groups,cohort.full,stage)
            reproduce(rows,cohort)
            store.json(dest/"verified.json",{"status":"MATCHED","cohort":stage})
        store.unit("reference_"+stage,verify_metrics)
        for k in range(5):
            store.unit(f"replay_{stage}_{k}",lambda dest,k=k:archive_raw(dest,study,cohort,k))
        del cohort
    store.json(out/"reproduction.json",{"status":"MATCHED","panels":3,"cohorts":2,
             "models":["A","C","G","G+A"],"folds":5,"probability_replay_atol":2e-5,
             "metric_replay_atol":1e-9,"positive_class":"ERAS_failure"})


def fit(study,store,out):
    from evaluation_contract import pod_mask
    docs,_,provider = study.documents(study.dev,study.lock["binding"]["documents"])
    del docs
    y = 1-np.array([e.canonical_label for e in study.dev.episodes])
    def train_fold(path,k):
        fold = study.restore(k)
        # 원래 순서(calibration 다음 held)를 보존한다. 목적함수에는 calibration 행만 전달한다.
        selected = np.concatenate((fold.cal,fold.held))
        g = extract(study,fold,"G",None,selected)[:len(fold.cal)]
        c = extract(study,fold,"C",provider,selected)[:len(fold.cal)]
        mask = pod_mask(fold.prep,study.groups,fold.cal)
        head = fit_head(g,c,mask,y[fold.cal],study.cfg,k,study.device)
        torch.save({"fold":k,"model":head.cpu().state_dict(),"calibration_fold":(k+1)%5},path/"head.pt")
    for k in range(5):
        store.unit(f"head_{k}",lambda dest,k=k:train_fold(dest,k))
    store.json(out/"fusion.json",{"status":"FROZEN","folds":list(range(5)),
          "fit_scope":"development_calibration_only","features":["structured_raw_logit","C_raw_logit"],
          "loss":"episode mean of common-POD BCE plus L2 including intercept",
          "solver":"original strong-Wolfe LBFGS","aggregation":"sigmoid per fold then equal probability mean"})


def head_for(study,store,k):
    from p3_stage3_fusion_models import LogisticFusion
    head = LogisticFusion()
    payload = torch.load(store.file(f"head_{k}","head.pt"),map_location="cpu",weights_only=True)
    check(payload["fold"]==k and payload["calibration_fold"] == (k+1)%5,"FUSION_HEAD_FOLD_CHANGED")
    head.load_state_dict(payload["model"],strict=True)
    return head.to(study.device).eval().requires_grad_(False)


def evaluate(study,store,out,stage):
    data = study.cohort(stage)
    scores = []
    for k in range(5):
        head = head_for(study,store,k)
        with np.load(store.file(f"replay_{stage}_{k}","raw.npz"),allow_pickle=False) as f:
            scores.append(probabilities(f["G"],f["C"],data.mask,head,study.device))
    full = dict(data.full,**{"G+C":np.mean(scores,axis=0)})
    np.savez_compressed(out/"scores.npz",**full)
    store.json(out/"metrics.json",assessment(data.y,data.ids,data.groups,full,stage))


def xai(study,store,out,stage):
    import p3_stage1_temporal_validation_v2 as backend
    import p3_stage2_structured_dynamic_temporal_validation_v3_1 as policy
    from masking import mask_fold
    data = study.cohort(stage)
    acc,presence = {},{}
    def calculate(path,k):
        fold = study.restore(k,data)
        with np.load(store.file(f"replay_{stage}_{k}","raw.npz"),allow_pickle=False) as f:
            masked,present = mask_fold(study,fold,data,f,head_for(study,store,k))
        for model,source in masked:
            check(model in ("A","C","G","G+A","G+C"),"INVALID_MODEL")
        np.savez_compressed(path/"masked.npz",**{m+":"+s:v for (m,s),v in masked.items()})
        np.savez_compressed(path/"present.npz",**{m+":"+s:v for (m,s),v in present.items()})
    for k in range(5):
        unit = f"masks_{stage}_{k}"
        store.unit(unit,lambda dest,k=k:calculate(dest,k))
        with np.load(store.file(unit,"masked.npz"),allow_pickle=False) as masks, np.load(
                store.file(unit,"present.npz"),allow_pickle=False) as flags:
            check(set(masks.files)==set(flags.files), "SOURCE_MASK_KEYS_CHANGED")
            if k:
                check(set(masks.files)==set(acc),"FOLD_MASK_KEYS_CHANGED")
            for key in masks.files:
                if k == 0:
                    acc[key],presence[key] = [],flags[key]
                check(np.array_equal(presence[key],flags[key]),"FOLD_TOKEN_SUPPORT_CHANGED")
                acc[key].append(masks[key])
    masked = {tuple(key.split(":")):np.mean(v,axis=0) for key,v in acc.items()}
    exposed = {tuple(key.split(":")):v for key,v in presence.items()}
    with np.load(store.file(stage,"scores.npz"),allow_pickle=False) as f:
        full = dict(f)
    # 입력이 없던 수술의 확률은 저장된 원값이다. 반올림 오차로 AP 순위가 바뀌는 것을 막는다.
    for (m,s),values in masked.items():
        absent = ~exposed[m,s]
        match(values[absent],full[m][absent],"ABSENT_SOURCE_CHANGED",2e-5)
        values[absent] = full[m][absent]
    rows = contributions(stage,data.y,data.ids,data.groups,full,masked,exposed,policy,backend)
    store.json(out/"rows.json",rows)
