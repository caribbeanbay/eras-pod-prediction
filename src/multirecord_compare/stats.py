"""고정된 비교 목록, 환자 클러스터 재표집과 공유 집계. 원자료 IO 없음."""
import numpy as np

PANELS = (("DG_PPG", 2), ("TG_PG", 3), ("TG_PG", 4))
COHORTS = ("validation", "test")
METRICS = ("failure_auroc", "failure_average_precision", "brier_score")
AP = METRICS[1]
MODELS = ("A", "C", "G", "G+A", "G+C")
CONTRASTS = (("C", "A"), ("G+C", "G+A"))
TEXT = ("NURSING", "OPERATION", "INPATIENT_INITIAL", "INPATIENT_PROGRESS",
        "OUTPATIENT_INITIAL", "OUTPATIENT_PROGRESS")
STRUCT = ("PREOPERATIVE", "INTRAOPERATIVE", "LABS", "VITALS_WEIGHT")


class Contract(ValueError):
    pass


def check(ok, code):
    if not ok:
        raise Contract(code)


def interventions(model, pod):
    if model == "A":
        return ("NURSING", *(f"NURSING_POD{i}" for i in range(pod + 1)))
    return {"G": STRUCT, "C": TEXT, "G+A": (*STRUCT, "NURSING"),
            "G+C": (*STRUCT, *TEXT)}[model]


def family_plan():
    return {c: {f"{g}:{p}": {m: interventions(m, p) for m in MODELS} for g,p in PANELS}
            for c in COHORTS}


def support(ids, y, mask):
    return all(len(np.unique(ids[mask & (y == k)])) >= 10 for k in (0, 1))


def share_exposure(ids, y, eligible, exposed):
    if not support(ids, y, eligible & exposed):
        return False
    for cls in (eligible, eligible & (y == 0), eligible & (y == 1)):
        with_record, without = cls & exposed, cls & ~exposed
        total = len(np.unique(ids[cls]))
        complement = total - len(np.unique(ids[with_record]))
        if any(0 < n < 10 for n in (complement, len(np.unique(ids[without])), without.sum())):
            return False
    return True


def paired_test(observed, samples, minimum=1900):
    values = np.asarray(samples)
    valid = values[np.isfinite(values)]
    n = len(valid)
    return n, (float((1 + np.count_nonzero(np.abs(valid - observed) >= abs(observed))) / (1 + n))
               if n >= minimum else None)


def holm(rows, size):
    check(len(rows) == size, "HOLM_FAMILY_INCOMPLETE")
    # 억제·추정불가 가설도 사전 고정한 family 크기에 포함한다 (p=1 자리).
    available = sorted((row for row in rows if row.get("p") is not None), key=lambda r:r["p"])
    highest = 0.
    for i,row in enumerate(available):
        highest = max(highest, min(1., (size-i)*row["p"]))
        row["p_holm"] = highest


def draws(y, ids, estimands, metrics, policy, backend):
    if not estimands:
        return {}
    check((policy.N_BOOTSTRAP, policy.MIN_VALID_BOOTSTRAP, policy.MIN_CELL_COUNT, policy.BOOTSTRAP_SEED)
          == (2000,1900,10,20260830), "BOOTSTRAP_POLICY_CHANGED")

    class Collector:
        def _single_metric(self, name, target, p):
            return backend._single_metric(name,target,p) if name in metrics else np.nan

        def _metric_values(self, target, p):
            return {m:self._single_metric(m,target,p) for m in policy.METRIC_NAMES}

        def _ci(self, point, values, minimum):
            return float(point), np.asarray(values)

    return policy.patient_cluster_bootstrap_suite(y, ids, estimands, temporal=Collector(),
        replicates=2000, seed=policy.BOOTSTRAP_SEED, minimum_valid=1900)


def interval(point, reps, backend, *, test=False):
    ci = backend._ci(point, reps, 1900)
    row = dict(estimate=float(point), low=ci["lower_95"], high=ci["upper_95"],
               valid=ci["valid_replicates"], status=ci["ci_status"])
    if test:
        row["valid"], row["p"] = paired_test(point, reps)
    return row


def performance(cohort, y, ids, groups, scores, policy, backend):
    keys, estimands = [], {}
    for g,p in PANELS:
        mask = (groups == g) & np.isfinite(scores["A"][:,p])
        for m in scores:
            check(np.array_equal(np.isfinite(scores[m]),np.isfinite(scores["A"])), "UNPAIRED_POD")
            if support(ids,y,mask):
                estimands[g,p,m] = dict(mask=mask, probability=scores[m][:,p])
        keys.extend((g,p,m,None) for m in scores)
        keys.extend((g,p,m,a) for m,a in CONTRASTS if m in scores and a in scores)
    out = draws(y,ids,estimands,METRICS,policy,backend)
    rows = []
    for g,p,m,a in keys:
        for metric in METRICS:
            row = dict(cohort=cohort, group=g, pod=p, model=m, reference=a, metric=metric, status="SUPPRESSED")
            if (g,p,m) in out:
                point, samples = out[g,p,m][metric]
                if a:
                    old, old_samples = out[g,p,a][metric]
                    point, samples = point-old, samples-old_samples
                row.update(interval(point,samples,backend,test=bool(a and metric == AP)))
            rows.append(row)
    return rows


def contributions(cohort, y, ids, groups, full, masked, exposed, policy, backend):
    estimands, rows = {}, []
    for group,pod in PANELS:
        eligible = (groups == group) & np.isfinite(full["A"][:,pod])
        for model in MODELS:
            for source in interventions(model,pod):
                row = dict(cohort=cohort, group=group, pod=pod, model=model, source=source, status="SUPPRESSED")
                rows.append(row)
                present = exposed[model,source][:,pod]
                score = masked[model,source][:,pod]
                native = full[model][:,pod]
                check(np.array_equal(np.isfinite(native), np.isfinite(score)), "XAI_MASK_MISMATCH")
                used = eligible & present
                if not support(ids,y,used):
                    continue
                delta = native[used] - score[used]
                row.update(mean_change=float(delta.mean()), mean_abs_change=float(np.abs(delta).mean()))
                if not share_exposure(ids,y,eligible,present):
                    row["status"] = "COMPLEMENTARY_SUPPRESSION"
                    continue
                row["coverage"] = float(used.sum()/eligible.sum())
                estimands[group,pod,model,None] = dict(mask=eligible, probability=native)
                estimands[group,pod,model,source] = dict(mask=eligible, probability=score)
    results = draws(y,ids,estimands,(AP,),policy,backend)
    for row in rows:
        g,p,m,s = (row[k] for k in ("group","pod","model","source"))
        if (g,p,m,s) in results:
            a,x = results[g,p,m,None][AP]
            b,z = results[g,p,m,s][AP]
            row.update(interval(a-b,x-z,backend,test=True))
    return rows
