"""원내 연구자 실행용 G+EXAONE 대 G+C. 실제 자료는 main 실행 시에만 연결한다."""
import argparse
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(ROOT/"src/multirecord_compare"))
from driver import Store, claim, configure, digest, read, save, state
from stats import COHORTS, PANELS, Contract, check

BASE = ROOT/"outputs/stage3_exaone_fusion"
PROTOCOL = "stage3_G_exaone_vs_G_C_v1"


class BoundStore(Store):
    """완료 단위의 원본 실행·설정 결속을 재개 시에도 확인한다."""
    plan_digest = None

    def unit(self,name,fn):
        check(self.plan_digest is not None,"OUTPUT_PLAN_REQUIRED")
        expected = {"plan_sha256":self.plan_digest,"unit":name}
        target = self.path/name
        if target.exists():
            check(target == target.resolve() and (target/"run_binding.json").is_file()
                  and read(target/"run_binding.json") == expected,"RESUME_UNIT_BINDING_CHANGED")
        def build(dest):
            fn(dest)
            save(dest/"run_binding.json",expected)
        super().unit(name,build)


def locations(args):
    check(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,60}",args.run_name), "INVALID_RUN_NAME")
    out = BASE/args.run_name
    check(out.resolve() == out, "OUTPUT_PATH_REDIRECTED")
    return out


def sources(args,out):
    def local(path):
        p = path.absolute()
        check(p.is_dir() and p.resolve() == p,"SOURCE_DIRECTORY_MISSING_OR_REDIRECTED")
        return p
    ex, gc = local(args.exaone_run),local(args.gc_run)
    ref_name = read(ex/"plan.json")["reference_run"]
    check(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,60}",ref_name), "INVALID_C_RUN_NAME")
    cdir = local(args.c_run or ROOT/"outputs/stage3_pod_c"/ref_name)
    cache = local(args.calibration_cache) if args.calibration_cache else None
    if cache is None and any(gc.glob("calibration_*")):
        cache = gc
    for source in [ex,gc,cdir, *([cache] if cache else [])]:
        check(not out.is_relative_to(source) and not source.is_relative_to(out),"RUN_DIRECTORIES_OVERLAP")
    return ex,gc,cdir,cache


def safe_rows(rows):
    # report prints only a typed, predeclared aggregate grid.
    import math
    from comparison import OLD,NEW
    from stats import AP, METRICS
    expected = {(c,g,p,m) for c in COHORTS for g,p in PANELS for m in METRICS}
    check(len(rows) == len(expected), "REPORT_GRID_INVALID")
    result = []
    for row in rows:
        key = tuple(row[k] for k in ("cohort","group","pod","metric"))
        check(key in expected, "REPORT_GRID_INVALID")
        expected.remove(key)
        public = dict(zip(("cohort","group","pod","metric"),key))
        public["status"] = row["status"]
        if row["status"] != "SUPPRESSED":
            check(row["status"] == "AVAILABLE","REPORT_STATUS_INVALID")
            for model in (OLD,NEW,"difference"):
                v = row[model]
                fields = ["estimate","low","high","valid","status"]
                if model == "difference" and key[-1] == AP:
                    fields.extend(("p","p_holm"))
                check(v["status"] in ("ESTIMATED","NONESTIMABLE_INSUFFICIENT_VALID_REPLICATES")
                      and type(v["valid"]) is int and 0 <= v["valid"] <= 2000
                      and all(v[k] is None or type(v[k]) in (float,int) and math.isfinite(v[k])
                              for k in fields if k != "status"),"REPORT_INTERVAL_INVALID")
                public[model] = {k:v[k] for k in fields}
        result.append(public)
    return result


def output_table(dest,store):
    from comparison import adjust,OLD,NEW
    rows = safe_rows(adjust([r for stage in COHORTS for r in read(store.file(stage,"metrics.json"))]))
    save(dest/"performance.json",rows)
    with (dest/"performance.csv").open("x",newline="",encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(("cohort","group","POD","metric","estimate_for","estimate","lower_95","upper_95",
                    "valid","interval_status","P","Holm_P","release"))
        for row in rows:
            for model in (OLD,NEW,"difference"):
                v = row.get(model,{})
                w.writerow((row["cohort"],row["group"],row["pod"],row["metric"],
                            NEW+" minus "+OLD if model=="difference" else model,
                            *(v.get(k) for k in ("estimate","low","high","valid","status","p","p_holm")),
                            row["status"]))


def execute(args,store,paths):
    import numpy as np
    from archive import Blocks, Receipts, exaone_source, gc_source, REPLAY_ATOL, ENSEMBLE_ATOL
    from comparison import (axes, temporal, audit_temporal, audit_development, calibration_binding,
                            collect_g, train_head, evaluate, cached_calibration, cal_axis, split)
    from frozen import Study
    ex,old,cdir,cache = paths
    gc = gc_source(ROOT,old,cdir)
    classifiers = exaone_source(ROOT,ex,cdir)
    study = Study(ROOT,cdir)
    check(study.plan["encoder"] == "klue/bert-base" and study.plan["nursing"] == "historical_daily_text"
          and study.plan["clock_features"] is False,"C_INPUT_METHOD_CHANGED")
    dev_axis = axes(study.dev.episodes,study.frame)
    panels = {stage:temporal(study,stage) for stage in COHORTS}
    check(panels["validation"].epochs == panels["test"].epochs and len(panels["test"].epochs)==5,
          "HISTORICAL_G_EPOCH_SET_CHANGED")
    patient_sets = [set(dev_axis["patient"]),*(set(d.axis["patient"]) for d in panels.values())]
    check(all(patient_sets[i].isdisjoint(patient_sets[j]) for i,j in ((0,1),(0,2),(1,2))),
          "COHORT_PATIENT_OVERLAP")
    dev_digest = study.lock["binding"]["development"]
    blocks = {"development":Blocks(ex,"development",dev_digest,len(study.folds))}
    for stage,data in panels.items():
        blocks[stage] = Blocks(ex,stage,data.inputs,len(data.axis["patient"]))

    cached = Receipts(cache) if cache else None
    available = set()
    if cached:
        names = {p.name for p in cache.glob("calibration_*")}
        check(names and names <= {f"calibration_{k}" for k in range(5)}, "CALIBRATION_CACHE_FORMAT_INVALID")
        available = {k for k in range(5) if f"calibration_{k}" in names}
        for k in available:
            for filename in ("binding.json","G.npz"):
                cached.file(f"calibration_{k}",filename)

    def snapshot():
        ex_files = ["plan.json","train/complete.json","complete.json",
                    *(f"train/fold_{k}.joblib" for k in range(5))]
        for stage in COHORTS:
            ex_files.extend(f"{stage}/{f}" for f in ("complete.json","aggregate.json","predictions.npz"))
        block_marks = {}
        for name,block in blocks.items():
            h = sha256((block.folder/"binding.json").read_bytes())
            for a,_,_ in block.receipts:
                h.update((block.folder/f"block_{a:06d}/complete.json").read_bytes())
            block_marks[name] = h.hexdigest()
        return dict(protocol=PROTOCOL,ex=str(ex),gc=str(old),c=str(cdir),
                    calibration_cache=str(cache) if cache else None,
                    ex_files={f:digest(ex/f) for f in ex_files},blocks=block_marks,
                    gc_plan=digest(old/"plan.json"),gc_units=dict(gc.hashes),
                    calibration_units={} if cached is None else dict(cached.hashes),
                    implementation={p.name:digest(p) for p in sorted(HERE.glob("*.py"))},
                    positive="ERAS failure", records="nursing and five approved physician record types",
                    g="same Stage 3 structured_gru checkpoints", calibration="(k+1)%5",
                    head_settings=study.cfg["fusion_training"],inputs=["G logit","EXAONE decision_function"],
                    ensemble="arithmetic mean of five sigmoid probabilities", fit="development calibration only",
                    comparison="G+EXAONE minus G+C", primary="failure_average_precision",
                    ap_family=[[stage,g,p] for stage in COHORTS for g,p in PANELS],
                    bootstrap={"unit":"whole-cohort patient cluster then landmark","seed":20260830,
                               "replicates":2000,"minimum_valid":1900,"ci":"percentile 95%","adjustment":"Holm"},
                    probability_atol=REPLAY_ATOL,exaone_ensemble_atol=ENSEMBLE_ATOL,rtol=0)

    lock = store.path/"plan.json"
    plan = snapshot()
    if lock.exists():
        check(read(lock) == plan, "RESUME_SOURCE_OR_PROTOCOL_CHANGED")
    else:
        save(lock,plan)
    store.plan_digest = digest(lock)
    for name,block in blocks.items():
        unit = "verify_"+name
        if (store.path/unit).exists():
            # Even if our private logits are reusable, a missing or replaced
            # source block must stop the run. The producer lacks a master vector digest.
            for _ in block.stream():
                pass
        if name == "development":
            store.unit(unit,lambda dest:audit_development(dest,study,dev_axis,block,classifiers))
        else:
            store.unit(unit,lambda dest:audit_temporal(dest,study,gc,ex,name,panels[name],block,classifiers))
    if available:
        with np.load(store.file("verify_development","inputs.npz"),allow_pickle=False) as dev:
            for k in sorted(available):
                _,cal,_ = split(study,k)
                binding = calibration_binding(study,k,panels["validation"].epochs[k],dev_digest)
                cached_calibration(cached,k,binding,cal_axis(dev,cal))
    check(snapshot() == plan,"INPUT_CHANGED_DURING_PREFLIGHT")
    if args.action == "preflight":
        if (store.path/"share").is_dir():
            store.file("share","performance.json")
            return "COMPLETE"
        return "PREFLIGHT_COMPLETE"
    with np.load(store.file("verify_development","inputs.npz"),allow_pickle=False) as dev:
        for k in range(5):
            binding = calibration_binding(study,k,panels["validation"].epochs[k],dev_digest)
            store.unit(f"calibration_{k}",lambda dest:collect_g(dest,study,k,dev,cached,binding))
            store.unit(f"head_{k}",lambda dest:train_head(dest,study,k,dev,store,binding))
    for stage in COHORTS:
        store.unit(stage,lambda dest:evaluate(dest,study,gc,store,stage))
    check(snapshot() == plan and all(digest(old/name) == h for name,h in gc.hashes.items())
          and all(digest(Path(name)) == h for name,h in read(old/"plan.json")["inputs"].items()),
          "INPUT_CHANGED_DURING_COMPARISON")
    store.unit("share",lambda dest:output_table(dest,store))
    return "COMPLETE"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action",required=True)
    for action in ("preflight","run","status","report"):
        p = sub.add_parser(action)
        p.add_argument("--run-name",required=True)
        if action in ("preflight","run"):
            p.add_argument("--exaone-run",type=Path,required=True)
            p.add_argument("--gc-run",type=Path,required=True)
            p.add_argument("--c-run",type=Path)
            p.add_argument("--calibration-cache",type=Path,
                           help="같은 결속 규약으로 생성된 calibration_<k> 단위들을 가진 별도 실행 경로")
    args = parser.parse_args()
    out = locations(args)
    if args.action == "status":
        print(json.dumps(state(out)))
        return
    if args.action == "report":
        from archive import Receipts
        check(state(out)["status"] == "COMPLETE","RUN_NOT_COMPLETE")
        receipt = Receipts(out)
        check(read(receipt.file("share","run_binding.json")) == {"plan_sha256":digest(out/"plan.json"),"unit":"share"},
              "REPORT_PLAN_BINDING_CHANGED")
        for row in safe_rows(read(receipt.file("share","performance.json"))):
            print(json.dumps(row,ensure_ascii=False,allow_nan=False))
        return
    os.umask(0o077)
    # Check separation before creating any outputs, even for invalid user paths.
    for val in (args.exaone_run,args.gc_run,args.c_run,args.calibration_cache):
        if val:
            check(not out.is_relative_to(val.resolve()) and not val.resolve().is_relative_to(out),
                  "RUN_DIRECTORIES_OVERLAP")
    out.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
    with claim(out.parent/("."+out.name+".lock")):
        if out.exists() and not (out/"plan.json").exists():
            check(all(p.name=="state.json" for p in out.iterdir()),"UNBOUND_OUTPUT_DIRECTORY")
        out.mkdir(mode=0o700,exist_ok=True)
        with os.fdopen(os.dup(1),"w",buffering=1) as console, open(os.devnull,"w") as quiet:
            os.dup2(quiet.fileno(),1)
            os.dup2(quiet.fileno(),2)
            emit = lambda line:print(line,file=console,flush=True)
            store = BoundStore(out,emit)
            try:
                store.current = "source_checks"
                save(out/"state.json",dict(status="RUNNING",stage=store.current))
                emit("START source_checks")
                result = execute(args,store,sources(args,out))
                save(out/"state.json",dict(status=result))
                emit(result)
            except Exception as exc:
                trusted = {"evaluation_contract","train","c_only.pipeline","validation","stage3_exaone_c.compare"}
                label = str(exc) if isinstance(exc,Contract) or type(exc).__module__ in trusted else ""
                code = label if re.fullmatch("[A-Z][A-Z0-9_]{3,75}",label) else type(exc).__name__
                save(out/"state.json",dict(status="FAILED",stage=store.current,code=code))
                emit("FAILED "+store.current+" "+code)
                raise SystemExit(2) from None


if __name__ == "__main__":
    try:
        configure(ROOT)
        main()
    except (OSError,ValueError,KeyError) as exc:
        raise SystemExit(str(exc) if isinstance(exc,Contract) else "INVALID_RUN_OR_REPORT") from None
