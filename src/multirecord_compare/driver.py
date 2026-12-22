"""동일 실행명 잠금과 해시로 검증하는 원내 전용 단계 저장. import 시 IO 없음."""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile

from stats import COHORTS, Contract, check, family_plan

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path,value):
    with tempfile.NamedTemporaryFile("w",dir=path.parent,delete=False,encoding="utf-8") as f:
        temp = Path(f.name)
        try:
            json.dump(value,f,allow_nan=False,ensure_ascii=False,sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    os.replace(temp,path)


@contextmanager
def claim(path):
    with path.open("a+b") as stream:
        try:
            fcntl.flock(stream,fcntl.LOCK_NB | fcntl.LOCK_EX)
        except BlockingIOError:
            raise Contract("WORKER_ALREADY_RUNNING") from None
        yield


def state(path):
    lock = path.parent/("."+path.name+".lock")
    info = read(path/"state.json") if (path/"state.json").is_file() else {"status":"NOT_STARTED"}
    active = False
    if lock.is_file():
        with lock.open("rb") as f:
            try:
                fcntl.flock(f,fcntl.LOCK_NB|fcntl.LOCK_SH)
            except BlockingIOError:
                active = True
    if info["status"]=="RUNNING" and not active:
        info["status"] = "INTERRUPTED"
    return dict(info,active=active)


class Store:
    json = staticmethod(save)

    def __init__(self,path,emit=print):
        self.path,self.emit = path,emit
        self.checked = set()
        self.current = "setup"

    def unit(self,name,fn):
        self.current = name
        target = self.path/name
        if name in self.checked:
            return
        save(self.path/"state.json",{"status":"RUNNING","stage":name})
        if target.exists():
            stamp = read(target/"complete.json")
            check(stamp["unit"] == name and stamp["files"] and
                  all((target/f).is_file() and digest(target/f)==d for f,d in stamp["files"].items()),
                  "COMPLETED_ARTIFACT_CHANGED")
            self.checked.add(name)
            self.emit("REUSE "+name)
            return
        self.emit("START "+name)
        with tempfile.TemporaryDirectory(dir=self.path,prefix=".partial_") as tmp:
            pending = Path(tmp)/"stage"
            pending.mkdir(mode=0o700)
            fn(pending)
            files = {p.name:digest(p) for p in pending.iterdir() if p.is_file()}
            check(files and "complete.json" not in files,"STAGE_ARTIFACT_MISSING")
            save(pending/"complete.json",{"unit":name,"files":files})
            pending.rename(target)
        self.checked.add(name)
        self.emit("COMPLETE "+name)

    def file(self,name,filename):
        if name not in self.checked:
            def missing(_):
                raise Contract("DEPENDENCY_STAGE_MISSING")
            self.unit(name,missing)
        path = self.path/name/filename
        check(filename in read(path.parent/"complete.json")["files"],"DEPENDENCY_ARTIFACT_MISSING")
        return path


def configure(root):
    paths = [root/"src"/d for d in ("stage3_multirecord_v1_20261120","stage3_resumable_20261016",
            "stage3_validation_20261017","stage3_test_20261017","stage3_xai_20261026","stage3_clinical_metrics_20261022","")]
    sys.path[1:1] = [str(p) for p in paths]


def manifest(root,cdir):
    from c_only.pipeline import signature
    from importlib.metadata import version
    check((cdir/"plan.json").is_file() and (cdir/"state.json").is_file(),"AC_RUN_MISSING")
    check(read(cdir/"state.json").get("status")=="TEST_COMPLETE","AC_RUN_INCOMPLETE")
    plan = read(cdir/"plan.json")
    base = Path(plan["baseline"])/"checkpoints"
    immutable = [cdir/"plan.json",cdir/"train/complete.json",cdir/"development_binding.json",
                 Path(plan["approved"]),base/"run.json",base.parent/"experiments.json"]
    for folder,names in (("stage3_xai_20261026",("xai_source","xai_compute")),
                         ("stage3_clinical_metrics_20261022",("clinical_source",)),
                         ("stage3_validation_20261017",("p3_stage3_validation_metrics",))):
        immutable.extend(root/"src"/folder/(n+".py") for n in names)
    for stage in COHORTS:
        historic = Path(plan[stage])
        immutable.extend((historic,historic.with_name(stage+".json"),cdir/stage/"aggregate.json",
                          cdir/stage/"predictions.npz",cdir/(stage+"_binding.json")))
        immutable.extend(cdir/("."+stage+"_folds")/f"fold_{k}.pt" for k in range(5))
    for k in range(5):
        immutable.extend(base/f"fold_{k}"/(n+".pt") for n in ("complete","structured_gru","nursing_transformer","late_logistic"))
        immutable.append(cdir/"train"/f"fold_{k}"/"best.pt")
    missing = {"structured_gru.pt":"HISTORICAL_G_CHECKPOINT_MISSING",
               "nursing_transformer.pt":"HISTORICAL_A_CHECKPOINT_MISSING",
               "late_logistic.pt":"HISTORICAL_GA_CHECKPOINT_MISSING",
               "inference_state.pt":"HISTORICAL_TEMPORAL_PREDICTIONS_MISSING",
               "best.pt":"C_CHECKPOINT_MISSING", "predictions.npz":"AC_PREDICTIONS_MISSING",
               "aggregate.json":"AC_AGGREGATE_MISSING", "validation.json":"HISTORICAL_VALIDATION_REPORT_MISSING",
               "test.json":"HISTORICAL_TEST_REPORT_MISSING"}
    for p in immutable:
        if not p.is_file():
            code = "C_FOLD_PREDICTIONS_MISSING" if p.name.startswith("fold_") else "REQUIRED_ARCHIVE_OR_SOURCE_MISSING"
            raise Contract(missing.get(p.name,code))
    return dict(protocol="compare_ac_gc_v1", c_run=cdir.name, c_source=signature(root),
                implementation={p.name:digest(p) for p in [*sorted(HERE.glob("*.py")),HERE/"run.sh"]},
                inputs={str(p):digest(p) for p in immutable},
                versions={p:version(p) for p in ("torch","numpy","pandas","transformers","scikit-learn","matplotlib")},
                families=family_plan(), model_comparisons=12, bootstrap=2000, minimum_valid=1900,
                archival_status={"stage1_logistic":"별도 보관본 미확인","independent_stage2_gru":"별도 보관본 미확인"})


def execute(args,store,root,cdir):
    from frozen import Study
    from analysis_steps import preflight,fit,evaluate,xai
    from report import figures,tables
    configure_plan = manifest(root,cdir)
    # JSON 왕복으로 열거된 tuple/list를 같은 표현으로 비교한다.
    setup = store.path/"plan.json"
    if setup.exists():
        check(read(setup)==json.loads(json.dumps(configure_plan)),"RUN_INPUT_OR_CODE_CHANGED")
    else:
        save(setup,configure_plan)
    cached = []
    def study():
        if not cached:
            cached.append(Study(root,cdir))
        return cached[0]
    store.unit("preflight",lambda out:preflight(study(),store,out))
    for stage in COHORTS:
        for k in range(5):
            store.file(f"replay_{stage}_{k}","raw.npz")
    if args.command == "preflight":
        if (store.path/"share/complete.json").is_file():
            store.file("share","methods.json")
            return "COMPLETE"
        return "PREFLIGHT_COMPLETE"
    store.unit("fit",lambda out:fit(study(),store,out))
    for k in range(5):
        store.file(f"head_{k}","head.pt")
    # 부모 단계 완료 후에도 재개 시 실제 소비하는 각 하위 파일을 검증한다.
    for stage in COHORTS:
        store.unit(stage,lambda out,stage=stage:evaluate(study(),store,out,stage))
    for stage in COHORTS:
        store.unit("xai_"+stage,lambda out,stage=stage:xai(study(),store,out,stage))
    def report(out):
        check(manifest(root,cdir) == configure_plan, "SOURCE_CHANGED_DURING_EXECUTION")
        perf,xrows = [],[]
        for stage in COHORTS:
            perf.extend(read(store.file(stage,"metrics.json")))
            xrows.extend(read(store.file("xai_"+stage,"rows.json")))
        contrasts = tables(out,perf,xrows)
        figures(out,contrasts,xrows)
        save(out/"methods.json", dict(stage3_models={"A":"primary nursing","C":cdir.name,
             "G":"Stage 3 structured_gru.pt","G+A":"original late_logistic.pt","G+C":"fixed development head"},
             other_models=configure_plan["archival_status"], comparison_ap_hypotheses=12,xai_ap_hypotheses=len(xrows),
             confidence_intervals="individual patient-cluster percentile",ap_p="two-sided null-centered bootstrap with plus one",
             inference="exploratory after inspection of AC results",positive="ERAS failure",minimum_distinct_patients=10,
             exposure="fraction of evaluable episodes with retained input through the landmark",
             structured_exposure="model input including fold imputation and carried state; not frequency of direct measurement",
             mask_effect="full minus masked; fixed model dependence",mean_change_population="exposed episodes",
             delta_ap_population="all evaluable episodes",preoperative_form_timing="form date proxy",
             ci_valid_minimum=1900,stage1_stage2_refit=False))
    store.unit("share",report)
    return "COMPLETE"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command",choices=("preflight","run","status"))
    parser.add_argument("--run-name",default="ac_pod01_compare")
    parser.add_argument("--c-run-name",default="ac_pod01")
    args=parser.parse_args()
    for name in (args.run_name,args.c_run_name):
        check(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,60}",name),"INVALID_RUN_NAME")
    path = ROOT/"outputs"/"multirecord_compare"/args.run_name
    check(path.resolve()==path,"REDIRECTED_RUN_DIRECTORY")
    if args.command=="status":
        print(json.dumps(state(path)))
        return
    os.umask(0o077)
    path.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
    with claim(path.parent/("."+path.name+".lock")):
        path.mkdir(mode=0o700,exist_ok=True)
        # 외부 로더와 네이티브 라이브러리 출력을 차단하고 사전 정의한 단계/오류만 기록한다.
        with os.fdopen(os.dup(1),"w",buffering=1) as console, open(os.devnull,"w") as quiet:
            os.dup2(quiet.fileno(),1)
            os.dup2(quiet.fileno(),2)
            emit=lambda line:print(line,file=console,flush=True)
            store=Store(path,emit)
            try:
                configure(ROOT)
                save(path/"state.json",{"status":"RUNNING","stage":"setup"})
                result=execute(args,store,ROOT,ROOT/"outputs/stage3_pod_c"/args.c_run_name)
                save(path/"state.json",{"status":result})
                emit(result)
            except Exception as exc:
                code = str(exc) if isinstance(exc,Contract) else type(exc).__name__
                # 외부 계약 예외는 코드형 메시지만 전달한다. 경로/자료 값은 전파하지 않는다.
                if type(exc).__module__ in ("c_only.pipeline","evaluation_contract","train","clinical_source",
                       "p3_stage3_validate_ensemble","xai_source") and re.fullmatch("[A-Z][A-Z0-9_]{4,79}",str(exc)):
                    code=str(exc)
                save(path/"state.json",{"status":"FAILED","stage":store.current,"code":code})
                emit("FAILED "+store.current+" "+code)
                raise SystemExit(2) from None


if __name__=="__main__":
    try:
        main()
    except Contract as error:
        raise SystemExit(str(error)) from None
