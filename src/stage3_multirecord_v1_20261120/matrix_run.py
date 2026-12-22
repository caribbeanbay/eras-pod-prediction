"""연구자가 호출하는 단일 서버 순차 실행기. 파일 잠금은 프로세스 종료·재부팅 시 해제된다."""
import argparse
from contextlib import contextmanager
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import train
from catalog import load_final
from documents import MODES
from text_estimators import LEARNERS, QWEN_ID, QWEN_REVISION

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def publish(path, value):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as tmp:
        temp = Path(tmp.name)
        try:
            json.dump(value,tmp,ensure_ascii=False,allow_nan=False)
            tmp.flush()
            os.fsync(tmp.fileno())
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp,path)
    finally:
        temp.unlink(missing_ok=True)


def code_signature():
    digest = sha256()
    for name in sorted(HERE.glob("*.py")):
        digest.update(name.name.encode()+b"\0"+name.read_bytes())
    return digest.hexdigest()


def resolve_approval(path, receipt_path, *, required=False):
    if receipt_path and receipt_path.is_file():
        receipt = read(receipt_path)
        if str(path.resolve()) in (receipt["base"], receipt["approved"]):
            reviewed = Path(receipt["approved"])
            if load_final(reviewed)[1] != receipt["binding"][0]:
                raise ValueError("APPROVAL_CHANGED_AFTER_REVIEW")
            return reviewed, receipt["binding"]
    if required:
        raise ValueError("RUN_DOCUMENTS_TO_REVIEW_INPUTS")
    return path, None


def build_plan(args):
    learners = list(dict.fromkeys(args.models.split(",")))
    if "klue" not in learners or any(m not in LEARNERS for m in learners):
        raise ValueError("MODELS_REQUIRE_KLUE_AND_SUPPORTED_NAMES")
    learners = [m for m in LEARNERS if m in learners]
    args.approved, reviewed = resolve_approval(args.approved, args.review_receipt, required=True)
    _, digest = load_final(args.approved)
    return {"root":str(args.root.resolve()),"run":args.run_name,"models":learners,
            "review_binding":reviewed,"approved":str(args.approved.resolve()),"approval_sha256":digest,"source_sha256":code_signature(),
            "baseline":str(args.baseline_train.resolve()),"validation":str(args.validation_state.resolve()),
            "test":str(args.test_state.resolve()),"qwen":[QWEN_ID,QWEN_REVISION],"bootstrap":2000,
            "runtime_python":str(Path(sys.executable).absolute()),
            "local_cache":{k:os.environ[k] for k in ("HF_HOME", "HF_HUB_CACHE", "TRANSFORMERS_CACHE")
                           if k in os.environ}}


def jobs(plan,directory):
    python = plan["runtime_python"]
    common = ["--root",plan["root"],"--run-name",plan["run"],"--allowlist",plan["approved"],
              "--baseline-train",plan["baseline"]]
    items = [(m,k) for m in plan["models"] for k in MODES if (m,k)!=("klue","nursing")]
    yield "preflight",[python,str(HERE/"train.py"),"preflight",*common],None
    if "qwen" in plan["models"]:
        yield "gpu-check", [python,str(HERE/"matrix_run.py"),"gpu-check"], None
    for m,k in items:
        sub = directory/f"{m}-{k}"
        yield "train/"+sub.name,[python,str(HERE/"train.py"),"train",*common,"--learner",m,"--input-mode",k,
                                  "--resume"],sub/"training_complete.json"
    for cohort in ("validation","test"):
        for m,k in items:
            sub = directory/f"{m}-{k}"
            yield cohort+"/"+sub.name,[python,str(HERE/"validation.py"),"--cohort",cohort,
                "--baseline-state",plan[cohort],*common,"--learner",m,"--input-mode",k],sub/cohort/"aggregate.json"
        yield cohort+"/tables",[python,str(HERE/"matrix_run.py"),"table","--root",plan["root"],
                                "--run-name",plan["run"],"--cohort",cohort],directory/(cohort+"_tables")/"complete.json"
    for cohort in ("validation","test"):
        yield "xai/"+cohort,[python,str(HERE/"validation.py"),"--xai","--cohort",cohort,"--baseline-state",
                             plan[cohort],*common],directory/"klue-both"/cohort/"record_type_xai.json"


def finished(stage, marker):
    if marker is None or not marker.is_file():
        return False
    result = read(marker)
    group = stage.split("/")[0]
    expected = ("TABLES_COMPLETE" if stage.endswith("/tables") else
                {"train":"TRAIN_COMPLETE","validation":"VALIDATION_COMPLETE","test":"TEST_COMPLETE",
                 "xai":"XAI_COMPLETE"}[group])
    if result.get("status") != expected:
        raise ValueError("INCOMPLETE_STAGE_ARTIFACT")
    return True


def drive(directory, sequence, execute):
    state_file = directory/"state.json"
    state = read(state_file) if state_file.exists() else {"done":[]}
    for stage, argv, marker in sequence:
        complete = finished(stage,marker)
        if stage in state["done"]:
            if marker is not None and not complete:
                raise ValueError("COMPLETED_ARTIFACT_MISSING")
            continue
        state.update(status="RUNNING",stage=stage)
        publish(state_file,state)
        try:
            if not complete:
                execute(argv)
                if marker is not None and not finished(stage,marker):
                    raise ValueError("STAGE_DID_NOT_PUBLISH")
        except BaseException:
            state.update(status="FAILED")
            publish(state_file,state)
            raise
        state["done"].append(stage)
        publish(state_file,state)
    state.update(status="COMPLETE",stage="COMPLETE")
    publish(state_file,state)


@contextmanager
def claim(path):
    with path.open("a+b") as stream:
        try:
            fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("MATRIX_WORKER_ALREADY_RUNNING") from None
        yield stream


def launch(args, directory):
    directory.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
    with claim(directory.parent/"matrix-gpu.lock") as gpu:
        if args.action=="start":
            plan = build_plan(args)
            if directory.exists():
                raise ValueError("RUN_EXISTS_USE_RESUME")
            with tempfile.TemporaryDirectory(dir=directory.parent) as work:
                pending = Path(work) / "run"
                pending.mkdir(mode=0o700)
                publish(pending / "plan.json", plan)
                pending.rename(directory)
        else:
            plan = read(directory/"plan.json")
        if (load_final(plan["approved"])[1] != plan["approval_sha256"] or code_signature()!=plan["source_sha256"]
                or plan["root"]!=str(args.root.resolve()) or plan["run"]!=args.run_name):
            raise ValueError("REVIEWED_INPUT_OR_CODE_CHANGED")
        with claim(directory/"worker.lock") as runlock, (directory/"worker.log").open("ab") as log:
            fds = (gpu.fileno(),runlock.fileno())
            child = subprocess.Popen([plan["runtime_python"],"-u",str(HERE/"matrix_run.py"),"worker",
                "--root",plan["root"],"--run-name",plan["run"],"--lock-fds",*(str(i) for i in fds)],
                stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True,pass_fds=fds)
        print(f"PID={child.pid}  run={plan['run']}  log={directory/'worker.log'}")


def gpu_check():
    import torch
    from text_estimators import FrozenEncoder
    torch.cuda.reset_peak_memory_stats()
    features, stats = FrozenEncoder().embed_days([("가상 기록 " * 2500,)*2+("",)*5])
    if features.shape!=(1,7,1024) or stats["chunks"]<4:
        raise ValueError("QWEN_GPU_SMOKE_FAILED")
    print(json.dumps({"status":"GPU_CHECK_COMPLETE","device":torch.cuda.get_device_name(),
                      "peak_allocated_bytes":torch.cuda.max_memory_allocated(),"chunks":stats["chunks"]}))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("start","resume","status","worker","table","gpu-check","approved"))
    parser.add_argument("--root",type=Path,default=Path.cwd())
    parser.add_argument("--run-name",default="multirecord_matrix_v6")
    parser.add_argument("--approved",type=Path)
    parser.add_argument("--review-receipt",type=Path)
    parser.add_argument("--baseline-train",type=Path)
    parser.add_argument("--validation-state",type=Path)
    parser.add_argument("--test-state",type=Path)
    parser.add_argument("--models",default="klue,qwen,tfidf")
    parser.add_argument("--lock-fds",type=int,nargs=2)
    parser.add_argument("--cohort",choices=("validation","test"))
    args=parser.parse_args()
    os.umask(0o077)
    if args.action=="approved":
        print(resolve_approval(args.approved, args.review_receipt)[0])
        return
    directory=train.run_directory(args.root,args.run_name)
    if args.action=="gpu-check":
        if args.lock_fds:
            gpu_check()
        else:
            directory.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            with claim(directory.parent/"matrix-gpu.lock"):
                gpu_check()
    elif args.action in ("start","resume"):
        launch(args,directory)
    elif args.action=="status":
        state = read(directory/"state.json") if (directory/"state.json").exists() else {"status":"NOT_STARTED"}
        if (directory/"worker.lock").exists():
            try:
                with claim(directory/"worker.lock"):
                    if state["status"]=="RUNNING":
                        state["status"]="INTERRUPTED"
            except ValueError:
                state["worker"]="ACTIVE"
        print(json.dumps(state,ensure_ascii=False))
    elif args.action=="table":
        from matrix_report import build_table
        train.configure_runtime(args.root)
        from p3_stage3_fusion_experiments import paired_delta
        build_table(directory,args.cohort,read(directory/"plan.json")["models"],paired_delta)
    else:
        if not args.lock_fds:
            raise ValueError("START_OR_RESUME_REQUIRED")
        plan=read(directory/"plan.json")
        for key in ("HF_HOME", "HF_HUB_CACHE", "TRANSFORMERS_CACHE"):
            os.environ.pop(key, None)
        os.environ.update(plan.get("local_cache", {}))
        os.environ.pop("ERAS_MATRIX_REVIEW_BINDING",None)
        if plan["review_binding"]:
            os.environ["ERAS_MATRIX_REVIEW_BINDING"]=json.dumps(plan["review_binding"])
        def execute(argv):
            if load_final(plan["approved"])[1] != plan["approval_sha256"] or code_signature()!=plan["source_sha256"]:
                raise ValueError("REVIEWED_INPUT_OR_CODE_CHANGED")
            if argv[-1] == "gpu-check":
                argv = [*argv, "--lock-fds", *(str(fd) for fd in args.lock_fds)]
            subprocess.run(argv, cwd=plan["root"], check=True, pass_fds=tuple(args.lock_fds))
        drive(directory,jobs(plan,directory),execute)


if __name__=="__main__":
    try:
        main()
    except (ValueError,OSError,subprocess.SubprocessError) as error:
        reason=str(error)
        code=reason if reason.isidentifier() and reason.isupper() else type(error).__name__
        raise SystemExit("MATRIX_INCOMPLETE "+code)
