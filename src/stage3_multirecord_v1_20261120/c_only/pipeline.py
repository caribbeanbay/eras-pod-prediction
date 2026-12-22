"""run-c의 포그라운드 제어 및 읽기 전용 상태 조회."""
import argparse
import fcntl
from hashlib import sha256
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from catalog import load_final
from evaluation_contract import checkpoint_digest
from matrix_run import claim, publish, read, resolve_approval
from validation import LANDMARKS

STAGES = ("train", "validation", "test")
RULE = "calibration_group_cutoff_failure_average_precision"
METRICS = {"failure_auroc", "failure_average_precision", "brier_score"}


class PipelineError(ValueError):
    """이 모듈이 정의한 식별정보 없는 상수 코드."""


def require(condition, code):
    if not condition:
        raise PipelineError(code)


def bind(path, value):
    if path.exists():
        require(read(path) == value, "RUN_BINDING_CHANGED")
    else:
        publish(path, value)


def run_path(root, name):
    require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,50}", name), "INVALID_RUN_NAME")
    path = root.resolve() / "outputs" / "stage3_pod_c" / name
    require(path.resolve() == path, "REDIRECTED_RUN")
    return path


def signature(root):
    h = sha256()
    src = root / "src"
    files = [*sorted(HERE.glob("*.py"))]
    files.extend(HERE.parent/(name+".py") for name in (
        "train","validation","documents","records","evaluation_contract","catalog","form_catalog",
        "form_episodes","matrix_run"))
    for folder, names in (
        ("stage3_validation_20261017", ("p3_stage3_validate_ensemble", "p3_stage3_validation_source")),
        ("stage3_test_20261017", ("p3_stage3_test_source",)),
        ("", ("p3_stage2_structured_dynamic_temporal_validation_v3_1", "p3_stage1_temporal_validation_v2",
              "p3_stage1_calibration_lock")),
    ):
        files.extend(src/folder/(n+".py") for n in names)
    for file in files:
        h.update(str(file.relative_to(src)).encode() + b"\0" + file.read_bytes())
    return h.hexdigest()


def plan_for(args):
    approved, receipt = resolve_approval(args.approved, args.review_receipt)
    require(approved.is_file(), "APPROVED_FORMS_MISSING")
    rules, digest = load_final(approved)
    require(bool(rules), "NO_APPROVED_PHYSICIAN_FIELDS")
    return dict(protocol="pod_c_v1", run=args.run_name, root=str(args.root.resolve()),
                python=str(args.root.resolve()/".venv/bin/python"), code=signature(args.root.resolve()),
                approved=str(approved.resolve()), approval_digest=digest, review_binding=receipt,
                baseline=str(args.baseline_train.resolve()), validation=str(args.validation_state.resolve()),
                test=str(args.test_state.resolve()), encoder="klue/bert-base", nursing="historical_daily_text",
                clock_features=False, bootstrap=2000, seed=20260830, python_version=sys.version.split()[0],
                packages={p:version(p) for p in ("numpy","torch","transformers","tokenizers","scikit-learn","scipy")})


def verify_stage(directory, stage, plan):
    marker = directory/stage/("complete.json" if stage == "train" else "aggregate.json")
    report = read(marker)
    require(report["status"] == stage.upper()+"_COMPLETE" and report["code"] == plan["code"]
            and report["run"] == plan["run"], "WRONG_STAGE_ARTIFACT")
    if stage == "train":
        require(report["folds"] == list(range(5)) and len(report["weights"]) == len(report["epochs"]) == 5
                and all(type(e) is int and e >= 1 for e in report["epochs"])
                and report["binding"] == read(directory/"development_binding.json"), "INCOMPLETE_TRAIN_LOCK")
        for k, digest in enumerate(report["weights"]):
            require(checkpoint_digest(directory/"train"/f"fold_{k}"/"best.pt") == digest, "FROZEN_WEIGHTS_CHANGED")
    else:
        training = read(directory/"train"/"complete.json")
        require(report["cohort"] == stage and report["binding"] == read(directory/(stage+"_binding.json"))
                and report["binding"]["training_sha256"] == checkpoint_digest(directory/"train"/"complete.json")
                and report["epochs"] == training["epochs"] and report["fold_weights"] == [0.2]*5
                and report["bootstrap"] == 2000
                and checkpoint_digest(directory/stage/"predictions.npz") == report["predictions_sha256"],
                "INCOMPLETE_PAIRED_ARTIFACT")
        rows = report["landmarks"]
        require(set(rows) == {f"{g}_POD{p}" for g,p in LANDMARKS}, "LANDMARKS_CHANGED")
        for row in rows.values():
            if row == {"status":"SUPPRESSED"}:
                continue
            require(row["status"] == "AVAILABLE" and all(set(row[m]) == METRICS for m in ("A","C","C_minus_A")),
                    "PAIRED_METRICS_MISSING")
            for model in ("A","C","C_minus_A"):
                for metric in row[model].values():
                    lo, hi = metric["lower_95"], metric["upper_95"]
                    if metric["ci_status"] == "ESTIMATED":
                        bounds_ok = lo is not None and hi is not None and math.isfinite(lo) and math.isfinite(hi) and lo <= hi
                    else:
                        bounds_ok = lo is None and hi is None and metric["ci_status"] == "NONESTIMABLE_INSUFFICIENT_VALID_REPLICATES"
                    require(math.isfinite(metric["estimate"]) and bounds_ok, "METRIC_OR_INTERVAL_MISSING")


def safe_error(error):
    if str(error) == "MATRIX_WORKER_ALREADY_RUNNING":
        return "C_WORKER_ALREADY_RUNNING"
    if isinstance(error, PipelineError):
        return str(error)
    return type(error).__name__


def drive(directory, plan, execute):
    state = directory/"state.json"
    for stage in STAGES:
        publish(state, {"status":"RUNNING", "stage":stage})
        rc = None
        try:
            rc = execute(stage)
            require(rc == 0, "STAGE_PROCESS_FAILED")
            verify_stage(directory, stage, plan)
        except BaseException as error:
            failed = read(state)
            failed.update(status="FAILED", code=failed.get("code", safe_error(error)))
            if rc is not None:
                failed["exit_code"] = rc
            publish(state, failed)
            raise
        event = {"status":stage.upper()+"_COMPLETE", "stage":stage, "exit_code":0}
        publish(state, event)
        print(json.dumps(event), flush=True)


def lock_path(directory):
    return directory.parent/("."+directory.name+".lock")


def status(directory):
    lock = lock_path(directory)
    active = False
    if lock.is_file():
        with lock.open("rb") as stream:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                active = True
            state = read(directory/"state.json") if (directory/"state.json").is_file() else {}
    else:
        state = {}
    if active and not state:
        state["status"] = "STARTING"
    elif not active and (state.get("status") in ("RUNNING","TRAIN_COMPLETE","VALIDATION_COMPLETE")
                         or (not state and directory.exists())):
        state["status"] = "INTERRUPTED"
    state.setdefault("status", "NOT_STARTED")
    return dict(state, worker="ACTIVE" if active else "INACTIVE")


def run(args, directory):
    directory.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    with claim(lock_path(directory)) as lock:
        plan_path = directory/"plan.json"
        state_path = directory/"state.json"
        if args.resume:
            require(directory.is_dir(), "RUN_TO_RESUME_NOT_FOUND")
            if not plan_path.exists():
                require(state_path.is_file() and read(state_path).get("stage") == "setup",
                        "RUN_PLAN_MISSING")
        else:
            require(not directory.exists(), "RUN_EXISTS_USE_RESUME")
            with tempfile.TemporaryDirectory(dir=directory.parent) as tmp:
                pending = Path(tmp)/"run"
                pending.mkdir(mode=0o700)
                publish(pending/"state.json", {"status":"RUNNING", "stage":"setup"})
                pending.rename(directory)
        try:
            plan = plan_for(args)
            if plan_path.exists():
                require(read(plan_path) == plan, "RUN_PLAN_CHANGED")
            else:
                publish(plan_path, plan)
        except Exception as exc:
            publish(state_path, {"status":"FAILED", "stage":"setup", "code":safe_error(exc)})
            raise

        def execute(stage):
            require(signature(args.root.resolve()) == plan["code"]
                    and load_final(Path(plan["approved"]))[1] == plan["approval_digest"], "RUN_INPUT_CHANGED")
            return subprocess.run([plan["python"], "-u", str(HERE/"worker.py"), str(directory), stage, str(lock.fileno())],
                                  cwd=plan["root"], pass_fds=(lock.fileno(),), check=False).returncode

        drive(directory, plan, execute)


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    start = commands.add_parser("run-c")
    query = commands.add_parser("status-c")
    for p in (start, query):
        p.add_argument("--run-name", required=True)
        p.add_argument("--root", type=Path, required=True)
    start.add_argument("--resume", action="store_true")
    for name in ("approved","review-receipt","baseline-train","validation-state","test-state"):
        start.add_argument("--"+name, required=True, type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    directory = run_path(args.root, args.run_name)
    if args.command == "status-c":
        print(json.dumps(status(directory)))
    else:
        run(args, directory)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise SystemExit("C_INCOMPLETE "+safe_error(exc)) from None
