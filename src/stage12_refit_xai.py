"""연구자 서버 전용. 동결 설정 재적합과 재현 판정 후 설명 집계."""
import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import re
import sys

from stage12_refit.core import ATOL, ContractError, check, read, save, sha

MODELS = ("stage1", "stage2")


@contextmanager
def private_console():
    # Also silence native libraries and frozen writers using sys.__stdout__.
    sys.stdout.flush()
    sys.stderr.flush()
    with os.fdopen(os.dup(1), "w", buffering=1) as progress, os.fdopen(os.dup(2), "w") as err:
        with open(os.devnull, "w") as sink:
            os.dup2(sink.fileno(), 1)
            os.dup2(sink.fileno(), 2)
            try:
                yield progress
            finally:
                sys.stdout.flush()
                sys.stderr.flush()
                os.dup2(progress.fileno(), 1)
                os.dup2(err.fileno(), 2)


def code(exc):
    if isinstance(exc, ContractError):
        return str(exc)
    value = getattr(exc, "blocker_code", None)
    return value if isinstance(value, str) and re.fullmatch("[A-Z][A-Z0-9_]{1,80}", value) else type(exc).__name__


def run(root, out, progress):
    from stage12_refit.sources import prepare, references
    from stage12_refit.models import fit_logistic, fit_gru
    from stage12_refit.compare import compare, passed
    from stage12_refit.explain import logistic, gru

    src = Path(__file__).resolve().parent
    manifest = dict(analysis="refit_frozen_configuration", models={}, tuning=False,
                    fit_scope="2016–2023 development only, original order, one full fit per model",
                    outcome="ERAS failure", historical_comparison="common report aggregates only",
                    bootstrap=dict(unit="patient cluster", replicates=2000, seed=20260830, minimum=1900,
                                   interval="2.5 and 97.5 percentiles, linear"),
                    precision=dict(source="unrounded JSON floats and pandas default CSV precision",
                                   policy="Stage12 archive comparison absolute tolerance",
                                   atol=ATOL, rtol=0, counts_and_status="exact", reload="array_equal"),
                    stage1=dict(role="uncalibrated logistic comparator", C=0.01, class_weight=None),
                    stage2=dict(role="independent event-driven GRU", static=33, dynamic=13, epochs=21,
                                seed=42, last_pod={"DG_PPG":4,"TG_PG":6}, landmark={"DG_PPG":2,"TG_PG":3}),
                    analysis_sha256={str(p.relative_to(src)):sha(p) for p in
                                     [src/"stage12_refit_xai.py", *sorted((src/"stage12_refit").glob("*.py"))]})
    comparison = dict(analysis="refit_frozen_configuration", models={})
    summary = dict(analysis="동결 설정으로 새로 적합한 모델의 설명", models={})
    status = dict(stage="PREFLIGHT", model=None, last_completed="RESERVED", failed_models=[],
                  models={m:dict(reload="PENDING", reproduction="PENDING", xai="PENDING") for m in MODELS})

    def publish(stage, model=None):
        status.update(stage=stage, model=model)
        save(out/"status.json", status)
        print(json.dumps(status, ensure_ascii=False), file=progress, flush=True)

    def persist():
        save(out/"manifest.json", manifest)
        save(out/"comparison.json", comparison)
        save(out/"xai_summary.json", summary)

    publish("PREFLIGHT")
    persist()
    try:
        ctx = prepare(root, manifest)
        status["last_completed"] = "PREFLIGHT"
        persist()
    except Exception as exc:
        manifest["preflight_failure"] = code(exc)
        for model in MODELS:
            status["models"][model].update(reload="NOT_RUN", reproduction="NOT_RUN", xai="WITHHELD")
        status["failed_models"] = list(MODELS)
        persist()
        publish("PREFLIGHT_FAILED")
        return 1
    refs, fitted = {}, {}
    for model in MODELS:
        (out/model).mkdir()
        manifest["models"][model] = {}
        comparison["models"][model] = dict(reload="PENDING", reproduction="PENDING", cohorts={})

    def fail(model, exc):
        state = status["models"][model]
        audit = manifest["models"][model]
        record = comparison["models"][model]
        audit.update(failure_stage=status["stage"], failure_code=code(exc),
                     last_completed=state.get("last_completed", "PREFLIGHT"))
        if state["reload"] == "PENDING":
            state["reload"] = record["reload"] = "FAIL" if status["stage"] == "RELOAD_CHECK" else "NOT_RUN"
        if state["reproduction"] == "PENDING":
            state["reproduction"] = record["reproduction"] = "NOT_RUN"
        state["xai"] = "FAILED" if status["stage"] == "XAI" else "WITHHELD"
        summary["models"][model] = dict(status=state["xai"])
        status["failed_models"].append(model)
        persist()
        publish("MODEL_FAILED", model)

    def complete(model, stage):
        status["models"][model]["last_completed"] = stage
        status["last_completed"] = model + "." + stage
        persist()

    for model in MODELS:
        publish("REFERENCE_PREFLIGHT", model)
        try:
            refs[model] = references(ctx, model, manifest["models"][model])
            complete(model, "REFERENCE_PREFLIGHT")
        except Exception as exc:
            fail(model, exc)
    for model in refs:
        publish("DEVELOPMENT_REFIT", model)
        try:
            def saved(stage):
                complete(model, stage)
                publish("RELOAD_CHECK", model)
            fit = fit_logistic if model == "stage1" else fit_gru
            fitted[model] = fit(ctx, out/model, manifest["models"][model], saved)
            record = comparison["models"][model]
            status["models"][model]["reload"] = record["reload"] = "PASS"
            record["reload_checks"] = dict(preprocessing="development, validation, test: exact",
                                            failure_probability="validation and test: exact")
            complete(model, "RELOAD")
        except Exception as exc:
            fail(model, exc)
    for cohort in ("validation", "test"):
        for model, result in fitted.items():
            publish(cohort.upper()+"_COMPARISON", model)
            rows = comparison["models"][model]["cohorts"][cohort] = []
            try:
                compare(ctx, model, cohort, result.scores[cohort], refs[model][cohort],
                        rows, manifest["models"][model])
            except Exception as exc:
                rows.append(dict(key="cohort_comparison", status="FAILED", code=code(exc)))
            if passed(rows):
                complete(model, cohort.upper())
            persist()
    for model, result in fitted.items():
        state = status["models"][model]
        record = comparison["models"][model]
        ok = all(passed(record["cohorts"][cohort]) for cohort in ("validation", "test"))
        state["reproduction"] = record["reproduction"] = "PASS" if ok else "FAIL"
        if not ok:
            publish("REPRODUCTION_CHECK", model)
            fail(model, ContractError("AGGREGATE_REPRODUCTION_FAILED"))
            continue
        publish("XAI", model)
        try:
            explanations = {}
            for cohort in ("validation", "test"):
                explanations[cohort] = (logistic(result, ctx.data[cohort]) if model == "stage1"
                                        else gru(result, ctx, cohort))
            summary["models"][model] = dict(status="PASS", cohorts=explanations)
            state["xai"] = "PASS"
            complete(model, "XAI")
            publish("MODEL_FINISHED", model)
        except Exception as exc:
            fail(model, exc)
    success = not status["failed_models"]
    publish("COMPLETE" if success else "INCOMPLETE")
    return 0 if success else 1


def dispatch(action, root, run_name):
    check(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", run_name), "INVALID_RUN_NAME")
    root = root.resolve()
    check(root == Path(__file__).resolve().parents[1], "SOURCE_ROOT_MISMATCH")
    out = root / "outputs/stage12_refit_xai" / run_name
    check(out.resolve() == out, "OUTPUT_PATH_REDIRECTED")
    if action == "status":
        if not out.is_dir():
            print('{"stage":"NOT_STARTED"}')
            return 0
        status_path = out/"status.json"
        state = read(status_path) if status_path.is_file() else dict(stage="RESERVED")
        lock_path = out/"worker.lock"
        if lock_path.is_file():
            with lock_path.open("rb") as fd:
                try:
                    fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
                    if state["stage"] not in ("COMPLETE", "INCOMPLETE", "PREFLIGHT_FAILED"):
                        state["last_recorded_stage"] = state["stage"]
                        state["stage"] = "INTERRUPTED"
                except BlockingIOError:
                    pass
                if state["stage"] == "INTERRUPTED":
                    active = state.get("model")
                    if active and active not in state.setdefault("failed_models", []):
                        state["failed_models"].append(active)
        print(json.dumps(state, ensure_ascii=False))
        return 0
    os.umask(0o077)
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        out.mkdir(mode=0o700)
    except FileExistsError:
        print('{"stage":"RUN_NAME_ALREADY_RESERVED"}')
        return 2
    with (out/"worker.lock").open("xb") as lock, private_console() as progress:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            return run(root, out, progress)
        except Exception as exc:
            p = out/"status.json"
            state = read(p) if p.is_file() else dict(last_completed="RESERVED", model=None)
            state.update(stage="INCOMPLETE", failed_models=[state["model"]] if state["model"] else list(MODELS))
            save(out/"failure.json", dict(code=code(exc)))
            save(p, state)
            print(json.dumps(state), file=progress)
            return 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run","status"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--run-name", required=True)
    args = parser.parse_args()
    sys.dont_write_bytecode = True
    try:
        sys.exit(dispatch(args.action, args.root, args.run_name))
    except (OSError, ContractError):
        sys.exit("RUN_PATH_OR_STATUS_UNAVAILABLE")
