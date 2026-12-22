"""Server entry point. Status and report never initialize an encoder or a cohort."""
import argparse
from contextlib import contextmanager, redirect_stderr, redirect_stdout
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys
from types import SimpleNamespace as NS

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[1:1] = [str(ROOT / "src" / p) for p in ("stage3_exaone_fusion", "multirecord_compare")]
from driver import claim, configure, digest, read, save, state
from run_compare import BoundStore, PROTOCOL as PARENT_PROTOCOL
from stats import COHORTS, PANELS, Contract, check

OUT = ROOT / "outputs/stage3_note_scope"
ENCODERS = ("klue", "exaone")


class ScopeStore(BoundStore):
    """Also bind a completed consumer to the exact producer receipts used."""
    def unit(self, name, fn, dependencies=None):
        target = self.path / name
        if dependencies is None and target.is_dir():
            deps = read(target / "dependencies.json")
            dependencies = list(deps)
        expected = {}
        for dep in dependencies or ():
            check(dep in self.checked, "UPSTREAM_UNIT_NOT_VERIFIED")
            expected[dep] = digest(self.path / dep / "complete.json")
        if target.is_dir():
            check(read(target / "dependencies.json") == expected, "COMPLETED_UNIT_DEPENDENCY_CHANGED")
        def build(dest):
            fn(dest)
            save(dest / "dependencies.json", expected)
        super().unit(name, build)


def arguments():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("run", "status", "report"):
        cmd = sub.add_parser(action)
        cmd.add_argument("--run-name", required=True)
        if action == "run":
            cmd.add_argument("--encoders", choices=["klue,exaone"], default="klue,exaone")
            cmd.add_argument("--mixed-run", type=Path, default=os.environ.get("NOTE_SCOPE_MIXED_RUN"))
    return parser.parse_args()


def source_directory(path):
    p = Path(path).absolute()
    check(p == p.resolve() and p.is_dir(), "MIXED_SOURCE_MISSING_OR_REDIRECTED")
    return p


def source_run(requested, out):
    if requested is not None:
        return source_directory(requested)
    if (out / "plan.json").exists():
        return source_directory(read(out / "plan.json")["mixed_run"])
    possible = []
    for plan_file in (ROOT / "outputs/stage3_exaone_fusion").glob("*/plan.json"):
        plan = read(plan_file)
        marker = plan_file.with_name("state.json")
        if (plan.get("protocol") == PARENT_PROTOCOL and Path(plan.get("c", "")).name == "ac_pod01"
                and marker.is_file() and read(marker).get("status") == "COMPLETE"):
            possible.append(plan_file.parent)
    check(len(possible) == 1, "SET_NOTE_SCOPE_MIXED_RUN")
    return source_directory(possible[0])


def axis_digest(axis):
    import numpy as np
    from comparison import AXIS
    h = sha256()
    for name in AXIS:
        a = np.ascontiguousarray(axis[name])
        check(not a.dtype.hasobject, "UNSERIALIZABLE_EPISODE_AXIS")
        h.update(json.dumps([name, a.shape, a.dtype.str]).encode() + b"\0")
        h.update(a.tobytes())
    return h.hexdigest()


def pack(axis, provider, **rest):
    from scope_inputs import text_signature
    return NS(axis=axis, provider=provider, axis_hash=axis_digest(axis),
              text_hash=text_signature(axis["episode_key"], provider._daily_texts), **rest)


def parent_contract(path, out):
    from archive import exaone_source, gc_source, plain_file
    from scope_inputs import MixedArchive
    archive = MixedArchive(path)
    plan = read(plain_file(path / "plan.json"))
    check(plan["protocol"] == PARENT_PROTOCOL and read(path / "state.json")["status"] == "COMPLETE",
          "MIXED_FUSION_RUN_INCOMPLETE")
    c, ex, old = (source_directory(plan[key]) for key in ("c", "ex", "gc"))
    check(c.name == "ac_pod01" and all(not p.is_relative_to(out) and not out.is_relative_to(p)
          for p in (path, c, ex, old)), "WRONG_MIXED_RUN")
    gc = gc_source(ROOT, old, c)
    check(digest(old / "plan.json") == plan["gc_plan"] and gc.hashes == plan["gc_units"], "GC_SOURCE_CHANGED")
    sources = ROOT / "src/stage3_exaone_fusion"
    check({p.name:digest(p) for p in sources.glob("*.py")} == plan["implementation"], "MIXED_PRODUCER_CHANGED")
    exaone_source(ROOT, ex, c)
    check(all(digest(plain_file(ex / name)) == v for name, v in plan["ex_files"].items()), "MIXED_EX_SOURCE_CHANGED")
    archive.file("share", "performance.json")
    return archive, gc, c, read(ex / "plan.json")["encoder_contract"]


def prepare(out, path, store, emit):
    import numpy as np
    import train
    from c_only.pipeline import RULE
    from comparison import cal_axis, cached_calibration, calibration_binding, calibration_g, prepared, split
    from scope_inputs import PhysicianStudy, development, temporal_reference
    parent, gc, c, contract = parent_contract(path, out)
    study = PhysicianStudy(ROOT, c)
    check(study.cfg["experiment"]["base_epoch_selection"] == RULE and train.CUTOFFS == {"DG_PPG":4,"TG_PG":6}
          and study.plan["clock_features"] is False and study.plan["nursing"] == "historical_daily_text"
          and study.cfg["encoder"]["model_name"] == study.plan["encoder"] == "klue/bert-base"
          and study.cfg["fusion_training"] == read(path / "plan.json")["head_settings"], "TRAINING_PROTOCOL_CHANGED")
    cohorts = {"development":pack(*development(study, parent))}
    epochs = []
    for stage in COHORTS:
        emit("VERIFY_" + stage.upper())
        cohort, axis, logits, mixed, flags = temporal_reference(study, parent, gc, stage)
        cohorts[stage] = pack(axis, cohort.c_provider, frame=cohort.inputs.registry, g=logits, mixed=mixed, public=flags)
        epochs.append([s["structured_gru"] for s in cohort.selections])
        del cohort
    patients = [set(v.axis["patient"]) for v in cohorts.values()]
    check(all(patients[a].isdisjoint(patients[b]) for a,b in ((0,1),(0,2),(1,2))), "COHORT_PATIENT_OVERLAP")
    check(epochs[0] == epochs[1] and len(epochs[0]) == 5, "G_EPOCHS_CHANGED")
    dev = cohorts["development"]
    bindings, archived = [], {}
    for k in range(5):
        _, cal, _ = split(study, k)
        binding = calibration_binding(study, k, epochs[0][k], study.lock["binding"]["development"])
        bindings.append(binding)
        if (path / f"calibration_{k}").exists():
            archived[k] = cached_calibration(parent, k, binding, cal_axis(dev.axis, cal))
    plan = dict(protocol="stage3_physician_only_v1", run=out.name, mixed_run=str(path),
                parent_plan=parent.plan_sha, parent_artifacts=parent.hashes,
                approval_sha256=study.plan["approval_digest"], approved=study.plan["approved"],
                renderer="ac_pod01 c_provider/physician_text with no nursing rows or cached views",
                input_window={"outpatient":"three calendar months before surgery through previous calendar day",
                              "inpatient":"same admission, document day through end of prediction POD",
                              "operation":"linked surgery date", "preoperative":"once on POD0",
                              "last_pod":train.CUTOFFS, "empty":"original patient grid and empty-day encoder rule"},
                code={p.name:digest(p) for p in (*sorted(HERE.glob("*.py")), HERE/"launch.sh")},
                collection={s:dict(axis=v.axis_hash, daily_string=v.text_hash) for s,v in cohorts.items()},
                stage3_G=bindings, fixed_G_cache_folds=sorted(archived), encoder=study.cfg["encoder"],
                text_model=study.cfg["text_model"], text_training=study.cfg["text_training"],
                runtime=study.cfg["runtime"], epoch_rule=RULE,
                fusion=study.cfg["fusion_training"], exaone=contract, split="held=k, calibration=(k+1)%5",
                estimand="mixed minus physician; positive label ERAS failure",
                analyses={"klue":"primary", "exaone":"secondary"}, ensemble="mean of five sigmoid probabilities",
                ap_families={e:[[s,g,p] for s in COHORTS for g,p in PANELS] for e in ENCODERS},
                bootstrap={"seed":20260830, "replicates":2000, "minimum":1900, "unit":"whole-cohort patient",
                           "ci":"paired percentile 95%", "interaction":"KLUE delta AP minus EXAONE delta AP"})
    plan_path = out / "plan.json"
    if plan_path.exists():
        check(read(plan_path) == plan, "RESUME_SOURCE_OR_CONFIGURATION_CHANGED")
    else:
        save(plan_path, plan)
    store.plan_digest = digest(plan_path)
    g = []
    for k, binding in enumerate(bindings):
        _, cal, _ = split(study, k)
        def calibration(dest):
            from comparison import verify_g_mask
            mask = dev.axis["evaluable"][cal]
            if k in archived:
                raw = archived[k]
            else:
                prep, actual = prepared(study, k)
                check(np.array_equal(actual, mask), "CALIBRATION_MASK_CHANGED")
                raw = calibration_g(study, k, cal, prep, binding["epoch"])
            verify_g_mask(raw, mask)
            np.save(dest / "G.npy", raw, allow_pickle=False)
        store.unit(f"g_calibration_{k}", calibration)
        g.append(np.load(store.file(f"g_calibration_{k}", "G.npy"), allow_pickle=False))
    return study, cohorts, g, contract


def execute(store, path, emit):
    import gc
    import torch
    from scope_models import apply_folds, exaone_features, fit_branch
    from scope_metrics import evaluate, interaction, share_encoder
    study, cohorts, fixed_g, contract = prepare(store.path, path, store, emit)
    for encoder in ENCODERS:
        def features(stage):
            if encoder == "exaone":
                store.current = "exaone_embedding_" + stage
                save(store.path / "state.json", {"status":"RUNNING", "stage":store.current})
                emit(store.current.upper())
                return exaone_features(study, store, stage, cohorts[stage], contract, emit)
            return None
        dev_features = features("development")
        fit_branch(study, store, encoder, cohorts["development"], fixed_g, dev_features, emit)
        del dev_features
        for stage in COHORTS:
            temporal_features = features(stage)
            score = apply_folds(study, store, encoder, stage, cohorts[stage], temporal_features)
            store.unit(encoder + "_" + stage,
                       lambda d:evaluate(d, encoder, stage, cohorts[stage], score),
                       [f"{encoder}_{stage}_{k}" for k in range(5)])
            del temporal_features
        store.unit("share_" + encoder, lambda d:share_encoder(d, store, encoder),
                   [encoder + "_" + stage for stage in COHORTS])
        gc.collect()
        torch.cuda.empty_cache()
    store.unit("share_interaction", lambda dest:interaction(dest, store), ["share_klue", "share_exaone"])


def report(out):
    from scope_inputs import MixedArchive
    if not (out / "plan.json").is_file():
        return {"status":"NO_COMPLETED_REPORT"}
    checked = MixedArchive(out)
    result = {}
    for name in (*ENCODERS, "interaction"):
        unit = "share_" + name
        if (out / unit).is_dir():
            fname = "interaction.json" if name == "interaction" else "performance.json"
            result[name] = read(checked.file(unit, fname))
    return result or {"status":"NO_COMPLETED_REPORT"}


@contextmanager
def gpu_lock():
    # Same existing flock inode as the mixed EXAONE worker, opened read-only.
    path = ROOT / "outputs/stage3_multirecord_matrix_v6/matrix-gpu.lock"
    with claim(OUT / ".note-scope-gpu.lock"):
        if not path.exists():
            yield
            return
        check(path.is_file() and path == path.resolve(), "ORIGINAL_GPU_LOCK_REDIRECTED")
        with path.open("rb") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise Contract("GPU_WORKER_ALREADY_RUNNING") from None
            yield


def error_code(exc):
    if isinstance(exc, Contract) or type(exc).__module__ in {
            "stage3_exaone_c.encoder_pipe", "stage3_exaone_c.compare", "train", "c_only.pipeline",
            "validation", "p3_stage3_gru_klue_training", "evaluation_contract"}:
        code = str(getattr(exc, "code", exc))
        if re.fullmatch(r"[A-Z][A-Z0-9_]{2,80}", code):
            return code
    return type(exc).__name__


def main():
    args = arguments()
    check(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,60}",args.run_name), "INVALID_RUN_NAME")
    out = OUT / args.run_name
    check(out == out.resolve(), "OUTPUT_PATH_REDIRECTED")
    configure(ROOT)
    if args.action in ("status", "report"):
        print(json.dumps(state(out) if args.action == "status" else report(out), ensure_ascii=False))
        return
    stream = sys.stdout
    def emit(stage, **values):
        print(json.dumps(dict(stage=stage, **values)), flush=True, file=stream)
    OUT.mkdir(mode=0o700, parents=True, exist_ok=True)
    with claim(OUT / ("." + out.name + ".lock")):
        out.mkdir(mode=0o700, exist_ok=True)
        for base, directories, files in os.walk(out):
            check(all(not (Path(base) / name).is_symlink() for name in directories + files),
                  "OUTPUT_ARTIFACT_REDIRECTED")
        if not (out / "plan.json").exists():
            check(all(p.name == "state.json" or p.name.startswith(".partial_") for p in out.iterdir()),
                  "EXISTING_OUTPUT_WITHOUT_PLAN")
        store = ScopeStore(out, emit)
        store.current = "preflight"
        try:
            save(out/"state.json", {"status":"RUNNING", "stage":"preflight"})
            emit("PREFLIGHT")
            with gpu_lock(), open(os.devnull, "w") as quiet, redirect_stdout(quiet), redirect_stderr(quiet):
                execute(store, source_run(args.mixed_run, out), emit)
            save(out / "state.json", {"status":"COMPLETE", "stage":"share_interaction"})
            emit("COMPLETE")
        except BaseException as exc:
            save(out / "state.json", {"status":"INCOMPLETE", "stage":store.current, "code":error_code(exc)})
            raise


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(json.dumps({"status":"INCOMPLETE", "code":error_code(exc)}), flush=True)
        sys.exit(2)
