"""원내의 고정 확률 파일을 에피소드 단위로 대조하고 공유용 표만 게시한다."""
from itertools import combinations
from evaluation_contract import checkpoint_digest
import csv
import json
from pathlib import Path
import tempfile

import numpy as np
from validation import LANDMARKS, check
from documents import MODES

METRICS = ("failure_auroc", "failure_average_precision", "brier_score")


def read_arrays(path):
    with np.load(path, allow_pickle=False) as archive:
        return {name:archive[name] for name in archive.files}


def aligned(reference, item):
    for key in ("episode_key","patient","failure","fold","group","pod","evaluable"):
        check(np.array_equal(reference[key],item[key]), "MATRIX_COHORT_OR_POD_CHANGED")
    check(np.array_equal(reference["nursing_probability"],item["nursing_probability"],equal_nan=True)
          and np.array_equal(reference["evaluable"],np.isfinite(item["augmented_probability"])),
          "MATRIX_REFERENCE_CHANGED")


def build_table(directory, cohort, learners, paired_delta):
    items = [(m,k) for m in learners for k in MODES if (m,k) != ("klue","nursing")]
    reference = None
    scores, absolute, changes = {}, [], []
    saved_nursing = None
    identity = None
    for model, mode in items:
        source = directory / f"{model}-{mode}" / cohort
        report = json.loads((source/"aggregate.json").read_text())
        check(report["learner"] == model and report["input_mode"] == mode and report["cohort"] == cohort,
              "MATRIX_MODEL_CHANGED")
        contract = (report["evaluation_inputs"], report["model_lock"]["training_binding"]["allowlist_digest"],
                    report["model_lock"]["training_binding"]["baseline_input_digest"],
                    report["model_lock"]["training_binding"]["form_digest"])
        archive = source / "predictions.npz"
        check(checkpoint_digest(archive) == report["predictions_sha256"], "MATRIX_PREDICTION_ARCHIVE_CHANGED")
        arrays = read_arrays(archive)
        if reference is None:
            reference, identity = arrays, contract
            reference_inputs = report["evaluation_inputs"]["historical_input_sha256"]
            scores["klue","nursing"] = arrays["nursing_probability"]
            saved_nursing = {k:v for k,v in arrays.items() if k not in ("augmented_probability","nursing_probability")}
            saved_nursing["failure_probability"] = arrays["nursing_probability"]
        aligned(reference,arrays)
        check(contract == identity, "MATRIX_DOCUMENTS_CHANGED")
        scores[model,mode] = arrays["augmented_probability"]
        for landmark, row in report["landmarks"].items():
            cases = [(model,mode,"performance")]
            if (model,mode)==items[0]:
                cases.append(("klue","nursing","nursing_only"))
            for m,k,field in cases:
                for metric in METRICS:
                    x = row.get(field,{}).get(metric,{})
                    absolute.append(["primary" if m=="klue" else "exploratory",m,k,landmark,metric,row["status"],
                                     x.get("point_estimate"),x.get("lower_95"),x.get("upper_95")])
    pairs = [((m,"both"),(m,k)) for m in learners for k in ("nursing","physician")]
    pairs.extend(((b,k),(a,k)) for a,b in combinations(learners,2) for k in MODES)
    for (m,k),(base,bmode) in pairs:
        for group,pod in LANDMARKS:
            mask = (reference["group"] == group) & reference["evaluable"][:,pod]
            y, patients = reference["failure"][mask], reference["patient"][mask]
            a, b = scores[base,bmode][mask,pod], scores[m,k][mask,pod]
            delta = paired_delta(y,a,b,patients,replicates=2000,seed=20260830)
            for metric in METRICS:
                value = delta.get("metrics",{}).get(metric,{})
                changes.append(["primary" if m==base=="klue" else "exploratory", m+"-"+k,base+"-"+bmode,
                                f"{group}_POD{pod}",metric,delta["status"],value.get("delta"),
                                *value.get("ci95",[None,None])])
    dest = directory / (cohort+"_tables")
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        pending = Path(tmp)/"tables"
        pending.mkdir()
        # 기존 간호 확률의 잠근 비교용 사본은 환자 축을 포함하므로 공유 집계 표와 분리한다.
        baseline_dir = directory / "klue-nursing" / cohort
        if baseline_dir.exists():
            stored = read_arrays(baseline_dir/"predictions.npz")
            check(set(stored)==set(saved_nursing) and all(
                np.array_equal(stored[k],v,equal_nan=True) if v.dtype.kind=="f" else np.array_equal(stored[k],v)
                for k,v in saved_nursing.items()), "STORED_NURSING_REFERENCE_CHANGED")
        else:
            historical = Path(tmp) / "nursing"
            historical.mkdir(mode=0o700)
            np.savez_compressed(historical/"predictions.npz", **saved_nursing)
            (historical/"source.json").write_text(json.dumps({"source":"historical_five_fold_probability_mean",
                "cohort":cohort,"evaluation_inputs":reference_inputs,"training":"reused"}))
            baseline_dir.parent.mkdir(mode=0o700,exist_ok=True)
            historical.rename(baseline_dir)
        for name, columns, rows in [
                ("performance",["analysis","model","input","landmark","metric","status","estimate","low95","high95"],absolute),
                ("paired",["analysis","candidate","reference","landmark","metric","status","candidate_minus_reference","low95","high95"],changes)]:
            with (pending/(name+".tsv")).open("w",encoding="utf-8",newline="") as out:
                writer=csv.writer(out,delimiter="\t")
                writer.writerow(columns)
                writer.writerows(rows)
        (pending/"complete.json").write_text(json.dumps({"status":"TABLES_COMPLETE","cohort":cohort,
            "models":learners,"test_role":"previously_evaluated_temporal_test" if cohort=="test" else "not_used","bootstrap":2000}))
        pending.rename(dest)
