"""Archive-to-reload comparison on the producer's original scale and clocks."""
import hashlib
import io
import math
from types import SimpleNamespace

import numpy as np
import pandas as pd

from .core import ATOL, check, read, sha

GROUPS = {"DG_PPG": (4, 2), "TG_PG": (6, 3)}
FIELDS = ("point_estimate", "lower_95", "upper_95", "valid_replicates", "ci_status")


def add_check(rows, key, ref, actual, *, atol=0, numeric=False):
    if numeric:
        valid = all(isinstance(v, (float, int, np.number)) and not isinstance(v, bool)
                    and math.isfinite(v) for v in (ref, actual))
        diff = float(actual) - float(ref) if valid else None
        ok = diff is not None and abs(diff) <= atol
    else:
        diff = None
        ok = ref == actual
    rows.append(dict(key=key, reference=ref, recalculated=actual, difference=diff,
                     absolute_tolerance=atol, status="PASS" if ok else "MISMATCH"))


def metrics(rows, scope, reference, actual, names, *, optional=False):
    for metric in names:
        key = scope + "." + metric
        ref = reference.get(metric)
        if not isinstance(ref, dict):
            rows.append(dict(key=key, status="MISSING_REQUIRED_REFERENCE"))
            continue
        now = actual[metric]
        if ref.get("ci_status") != "ESTIMATED":
            # An explicit nonestimable interval has no historical endpoints.
            add_check(rows, key+".ci_status", ref.get("ci_status"), now["ci_status"])
            if isinstance(ref.get("valid_replicates"), int):
                add_check(rows, key+".valid_replicates", ref["valid_replicates"], now["valid_replicates"], numeric=True)
            if ref.get("point_estimate") is not None:
                add_check(rows, key+".point_estimate", ref["point_estimate"], now["point_estimate"],
                          atol=ATOL, numeric=True)
            rows.append(dict(key=key, status="NO_REFERENCE_INTERVAL" if optional else "REQUIRED_CI_UNAVAILABLE"))
            continue
        for field in FIELDS:
            exact = field in ("ci_status", "valid_replicates")
            add_check(rows, key+"."+field, ref.get(field), now[field], atol=0 if exact else ATOL,
                      numeric=field != "ci_status")
        if now["valid_replicates"] < 1900:
            rows.append(dict(key=key, status="REQUIRED_CI_UNAVAILABLE"))


def test_counts(report, part, rows):
    # Cohort selection is bound to the October input bytes, producer, date, and
    # historical completion. Group denominators can also be checked when public.
    entries = report["subgroups"]["groups"]
    check(len(entries) == len(GROUPS) and {r["surgery_group"] for r in entries} == set(GROUPS),
          "TEST_SUBGROUP_MEMBERSHIP_CHANGED")
    for item in entries:
        if item["publication_status"].startswith("SUPPRESSED"):
            rows.append(dict(key="cohort.groups", status="SUPPRESSED_PRIVACY"))
            continue
        mask = part.groups == item["surgery_group"]
        for key, observed in (("episodes", int(mask.sum())), ("patients", len(set(part.patients[mask]))),
                              ("failure_episodes", int(part.y[mask].sum())),
                              ("success_episodes", int((part.y[mask] == 0).sum()))):
            add_check(rows, item["surgery_group"]+"."+key, item[key], observed, numeric=True)


def extra_pod(ctx, cohort, report, part, dense, audit):
    m = ctx.modules
    optional = None
    if "pod_performance" in report:
        daily = report["pod_performance"]
        check(daily["positive_class"] == "failure" and daily["prediction_clock"] == "end_of_pod",
              "POD_REFERENCE_CONTRACT_CHANGED")
        candidates = [r for r in daily["rows"] if (r["scope"], r["POD"]) == ("TG_PG", 4)]
        check(len(candidates) <= 1, "POD_REFERENCE_DUPLICATED")
        optional = candidates[0] if candidates else None
    if cohort == "test" and optional is None:
        csv = ctx.test_dir / "results_pod/stage2_pod_metrics.csv"
        if csv.is_file():
            b = csv.read_bytes()
            audit["pod_csv_sha256_observed_now"] = hashlib.sha256(b).hexdigest()
            pod_completion = csv.parent / "completion.json"
            if pod_completion.is_file():
                meta = read(pod_completion)
                check(all(meta[k] == ctx.completion[k] for k in ("test_input_sha256","data_as_of",
                      "test_window","development_lineage","stage2_development_report_sha256","status"))
                      and meta["pod_metrics_requested"] is True, "POD_RUN_BINDING_FAILED")
                audit["pod_completion_sha256"] = sha(pod_completion)
            frame = pd.read_csv(io.BytesIO(b), float_precision="round_trip")
            if not pod_completion.is_file():
                # An isolated CSV must reproduce the original references and
                # their denominators before borrowing its extra POD cell.
                for group, horizons in GROUPS.items():
                    for pod, suffix in zip(horizons, ("_full", "_landmark")):
                        match = frame.loc[frame.scope.eq(group) & frame.POD.eq(pod)]
                        check(len(match) == 1, "POD_ARCHIVE_ANCHOR_MISSING")
                        anchor = match.iloc[0]
                        mask = part.groups == group
                        check(anchor["status"] == "PUBLISHED"
                              and anchor["prediction_available_episodes"] == int(mask.sum())
                              and anchor["prediction_available_patients"] == len(set(part.patients[mask])),
                              "POD_ARCHIVE_SCOPE_CHANGED")
                        for metric in m.stage2.METRIC_NAMES:
                            ref = report["performance"][group+suffix][metric]
                            for field in FIELDS:
                                v = anchor[metric+"_"+field]
                                ok = v == ref[field] if field in ("valid_replicates","ci_status") else (
                                    math.isclose(v, ref[field], abs_tol=ATOL, rel_tol=0))
                                check(ok, "POD_ARCHIVE_ANCHOR_DISAGREES")
            rows = frame.loc[frame.scope.eq("TG_PG") & frame.POD.eq(4)]
            check(len(rows) <= 1, "POD_REFERENCE_DUPLICATED")
            if len(rows):
                optional = rows.to_dict("records")[0]
                if optional["status"].startswith("PUBLISHED"):
                    block = {}
                    for metric in m.stage2.METRIC_NAMES:
                        values = {}
                        for f in FIELDS:
                            v = optional[metric+"_"+f]
                            values[f] = None if pd.isna(v) else int(v) if f == "valid_replicates" else v
                        block[metric] = values
                    optional["performance"] = block
    # Apply October eligibility / privacy before requesting any supplemental CI.
    rows, estimands = m.october.build_pod_estimands(dense, part.groups, part.y, part.patients,
        features=m.features, stage2=m.stage2, minimum=ctx.s2.min_cell_count, np=np, pd=pd)
    now = next(r for r in rows if (r["scope"],r["POD"]) == ("TG_PG",4))
    if optional is not None and optional["status"].startswith("PUBLISHED"):
        check(now["status"] == "PUBLISHED", "POD_REFERENCE_DENOMINATOR_CHANGED")
    if (optional is not None and optional["status"] == "SUPPRESSED_PRIVACY") or now["status"] == "SUPPRESSED_PRIVACY":
        return None, None, "SUPPRESSED_PRIVACY"
    if optional is not None and optional["status"] == "NOT_ESTIMABLE_NO_PREDICTIONS_OR_SINGLE_CLASS":
        return None, None, "NO_REFERENCE"
    if optional is not None:
        check(optional["status"] in ("PUBLISHED","PUBLISHED_WITH_NONESTIMABLE_METRICS"),
              "POD_REFERENCE_NOT_COMPARABLE")
        for field in ("eligible_episodes","eligible_patients","prediction_available_episodes",
                      "prediction_available_patients","failure_episodes","success_episodes",
                      "failure_patients","success_patients"):
            check(optional[field] == now[field], "POD_REFERENCE_DENOMINATOR_CHANGED")
    return estimands[now["estimand_key"]], optional, "COMPARABLE" if optional else "NO_REFERENCE"


def compare(ctx, model, cohort, scores, report, rows, audit):
    m, part = ctx.modules, ctx.data[cohort]
    y, patients = part.y, part.patients
    if cohort == "validation":
        for name, val in (("temporal_validation_episodes", len(y)), ("temporal_validation_patients",len(set(patients))),
                          ("temporal_failure_episodes", int(y.sum())), ("temporal_success_episodes",int((y==0).sum()))):
            add_check(rows, "cohort."+name, report["cohort"][name], val, numeric=True)
    else:
        # October constructs both models' targets from this single roster.
        # Its Stage2 main JSON carries no independent printed overall counts.
        audit["test_population_evidence"] = "verified October input, canonical selection and shared completion"
        if model == "stage1":
            test_counts(report, part, rows)
    check(not any(r["status"] == "MISMATCH" for r in rows), "DENOMINATOR_MISMATCH")
    kw = dict(replicates=2000, seed=20260830, minimum_valid=1900)
    if model == "stage1":
        reference = report["logistic_comparator"]
        reference = reference["performance"] if cohort == "validation" else reference
        result = m.stage1.patient_cluster_bootstrap(y, scores, scores, patients, {}, **kw)["comparator"]
        metrics(rows, "preoperative.logistic_comparator", reference, result, m.stage1.METRIC_NAMES)
        return
    m.stage2._validate_descriptive_patient_support(part.frame, y, part.groups,
        patient_key=m.strict.canonical.PROTECTED_PATIENT_KEY, minimum=10)
    _, estimands = m.stage2._extract_probability_estimands(scores, part.groups)
    if cohort == "validation":
        refs = {"overall":report["overall_temporal_performance"]}
        for group, (full, landmark) in GROUPS.items():
            full_ref = report["surgery_group_full_horizon"][group]
            early = report["clinical_landmarks_descriptive"][group]
            mask = part.groups == group
            check(full_ref["full_horizon_pod"] == full and early["clinical_landmark_pod"] == landmark
                  and full_ref["episodes"] == early["prediction_required_episodes"] == int(mask.sum())
                  and full_ref["patients"] == early["prediction_required_patients"] == len(set(patients[mask]))
                  and early["prediction_available_episodes"] == int(mask.sum())
                  and early["prediction_available_patients"] == len(set(patients[mask])), "GROUP_ENDPOINT_CHANGED")
            refs[group+"_full"], refs[group+"_landmark"] = full_ref["performance"], early["performance"]
    else:
        refs = report["performance"]
    extra, extra_ref, status = extra_pod(ctx, cohort, report, part, scores, audit)
    result = m.stage2.patient_cluster_bootstrap_suite(y, patients, estimands, temporal=m.stage1, **kw)
    for scope in estimands:
        metrics(rows, scope, refs[scope], result[scope], m.stage2.METRIC_NAMES)
    if extra is not None:
        # October's supplemental POD producer allows a nonestimable calibration
        # slope even when its discrimination and Brier score are estimable.
        def points(y, p):
            values = {}
            for name in m.stage2.METRIC_NAMES:
                try:
                    values[name] = float(m.stage1._single_metric(name, y, p))
                except (ValueError, m.stage1.PreflightBlocked):
                    values[name] = math.nan
            return values

        def interval(point, draws, minimum):
            item = m.stage1._ci(point, draws, minimum)
            if not math.isfinite(point):
                item.update(point_estimate=None, lower_95=None, upper_95=None, ci_status="NONESTIMABLE_POINT_ESTIMATE")
            return item

        backend = SimpleNamespace(_metric_values=points, _single_metric=m.stage1._single_metric, _ci=interval)
        result.update(m.stage2.patient_cluster_bootstrap_suite(y, patients, {"TG_PG_POD4":extra},
                                                               temporal=backend, **kw))
    if extra_ref is not None:
        metrics(rows, "TG_PG_POD4", extra_ref["performance"], result["TG_PG_POD4"], m.stage2.METRIC_NAMES, optional=True)
    else:
        row = dict(key="TG_PG_POD4", status=status)
        if status == "NO_REFERENCE" and extra is not None:
            row["new_estimate"] = result["TG_PG_POD4"]
        rows.append(row)


def passed(rows):
    allowed = {"PASS", "NO_REFERENCE", "NO_REFERENCE_INTERVAL", "SUPPRESSED_PRIVACY"}
    return any(r["status"] == "PASS" and r["key"].endswith(".failure_average_precision.point_estimate") for r in rows
               ) and all(r["status"] in allowed for r in rows)
