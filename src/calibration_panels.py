"""In-memory calibration panel construction and disclosure checks for both encoders."""
import math
from types import SimpleNamespace

PANELS = (("DG_PPG", 2), ("TG_PG", 3), ("TG_PG", 4))
SCOPES = {"physician_only": "physician", "physician_plus_nursing": "mixed"}
REFERENCE_SERIES = {"physician_only": "G+P", "physician_plus_nursing": "G+C"}
METRICS = {"intercept": "calibration_intercept_in_large", "slope": "calibration_slope"}
STATS = ("estimate", "ci_lower", "ci_upper")
class CheckFailed(ValueError):
    pass


def need(ok, code):
    if not ok:
        raise CheckFailed(code)


def bin_panels(axis, grids, encoder, clinical, figure5, old_test):
    import numpy as np
    episodes = [SimpleNamespace(key=k, patient=str(pid), surgery_group=str(group))
                for k,(pid,group) in enumerate(zip(axis["patient"],axis["group"],strict=True))]
    # extract_calibration expects the original three slot names. Only the two explicitly
    # assigned fusion slots below are consumed. Its copied legacy metric summaries are ignored.
    a, b = grids[encoder,"physician_only"], grids[encoder,"physician_plus_nursing"]
    scores = {"structured_gru": b, "nursing_transformer": a, "late_logistic": b}
    report = clinical.build_report(episodes, np.asarray(axis["failure"], dtype=int), scores, existing_report=old_test)
    return {(r["group"],r["pod"]):r for r in figure5.extract_calibration(report)["panels"]}


def public_bins(bins):
    result = []
    for item in bins:
        if item["status"] != "AVAILABLE":
            need(item["status"] in ("EMPTY_BIN","SMALL_BIN") and all(item[k] is None for k in
                 ("mean_predicted_probability","observed_failure_rate","ci_lower","ci_upper")),
                 "VALUE_ON_WITHHELD_BIN")
            continue
        x, y = item["mean_predicted_probability"], item["observed_failure_rate"]
        need(all(math.isfinite(v) and 0 <= v <= 1 for v in (x,y)), "INVALID_BIN_POINT")
        lo, hi = item["ci_lower"], item["ci_upper"]
        if item["ci_status"] == "AVAILABLE":
            need(all(math.isfinite(v) for v in (lo,hi)) and 0 <= lo <= hi <= 1, "INVALID_BIN_CI")
        else:
            need(item["ci_status"] in ("INSUFFICIENT_VALID_REPLICATES","BOUNDARY_DEGENERATE")
                 and lo is None and hi is None, "INVALID_UNAVAILABLE_BIN_CI")
        result.append(dict(bin_index=item["bin_index"], mean_predicted=x, observed=y, lower=lo, upper=hi))
    return result


def bins_match(a,b, *, intervals=True):
    if len(a) != len(b):
        return False
    for x,y in zip(a,b):
        if any(x[k] != y[k] for k in ("bin_index","status","ci_status")):
            return False
        fields = ("mean_predicted_probability","observed_failure_rate")
        if intervals:
            fields += ("ci_lower","ci_upper")
        for k in fields:
            if x[k] is None or y[k] is None:
                if x[k] is not y[k]:
                    return False
            elif not math.isclose(x[k],y[k],rel_tol=0,abs_tol=1e-6):
                return False
    return True


def public_fit(result, reference=None):
    status = result["status"]
    if status != "ESTIMATED":
        need(reference is None, "KLUE_PUBLISHED_METRIC_NOT_REPRODUCED")
        if status == "SUPPRESSED_INSUFFICIENT_CLASS_SUPPORT":
            return {"status":"WITHHELD"}
        need(status in ("NONESTIMABLE_POINT_ESTIMATE","NONESTIMABLE_INSUFFICIENT_VALID_REPLICATES"),
             "UNKNOWN_CALIBRATION_STATUS")
        return {"status":"NOT_ESTIMABLE"}
    values = tuple(result[k] for k in ("estimate","low","high"))
    need(all(math.isfinite(v) for v in values) and values[1] <= values[2], "INVALID_CALIBRATION_CI")
    if reference is not None:
        need(all(f"{v:.4f}" == f"{ref:.4f}" for v,ref in zip(values,reference,strict=True)),
             "KLUE_TABLE4_POINT_OR_CI_NOT_REPRODUCED")
        values = reference
    return dict(zip(("estimate","lower","upper"),values),status="PUBLISHED")
