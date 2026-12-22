"""Aggregate explanations of the newly refitted models only."""
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd

from multirecord_compare.stats import share_exposure
from stage3_xai_20261026.xai_source import build_static_interventions, build_dynamic_interventions
from .core import check
from .models import event_score


def aggregate(row, delta, part, eligible, observed):
    use = eligible & observed
    if not share_exposure(part.patients, part.y, eligible, observed):
        return dict(row, status="SUPPRESSED_PRIVACY")
    values = np.asarray(delta)[use]
    check(np.isfinite(values).all(), "NONFINITE_CONTRIBUTION")
    return dict(row, status="PUBLISHED", episodes=int(use.sum()), patients=len(set(part.patients[use])),
                mean=float(values.mean()), mean_absolute=float(np.abs(values).mean()))


def logistic(result, part):
    spec = result.spec
    z = result.model.named_steps["preprocessor"].transform(part.x)
    beta, ref = np.asarray(spec["beta"]), np.asarray(spec["reference"])
    base = float(spec["intercept"] + ref @ beta)
    contributions = (z - ref) * beta
    n = len(spec["numeric"])
    grouped = np.column_stack((contributions[:, :n], contributions[:, n:].sum(axis=1)))
    check(np.allclose(base + grouped.sum(axis=1), result.model.decision_function(part.x),
                      atol=1e-10, rtol=0), "LOG_ODDS_IDENTITY_FAILED")
    both = np.ones(len(z), dtype=bool)
    rows = []
    for i, name in enumerate([*spec["numeric"], spec["categorical"]]):
        if i < n:
            reference = dict(design_value=float(ref[i]), original_scale=spec["numeric_reference_original"][i],
                             standardization_divisor=spec["numeric_scale"][i], scale="fitted standardized input")
        else:
            reference = dict(category=spec["levels"][int(ref[n:].argmax())], scale="sum of one-hot terms")
        rows.append(aggregate(dict(variable=name, timing="preoperative", reference=reference,
                                   base_failure_log_odds=base), grouped[:, i], part, both, both))
    return dict(unit="failure log odds relative to development reference", identity="PASS", rows=rows)


def observed_static(plan, raw, state):
    if plan["name"] == state["eus_column"]:
        x = pd.to_numeric(raw[plan["name"]], errors="coerce")
        return (x.notna() & x.ne(-1)).to_numpy()
    for columns in state["categorical_groups"]:
        if plan["name"] == " / ".join(columns):
            return raw[list(columns)].notna().all(axis=1).to_numpy()
    return np.isfinite(pd.to_numeric(raw[plan["name"]], errors="coerce").to_numpy(dtype=float))


def mask_dynamic(events, raw, channel, landmark):
    """Replace only states reached after this channel's first real observation."""
    observed = np.maximum.accumulate(np.isfinite(raw[:, :landmark+1, channel]), axis=1)
    active = np.arange(events.values.shape[1])[None, :] < events.lengths[:, None]
    valid = active & (events.pod_indices >= 0) & (events.pod_indices <= landmark)
    rows, steps = np.where(valid)
    affected = np.zeros_like(valid)
    affected[rows, steps] = observed[rows, events.pod_indices[rows, steps]]
    masked = events.values.copy()
    masked[:, :, channel][affected] = 0
    return NS(values=masked, lengths=events.lengths, pod_indices=events.pod_indices), affected.any(axis=1)


def gru(result, ctx, cohort):
    part, prepared = ctx.data[cohort], result.prepared[cohort]
    train = result.prepared["development"]
    state, scaler = result.states
    source = NS(static_state=state, x_static=train.static, dynamic_state=scaler, event_values=train.events.values)
    statics = build_static_interventions(source, np.arange(len(train.static)))
    dynamics = build_dynamic_interventions(source)
    raw_static = pd.concat([part.x.reset_index(drop=True), prepared.intra.reset_index(drop=True)], axis=1)
    rows = []
    panels = (("DG_PPG", 2), ("TG_PG", 3), ("TG_PG", 4))
    for group, pod in panels:
        eligible = part.groups == group
        idx = np.flatnonzero(eligible)
        raw = prepared.raw[idx]
        groups = part.groups[idx]
        # Transform original observations through this POD only. Event PODs and
        # padding are then shared by the original and every masked forward pass.
        events = ctx.modules.features.transform_dynamic_events(raw, scaler, groups, landmark_index=pod)
        check((events.lengths > 0).all(), "LANDMARK_MISSING_EVENT")
        static = prepared.static[idx]
        terminal = (np.arange(len(idx)), events.lengths - 1)
        full = event_score(result.model, static, events)[terminal]
        check(np.allclose(full, result.scores[cohort][idx, pod], atol=1e-6, rtol=0),
              "PREFIX_SCORE_MISMATCH")
        for dynamic, plans in ((False, statics), (True, dynamics)):
            for plan in plans:
                static_in, event_in = static, events
                reference = {"method":plan["reference"], "transformed":plan["replacement"]}
                if dynamic:
                    k = plan["index"]
                    event_in, present = mask_dynamic(events, raw, k, pod)
                    reference["original_scale"] = float(scaler.mean[k])
                else:
                    present = observed_static(plan, raw_static.iloc[idx], state)
                    static_in = static.copy()
                    static_in[np.ix_(present, plan["indices"])] = plan["replacement"]
                    if plan["name"] in state["numeric_columns"]:
                        reference["original_scale"] = float(state["medians"][plan["indices"][0]])
                masked = event_score(result.model, static_in, event_in)[terminal]
                observed = np.zeros(len(part.y), dtype=bool)
                observed[idx] = present
                delta = np.zeros(len(part.y))
                delta[idx] = full - masked
                row = aggregate(dict(group=group, pod=pod, variable=plan["name"],
                                     input="dynamic" if dynamic else "static", reference=reference),
                                delta, part, eligible, observed)
                rows.append((row, observed))
    # At nested horizons, releasing two denominators can reveal small increments.
    # Withhold all panels for the same group/variable when subtraction is unsafe.
    from itertools import groupby
    key = lambda item: (item[0]["group"], item[0]["variable"])
    released = []
    for _, family in groupby(sorted(rows, key=key), key=key):
        family = list(family)
        unsafe = any(r["status"] != "PUBLISHED" for r, _ in family)
        for i, (_, earlier) in enumerate(family):
            for _, later in family[i+1:]:
                for outcome in (np.ones(len(part.y), dtype=bool), part.y == 0, part.y == 1):
                    difference = set(part.patients[later & outcome]) - set(part.patients[earlier & outcome])
                    unsafe |= 0 < len(difference) < 10 or 0 < ((later & ~earlier) & outcome).sum() < 10
        for row, _ in family:
            released.append({k:row[k] for k in ("group","pod","variable","input")} |
                            {"status":"SUPPRESSED_PRIVACY"} if unsafe else row)
    return dict(unit="full minus masked ERAS failure probability among observed episodes",
                clock="end of POD; carried event state", rows=released)
