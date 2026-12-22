"""Paired nursing increment. Private draws are aligned by whole-cohort patient draw."""
import numpy as np

from comparison import NEW, OLD, adjust, same_axis
from driver import read, save
from run_compare import safe_rows
import stats

ENCODERS = ("klue", "exaone")
ROLE = {"klue": "primary", "exaone": "secondary"}


def panel_release(axis, public):
    ids, y = axis["patient"], axis["failure"]
    panels = [(axis["group"] == g) & axis["evaluable"][:, p] for g, p in stats.PANELS]
    flags = [bool(flag and stats.support(ids, y, mask)) for flag, mask in zip(public, panels, strict=True)]
    # TG POD3 and POD4 can reveal a small residual by subtraction.
    a, b = panels[1:]
    for cls in (np.ones(len(ids), bool), y == 0, y == 1):
        left, right = set(ids[a & cls]), set(ids[b & cls])
        residuals = (len(left-right), len(right-left), np.sum(a & ~b & cls), np.sum(b & ~a & cls))
        if any(0 < n < 10 for n in residuals):
            flags[1:] = [False, False]
    return flags


def increment(physician, mixed):
    return mixed - physician


def evaluate(dest, encoder, stage, cohort, physician):
    import p3_stage1_temporal_validation_v2 as backend
    import p3_stage2_structured_dynamic_temporal_validation_v3_1 as policy
    axis, mixed = cohort.axis, cohort.mixed[encoder]
    mask, y, ids = axis["evaluable"], axis["failure"], axis["patient"]
    stats.check(all(np.array_equal(mask, np.isfinite(p)) for p in (physician, mixed)), "COMPARISON_MASK_CHANGED")
    release = panel_release(axis, cohort.public)
    estimands = {}
    for (group, pod), ok in zip(stats.PANELS, release, strict=True):
        if ok:
            use = (axis["group"] == group) & mask[:, pod]
            for name, grid in (("physician", physician), ("mixed", mixed)):
                estimands[group, pod, name] = dict(mask=use, probability=grid[:, pod])
    samples = stats.draws(y, ids, estimands, stats.METRICS, policy, backend)
    rows = []
    draws = np.full((3, 2000), np.nan)
    point = np.full(3, np.nan)
    for i, (group, pod) in enumerate(stats.PANELS):
        for metric in stats.METRICS:
            row = dict(cohort=stage, group=group, pod=pod, metric=metric, status="SUPPRESSED")
            if release[i]:
                a, sa = samples[group, pod, "physician"][metric]
                b, sb = samples[group, pod, "mixed"][metric]
                delta, sd = increment(a, b), increment(sa, sb)
                row.update(status="AVAILABLE", physician=stats.interval(a, sa, backend),
                           mixed=stats.interval(b, sb, backend),
                           difference=stats.interval(delta, sd, backend, test=metric == stats.AP))
                if metric == stats.AP:
                    draws[i], point[i] = sd, delta
            rows.append(row)
    save(dest / "metrics.json", rows)
    np.savez_compressed(dest / "private.npz", **axis, physician=physician, mixed=mixed, release=release,
                        delta_ap_draws=draws, delta_ap=point)


def public_rows(rows, encoder):
    # Use the frozen comparison's interval/grid whitelist. Translate only its two column names.
    grid = []
    for row in rows:
        item = dict(row)
        if item["status"] == "AVAILABLE":
            item[OLD], item[NEW] = item.pop("physician"), item.pop("mixed")
        grid.append(item)
    validated = safe_rows(adjust(grid))
    for item in validated:
        item.update(encoder=encoder, analysis=ROLE[encoder], contrast="mixed_minus_physician",
                    ap_holm_family=encoder + "_two_cohorts_three_landmarks")
        if item["status"] == "AVAILABLE":
            item["physician_only"], item["physician_plus_nursing"] = item.pop(OLD), item.pop(NEW)
    return validated


def share_encoder(dest, store, encoder):
    rows = [r for s in stats.COHORTS for r in read(store.file(encoder + "_" + s, "metrics.json"))]
    save(dest / "performance.json", public_rows(rows, encoder))


def interaction(dest, store):
    import p3_stage1_temporal_validation_v2 as backend
    rows = []
    for stage in stats.COHORTS:
        with np.load(store.file("klue_" + stage, "private.npz"), allow_pickle=False) as k, np.load(
                store.file("exaone_" + stage, "private.npz"), allow_pickle=False) as e:
            same_axis(k, e)
            stats.check(np.array_equal(k["release"], e["release"]), "INTERACTION_RELEASE_CHANGED")
            for i, (group, pod) in enumerate(stats.PANELS):
                row = dict(cohort=stage, group=group, pod=pod, status="SUPPRESSED")
                if k["release"][i]:
                    # Both calls to draws used the same ordered patients, labels, seed and POD mask.
                    diff = k["delta_ap"][i] - e["delta_ap"][i]
                    reps = k["delta_ap_draws"][i] - e["delta_ap_draws"][i]
                    row.update(status="AVAILABLE", klue_minus_exaone_delta_ap=stats.interval(diff, reps, backend))
                rows.append(row)
    save(dest / "interaction.json", rows)
