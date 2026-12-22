"""Physician-only projection of the approved ac_pod01 documents."""
from copy import copy
from hashlib import sha256

import numpy as np

from archive import ENSEMBLE_ATOL, REPLAY_ATOL, Receipts
from comparison import AXIS, axes, replay_fold, same_axis
from driver import digest, read
from frozen import Study, match
from stats import PANELS, check


def physician_provider(documents):
    from c_only.inputs import c_provider

    view = copy(documents)
    view.nursing_rows = ()
    view._nursing_views = {}
    return c_provider(view)


def text_signature(keys, days):
    h = sha256()
    for key, episode in zip(keys, days, strict=True):
        check(len(episode) == 7, "DAILY_POD_GRID_CHANGED")
        for text in (key, *episode):
            value = text.encode("utf-8")
            h.update(len(value).to_bytes(8, "big"))
            h.update(value)
    return h.hexdigest()


class PhysicianStudy(Study):
    def documents(self, inputs, expected):
        import train

        docs = train.load_documents(inputs, self.cfg, self.rules, require_any=False)
        check(docs.digest() == expected, "APPROVED_DOCUMENTS_CHANGED")
        return None, None, physician_provider(docs)


class MixedArchive(Receipts):
    def __init__(self, path):
        super().__init__(path)
        self.plan_sha = digest(path / "plan.json")

    def file(self, unit, name):
        binding = super().file(unit, "run_binding.json")
        check(read(binding) == {"plan_sha256": self.plan_sha, "unit": unit},
              "MIXED_ARTIFACT_FROM_OTHER_RUN")
        return super().file(unit, name)


def development(study, parent):
    from comparison import prepared, split
    axis = axes(study.dev.episodes, study.frame)
    mask = np.zeros((len(axis["patient"]), 7), dtype=bool)
    for k in range(5):
        _, cal, _ = split(study, k)
        prep, cal_mask = prepared(study, k)
        mask[cal] = cal_mask
        del prep
    axis["evaluable"] = mask
    with np.load(parent.file("verify_development", "inputs.npz"), allow_pickle=False) as saved:
        same_axis(saved, axis)
    _, _, provider = study.documents(study.dev, study.lock["binding"]["documents"])
    return axis, provider


def temporal_reference(study, parent, gc, stage):
    """Validate keyless G through historical fold probabilities before using it."""
    from analysis_steps import head_for
    from validation import ensemble
    cohort = study.cohort(stage)
    axis = axes(cohort.inputs.episodes, cohort.inputs.registry)
    axis["evaluable"] = mask = cohort.mask
    with np.load(parent.file("verify_" + stage, "inputs.npz"), allow_pickle=False) as saved:
        same_axis(saved, axis)
        flags = saved["public"]
        check(flags.shape == (len(PANELS),) and flags.dtype == bool, "PUBLIC_MASK_CHANGED")
    replay = []
    logits = []
    for k in range(5):
        with np.load(gc.file(f"replay_{stage}_{k}", "raw.npz"), allow_pickle=False) as raw:
            g = raw["G"]
            replay.append(replay_fold(g, raw["C"], mask, cohort.historical[k]["structured_gru"],
                                      cohort.c_folds[k], head_for(study, gc, k), study.device))
            logits.append(g)
    with np.load(parent.file(stage, "predictions.npz"), allow_pickle=False) as saved:
        same_axis(saved, axis)
        mixed = {"klue": saved["G+C"], "exaone": saved["G+EXAONE"]}
        match(ensemble(replay), mixed["klue"], "MIXED_KLUE_REPLAY_CHANGED", REPLAY_ATOL)
        match(ensemble(saved["candidate_folds"]), mixed["exaone"], "MIXED_EXAONE_MEAN_CHANGED", ENSEMBLE_ATOL)
    with np.load(gc.file(stage, "scores.npz"), allow_pickle=False) as saved:
        match(mixed["klue"], saved["G+C"], "MIXED_KLUE_STORED_SCORES_CHANGED")
    for grid in mixed.values():
        check(np.array_equal(np.isfinite(grid), mask), "MIXED_MASK_CHANGED")
    return cohort, axis, logits, mixed, flags
