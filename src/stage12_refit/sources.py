"""Read-only bindings to the August release and October evaluation producers."""
import hashlib
import importlib
import json
import subprocess
import tomllib
from dataclasses import asdict
from datetime import date
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd

from .core import TAG, COMMIT, check, read, sha

BUNDLE = "src/final_selected_stage1_stage2_v3_1_20260830"
OCTOBER = {"src/p3_evaluate_locked_test_2026.py": "9884b29effd942426417b9ad14f98644aac113a2ee2a6da50c45ce5d65f34941",
           "src/p3_prepare_locked_test_2026.py": "8a56f028da3eb2a3a34f76c67c96f7af2262f53ad88621a5fe804303345caa4b"}


def frozen_sources(root, manifest):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args])

    check(git("rev-parse", TAG + "^{commit}").decode().strip() == COMMIT, "TAG_MISMATCH")
    bundle_path = BUNDLE + "/bundle_manifest.json"
    pinned = git("show", COMMIT + ":" + bundle_path)
    check((root / bundle_path).read_bytes() == pinned, "BUNDLE_CHANGED")
    releases = json.loads(pinned)["releases"]
    sources = {bundle_path: hashlib.sha256(pinned).hexdigest()}
    for release in releases:
        archive = root / BUNDLE / release["path"]
        spec = archive / "freeze_manifest.json"
        check(sha(spec) == release["freeze_manifest_sha256"], "FREEZE_MANIFEST_CHANGED")
        sources[str(spec.relative_to(root))] = sha(spec)
        for entry in read(spec)["payload"]:
            if entry["kind"] in ("source", "config"):
                rel = entry["path"]
                check(sha(archive / rel) == sha(root / rel) == entry["sha256"], "FROZEN_PAYLOAD_CHANGED")
                sources[rel] = entry["sha256"]
    for rel, digest in OCTOBER.items():
        check(sha(root / rel) == digest, "TEST_EVALUATION_SOURCE_CHANGED")
        sources[rel] = digest
    for rel in ("configs/p2_v3_1_derived_readmission.toml", "configs/p2_nested_development_validation_v3_1_derived_readmission.toml",
                "src/p1_preflight.py", "src/p2_v3_reconciliation.py", "src/p1_schema_manifest.py",
                "src/p2_finalize_canonical.py", "src/p2_finalize_nested_folds.py", "src/p0_episode.py",
                "src/p2_v3_reconciliation_audit.py", "src/p1_preflight_audit.py", "src/p0_aggregate_audit.py"):
        digest = hashlib.sha256(git("show", COMMIT + ":" + rel)).hexdigest()
        check(sha(root / rel) == digest, "COHORT_PRODUCER_CHANGED")
        sources[rel] = digest
    for rel in ("src/stage3_xai_20261026/xai_source.py", "src/multirecord_compare/stats.py"):
        sources[rel] = sha(root / rel)
    manifest.update(tag=TAG, commit=COMMIT, source_sha256=sources)
    return {r["role"]: r for r in releases}


def modules():
    names = dict(stage1="p3_stage1_temporal_validation_v2", stage2="p3_stage2_structured_dynamic_temporal_validation_v3_1",
                 dev="p3_stage2_structured_dynamic_development_v3_1", features="p3_stage2_feature_contract_v3_1",
                 strict="p3_stage1_logistic_strict", cal="p3_stage1_calibration_lock",
                 october="p3_evaluate_locked_test_2026", outcome="p2_v3_reconciliation", preflight="p1_preflight")
    return NS(**{key: importlib.import_module(name) for key, name in names.items()})


def partition(frame, x, y, patient_key):
    pid = frame[patient_key]
    identifiers = pd.DataFrame({"patient": pid, "date": pd.to_datetime(frame.index_surgery_date).dt.normalize()})
    check(not identifiers.isna().any().any() and not identifiers.duplicated().any(), "EPISODE_KEY_INVALID")
    return NS(frame=frame, x=x, y=np.asarray(y, dtype=int), patients=pid.to_numpy(),
              groups=frame.surgery_group.astype(str).to_numpy())


def prepare(root, manifest):
    releases = frozen_sources(root, manifest)
    m = modules()
    s1 = m.stage1.validate_config(m.stage1._read_toml_snapshot(m.stage1.DEFAULT_CONFIG)[0])
    s2 = m.stage2.validate_config(m.dev._read_toml(m.stage2.DEFAULT_CONFIG))
    check(s2.fixed_epochs == 21 and s2.seed == 42 and all(
        (s.bootstrap_replicates, s.bootstrap_seed, s.minimum_valid_replicates) == (2000, 20260830, 1900)
        for s in (s1, s2)), "FIXED_SETTINGS_CHANGED")
    strict = m.strict
    settings = strict.validate_config(strict._read_toml(s2.strict_config_path))
    nested = strict._read_toml(s2.nested_fold_config_path)
    nested_sha = strict.nested._config_sha256(nested)
    strict._precheck_fold_config_binding(settings, nested_sha)
    canonical, side, csha, msha = strict.nested.load_verified_canonical_bundle(
        s2.canonical_artifact_path, s2.canonical_manifest_path, expected_counts=strict.canonical.PRODUCTION_COUNTS,
        expected_outcome_version=m.stage2.OUTCOME_VERSION)
    folds, _, fsha, fmsha = m.cal._load_verified_fold_bundle_with_manifest_digest(
        settings, nested_settings=strict.validate_nested_config_exact(nested), canonical_frame=canonical,
        canonical_manifest=side, canonical_artifact_sha=csha, canonical_sidecar_sha=msha)
    m.stage2._validate_observed_cohort_accounting(canonical, folds, strict=strict)
    source, ssha, semsha = m.dev._load_stage12(s2, strict)
    lineage = dict(canonical_artifact_sha256=csha, canonical_manifest_sha256=msha, fold_artifact_sha256=fsha,
                   fold_manifest_sha256=fmsha, nested_config_sha256=nested_sha, stage12_sha256=ssha,
                   semantic_manifest_sha256=semsha)
    patient_key = strict.canonical.PROTECTED_PATIENT_KEY
    episode_key = strict.canonical.PROTECTED_EPISODE_KEY
    parts = m.stage2._prepare_partitions(canonical, folds, source, strict_settings=settings, strict=strict)
    logistic = m.stage1.prepare_outer_data(canonical, folds, source, settings=s1)
    data = {}
    for i, name in ((0, "development"), (3, "validation")):
        frame, x, y = parts[i:i+3]
        check(frame[[patient_key, episode_key]].equals(logistic[i][[patient_key, episode_key]])
              and x.equals(logistic[i+1]) and np.array_equal(y, logistic[i+2]), "MODEL_ORDER_OR_LABEL_MISMATCH")
        data[name] = partition(frame, x, y, patient_key)
    check(pd.to_datetime(data["development"].frame.index_surgery_date).between("2016-01-01","2023-12-31").all(),
          "DEVELOPMENT_WINDOW_CHANGED")
    history = m.october.historical_episode_identity(canonical, folds, patient_key=patient_key, episode_key=episode_key)
    test_dir = root / "data/processed/test294_original_20261013"
    completion_path = test_dir / "results/completion.json"
    completion = read(completion_path)
    prep = read(test_dir / "preparation.json")
    config = tomllib.loads((root / "configs/p2_v3_1_derived_readmission.toml").read_text())
    csv = test_dir / "stage12_test_2026.csv"
    fingerprint = sha(csv)
    check(completion["status"] == "STAGE1_STAGE2_TEST_COMPLETE"
          and completion["test_window"] == ["2026-01-01", "2026-07-31"]
          and completion["data_as_of"] == "2026-09-15"
          and completion["development_lineage"] == lineage
          and completion["test_input_sha256"] == fingerprint == prep["stage12_sha256"]
          and prep["status"] == "PREPARED_WITH_LOCKED_PRODUCER"
          and completion["producer_source_sha256"] == prep["producer_source_sha256"]
          == config["version3"]["readmission"]["producer_source_only_sha256"]
          and completion["same_episodes_stage1_stage2"] is True
          and all(completion[k] is False for k in ("test_fit","test_tuning","duplicate_auto_exclusion",
                                                   "september_endpoint_filter","zero_event_auto_exclusion")),
          "OCTOBER_RUN_BINDING_FAILED")
    frame = pd.read_csv(csv, dtype={"환자번호":str, "patient_id":str}, encoding="utf-8-sig")
    check(sha(csv) == fingerprint and frame["환자번호"].nunique() == 294, "TEST_ROSTER_CHANGED")
    component, _ = m.october.canonical_test(frame, config, date(2026,9,15),
                                             outcome=m.outcome, preflight=m.preflight, pd=pd)
    selected = m.october.select_evaluable(component, outcome=m.outcome)
    selected[patient_key] = selected["patient_id"]
    review, overlap = m.october.build_history_overlap_review(selected, history)
    overlap["comparison_scope"] = "evaluable_test_patients_against_locked_train_and_validation"
    check(review.empty and overlap == completion["history_overlap_check"], "TEST_HISTORY_CHANGED")
    y = 1 - selected[m.outcome.OUTPUT_LABEL].astype(int)
    check(len(y) == 256 and set(y) == {0, 1} and
          pd.to_datetime(selected.index_surgery_date).between("2026-01-01","2026-07-31").all(), "TEST_SCOPE_CHANGED")
    data["test"] = partition(selected, strict.strict_numeric_features(selected), y, patient_key)
    check(data["test"].x.columns.equals(data["development"].x.columns) and
          all(set(p.y) == {0, 1} and min(len(set(p.patients[p.y == c])) for c in (0, 1)) >= 10
              for p in data.values()), "FEATURE_ORDER_OR_CLASS_SUPPORT_CHANGED")
    manifest["cohort_binding"] = {}
    for name, part in data.items():
        dates = pd.to_datetime(part.frame.index_surgery_date).dt.strftime("%Y-%m-%d")
        digest = hashlib.sha256()
        for pid, day, group, target in zip(part.patients, dates, part.groups, part.y):
            digest.update(json.dumps([str(pid), day, str(group), int(target)], ensure_ascii=False).encode() + b"\n")
        manifest["cohort_binding"][name] = dict(episodes=len(part.y), patients=len(set(part.patients)),
            ordered_episode_group_target_sha256=digest.hexdigest())
    manifest.update(development_lineage=lineage, october_completion_sha256=sha(completion_path),
                    test_input_sha256=fingerprint, test_report_historical_byte_hash="unavailable",
                    test_provenance="October evaluation conditions and completion record",
                    validation_provenance="official report hashes from tagged bundle",
                    environment=m.stage1._runtime_versions())
    manifest["stage2"]["training_settings"] = {
        k:v for k,v in asdict(s2).items() if isinstance(v,(int,float,bool,str))}
    return NS(root=root, modules=m, s1=s1, s2=s2, data=data, lineage=lineage, releases=releases,
              test_dir=test_dir, completion=completion)


def references(ctx, model, audit):
    m = ctx.modules
    role = "stage1_final_temporal_pipeline" if model == "stage1" else "stage2_final_temporal_pipeline"
    release = ctx.releases[role]
    path = ctx.root / release["official_report_path"]
    val_bytes = path.read_bytes()
    vsha = hashlib.sha256(val_bytes).hexdigest()
    check(vsha == release["official_report_sha256"], "VALIDATION_REPORT_HASH_CHANGED")
    val = json.loads(val_bytes)
    module = getattr(m, model)
    module.validate_report(val)
    check(all(val["integrity"][k] == v for k, v in ctx.lineage.items()), "VALIDATION_LINEAGE_CHANGED")
    check(val["experiment"]["positive_class"] == "failure", "OUTCOME_DIRECTION_CHANGED")
    test_path = ctx.test_dir / "results" / (model + "_test.json")
    blob = test_path.read_bytes()
    test = json.loads(blob)
    check(test["status"] == "PASS", "TEST_REFERENCE_INCOMPLETE")
    audit["reference_sha256"] = {"validation": vsha, "test_observed_now": hashlib.sha256(blob).hexdigest()}
    if model == "stage1":
        check(m.stage1._runtime_versions() == m.stage1.EXPECTED_RUNTIME, "STAGE1_RUNTIME_CHANGED")
        check(ctx.completion["calibration_report_sha256"] == val["integrity"]["calibration_lock_report_sha256"],
              "OCTOBER_STAGE1_LINEAGE_CHANGED")
    else:
        dev_report, dev_sha = m.stage2._read_development_anchor(ctx.s2)
        check(dev_sha == ctx.completion["stage2_development_report_sha256"]
              == ctx.releases["stage2_final_development_pipeline"]["official_report_sha256"]
              and all(dev_report["integrity"][k] == v for k, v in ctx.lineage.items()), "STAGE2_ANCHOR_CHANGED")
        check(test["same_episodes_as_stage1"] is True and test["final_horizons"] == {"DG_PPG":4, "TG_PG":6}
              and test["clinical_landmarks"] == {"DG_PPG":2, "TG_PG":3}, "TEST_ENDPOINT_CHANGED")
    if model == "stage2":
        audit["device"] = m.stage2._validate_runtime_device(ctx.s2)
    return {"validation":val, "test":test}
