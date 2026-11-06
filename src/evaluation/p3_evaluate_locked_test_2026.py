"""연구자 실행 전용: 고정된 Stage1/2 파이프라인을 2026 test에 적용한다.

기존 코드·설정·개발군을 변경하지 않는다. 신규 test를 이용한 fit, tuning,
calibration/threshold 선택 경로는 없다. 9월 양 끝점 비교나 자동 행 제외도 없다.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
from datetime import date
import io
import json
import os
from pathlib import Path
import sys
import tomllib
from unittest.mock import patch

from p3_prepare_locked_test_2026 import ContractError, ROOT, RUN_NAME, require, sha, write_json, write_csv, validate_run_name, safe_failure


class MissingEvaluationInputs(ContractError):
    def __init__(self, roles):
        super().__init__('REQUIRED_INPUT_MISSING')
        self.roles = tuple(roles)


@contextlib.contextmanager
def evaluation_stage(name):
    try:
        yield
    except Exception as exc:
        exc._test_evaluation_stage = name
        raise


def check_required_inputs(root, run_name):
    """Researcher-run existence check. Read configs only, never data contents.

    No directory search, output creation, model imports, or fitting. Console
    diagnostics contain predefined file roles only, never full paths or values.
    """
    validate_run_name(run_name)
    source = root / 'data/processed' / run_name
    s1_path = root / 'configs/p3_stage1_temporal_validation_v3_1_v2.toml'
    s2_path = root / 'configs/p3_stage2_structured_dynamic_temporal_validation_v3_1.toml'
    paths = {'TEST_PREPARATION_JSON': source / 'preparation.json',
        'TEST_EXTRACTED_CSV': source / 'stage12_test_2026.csv',
        'STAGE1_CONFIG': s1_path, 'STAGE2_CONFIG': s2_path,
        'OUTCOME_CONFIG': root / 'configs/p2_v3_1_derived_readmission.toml'}
    specs = (
        (s1_path, 'source', (
            ('STAGE1_LGBM_SELECTION', 'lightgbm_selection_report_path'),
            ('STAGE1_LOGISTIC_SELECTION', 'logistic_selection_report_path'),
            ('STAGE1_CALIBRATION_REPORT', 'calibration_lock_report_path'),
            ('STAGE1_CALIBRATION_CONFIG', 'calibration_lock_config_path'))),
        (s2_path, 'source', (
            ('STAGE2_DEVELOPMENT_CONFIG', 'development_config_path'),
            ('STAGE1_STRICT_CONFIG', 'strict_stage1_config_path'),
            ('DEVELOPMENT_STAGE12_CSV', 'stage12_path'),
            ('DEVELOPMENT_SEMANTIC_MANIFEST', 'semantic_manifest_path'),
            ('DEVELOPMENT_CANONICAL', 'canonical_artifact_path'),
            ('DEVELOPMENT_CANONICAL_MANIFEST', 'canonical_manifest_path'),
            ('DEVELOPMENT_FOLDS', 'fold_artifact_path'),
            ('DEVELOPMENT_FOLD_MANIFEST', 'fold_manifest_path'),
            ('DEVELOPMENT_FOLD_CONFIG', 'nested_fold_config_path'))),
        (s2_path, 'development_anchor', (('STAGE2_DEVELOPMENT_REPORT', 'report_path'),)),
    )
    configs = {}
    for config_path, section, fields in specs:
        if not config_path.is_file():
            continue
        if config_path not in configs:
            configs[config_path] = tomllib.loads(config_path.read_text(encoding='utf-8'))
        values = configs[config_path].get(section, {})
        for role, field in fields:
            value = values.get(field)
            require(isinstance(value, str) and bool(value.strip()), 'EVALUATION_INPUT_CONFIG_INVALID')
            path = Path(value)
            paths[role] = path if path.is_absolute() else root / path
    missing = [role for role, path in paths.items() if not path.is_file()]
    if missing:
        raise MissingEvaluationInputs(missing)


def evaluation_failure(exc):
    diagnostic = {'stage': getattr(exc, '_test_evaluation_stage', 'STARTUP'),
        'code': safe_failure(exc, 'STARTUP')['code']}
    # Frozen Stage2 exceptions already restrict code to a source-defined list.
    # Do not print their arbitrary message/stage, traceback text or frame locals.
    known_stage2_errors = {
        ('p3_stage2_structured_dynamic_temporal_validation_v3_1', 'Stage2TemporalBlocked'),
        ('p3_stage2_structured_dynamic_development_v3_1', 'Stage2Blocked')}
    if (type(exc).__module__, type(exc).__name__) in known_stage2_errors:
        code = getattr(exc, 'code', None)
        if isinstance(code, str) and code in type(exc).ALLOWED:
            diagnostic['code'] = code
    event_detail = getattr(exc, '_test_event_detail', {})
    for key, allowed_values in {
            'scope': {'TRAIN', 'TEST', 'TRAIN_AND_TEST'},
            'reason': {'NO_UPDATE_EVENT', 'INVALID_EVENT_LENGTHS'},
            'review': {'WRITTEN', 'WRITE_FAILED'}}.items():
        value = event_detail.get(key)
        if isinstance(value, str) and value in allowed_values:
            diagnostic[key] = value
    if isinstance(exc, MissingEvaluationInputs):
        diagnostic['missing'] = ','.join(exc.roles)
    # Source coordinates help diagnose unlisted dependencies without printing
    # filenames from exceptions, data paths, traceback source text, or locals.
    allowed = {'p3_evaluate_locked_test_2026.py', 'p3_stage1_temporal_validation_v2.py',
        'p3_stage1_calibration_lock.py', 'p3_stage1_logistic_strict.py',
        'p3_stage1_lightgbm_strict.py', 'p3_stage2_structured_dynamic_development_v3_1.py',
        'p3_stage2_structured_dynamic_temporal_validation_v3_1.py'}
    tb = exc.__traceback__
    while tb is not None:
        name = Path(tb.tb_frame.f_code.co_filename).name
        if name in allowed:
            diagnostic['source'] = name
            diagnostic['line'] = tb.tb_lineno
        tb = tb.tb_next
    return diagnostic


def check_existing_event_estimand(train_events, test_events, *, train, selected,
        train_raw, test_raw, patient_key, destination, stage2, features):
    """Call the unchanged guard; explain failures for researcher review only.

    No source-file reads, additional exclusion, imputation or fallback. This
    helper runs ONLY when the researcher executes the evaluator on the server.
    """
    import numpy as np
    import pandas as pd

    try:
        stage2._assert_nonzero_update_event_estimand(train_events, test_events)
    except stage2.Stage2TemporalBlocked as exc:
        detail = {}
        exc._test_event_detail = detail
        try:
            scopes, rows = [], []
            invalid_lengths = False
            for scope, events, frame, raw in (
                    ('TRAIN', train_events, train, train_raw),
                    ('TEST', test_events, selected, test_raw)):
                lengths = np.asarray(events.lengths, dtype=int)
                if lengths.ndim != 1 or not len(lengths) or np.any(lengths <= 0):
                    scopes.append(scope)
                if lengths.shape != (len(frame),) or not len(lengths) or np.any(lengths < 0):
                    invalid_lengths = True
                    continue
                for position in np.flatnonzero(lengths == 0):
                    row = frame.iloc[position]
                    group = str(row['surgery_group'])
                    cutoff = features.GROUP_LAST_INDEX[group]
                    valid = np.isfinite(raw[position])
                    if valid[:cutoff + 1].any():
                        reason = 'EVENT_COMPRESSION_MISMATCH'
                    elif valid.any():
                        reason = 'MEASUREMENTS_ONLY_AFTER_GROUP_CUTOFF'
                    else:
                        reason = 'NO_VALID_POD0_6_MEASUREMENT'
                    rows.append({'scope': scope, 'patient_id': row[patient_key],
                        'index_surgery_date': pd.Timestamp(row['index_surgery_date']).strftime('%Y-%m-%d'),
                        'surgery_group': group, 'last_pod': int(cutoff), 'reason': reason})
            if scopes:
                detail['scope'] = 'TRAIN_AND_TEST' if len(scopes) == 2 else scopes[0]
            detail['reason'] = 'INVALID_EVENT_LENGTHS' if invalid_lengths else 'NO_UPDATE_EVENT'
            if rows:
                write_csv(destination / 'stage2_event_review.csv', pd.DataFrame(rows))
                detail['review'] = 'WRITTEN'
        except Exception:
            # A review-write failure must not replace the original model error.
            detail['review'] = 'WRITE_FAILED'
        raise


def canonical_test(frame, config, as_of, *, outcome, preflight, pd):
    adapted = copy.deepcopy(config)
    adapted['cohort']['expected_source_candidate_row_count'] = len(frame)
    adapted['cohort'].pop('audit_expectations', None)
    adapted['version3']['data_as_of'] = as_of.isoformat()
    adapted['version3']['data_as_of_confirmed'] = True
    # Only the date bounds of the original identity check are rebound. Its
    # missing/invalid/date parsing, duplicate, alias and cardinality checks stay.
    # Restore all globals before loading historical development data.
    with patch.multiple(preflight,
            DEVELOPMENT_START=pd.Timestamp('2026-01-01'),
            DEVELOPMENT_END=pd.Timestamp('2026-07-31'),
            DEVELOPMENT_END_EXCLUSIVE=pd.Timestamp('2026-08-01')):
        return outcome.build_canonical_episode_frame(frame, config=adapted)


def select_evaluable(component, *, outcome):
    # This is the canonical producer's eligibility, not another clinical rule.
    mask = component['_v3_modeling_eligible'].eq(True)
    selected = component.loc[mask].copy().reset_index(drop=True)
    require(not selected.empty, 'NO_CANONICAL_EVALUABLE_EPISODES')
    require(selected[outcome.OUTPUT_LABEL].isin([0, 1]).all(), 'CANONICAL_LABEL_INVALID')
    selected['surgery_group'] = selected['_v3_surgery_group']
    return selected


def historical_episode_identity(canonical, folds, *, patient_key, episode_key):
    """Use already verified in-memory inputs; no additional artifact reads."""
    require({patient_key, episode_key, 'index_surgery_date'}.issubset(canonical.columns)
            and {patient_key, episode_key, 'outer_role'}.issubset(folds.columns),
            'HISTORY_IDENTITY_COLUMNS_MISSING')
    history = folds[[patient_key, episode_key, 'outer_role']].merge(
        canonical[[patient_key, episode_key, 'index_surgery_date']],
        on=[patient_key, episode_key], how='left', validate='one_to_one', indicator=True)
    require(history['_merge'].eq('both').all()
            and history['outer_role'].isin(['training', 'temporal_validation']).all(),
            'HISTORY_IDENTITY_BINDING_INVALID')
    return history[[patient_key, 'index_surgery_date', 'outer_role']].rename(columns={
        patient_key: 'patient_id', 'index_surgery_date': 'history_surgery_date',
        'outer_role': 'history_role'})


def build_history_overlap_review(components, history):
    """Researcher-only identity review; never select or remove test episodes."""
    import pandas as pd

    required_test = {'patient_id', 'index_surgery_date', '_v3_modeling_eligible'}
    required_history = {'patient_id', 'history_surgery_date', 'history_role'}
    require(required_test.issubset(components.columns)
            and required_history.issubset(history.columns), 'HISTORY_REVIEW_COLUMNS_MISSING')
    test = components[['patient_id', 'index_surgery_date', '_v3_modeling_eligible']].copy()
    test = test.rename(columns={'index_surgery_date': 'test_surgery_date',
                               '_v3_modeling_eligible': 'test_modeling_eligible'})
    past = history[['patient_id', 'history_surgery_date', 'history_role']].copy()
    for frame, date_column in ((test, 'test_surgery_date'), (past, 'history_surgery_date')):
        require(frame['patient_id'].map(lambda value: isinstance(value, str) and bool(value)
                and value == value.strip()).all(), 'HISTORY_REVIEW_PATIENT_ID_INVALID')
        frame[date_column] = pd.to_datetime(frame[date_column], errors='coerce').dt.normalize()
        require(frame[date_column].notna().all(), 'HISTORY_REVIEW_DATE_INVALID')
        require(not frame.duplicated(['patient_id', date_column]).any(),
                'HISTORY_REVIEW_DUPLICATE_EPISODE')
    require(test['test_modeling_eligible'].isin([True, False]).all(),
            'HISTORY_REVIEW_ELIGIBILITY_INVALID')
    require(past['history_role'].isin(['training', 'temporal_validation']).all(),
            'HISTORY_REVIEW_ROLE_INVALID')
    # Many-to-many is intentional: show every prior operation of an overlapping
    # patient, keeping distinct operations rather than selecting one arbitrarily.
    review = test.merge(past, on='patient_id', how='inner', validate='many_to_many', sort=False)
    review['same_patient_and_surgery_date'] = review['test_surgery_date'].eq(review['history_surgery_date'])
    review = review[['patient_id', 'test_surgery_date', 'history_surgery_date',
                     'history_role', 'test_modeling_eligible', 'same_patient_and_surgery_date']]
    summary = {'status': 'OVERLAP_REVIEW_REQUIRED' if not review.empty else 'NO_PATIENT_OVERLAP',
        'comparison_scope': 'supplied_test_episodes_against_locked_train_and_validation',
        'overlap_patients': int(review['patient_id'].nunique()),
        'overlap_with_training_patients': int(review.loc[review.history_role.eq('training'), 'patient_id'].nunique()),
        'overlap_with_validation_patients': int(review.loc[review.history_role.eq('temporal_validation'), 'patient_id'].nunique()),
        'overlap_evaluable_test_patients': int(review.loc[review.test_modeling_eligible.eq(True), 'patient_id'].nunique()),
        'same_patient_and_surgery_date_pairs': int(review.same_patient_and_surgery_date.sum()),
        'same_patient_different_surgery_date_pairs': int((~review.same_patient_and_surgery_date).sum()),
        'identity_only_no_clinical_values': True, 'patient_level_disjointness_required': True,
        'cohort_selection_changed': False,
        'rows_removed': 0, 'model_fit_run': False}
    for column in ('test_surgery_date', 'history_surgery_date'):
        review[column] = review[column].dt.strftime('%Y-%m-%d')
    return review, summary


def check_history_overlap(selected, history, destination, *, progress=None):
    # The existing canonical/cohort pipeline has already selected this exact
    # test frame. Check the patients actually supplied to BOTH model stages,
    # not the unfiltered Registry. Patient-level isolation is still required.
    require('_v3_modeling_eligible' in selected and not selected.empty
            and selected['_v3_modeling_eligible'].eq(True).all(),
            'HISTORY_CHECK_REQUIRES_EVALUABLE_TEST')
    review, summary = build_history_overlap_review(selected, history)
    summary['comparison_scope'] = 'evaluable_test_patients_against_locked_train_and_validation'
    write_json(destination / 'history_overlap_check.json', summary)
    if review.empty:
        if progress:
            progress('[test.overlap] status=PASS scope=EVALUABLE_TEST_PATIENTS')
        return summary
    write_csv(destination / 'history_overlap_review.csv', review)
    write_json(destination / 'history_overlap_review.json', summary)
    if progress:
        progress('[test.overlap] status=REVIEW_WRITTEN files=history_overlap_review.csv,history_overlap_review.json')
    raise ContractError('TEST_HISTORY_PATIENT_OVERLAP')


def load_development(s2, *, strict, calibration, dev, stage2):
    strict_settings = strict.validate_config(strict._read_toml(s2.strict_config_path))
    nested_config = strict._read_toml(s2.nested_fold_config_path)
    nested_settings = strict.validate_nested_config_exact(nested_config)
    nested_sha = strict.nested._config_sha256(nested_config)
    canonical, manifest, canonical_sha, manifest_sha = strict.nested.load_verified_canonical_bundle(
        s2.canonical_artifact_path, s2.canonical_manifest_path,
        expected_counts=strict.canonical.PRODUCTION_COUNTS,
        expected_outcome_version=stage2.OUTCOME_VERSION)
    strict._precheck_fold_config_binding(strict_settings, nested_sha)
    folds, fold_manifest, fold_sha, fold_manifest_sha = calibration._load_verified_fold_bundle_with_manifest_digest(
        strict_settings, nested_settings=nested_settings, canonical_frame=canonical,
        canonical_manifest=manifest, canonical_artifact_sha=canonical_sha,
        canonical_sidecar_sha=manifest_sha)
    source, source_sha, semantic_sha = dev._load_stage12(s2, strict)
    selected, x, y, inner = dev._prepare_outer_training(canonical, folds, source,
        strict_settings=strict_settings, strict=strict)
    hashes = {'canonical_artifact_sha256': canonical_sha,
              'canonical_manifest_sha256': manifest_sha,
              'fold_artifact_sha256': fold_sha, 'fold_manifest_sha256': fold_manifest_sha,
              'stage12_sha256': source_sha, 'semantic_manifest_sha256': semantic_sha,
              'nested_config_sha256': nested_sha}
    history = historical_episode_identity(canonical, folds,
        patient_key=strict.canonical.PROTECTED_PATIENT_KEY,
        episode_key=strict.canonical.PROTECTED_EPISODE_KEY)
    return selected, x, y, inner, folds, hashes, history


def stage1_report(selected, y, primary, comparator, thresholds, *, s1, stage1, np):
    patients = selected['patient_id'].to_numpy()
    bootstrap = stage1.patient_cluster_bootstrap(y, primary, comparator, patients, thresholds,
        replicates=s1.bootstrap_replicates, seed=s1.bootstrap_seed,
        minimum_valid=s1.minimum_valid_replicates, progress=True)
    require(all(bootstrap['primary'][name]['valid_replicates'] >= s1.minimum_valid_replicates
                for name in stage1.METRIC_NAMES), 'STAGE1_BOOTSTRAP_INCOMPLETE')
    require(all(bootstrap['thresholds'][role][name]['valid_replicates'] >= s1.minimum_valid_replicates
                for role in thresholds for name in stage1.THRESHOLD_METRICS),
            'STAGE1_THRESHOLD_BOOTSTRAP_INCOMPLETE')
    overlap = len(set(patients[y == 1])) + len(set(patients[y == 0])) - len(set(patients))
    outcome_safe = not 0 < overlap < s1.min_cell_count
    operating_safe = outcome_safe and stage1._operating_point_patient_privacy_safe(
        y, primary, patients, thresholds, min_cell_count=s1.min_cell_count)
    operating = {}
    for role, threshold in thresholds.items():
        operating[role] = {'threshold': threshold, 'publication_status':
            'PUBLISHED' if operating_safe else 'SUPPRESSED_PRIVACY',
            'metrics': bootstrap['thresholds'][role] if operating_safe else None}
    return {'status': 'PASS', 'overall_performance': bootstrap['primary'],
        'logistic_comparator': bootstrap['comparator'], 'paired_comparison': bootstrap['delta'],
        'operating_points': operating,
        'decision_curve': stage1.decision_curve(y, primary, patients, min_cell_count=s1.min_cell_count),
        'calibration_bins': stage1.equal_frequency_calibration_bins(y, primary, patients,
            min_cell_count=s1.min_cell_count, force_suppress=not outcome_safe),
        'subgroups': stage1._subgroups(selected, y, primary, s1.min_cell_count,
                                      force_suppress=not outcome_safe)}


def build_pod_estimands(dense, groups, y, patients, *, features, stage2, minimum, np, pd):
    """기존 POD별 예측을 집계한다. 대상 재선정·재예측·퇴원일 필터링 없음."""
    dense = np.asarray(dense, dtype=float)
    groups = np.asarray(groups, dtype=str)
    y = np.asarray(y)
    patients = np.asarray(patients)
    require(y.ndim == groups.ndim == patients.ndim == 1
            and len(groups) == len(y) == len(patients)
            and dense.shape == (len(y), len(features.TIME_STEPS))
            and set(groups).issubset(features.GROUP_LAST_INDEX)
            and set(y).issubset({0, 1}) and not pd.isna(patients).any(),
            'POD_REPORT_INPUT_INVALID')
    require(not np.isinf(dense).any()
            and ((dense[np.isfinite(dense)] >= 0) & (dense[np.isfinite(dense)] <= 1)).all(),
            'POD_REPORT_PROBABILITY_INVALID')
    cutoffs = np.asarray([features.GROUP_LAST_INDEX[group] for group in groups])
    rows, estimands = [], {}
    for scope in ('overall', *features.GROUP_LAST_INDEX):
        last = max(features.GROUP_LAST_INDEX.values()) if scope == 'overall' else features.GROUP_LAST_INDEX[scope]
        for pod in range(last + 1):
            eligible = cutoffs >= pod
            if scope != 'overall':
                eligible &= groups == scope
            available = eligible & np.isfinite(dense[:, pod])
            unavailable = eligible & ~available
            counts = {
                'eligible_episodes': int(eligible.sum()),
                'eligible_patients': int(len(set(patients[eligible]))),
                'prediction_available_episodes': int(available.sum()),
                'prediction_available_patients': int(len(set(patients[available]))),
                'prediction_unavailable_episodes': int(unavailable.sum()),
                'prediction_unavailable_patients': int(len(set(patients[unavailable]))),
                'failure_episodes': int(y[available].sum()),
                'success_episodes': int(available.sum() - y[available].sum()),
                'failure_patients': int(len(set(patients[available & (y == 1)]))),
                'success_patients': int(len(set(patients[available & (y == 0)]))),
            }
            # 기존 작은 집계 보호 기준을 재사용한다. 평가 대상을 제거하는 규칙이 아니다.
            try:
                stage2._assert_private_counts(tuple(counts.values()), minimum=minimum)
                status = ('PUBLISHED' if set(y[available]) == {0, 1}
                          else 'NOT_ESTIMABLE_NO_PREDICTIONS_OR_SINGLE_CLASS')
            except stage2.Stage2TemporalBlocked:
                counts = {name: None for name in counts}
                status = 'SUPPRESSED_PRIVACY'
            key = f'pod_{scope}_{pod}'
            rows.append({'scope': scope, 'POD': pod,
                         'included_surgery_groups': [group for group in features.GROUP_LAST_INDEX
                             if features.GROUP_LAST_INDEX[group] >= pod and (scope == 'overall' or scope == group)],
                         'status': status, **counts,
                         'failure_prevalence': float(y[available].mean()) if status == 'PUBLISHED' else None,
                         'estimand_key': key})
            if status == 'PUBLISHED':
                estimands[key] = {'mask': available.copy(), 'probability': dense[:, pod].copy()}
    return rows, estimands


def stage2_pod_report(dense, groups, y, patients, reference_estimands, reference_metrics,
                      *, features, stage2, stage1, settings, np, pd, stream=None):
    """기존 지표 함수·환자 단위 bootstrap으로 POD별 기술적 평가를 추가한다."""
    from types import SimpleNamespace
    rows, daily = build_pod_estimands(dense, groups, y, patients, features=features,
        stage2=stage2, minimum=settings.min_cell_count, np=np, pd=pd)
    known = dict(reference_estimands)
    fresh, bindings = {}, {}
    for name, item in daily.items():
        # 이미 계산한 최종/landmark 또는 동일 예측을 재사용해 중복 bootstrap을 피한다.
        equivalent = next((key for key, other in known.items()
            if np.array_equal(item['mask'], other['mask'])
            and np.array_equal(item['probability'][item['mask']], other['probability'][other['mask']])), None)
        if equivalent is None:
            known[name] = item
            fresh[name] = item
            equivalent = name
        bindings[name] = equivalent

    def point_metrics(outcomes, probabilities):
        values = {}
        for name in stage2.METRIC_NAMES:
            try:
                values[name] = float(stage1._single_metric(name, outcomes, probabilities))
            except Exception:
                values[name] = float('nan')
        return values

    def interval(point, values, minimum):
        item = stage1._ci(point, values, minimum)
        if not np.isfinite(point):
            item.update(point_estimate=None, lower_95=None, upper_95=None,
                        ci_status='NONESTIMABLE_POINT_ESTIMATE')
        return item

    # 지표별 산출 불가만 표시한다. 계수 보정·확률 변경·대상 자동 제외는 하지 않는다.
    metric_adapter = SimpleNamespace(_metric_values=point_metrics,
        _single_metric=stage1._single_metric, _ci=interval)
    calculated = stage2.patient_cluster_bootstrap_suite(y, patients, fresh,
        temporal=metric_adapter, replicates=settings.bootstrap_replicates,
        seed=settings.bootstrap_seed, minimum_valid=settings.minimum_valid_replicates,
        stream=stream) if fresh else {}
    lookup = {**reference_metrics, **calculated}
    for row in rows:
        key = row.pop('estimand_key')
        row['performance'] = lookup[bindings[key]] if key in bindings else None
        if row['performance'] and any(item['ci_status'] != 'ESTIMATED' for item in row['performance'].values()):
            row['status'] = 'PUBLISHED_WITH_NONESTIMABLE_METRICS'
    return {'role': 'descriptive_secondary_not_model_selection', 'positive_class': 'failure',
            'prediction_clock': 'end_of_pod',
            'between_updates': 'last_event_prediction_carried_forward',
            'before_first_update': 'prediction_unavailable_not_imputed',
            'pooled_membership': 'surgery_groups_with_locked_cutoff_at_or_after_this_POD',
            'discharge_filter_applied': False, 'cohort_selection_changed': False,
            'bootstrap_replicates': settings.bootstrap_replicates,
            'bootstrap_unit': 'patient_cluster', 'bootstrap_seed': settings.bootstrap_seed,
            'minimum_valid_replicates': settings.minimum_valid_replicates,
            'metric_names': list(stage2.METRIC_NAMES),
            'rows': rows}


def pod_metrics_frame(report, *, pd):
    """식별자·개별 예측 없이 1개 CSV에 전체/수술군별 POD 집계만 저장한다."""
    rows = []
    for item in report['rows']:
        row = {key: value for key, value in item.items() if key != 'performance'}
        row['included_surgery_groups'] = '|'.join(item['included_surgery_groups'])
        for metric in report['metric_names']:
            value = (item['performance'] or {}).get(metric, {})
            for field in ('point_estimate', 'lower_95', 'upper_95', 'valid_replicates', 'ci_status'):
                row[f'{metric}_{field}'] = value.get(field)
        rows.append(row)
    return pd.DataFrame(rows)


def print_pod_metrics(report, *, stream):
    def interval(item):
        def fmt(value):
            return 'NA' if value is None else f'{value:.4f}'
        return f"{fmt(item['point_estimate'])} [{fmt(item['lower_95'])}, {fmt(item['upper_95'])}]"
    print('[test.pod] 양성=ERAS 실패; 괄호=95% CI; 전체 POD5–6은 TG/PG만 포함', file=stream)
    for row in report['rows']:
        line = f"[test.pod] group={row['scope']} POD={row['POD']} status={row['status']}"
        if row['performance']:
            line += f" N={row['prediction_available_episodes']}/{row['eligible_episodes']}"
            for name, label in (('failure_auroc', 'AUROC'), ('failure_average_precision', 'AP'), ('brier_score', 'Brier')):
                line += f" {label}={interval(row['performance'][name])}"
        print(line, file=stream, flush=True)


def run(root, as_of, evaluation_name, run_name=RUN_NAME, *, pod_metrics=False):
    validate_run_name(run_name)
    with evaluation_stage('CHECK_REQUIRED_INPUTS'):
        check_required_inputs(root, run_name)
    import numpy as np
    import pandas as pd
    sys.path.insert(0, str(root / 'src'))
    import p1_preflight as preflight
    import p2_v3_reconciliation as outcome
    import p3_stage1_logistic_strict as strict
    import p3_stage1_temporal_validation_v2 as stage1
    import p3_stage1_calibration_lock as calibration
    import p3_stage1_lightgbm_strict as lgb
    import p3_stage2_feature_contract_v3_1 as features
    import p3_stage2_structured_dynamic_development_v3_1 as dev
    import p3_stage2_structured_dynamic_temporal_validation_v3_1 as stage2

    source_dir = root / 'data/processed' / run_name
    destination = source_dir / evaluation_name
    with evaluation_stage('CREATE_EVALUATION_OUTPUT'):
        require(not destination.exists(), 'EVALUATION_OUTPUT_EXISTS')
        os.umask(0o077)
        destination.mkdir(mode=0o700)  # atomic, no overwrite; one writer per run
    phase = 'VERIFY_LOCKED_CODE'
    def progress(name):
        nonlocal phase
        phase = name
        print('[test.evaluate] stage=' + name, file=sys.__stdout__, flush=True)

    try:
        s1 = stage1.validate_config(stage1._read_toml_snapshot(stage1.DEFAULT_CONFIG)[0])
        s2 = stage2.validate_config(dev._read_toml(stage2.DEFAULT_CONFIG))
        for module, expected in ((strict, stage1.EXPECTED_STRICT_CODE_SHA256),
                (lgb, stage1.EXPECTED_LGBM_CODE_SHA256),
                (features, stage2.FEATURE_CODE_SHA256), (dev, stage2.DEVELOPMENT_CODE_SHA256),
                (stage1, s1.temporal_runner_sha256), (stage2, s2.temporal_code_sha256)):
            require(sha(Path(module.__file__)) == expected, 'FROZEN_MODEL_CODE_CHANGED')
        require(stage1._runtime_versions() == stage1.EXPECTED_RUNTIME, 'STAGE1_RUNTIME_CHANGED')
        stage2._validate_runtime_device(s2)
        dev_report, dev_sha = stage2._read_development_anchor(s2)
        lgb_report, _ = stage1._read_json_locked(s1.lightgbm_selection_report_path,
            calibration.EXPECTED_LGBM_SELECTION_SHA256, lgb.validate_report)
        lr_report, _ = stage1._read_json_locked(s1.logistic_selection_report_path,
            calibration.EXPECTED_LR_SELECTION_SHA256, strict.validate_report)
        calibration._validate_selection_report_payloads(lgb_report, lr_report)
        cal_report, cal_sha = stage1._read_json_locked(s1.calibration_lock_report_path,
            stage1.EXPECTED_CALIBRATION_REPORT_SHA256, stage1._validate_calibration_lock)
        require(cal_report['integrity']['code_sha256'] == sha(Path(calibration.__file__))
                and cal_report['integrity']['config_sha256'] == sha(s1.calibration_lock_config_path),
                'CALIBRATION_CODE_CHANGED')
        config = tomllib.loads((root / 'configs/p2_v3_1_derived_readmission.toml').read_text(encoding='utf-8'))
        preparation = json.loads((source_dir / 'preparation.json').read_text(encoding='utf-8'))
        require(preparation['status'] == 'PREPARED_WITH_LOCKED_PRODUCER'
                and preparation['producer_source_sha256'] == config['version3']['readmission']['producer_source_only_sha256'],
                'PREPARATION_PRODUCER_NOT_LOCKED')
        input_path = source_dir / 'stage12_test_2026.csv'
        input_sha = sha(input_path)
        require(input_sha == preparation['stage12_sha256'], 'TEST_INPUT_CHANGED')
        frame = pd.read_csv(input_path, dtype={'환자번호': str, 'patient_id': str}, encoding='utf-8-sig')
        require(frame['환자번호'].nunique() == 294, 'TEST_PATIENT_LIST_CHANGED')
        progress('EXISTING_CANONICAL_OUTCOME')
        components, flow = canonical_test(frame, config, as_of,
            outcome=outcome, preflight=preflight, pd=pd)
        selected = select_evaluable(components, outcome=outcome)
        selected[strict.canonical.PROTECTED_PATIENT_KEY] = selected['patient_id']
        y = (1 - selected[outcome.OUTPUT_LABEL].astype(int)).to_numpy()
        require(set(y) == {0, 1}, 'TEST_CLASS_SUPPORT_INVALID')
        require(min(selected.loc[y == c, 'patient_id'].nunique() for c in (0, 1)) >= s1.min_cell_count,
                'TEST_PATIENT_SUPPORT_INVALID')
        progress('LOAD_FROZEN_DEVELOPMENT')
        train, x_train, y_train, inner, folds, hashes, history = load_development(s2,
            strict=strict, calibration=calibration, dev=dev, stage2=stage2)
        require(pd.to_datetime(train.index_surgery_date).between('2016-01-01', '2023-12-31').all(),
                'DEVELOPMENT_FIT_SCOPE_CHANGED')
        for key, value in hashes.items():
            require(cal_report['integrity'].get(key) == value, 'DEVELOPMENT_LINEAGE_CHANGED')
            require(dev_report['integrity'].get(key) == value, 'STAGE2_DEVELOPMENT_LINEAGE_CHANGED')
        progress('CHECK_HISTORY_OVERLAP')
        history_check = check_history_overlap(selected, history, destination,
            progress=lambda message: print(message, file=sys.__stdout__, flush=True))
        x_test = strict.strict_numeric_features(selected)
        require(list(x_test.columns) == list(x_train.columns), 'STAGE1_COLUMN_ORDER_CHANGED')

        progress('STAGE1_FROZEN_MODEL')
        raw_oof, _, rounds = calibration.generate_base_oof_predictions(train, x_train, y_train, inner,
            settings=stage1._as_calibration_settings(s1))
        require(rounds == stage1.LOCKED_ROUNDS, 'LOCKED_ROUNDS_CHANGED')
        calibrator = calibration._fit_calibrator(stage1.LOCKED_CALIBRATOR, raw_oof, y_train.to_numpy())
        require(calibration.calibrator_parameter_sha256(calibrator) == stage1.EXPECTED_CALIBRATOR_PARAMETER_SHA256,
                'LOCKED_CALIBRATOR_CHANGED')
        primary = calibration._apply_calibrator(calibrator, stage1._fit_primary(x_train, y_train, x_test, settings=s1))
        comparator = stage1._fit_comparator(x_train, y_train, x_test, settings=s1)
        progress('STAGE1_EXISTING_METRICS')
        report1 = stage1_report(selected, y, primary, comparator, stage1._locked_thresholds(cal_report),
            s1=s1, stage1=stage1, np=np)
        write_json(destination / 'stage1_test.json', report1)
        progress('STAGE1_TEST_COMPLETE')

        # Same fitted states and exact feature order as locked development.
        progress('EXISTING_PREPROCESSING')
        train_groups = train.surgery_group.astype(str).to_numpy()
        groups = selected.surgery_group.astype(str).to_numpy()
        positions = np.arange(len(train), dtype=int)
        static_state = dev.fit_static_state(x_train, features.parse_intraoperative(train),
            train_groups, positions, strict=strict)
        train_static = dev.transform_static(x_train, features.parse_intraoperative(train), train_groups, static_state)
        test_static = dev.transform_static(x_test, features.parse_intraoperative(selected), groups, static_state)
        train_raw = features.build_dynamic_raw(train)
        scaler = features.fit_dynamic_scaler(train_raw, positions, train_groups)
        train_events = features.transform_dynamic_events(train_raw, scaler, train_groups)
        test_raw = features.build_dynamic_raw(selected)
        test_events = features.transform_dynamic_events(test_raw, scaler, groups)
        progress('STAGE2_EXISTING_EVENT_CHECK')
        check_existing_event_estimand(train_events, test_events,
            train=train, selected=selected, train_raw=train_raw, test_raw=test_raw,
            patient_key=strict.canonical.PROTECTED_PATIENT_KEY,
            destination=destination, stage2=stage2, features=features)
        require(train_static.shape[1] == test_static.shape[1] == 33
                and train_events.values.shape[-1] == test_events.values.shape[-1] == 13,
                'STAGE2_FEATURE_DIMENSION_CHANGED')
        stage2._validate_descriptive_patient_support(selected, y, groups,
            patient_key=strict.canonical.PROTECTED_PATIENT_KEY, minimum=s2.min_cell_count)

        progress('STAGE2_FROZEN_21_EPOCH_MODEL')
        event_probability = stage2._fit_fixed_epochs(train_static, train_events,
            y_train.to_numpy(dtype=int), test_static, test_events, settings=s2, stream=sys.__stdout__)
        dense = dev._carry_event_predictions_to_pods(event_probability,
            test_events.pod_indices, test_events.lengths, groups)
        _, estimands = stage2._extract_probability_estimands(dense, groups)
        progress('STAGE2_EXISTING_METRICS')
        metrics = stage2.patient_cluster_bootstrap_suite(y, selected.patient_id.to_numpy(), estimands,
            temporal=stage1, replicates=s2.bootstrap_replicates, seed=s2.bootstrap_seed,
            minimum_valid=s2.minimum_valid_replicates, stream=sys.__stdout__)
        require(all(v['valid_replicates'] >= s2.minimum_valid_replicates
                    for item in metrics.values() for v in item.values()), 'STAGE2_BOOTSTRAP_INCOMPLETE')
        report2 = {'status': 'PASS', 'performance': metrics,
            'final_horizons': dict(features.GROUP_LAST_INDEX),
            'clinical_landmarks': dict(stage2.CLINICAL_LANDMARKS), 'same_episodes_as_stage1': True}
        if pod_metrics:
            progress('STAGE2_POD_EXISTING_METRICS')
            report2['pod_performance'] = stage2_pod_report(dense, groups, y,
                selected.patient_id.to_numpy(), estimands, metrics,
                features=features, stage2=stage2, stage1=stage1, settings=s2,
                np=np, pd=pd, stream=sys.__stdout__)
        write_json(destination / 'stage2_test.json', report2)
        if pod_metrics:
            write_csv(destination / 'stage2_pod_metrics.csv', pod_metrics_frame(report2['pod_performance'], pd=pd))
            print_pod_metrics(report2['pod_performance'], stream=sys.__stdout__)
            print('[test.pod] output=' + str(destination / 'stage2_pod_metrics.csv'), file=sys.__stdout__, flush=True)
        require(sha(input_path) == input_sha, 'TEST_INPUT_CHANGED_DURING_EVALUATION')
        write_json(destination / 'completion.json', {'status': 'STAGE1_STAGE2_TEST_COMPLETE',
            'test_window': ['2026-01-01', '2026-07-31'], 'data_as_of': as_of.isoformat(),
            'producer_source_sha256': preparation['producer_source_sha256'],
            'test_input_sha256': input_sha, 'development_lineage': hashes,
            'stage2_development_report_sha256': dev_sha, 'calibration_report_sha256': cal_sha,
            'same_episodes_stage1_stage2': True,
            'history_overlap_check': history_check,
            'stage1_raw_features': strict.FEATURE_COUNT,
            'stage1_transformed_features': strict.TRANSFORMED_FEATURE_COUNT,
            'stage2_static_features': int(test_static.shape[1]), 'stage2_dynamic_channels': 13,
            'test_fit': False, 'test_tuning': False, 'september_endpoint_filter': False,
            'duplicate_auto_exclusion': False, 'zero_event_auto_exclusion': False,
            'legacy_outcome_audit_reused': True, 'models_saved': False, 'predictions_saved': False,
            'pod_metrics_requested': pod_metrics,
            'pod_metrics_csv': 'stage2_pod_metrics.csv' if pod_metrics else None,
            'stage3_status': 'NEXT_DEVELOPMENT_STAGE_NOT_EXECUTED'})
        progress('COMPLETE')
    except Exception as exc:
        exc._test_evaluation_stage = phase
        try:
            write_json(destination / 'incomplete.json', {'status': 'INCOMPLETE',
                **evaluation_failure(exc), 'stage1_stage2_test_complete': False})
        except OSError:
            pass  # Keep the original failure visible if its report cannot be saved.
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--data-as-of', required=True, type=date.fromisoformat,
        help='실제 DB 관찰 종료일 YYYY-MM-DD. 월말을 자동 추정하지 않음.')
    parser.add_argument('--evaluation-name', default='evaluation')
    parser.add_argument('--run-name', default=RUN_NAME)
    parser.add_argument('--pod-metrics', action='store_true',
        help='기존 모델의 POD별 집계 추가: 전체 POD0–6, DG/PPG POD0–4, TG/PG POD0–6.')
    args = parser.parse_args(argv)
    try:
        require(args.evaluation_name.replace('_', '').isalnum(), 'EVALUATION_NAME_INVALID')
        with open(os.devnull, 'w') as sink, contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
            run(args.root.resolve(), args.data_as_of, args.evaluation_name, args.run_name,
                pod_metrics=args.pod_metrics)
        print('[test.evaluate] status=STAGE1_STAGE2_TEST_COMPLETE')
        return 0
    except Exception as exc:
        print('[test.evaluate] status=INCOMPLETE ' + ' '.join(
            f'{key}={value}' for key, value in evaluation_failure(exc).items()))
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
