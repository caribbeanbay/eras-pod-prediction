"""연구자 실행 전용: 잠긴 개발용 notebook source를 그대로 재사용한다.

Codex는 이 명령을 실제 프로젝트에서 실행하지 않는다. source-only 해시를
확인한 뒤 I/O·대상 기간과 초기 lab gate의 최종 일별 정책 연결만 바꾼다.
POD 집계, 체중 계산, legacy outcome 계산은 기존 source를 실행한다.
신규 DB의 단위가 붙은 항목명 대응은 기존 p3_extract_new_test_2026.py에서 재사용한다.
"""
from __future__ import annotations

import argparse
import ast
import contextlib
import csv
from collections import Counter
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[1]
RUN_NAME = 'locked_test_2026_0101_0731'
PRODUCER_FILENAME = '<locked-development-producer>'


class ContractError(ValueError):
    pass


def require(ok, code):
    if not ok:
        raise ContractError(code)


def validate_run_name(name):
    require(isinstance(name, str) and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,95}', name),
            'RUN_NAME_INVALID')
    return name


def identity_reason(exc):
    """Return fixed codes only; never return an exception message or values."""
    if type(exc).__name__ != 'EpisodeIdentityError':
        return 'NOT_IDENTITY_ERROR'
    message = str(exc)
    if ': invalid patient_id components (' in message:
        reasons = []
        for field, code in (('missing', 'MISSING'), ('blank', 'BLANK'),
                            ('non_string', 'NON_STRING'), ('outer_whitespace', 'OUTER_WHITESPACE')):
            match = re.search(r'\b' + field + r'=(\d+)(?=[,)])', message)
            if match and int(match.group(1)) > 0:
                reasons.append(code)
        return 'PATIENT_ID_' + '_AND_'.join(reasons) if reasons else 'PATIENT_ID_INVALID'
    for marker, reason in (
            (': numeric surgery-date components are forbidden ', 'SURGERY_DATE_NUMERIC'),
            (': invalid index_surgery_date components ', 'SURGERY_DATE_INVALID'),
            (': mixed timezone surgery dates', 'SURGERY_DATE_MIXED_TIMEZONE'),
            (': required key columns missing ', 'IDENTITY_COLUMNS_MISSING'),
            (': episode component column missing', 'IDENTITY_COLUMNS_MISSING'),
            (': existing episode_key disagrees with provisional key ', 'EXISTING_EPISODE_KEY_MISMATCH'),
            (': legacy _key disagrees with episode_key ', 'LEGACY_KEY_MISMATCH'),
            (': _key alias assertion failed', 'LEGACY_KEY_MISMATCH'),
            (': episode-key uniqueness cannot be disabled', 'UNIQUENESS_BYPASS_FORBIDDEN')):
        if marker in message:
            return reason
    if ': key uniqueness failure (' in message:
        match = re.search(r'\bduplicate_rows=(\d+)(?=[,)])', message)
        return 'DUPLICATE_EPISODE_KEY' if match and int(match.group(1)) > 0 else 'NULL_EPISODE_KEY'
    return 'IDENTITY_UNCLASSIFIED'


def safe_failure(exc, stage, spans=()):
    # Only these code-owned strings and source coordinates may leave this helper.
    # No traceback formatting, frame locals, patient values, or raw messages.
    known_types = {'EpisodeIdentityError', 'EpisodeLinkageError', 'CohortIntegrityError',
                   'FileNotFoundError', 'FileExistsError', 'PermissionError', 'KeyError',
                   'ValueError', 'TypeError', 'AssertionError', 'ImportError',
                   'ModuleNotFoundError', 'OperationalError', 'SyntaxError',
                   'AttributeError', 'NameError', 'UnboundLocalError', 'IndexError',
                   'RuntimeError', 'RecursionError', 'MemoryError', 'OverflowError',
                   'ZeroDivisionError', 'FloatingPointError', 'StopIteration',
                   'OSError', 'UnicodeDecodeError', 'UnicodeEncodeError',
                   'DatabaseError', 'ParserError', 'EmptyDataError', 'MergeError',
                   'InvalidIndexError', 'IntCastingNaNError', 'OutOfBoundsDatetime'}
    code = type(exc).__name__
    if isinstance(exc, ContractError):
        code = str(exc) if re.fullmatch(r'[A-Z][A-Z0-9_]{0,95}', str(exc)) else 'CONTRACT_ERROR'
    elif code not in known_types:
        code = 'UNEXPECTED_ERROR'
    diagnostic = {'stage': stage, 'code': code, 'reason': identity_reason(exc)}
    allowed_functions = {'normalize_patient_id', 'normalize_index_surgery_date',
                         'assert_unique_columns', 'add_episode_identity', 'link_events_to_episodes'}
    tb = exc.__traceback__
    while tb is not None:
        frame_code = tb.tb_frame.f_code
        if (Path(frame_code.co_filename).name == 'p0_episode.py'
                and frame_code.co_name in allowed_functions):
            diagnostic['function'] = frame_code.co_name
        if frame_code.co_filename == PRODUCER_FILENAME:
            for number, start, end in spans:
                if start <= tb.tb_lineno <= end:
                    diagnostic['cell'] = number + 1  # notebook UI is one-based
                    diagnostic['line'] = tb.tb_lineno - start + 1
                    break
        tb = tb.tb_next
    return diagnostic


@contextlib.contextmanager
def failure_stage(name):
    try:
        yield
    except Exception as exc:
        if not hasattr(exc, '_test_prepare_diagnostic'):
            exc._test_prepare_diagnostic = safe_failure(exc, name)
        raise


def failure_message(exc):
    diagnostic = getattr(exc, '_test_prepare_diagnostic', None) or safe_failure(exc, 'PREPARE')
    return '[test.prepare] status=INCOMPLETE ' + ' '.join(
        f'{key}={value}' for key, value in diagnostic.items())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
    Path(path).chmod(0o600)


def write_csv(path, frame):
    with Path(path).open('x', encoding='utf-8-sig', newline='') as stream:
        frame.to_csv(stream, index=False)
    Path(path).chmod(0o600)


def duplicate_registry_rows(original, episode):
    """Review all colliding rows; do not select, remove or change any input row."""
    import pandas as pd

    require(all(c in original for c in ('환자번호', '수술일')), 'IDENTITY_COLUMNS_MISSING')
    patients = episode.normalize_patient_id(original['환자번호'], context='test.review.patient_id')
    dates = episode.normalize_index_surgery_date(original['수술일'], context='test.review.surgery_date')
    identity = pd.DataFrame({'patient_id': patients, 'index_surgery_date': dates})
    duplicate = identity.duplicated(['patient_id', 'index_surgery_date'], keep=False)
    review = original.loc[duplicate].copy()
    row_column = '__review_csv_record_number'
    date_column = '__review_normalized_surgery_date'
    require(row_column not in review and date_column not in review, 'REVIEW_COLUMN_COLLISION')
    # Header is record 1. A quoted multiline cell is still one CSV record.
    review[row_column] = [position + 2 for position, repeated in enumerate(duplicate) if repeated]
    review[date_column] = dates.loc[duplicate].dt.strftime('%Y-%m-%d').to_numpy()
    summary = {'identity': 'patient_id_and_normalized_surgery_date',
        'duplicate_rows': int(duplicate.sum()),
        'duplicate_episode_keys': int(identity.loc[duplicate].drop_duplicates().shape[0]),
        'patient_count': int(patients.nunique()), 'expected_patient_count': 294,
        'patient_count_matches': bool(patients.nunique() == 294),
        'original_rows_removed': 0, 'original_cells_changed': False}
    return review, summary


def read_csv_header(path):
    with Path(path).open('r', encoding='utf-8-sig', newline='') as stream:
        header = next(csv.reader(stream), None)
    require(bool(header), 'CSV_HEADER_MISSING')
    return header


def compare_column_count(reference_csv, test_csv):
    """Researcher-run header comparison only; no column padding or renaming."""
    reference_count = len(read_csv_header(reference_csv))
    test_count = len(read_csv_header(test_csv))
    return {'status': 'PASS' if reference_count == test_count else 'MISMATCH',
        'reference_column_count': reference_count, 'test_column_count': test_count,
        'column_count_equal': reference_count == test_count,
        'column_names_compared': False, 'patient_values_checked': False,
        'reference_csv': str(reference_csv), 'test_csv': str(test_csv)}


def compare_column_names(reference_csv, test_csv):
    """Researcher-only comparison of exact headers; never read data records."""
    reference = read_csv_header(reference_csv)
    test = read_csv_header(test_csv)
    ref_counts, test_counts = Counter(reference), Counter(test)
    reference_duplicates = {name: count for name, count in ref_counts.items() if count > 1}
    test_duplicates = {name: count for name, count in test_counts.items() if count > 1}
    equal = reference == test and not reference_duplicates and not test_duplicates
    return {'status': 'PASS' if equal else 'MISMATCH',
        'reference_column_count': len(reference), 'test_column_count': len(test),
        'column_count_equal': len(reference) == len(test),
        'column_names_equal': ref_counts == test_counts,
        'column_order_equal': reference == test,
        'only_in_reference': [name for name in ref_counts if name not in test_counts],
        'only_in_test': [name for name in test_counts if name not in ref_counts],
        'duplicate_reference_headers': reference_duplicates,
        'duplicate_test_headers': test_duplicates,
        'column_names_compared': True, 'patient_values_checked': False}


def check_model_input_columns(columns, features):
    """Use the frozen input names; the Registry's total width is informational."""
    counts = Counter(columns)
    require(all(count == 1 for count in counts.values()), 'DUPLICATE_COLUMN_NAME')
    require(all(name in counts for name in features.STATIC_STAGE1_FEATURES),
            'STAGE1_INPUT_COLUMN_MISSING')
    require(all(name in counts for name in features.STAGE2_SOURCE_COLUMNS),
            'STAGE2_INPUT_COLUMN_MISSING')
    return {'status': 'PASS', 'feature_policy_version': features.FEATURE_POLICY_VERSION,
        'stage1_required_column_count': len(features.STATIC_STAGE1_FEATURES),
        'stage2_required_source_column_count': len(features.STAGE2_SOURCE_COLUMNS),
        'required_model_columns_present': True, 'duplicate_column_names': False,
        'total_column_count_used_as_gate': False, 'patient_values_checked': False}


def form_date_column(columns, role, explicit=None):
    if explicit is not None:
        require(explicit in columns, 'FORM_DATE_COLUMN_MISSING')
        return explicit
    # Resolve only the stated form-date headers; do not guess another date field.
    def canonical(name):
        return re.sub(r'\s+', '', str(name)).replace('（', '(').replace('）', ')')
    aliases = {f'{base}({role})' for base in ('서식작성일', '서식작성일시', '서식장성일')}
    matches = [column for column in columns if canonical(column) in aliases]
    require(len(matches) == 1, 'FORM_DATE_COLUMN_MISSING_OR_AMBIGUOUS')
    return matches[0]


def select_equal_form_dates(original, episode, *, initial_column=None, final_column=None):
    """User rule: retain equal first/final form dates ONLY within duplicate keys."""
    import pandas as pd

    review, _ = duplicate_registry_rows(original, episode)
    summary = {'policy': 'equal_initial_final_form_dates_within_duplicate_episode_only',
        'status': 'PASS', 'input_rows': len(original), 'selected_rows': len(original),
        'removed_duplicate_rows': 0, 'unresolved_episode_keys': 0,
        'nonduplicate_rows_unchanged': True, 'retained_cells_unchanged': True,
        'timestamp_comparison': 'full_timestamp_no_day_truncation',
        'original_file_modified': False}
    if review.empty:
        return original.reset_index(drop=True).copy(), review, summary
    initial = form_date_column(original.columns, '최초', initial_column)
    final = form_date_column(original.columns, '최종', final_column)
    require(initial != final, 'FORM_DATE_COLUMNS_MUST_DIFFER')

    def parse(value):
        if pd.isna(value) or not str(value).strip():
            return pd.NaT
        return pd.to_datetime(str(value).strip(), errors='coerce')

    first_dates = review[initial].map(parse)
    final_dates = review[final].map(parse)
    matches = first_dates.notna() & final_dates.notna() & first_dates.eq(final_dates)
    groups = [review['환자번호'], review['__review_normalized_surgery_date']]
    group_matches = matches.groupby(groups, sort=False).sum()
    unresolved = int(group_matches.ne(1).sum())
    match_column = '__selection_form_dates_equal'
    group_column = '__selection_group_matching_rows'
    require(match_column not in review and group_column not in review, 'REVIEW_COLUMN_COLLISION')
    review[match_column] = matches.to_numpy()
    review[group_column] = matches.groupby(groups, sort=False).transform('sum').to_numpy()
    keep = pd.Series(True, index=original.index)
    keep.loc[review.index] = matches.to_numpy()
    selected = original.loc[keep].reset_index(drop=True).copy()
    summary.update({'status': 'PASS' if unresolved == 0 else 'UNRESOLVED',
        'initial_date_column': initial, 'final_date_column': final,
        'selected_rows': len(selected), 'removed_duplicate_rows': len(original) - len(selected),
        'unresolved_episode_keys': unresolved,
        'missing_or_invalid_date_rows': int((first_dates.isna() | final_dates.isna()).sum())})
    return selected, review, summary


def notebook_sources(document, expected_hash, expected_cells):
    cells = document['cells']
    sources = [''.join(cell.get('source', [])) for cell in cells]
    digest = hashlib.sha256(json.dumps(sources, ensure_ascii=False,
                                      separators=(',', ':')).encode('utf-8')).hexdigest()
    require(len(sources) == expected_cells and digest == expected_hash,
            'LOCKED_PRODUCER_SOURCE_MISMATCH')
    # outputs/attachments/metadata are never exported or executed.
    return [(n, source) for n, (cell, source) in enumerate(zip(cells, sources))
            if cell.get('cell_type') == 'code'], digest


def locked_daily_lab_policy(root, features):
    """Reuse the final daily feature contract; do not confirm result availability.

    The initial notebook's False flag concerned result/verified availability.
    Final Stage 2 consumes the approved daily wide-source features. That distinct
    retrospective contract does not establish actual clinical result times.
    """
    settings = tomllib.loads((root / 'configs/p3_stage2_structured_dynamic_development_v3_1.toml')
                            .read_text(encoding='utf-8'))
    contract = settings['feature_contract']
    require(contract['policy_version'] == features.FEATURE_POLICY_VERSION
            and contract['manifest_sha256'] == features.FEATURE_MANIFEST_SHA256,
            'LOCKED_DAILY_FEATURE_CONTRACT_MISMATCH')
    landmark = features.FEATURE_MANIFEST_PAYLOAD['prediction_landmark']
    require(settings['experiment']['prediction_role']
            == 'end_of_pod_cumulative_prediction_of_final_eras_outcome'
            and landmark['daily_aggregate_timing'] == 'end_of_postoperative_calendar_day'
            and landmark['not_intra_day_real_time'] is True,
            'LOCKED_DAILY_PREDICTION_POLICY_MISMATCH')
    return {'mode': 'reuse_locked_daily_source_features',
            'feature_policy_version': features.FEATURE_POLICY_VERSION,
            'feature_manifest_sha256': features.FEATURE_MANIFEST_SHA256,
            'lab_event_time_column': 'test_performed_date',
            'daily_aggregate_timing': landmark['daily_aggregate_timing'],
            'actual_result_availability_confirmed': False,
            'legacy_availability_flag_overridden': False}


def existing_newdb_item_aliases(source):
    """Read only literal maps from the existing new-DB extractor; never import it."""
    constants = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            name = node.targets[0]
            if isinstance(name, ast.Name) and name.id in {'VITAL_MAP', 'WEIGHT_ITEMS'}:
                constants[name.id] = ast.literal_eval(node.value)
    require(set(constants) == {'VITAL_MAP', 'WEIGHT_ITEMS'}, 'EXISTING_ITEM_MAP_MISSING')
    reverse = constants['VITAL_MAP']
    require(isinstance(reverse, dict) and all(isinstance(k, str) and k
        and v in {'SBP', 'DBP', 'HR', 'BT'} for k, v in reverse.items()), 'EXISTING_VITAL_MAP_INVALID')
    require(all(reverse.get(k) == v for k, v in {'SBP':'SBP', 'DBP':'DBP', 'PR':'HR', 'BT':'BT'}.items()),
            'EXISTING_VITAL_MAP_CHANGED')
    weights = constants['WEIGHT_ITEMS']
    require(isinstance(weights, (tuple, list)) and '몸무게' in weights
        and all(isinstance(name, str) and name for name in weights), 'EXISTING_WEIGHT_MAP_INVALID')
    return {'vital_item_map': {role: [name for name, mapped in reverse.items() if mapped == role]
        for role in ('SBP', 'DBP', 'HR', 'BT')}, 'weight_items': tuple(weights)}


def load_existing_newdb_item_aliases(root):
    return existing_newdb_item_aliases((root / 'src/p3_extract_new_test_2026.py').read_text(encoding='utf-8'))


class BindTestIO(ast.NodeTransformer):
    """Bind I/O and optionally connect the legacy lab gate to the locked daily policy.

    Reuse the existing new-DB item's spelling aliases when provided. Clinical
    numbers, time windows, aggregations and model logic are not substituted.
    """
    def __init__(self, bindings, reuse_locked_daily_lab_policy=False, item_aliases=None):
        self.bindings = bindings
        self.bound = set()
        self.registry_readers = 0
        self.reuse_locked_daily_lab_policy = reuse_locked_daily_lab_policy
        self.lab_gates = 0
        self.item_aliases = item_aliases

    def visit_If(self, node):
        if (isinstance(node.test, ast.UnaryOp) and isinstance(node.test.op, ast.Not)
                and isinstance(node.test.operand, ast.Name)
                and node.test.operand.id == 'LAB_AVAILABILITY_TIME_CONFIRMED'):
            # Recognize this exact initial gate, never drop arbitrary raises.
            expected = ast.parse('''if not LAB_AVAILABILITY_TIME_CONFIRMED:
    raise RuntimeError("stage12.lab_event_link: 검사자료 이용 가능 시각 미확정; performed/received 시각 정의 확인 필요")
''').body[0]
            require(ast.dump(node) == ast.dump(expected), 'PRODUCER_LAB_GATE_CHANGED')
            self.lab_gates += 1
            if self.reuse_locked_daily_lab_policy:
                node.test = ast.copy_location(ast.parse(
                    'not (LAB_AVAILABILITY_TIME_CONFIRMED or _locked_daily_lab_policy)',
                    mode='eval').body, node.test)
        return self.generic_visit(node)

    def visit_Assign(self, node):
        names = [t.id for t in node.targets if isinstance(t, ast.Name)]
        if self.item_aliases is not None and names == ['vital_item_map']:
            node.value = ast.parse(repr(self.item_aliases['vital_item_map']), mode='eval').body
            return node
        if self.item_aliases is not None and names == ['query_weight']:
            query = ast.literal_eval(node.value)
            require(query.count("WHERE item_name = '몸무게'") == 1, 'ORIGINAL_WEIGHT_QUERY_CHANGED')
            literals = ', '.join("'" + name.replace("'", "''") + "'"
                for name in self.item_aliases['weight_items'])
            node.value = ast.Constant(query.replace("WHERE item_name = '몸무게'",
                'WHERE item_name IN (' + literals + ')'))
            return node
        replaced = set(names) & set(self.bindings)
        if replaced:
            require(len(node.targets) == 1 and len(replaced) == 1,
                    'PRODUCER_CONFIG_ASSIGNMENT_CHANGED')
            name = next(iter(replaced))
            self.bound.add(name)
            node.value = ast.parse(self.bindings[name], mode='eval').body
            return node
        return self.generic_visit(node)

    def visit_Call(self, node):
        node = self.generic_visit(node)
        if (isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == 'pd' and node.func.attr == 'read_excel'
                and node.args and isinstance(node.args[0], ast.Name)
                and node.args[0].id == 'CR_PATH'):
            require(not any(k.arg in {'sheet_name', 'engine'} for k in node.keywords),
                    'REGISTRY_READER_CONTRACT_CHANGED')
            node.func.attr = 'read_csv'
            node.keywords.append(ast.keyword(arg='encoding', value=ast.Constant('utf-8-sig')))
            self.registry_readers += 1
        if (isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name)
                and node.func.value.id == 'sqlite3' and node.func.attr == 'connect'):
            require(len(node.args) == 1 and isinstance(node.args[0], ast.Name)
                    and node.args[0].id == 'DB_PATH' and not node.keywords,
                    'DATABASE_CONNECTION_CONTRACT_CHANGED')
            node.func = ast.Name(id='_readonly_connection', ctx=ast.Load())
        # Output is published once below after preserving the original Registry.
        if isinstance(node.func, ast.Attribute) and node.func.attr == 'to_csv':
            require(node.args and isinstance(node.args[0], ast.Name)
                    and node.args[0].id == 'OUTPUT_PATH', 'UNEXPECTED_PRODUCER_WRITE')
            return ast.copy_location(ast.Constant(None), node)
        if isinstance(node.func, ast.Attribute) and node.func.attr in {
                'to_pickle', 'to_excel', 'dump', 'save', 'savez', 'savez_compressed',
                'write_text', 'write_bytes', 'remove', 'unlink', 'rmtree'}:
            raise ContractError('UNEXPECTED_PRODUCER_WRITE')
        if isinstance(node.func, ast.Name) and node.func.id == 'open':
            raise ContractError('UNEXPECTED_PRODUCER_FILE_IO')
        return node


def build_program(sources, *, root, registry, database, output,
                  reuse_locked_daily_lab_policy=False, item_aliases=None):
    bindings = {
        'BASE_DIR': repr(str(root)), 'CR_PATH': repr(str(registry)),
        'DB_PATH': repr(str(database)), 'PROCESSED_DIR': repr(str(output)),
        'OUTPUT_PATH': repr(str(output / 'stage12_test_2026.csv')),
        'STUDY_START': "pd.Timestamp('2026-01-01')",
        'STUDY_END': "pd.Timestamp('2026-07-31')",
    }
    adapter = BindTestIO(bindings, reuse_locked_daily_lab_policy, item_aliases)
    body = []
    spans = []
    offset = 0
    for number, source in sources:
        tree = ast.parse(source, filename=f'locked_producer_cell_{number}')
        tree = adapter.visit(tree)
        # Keep one module and the original execution order/future semantics, but
        # give every source cell a disjoint line range for safe error locations.
        tree = ast.fix_missing_locations(tree)
        line_count = max(1, len(source.splitlines()))
        ast.increment_lineno(tree, offset)
        spans.append((number, offset + 1, offset + line_count))
        offset += line_count + 1
        body.extend(tree.body)
    require(adapter.bound == set(bindings) and adapter.registry_readers == 1,
            'PRODUCER_IO_BINDINGS_CHANGED')
    if reuse_locked_daily_lab_policy:
        require(adapter.lab_gates == 1, 'PRODUCER_LAB_GATE_CHANGED')
    program = ast.fix_missing_locations(ast.Module(body=body, type_ignores=[]))
    program._producer_cell_spans = spans
    program._producer_lab_gates = adapter.lab_gates
    return program


def execute_program(program, namespace):
    try:
        exec(compile(program, PRODUCER_FILENAME, 'exec'), namespace)
    except Exception as exc:
        exc._test_prepare_diagnostic = safe_failure(
            exc, 'ORIGINAL_PRODUCER', program._producer_cell_spans)
        raise


def merge_preserving_registry(original, produced, features, episode):
    """Identity/order/content of every original Registry cell is preserved."""
    import numpy as np
    import pandas as pd

    require(not original.columns.duplicated().any() and not produced.columns.duplicated().any(),
            'DUPLICATE_COLUMN_NAME')
    with failure_stage('MERGE_ORIGINAL_REGISTRY_IDENTITY'):
        keys = episode.add_episode_identity(original[['환자번호', '수술일']],
            patient_col='환자번호', surgery_date_col='수술일', context='test.registry',
            keep_legacy_alias=False)
    require(keys.index_surgery_date.between('2026-01-01', '2026-07-31').all(),
            'TEST_WINDOW_CHANGED')
    require(keys.patient_id.nunique() == 294, 'TEST_PATIENT_LIST_CHANGED')
    with failure_stage('MERGE_PRODUCED_IDENTITY'):
        computed = episode.add_episode_identity(produced, patient_col='환자번호',
            surgery_date_col='수술일', context='test.produced', keep_legacy_alias=False)
    require(len(computed) == len(keys) and set(computed.episode_key) == set(keys.episode_key),
            'PRODUCER_CHANGED_REGISTRY_MEMBERSHIP')
    computed = computed.set_index('episode_key').loc[keys.episode_key].reset_index()
    result = original.reset_index(drop=True).copy()
    for column in computed.columns:
        if column not in result:
            result[column] = computed[column].to_numpy()
    # An entirely unobserved source slot is missing, as in the frozen feature
    # contract. Never synthesize a measured value or replace an original column.
    missing_slots = []
    for column in features.STAGE2_SOURCE_COLUMNS:
        if column not in result:
            require(column.startswith('E_'), 'REGISTRY_FEATURE_COLUMN_MISSING')
            result[column] = np.nan
            missing_slots.append(column)
    pd.testing.assert_frame_equal(result[list(original.columns)], original.reset_index(drop=True))
    require(all(c in result for c in ('readmit_30d', 'readmit_date', 'ERAS_success')),
            'ORIGINAL_OUTCOME_PRODUCER_COLUMNS_MISSING')
    return result, missing_slots


def prepare(root, registry, database, output, *, reference_csv=None, progress=None,
            keep_equal_form_dates=False, initial_date_column=None, final_date_column=None):
    import sqlite3
    import pandas as pd
    sys.path.insert(0, str(root / 'src'))
    import p0_episode as episode
    import p3_stage2_feature_contract_v3_1 as features

    require(not output.exists(), 'PREPARATION_OUTPUT_EXISTS')
    original_sha = sha(registry)
    original = pd.read_csv(registry, dtype=str, encoding='utf-8-sig', keep_default_na=False)
    os.umask(0o077)
    output.mkdir(parents=True, mode=0o700)
    extraction_registry = registry
    extraction_frame = original
    selection_summary = None
    # Always publish requested duplicate review before the producer's original
    # uniqueness check. The researcher alone executes and inspects these files.
    with failure_stage('REGISTRY_DUPLICATE_REVIEW'):
        duplicates, input_summary = duplicate_registry_rows(original, episode)
        write_csv(output / 'duplicate_patient_surgery.csv', duplicates)
        write_json(output / 'input_review.json', input_summary)
        if progress:
            progress('[test.prepare] duplicate_review=' + str(output / 'duplicate_patient_surgery.csv'))
        if not keep_equal_form_dates:
            require(duplicates.empty, 'DUPLICATE_EPISODE_KEY_REVIEW_CSV_WRITTEN')
        require(input_summary['patient_count_matches'], 'TEST_PATIENT_LIST_CHANGED')
        if keep_equal_form_dates:
            extraction_frame, selection_review, selection_summary = select_equal_form_dates(
                original, episode, initial_column=initial_date_column, final_column=final_date_column)
            write_csv(output / 'duplicate_selection.csv', selection_review)
            write_json(output / 'duplicate_selection.json', selection_summary)
            require(selection_summary['status'] == 'PASS', 'FORM_DATE_SELECTION_NOT_UNIQUE')
            _, selected_summary = duplicate_registry_rows(extraction_frame, episode)
            require(selected_summary['patient_count_matches'], 'TEST_PATIENT_LIST_CHANGED')
            require(selected_summary['duplicate_rows'] == 0, 'FORM_DATE_SELECTION_NOT_UNIQUE')
            extraction_registry = output / 'registry_test_2026_selected.csv'
            write_csv(extraction_registry, extraction_frame)
            if progress:
                progress('[test.prepare] selected_registry=' + str(extraction_registry))

    config = tomllib.loads((root / 'configs/p2_v3_1_derived_readmission.toml').read_text(encoding='utf-8'))
    lineage = config['version3']['readmission']
    # This read happens ONLY when the researcher runs the command. Codex does
    # not open the notebook or run this helper against project inputs.
    notebook = json.loads((root / lineage['producer_path']).read_text(encoding='utf-8'))
    sources, producer_sha = notebook_sources(notebook,
        lineage['producer_source_only_sha256'], lineage['producer_source_cell_count'])
    item_aliases = load_existing_newdb_item_aliases(root)
    program = build_program(sources, root=root, registry=extraction_registry,
        database=database, output=output, item_aliases=item_aliases)
    if progress:
        progress('[test.prepare] item_mapping=EXISTING_NEWDB_EXTRACTOR')
    lab_policy = None
    if program._producer_lab_gates:
        with failure_stage('LOCKED_DAILY_LAB_POLICY'):
            lab_policy = locked_daily_lab_policy(root, features)
            program = build_program(sources, root=root, registry=extraction_registry,
                database=database, output=output, reuse_locked_daily_lab_policy=True,
                item_aliases=item_aliases)
        if progress:
            progress('[test.prepare] lab_timing=LOCKED_DAILY_POLICY')
    extraction_registry_sha = sha(extraction_registry)
    if reference_csv is None:
        settings = tomllib.loads((root / 'configs/p3_stage1_temporal_validation_v3_1_v2.toml').read_text(encoding='utf-8'))
        reference_csv = root / settings['source']['stage12_path']
    connections = []

    def readonly_connection(path):
        connection = sqlite3.connect(Path(path).resolve().as_uri() + '?mode=ro', uri=True)
        connection.execute('PRAGMA query_only=ON')
        connections.append(connection)
        return connection

    namespace = {'__name__': '__locked_test_producer__',
                 '_readonly_connection': readonly_connection,
                 '_locked_daily_lab_policy': lab_policy is not None,
                 'display': lambda *args, **kwargs: None}
    try:
        execute_program(program, namespace)
        require('df_model_gru' in namespace, 'PRODUCER_OUTPUT_VARIABLE_MISSING')
        merged, missing_slots = merge_preserving_registry(extraction_frame,
            namespace['df_model_gru'], features, episode)
        with failure_stage('CHECK_MODEL_INPUT_COLUMNS'):
            model_column_check = check_model_input_columns(merged.columns, features)
        destination = output / 'stage12_test_2026.csv'
        write_csv(destination, merged)
        if progress:
            progress('[test.prepare] extracted_csv=' + str(destination))
        require(sha(registry) == original_sha, 'REGISTRY_CHANGED_DURING_EXTRACTION')
        require(sha(extraction_registry) == extraction_registry_sha, 'REGISTRY_CHANGED_DURING_EXTRACTION')
        with failure_stage('COMPARE_COLUMN_COUNT'):
            column_check = compare_column_count(reference_csv, destination)
            write_json(output / 'column_count_check.json', column_check)
        if progress:
            progress('[test.columns] reference=' + str(column_check['reference_column_count'])
                     + ' test=' + str(column_check['test_column_count'])
                     + ' status=' + column_check['status'] + ' role=INFORMATIONAL')
        write_json(output / 'model_input_column_check.json', model_column_check)
        if progress:
            progress('[test.model_columns] status=PASS; 고정 모델 입력 컬럼 확인 완료')
        report = {'status': 'PREPARED_WITH_LOCKED_PRODUCER',
            'producer_source_sha256': producer_sha, 'registry_sha256': original_sha,
            'item_mapping_source': 'src/p3_extract_new_test_2026.py',
            'item_mapping': item_aliases,
            'lab_timing_policy': lab_policy,
            'extraction_registry_sha256': extraction_registry_sha,
            'user_duplicate_selection': selection_summary,
            'stage12_sha256': sha(destination), 'registry_columns_preserved': True,
            'original_registry_column_count': len(original.columns),
            'merged_column_count': len(merged.columns),
            'original_registry_columns': list(original.columns),
            'appended_columns': [c for c in merged.columns if c not in original.columns],
            'unobserved_feature_slots': missing_slots,
            'stage1_raw_features': len(features.STATIC_STAGE1_FEATURES),
            'stage1_feature_order': list(features.STATIC_STAGE1_FEATURES),
            'stage2_dynamic_channels': len(features.DYNAMIC_FEATURES),
            'stage2_dynamic_feature_order': list(features.DYNAMIC_FEATURES),
            'column_count_equal': column_check['column_count_equal'],
            'model_input_column_check': model_column_check,
            'clinical_logic_modified': False, 'model_evaluation_run': False}
        write_json(output / 'preparation.json', report)
        return report
    finally:
        for connection in connections:
            connection.close()


def source_connection_summary(frame, connection, sources, *, episode, item_aliases=None):
    """Researcher-only read-only diagnosis using the original item maps/POD linker.

    Return fixed coverage categories only. No identifiers, dates, values or
    free-text item names leave this function. Never modify or export inputs.
    """
    import numpy as np
    import pandas as pd

    maps = {}
    for _, source in sources:
        for node in ast.parse(source).body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                target = node.targets[0]
                if isinstance(target, ast.Name) and target.id in {'lab_item_map', 'vital_item_map'}:
                    require(target.id not in maps, 'SOURCE_ITEM_MAP_AMBIGUOUS')
                    maps[target.id] = ast.literal_eval(node.value)
    require(set(maps) == {'lab_item_map', 'vital_item_map'}, 'SOURCE_ITEM_MAP_MISSING')
    if item_aliases is not None:
        maps['vital_item_map'] = item_aliases['vital_item_map']
    anchor = episode.add_episode_identity(frame[['환자번호', '수술일']],
        patient_col='환자번호', surgery_date_col='수술일',
        context='test.source.anchor', keep_legacy_alias=False)
    patients = tuple(anchor.patient_id.unique())
    require(bool(patients) and len(patients) <= 500, 'SOURCE_CHECK_PATIENT_SCOPE_INVALID')
    placeholders = ','.join('?' for _ in patients)

    def coverage(values):
        observed = set(values)
        return 'NONE' if not observed else ('ALL' if set(patients).issubset(observed) else 'PARTIAL')

    specs = (
        ('LAB', 'test_record', 'test_item_name', 'test_performed_date',
         'test_result_value', 'lab_item_map', (2, 5), ('E_Creatinine_POD', 'E_AST_POD',
         'E_ALT_POD', 'E_Total_bilirubin_POD')),
        ('VITAL', 'nursing_record', 'item_name', 'nursing_record_datetime',
         'item_value', 'vital_item_map', tuple(range(8)), ('E_BT_max_POD',
         'E_SBP_mean_POD', 'E_DBP_mean_POD', 'E_HR_mean_POD')),
    )
    report = []
    for role, table, item, event_time, value, map_name, pods, prefixes in specs:
        # Table/column identifiers are source-owned constants; values are bound.
        matched = pd.read_sql_query(
            f'SELECT DISTINCT patient_id FROM {table} WHERE patient_id IN ({placeholders})',
            connection, params=patients)
        items = tuple(dict.fromkeys(name for names in maps[map_name].values() for name in names))
        require(items and all(isinstance(name, str) and name for name in items), 'SOURCE_ITEM_MAP_INVALID')
        item_placeholders = ','.join('?' for _ in items)
        events = pd.read_sql_query(
            f'SELECT patient_id,{item},{event_time},{value} FROM {table} '
            f'WHERE patient_id IN ({placeholders}) AND {item} IN ({item_placeholders})',
            connection, params=(*patients, *items))
        numeric = pd.to_numeric(events[value], errors='coerce')
        valid = events.loc[numeric.notna() & np.isfinite(numeric)].copy()
        linked_patients = []
        if not valid.empty:
            linked, _ = episode.link_events_to_episodes(valid,
                anchor[['patient_id', 'index_surgery_date', 'episode_key']],
                event_time_col=event_time, allowed_pods=pods, include_preop=True,
                unmatched_policy='drop', context='test.source.' + role.lower())
            linked_patients = linked.loc[linked.POD.ge(0), 'patient_id']
        prepared_columns = [column for column in frame.columns
            if any(column == prefix + str(pod) for prefix in prefixes for pod in pods)]
        prepared_patients = []
        if prepared_columns:
            populated = frame[prepared_columns].apply(pd.to_numeric, errors='coerce')
            present = np.isfinite(populated.to_numpy(dtype=float)).any(axis=1)
            prepared_patients = anchor.loc[present, 'patient_id']
        format_match = 'NOT_CHECKED'
        if matched.empty:
            # A diagnostic candidate only; never rewrite identifiers or join by
            # this normalization. Do not return the matched database IDs.
            normalized = tuple(dict.fromkeys(str(pid).strip().lstrip('0') for pid in patients))
            format_placeholders = ','.join('?' for _ in normalized)
            candidate = connection.execute(
                f'SELECT 1 FROM {table} WHERE LTRIM(TRIM(CAST(patient_id AS TEXT)),\'0\') '
                f'IN ({format_placeholders}) LIMIT 1', normalized).fetchone()
            format_match = 'POSSIBLE' if candidate else 'NONE'
        report.append({'source': role, 'patient_match': coverage(matched.patient_id),
            'item_match': coverage(events.patient_id), 'numeric_value': coverage(valid.patient_id),
            'extraction_pod_match': coverage(linked_patients),
            'prepared_pod_value': coverage(prepared_patients), 'id_format_candidate': format_match})
    return report


def check_sources_only(root, source_csv, database):
    """No output directory, model execution, data modification or file export."""
    import sqlite3
    import pandas as pd
    sys.path.insert(0, str(root / 'src'))
    import p0_episode as episode
    config = tomllib.loads((root / 'configs/p2_v3_1_derived_readmission.toml').read_text(encoding='utf-8'))
    lineage = config['version3']['readmission']
    notebook = json.loads((root / lineage['producer_path']).read_text(encoding='utf-8'))
    sources, _ = notebook_sources(notebook,
        lineage['producer_source_only_sha256'], lineage['producer_source_cell_count'])
    frame = pd.read_csv(source_csv, dtype={'환자번호': str, 'patient_id': str}, encoding='utf-8-sig')
    require(frame['환자번호'].nunique() == 294, 'TEST_PATIENT_LIST_CHANGED')
    with contextlib.closing(sqlite3.connect(database.resolve().as_uri() + '?mode=ro', uri=True)) as connection:
        connection.execute('PRAGMA query_only=ON')
        return source_connection_summary(frame, connection, sources, episode=episode,
            item_aliases=load_existing_newdb_item_aliases(root))


def column_coverage_summary(frame, *, episode, features):
    """Aggregate only; preserve inputs and reuse the frozen missing/value parsers."""
    import pandas as pd

    frame = frame.reset_index(drop=True)
    anchor = episode.add_episode_identity(frame[['환자번호', '수술일']],
        patient_col='환자번호', surgery_date_col='수술일',
        context='test.column_coverage', keep_legacy_alias=False)
    patients = anchor.patient_id
    total_patients = int(patients.nunique())
    dynamic = {}
    for step in features.TIME_STEPS:
        for feature, column in features.DYNAMIC_SOURCE_MAP[step].items():
            if column is not None:
                dynamic[column] = feature
    model_columns = set(features.STAGE2_SOURCE_COLUMNS)
    columns = list(dict.fromkeys([*frame.columns, *features.STAGE2_SOURCE_COLUMNS]))
    rows = []
    for column in columns:
        exists = column in frame.columns
        values = frame[column] if exists else pd.Series(float('nan'), index=frame.index)
        present = ~features._source_missing_mask(values)
        with_value = int(present.groupby(patients, sort=False).any().sum())
        row = {'컬럼명': column, '컬럼상태': 'EXISTS' if exists else 'COLUMN_MISSING',
            '모델입력': 'YES' if column in model_columns else 'NO',
            '시계열입력': 'YES' if column in dynamic else 'NO',
            '전체환자수': total_patients, '값있음_환자수': with_value,
            '값없음_환자수': total_patients - with_value,
            '전체수술건수': len(frame), '값있음_수술건수': int(present.sum()),
            '값없음_수술건수': int((~present).sum()),
            '기존전처리후_유효환자수': None,
            '기존전처리후_유효수술건수': None,
            '기존전처리후_무효환자수': None}
        if column in dynamic:
            # Includes the already frozen BT range and CRP censoring rules.
            # No imputation, scaling, surgery-group cutoff or model execution.
            valid = features._parse_dynamic_source(values,
                feature=dynamic[column], column=column).notna()
            valid_patients = int(valid.groupby(patients, sort=False).any().sum())
            row['기존전처리후_유효환자수'] = valid_patients
            row['기존전처리후_유효수술건수'] = int(valid.sum())
            row['기존전처리후_무효환자수'] = total_patients - valid_patients
        rows.append(row)
    report = pd.DataFrame(rows)
    for column in report.columns[4:]:
        report[column] = report[column].astype('Int64')
    return report


def write_column_coverage(root, source_csv, destination):
    """Researcher-only: read the prepared CSV and write one aggregate table."""
    import pandas as pd
    sys.path.insert(0, str(root / 'src'))
    import p0_episode as episode
    import p3_stage2_feature_contract_v3_1 as features
    frame = pd.read_csv(source_csv, dtype=str, encoding='utf-8-sig')
    require(frame['환자번호'].nunique() == 294, 'TEST_PATIENT_LIST_CHANGED')
    report = column_coverage_summary(frame, episode=episode, features=features)
    write_csv(destination, report)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--registry', type=Path)
    parser.add_argument('--database', type=Path)
    parser.add_argument('--run-name', default=RUN_NAME)
    parser.add_argument('--reference-csv', type=Path,
        help='기본: 기존 Stage1 temporal 설정의 stage12_path. 비교는 헤더 컬럼 개수만 수행.')
    checks = parser.add_mutually_exclusive_group()
    checks.add_argument('--compare-columns-only', action='store_true',
        help='이미 저장된 추출 CSV와 기존 CSV의 헤더만 비교. DB 추출·전처리·평가·파일 저장 없음.')
    checks.add_argument('--check-source-only', action='store_true',
        help='연구자 전용: 기존 항목명·POD 연결 기준으로 DB→준비 CSV 연결 상태만 점검. 파일 저장 없음.')
    checks.add_argument('--column-coverage-only', action='store_true',
        help='연구자 전용: 준비 CSV의 모든 컬럼별 값 있음/없음 환자·수술 건수 집계표 하나 저장. DB 조회·모델 실행 없음.')
    parser.add_argument('--keep-equal-form-dates', action='store_true',
        help='중복 키 안에서 서식작성일(최초)=서식작성일(최종)인 행만 유지. 단독 행은 보존.')
    parser.add_argument('--initial-date-column')
    parser.add_argument('--final-date-column')
    args = parser.parse_args(argv)
    root = args.root.resolve()
    try:
        output = root / 'data/processed' / validate_run_name(args.run_name)
        if args.column_coverage_only:
            with failure_stage('COLUMN_COVERAGE'):
                destination = output / 'column_coverage.csv'
                with open(os.devnull, 'w') as sink, contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
                    write_column_coverage(root, output / 'stage12_test_2026.csv', destination)
                print('[test.coverage] output=' + str(destination))
                print('[test.coverage] status=WRITTEN files_written=1 model_evaluation=NOT_RUN')
            return 0
        if args.check_source_only:
            with failure_stage('CHECK_DATABASE_SOURCE'):
                with open(os.devnull, 'w') as sink, contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
                    report = check_sources_only(root, output / 'stage12_test_2026.csv',
                        args.database or root / 'data/raw/registry_2607_update.db')
                for item in report:
                    print('[test.source] ' + ' '.join(f'{key}={value}' for key, value in item.items()))
                print('[test.source] status=CHECKED files_written=0 model_evaluation=NOT_RUN')
            return 0
        if args.compare_columns_only:
            with failure_stage('COMPARE_COLUMN_NAMES'):
                reference_csv = args.reference_csv
                if reference_csv is None:
                    settings = tomllib.loads((root / 'configs/p3_stage1_temporal_validation_v3_1_v2.toml')
                                            .read_text(encoding='utf-8'))
                    reference_csv = root / settings['source']['stage12_path']
                comparison = compare_column_names(reference_csv, output / 'stage12_test_2026.csv')
            print('[test.columns] ' + json.dumps(comparison, ensure_ascii=False))
            return 0 if comparison['status'] == 'PASS' else 2
        print('[test.prepare] output_dir=' + str(output))
        console = sys.stdout
        with open(os.devnull, 'w') as sink, contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
            prepare(root, args.registry or root / 'data/raw/Cancer Registry_2601_07.csv',
                    args.database or root / 'data/raw/registry_2607_update.db', output,
                    reference_csv=args.reference_csv,
                    keep_equal_form_dates=args.keep_equal_form_dates,
                    initial_date_column=args.initial_date_column, final_date_column=args.final_date_column,
                    progress=lambda message: print(message, file=console, flush=True))
        print('[test.prepare] status=PASS; 추출·모델 입력 컬럼 확인 완료. 모델 평가는 실행하지 않았습니다.')
        return 0
    except Exception as exc:
        print(failure_message(exc))
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
