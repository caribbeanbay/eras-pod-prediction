"""진료공통서식의 메타데이터를 원내에서 검토하고 정확히 승인된 입력 필드를 읽는다."""

import argparse
from collections import defaultdict
from contextlib import closing, contextmanager
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile

try:
    from form_catalog import CATEGORIES, accepts_category, clinical_pair
except ModuleNotFoundError as exc:
    if exc.name != "form_catalog":
        raise
    # The release bundle includes form_catalog.py next to this file. A source
    # checkout keeps the same reviewed classifier in the existing inventory.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stage3_form_inventory"))
    from form_catalog import CATEGORIES, accepts_category, clinical_pair


SCHEMA = "clinical_form_exact_field_mapping_v1"


# Create_DB의 FORM_CODE_MAP. 값은 원본 파일의 서식 구분, DB form_type, 연구 범주 순서다.
# form_name은 병원 고유 양식명이므로 DB form_type과 별도로 보존한다.
SOURCE_FORMS = {
    "D001": ("외래초진기록", "외래초진", "OUTPATIENT_INITIAL"),
    "D002": ("외래경과기록", "외래경과", "OUTPATIENT_PROGRESS"),
    "D003": ("입원초진기록", "입원초진", "INPATIENT_INITIAL"),
    "D004": ("입원경과기록", "입원경과", "INPATIENT_PROGRESS"),
    "D005": ("수술기록", "수술기록", "OPERATION"),
    "D006": ("퇴원기록", "퇴원기록", None),
    "D010": ("마취기록", "마취기록", None),
    "D025": ("응급퇴원기록", "응급퇴원", None),
    "D030": ("응급초진기록", "응급초진", None),
    "D031": ("응급경과기록", "응급경과", None),
}
KNOWN = {code: category for code, (_, _, category) in SOURCE_FORMS.items() if category}


def classify_exact_form(code, name, kind):
    source = SOURCE_FORMS.get(code)
    inferred, reason, *_ = clinical_pair(name, kind)
    if source is None:
        return inferred  # 기존 목록의 다른 코드에는 기존 이름·유형 분류 규칙을 유지한다.
    file_type, db_type, expected = source
    if expected is None:
        return None
    if kind in (db_type, file_type):
        # 입력 경로의 해당 서식 코드와 유형이 일치하면 미등록 양식명도 분류한다.
        # 기존 사전의 명시적 충돌·제외 검사와 라벨 길이 범위는 그대로 적용한다.
        if valid_label(name) and len(name) <= 160 and accepts_category(name, kind, expected):
            return expected
        return None
    # 코드만 맞거나 유형이 비어 있을 때에는 기존의 독립적인 이름·유형 근거가 필요하다.
    if inferred == expected:
        return expected
    if (reason in {"MISSING_SETTING", "MISSING_VISIT_KIND"} and expected != "OPERATION"
            and accepts_category(name, kind, expected)):
        return expected
    return None


@dataclass(frozen=True)
class FormRule:
    category: str
    fields: tuple[str, ...]


@contextmanager
def readonly_database(path):
    uri = Path(path).resolve(strict=True).as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("PRAGMA query_only=ON")
        db.execute("PRAGMA temp_store=MEMORY")
        db.execute("BEGIN")
        yield db


def check_table(db):
    if sqlite3.sqlite_version_info >= (3, 37):
        row = db.execute(
            "SELECT type FROM pragma_table_list WHERE schema='main' AND name='clinical_form'"
        ).fetchone()
        ordinary = row == ("table",)
    else:
        row = db.execute(
            "SELECT sql FROM main.sqlite_master WHERE type='table' AND name='clinical_form'"
        ).fetchone()
        ordinary = bool(row and str(row[0]).lstrip().upper().startswith("CREATE TABLE "))
    if not ordinary:
        raise ValueError("CLINICAL_FORM_TABLE_UNAVAILABLE")
    columns = {row[1] for row in db.execute('PRAGMA main.table_info("clinical_form")')}
    if not {"form_code", "form_name", "form_type", "field_name"} <= columns:
        raise ValueError("CLINICAL_FORM_METADATA_COLUMNS_UNAVAILABLE")
    return columns


def valid_label(value):
    return isinstance(value, str) and bool(value.strip()) and value.isprintable()


def is_patient_key_field(label):
    # 2607 정적 매핑의 연결키. 필드 선택표와 이미 생성된 승인본 모두 검사한다.
    return "".join(label.lower().split()).replace("_", "") in {"환자번호", "patientid"}


def valid_type(value):
    return value is None or value == "" or valid_label(value)


def metadata_rows(db, codes, names):
    # Use binary comparisons even when the actual schema uses NOCASE.
    # The fields selected here are metadata only. In particular, never select
    # dates, identifying fields, field_value, or a group/patient count.
    query = """
        SELECT DISTINCT CAST(form_code AS TEXT) COLLATE BINARY,
                        form_name COLLATE BINARY, form_type COLLATE BINARY,
                        field_name COLLATE BINARY
        FROM main.clinical_form
        WHERE typeof(form_code) IN ('integer', 'text')
          AND typeof(form_name)='text' AND typeof(form_type) IN ('text','null')
          AND typeof(field_name)='text'
    """
    conditions = []
    parameters = []
    for code in codes:
        conditions.append("CAST(form_code AS TEXT) COLLATE BINARY = ?")
        parameters.append(code)
    for name in names:
        conditions.append("instr(lower(form_name), lower(?)) > 0")
        parameters.append(name)
    if conditions:
        query += " AND (" + " OR ".join(conditions) + ")"
    return db.execute(query + " ORDER BY 1, 2, 3, 4", parameters)


def make_catalog(db, codes=(), names=()):
    check_table(db)
    if any(not valid_label(item) for item in (*codes, *names)):
        raise ValueError("INVALID_SEARCH_TERM")
    forms = defaultdict(list)
    for code, name, kind, field in metadata_rows(db, codes, names):
        if valid_label(code) and valid_label(name) and valid_type(kind) and valid_label(field):
            forms[code, name, kind].append(field)
    if not forms:
        raise ValueError("NO_FORM_METADATA_MATCH")
    return {
        "schema": SCHEMA,
        "permitted_categories": list(CATEGORIES),
        "forms": [
            {
                "form_code": code, "form_name": name, "form_type": kind,
                "suggested_category": classify_exact_form(code, name, kind),
                "category": None, "available_fields": fields, "fields": [],
            }
            for (code, name, kind), fields in forms.items()
        ],
    }


def unique_json_keys(pairs):
    values = dict(pairs)
    if len(values) != len(pairs):
        raise ValueError("DUPLICATE_JSON_KEY")
    return values


def load_allowlist(path):
    """Only explicitly selected categories and exact field labels become model inputs."""
    with Path(path).open(encoding="utf-8-sig") as stream:
        document = json.load(stream, object_pairs_hook=unique_json_keys)
    return parse_allowlist(document)


def load_final(path):
    # 학습 입력과 결속 해시는 같은 바이트에서 생성한다.
    payload = Path(path).read_bytes()
    document = json.loads(payload.decode("utf-8-sig"), object_pairs_hook=unique_json_keys)
    if not isinstance(document, dict) or document.get("status") != "FINAL_CATEGORY_FIELDS_V1":
        raise ValueError("FINAL_APPROVED_FILE_REQUIRED")
    mapping = parse_allowlist(document, allow_empty=document.get("approved_empty_physician_input") is True and document.get("forms") == [])
    if any(is_patient_key_field(field) for rule in mapping.values() for field in rule.fields):
        raise ValueError("PATIENT_LINK_KEY_SELECTED_AS_TEXT")
    if any(classify_exact_form(*key) != rule.category for key, rule in mapping.items()):
        raise ValueError("APPROVED_CATEGORY_CONFLICT")
    return mapping, sha256(payload).hexdigest()


def parse_allowlist(document, *, allow_empty=False):
    if not isinstance(document, dict) or document.get("schema") != SCHEMA:
        raise ValueError("INVALID_MAPPING_SCHEMA")
    if not isinstance(document.get("forms"), list):
        raise ValueError("INVALID_MAPPING_FORMS")
    seen = set()
    mapping = {}
    for row in document["forms"]:
        if not isinstance(row, dict) or not {
            "form_code", "form_name", "form_type", "category", "available_fields", "fields"
        } <= row.keys():
            raise ValueError("INVALID_MAPPING_ROW")
        key = row["form_code"], row["form_name"], row["form_type"]
        if not valid_label(key[0]) or not valid_label(key[1]) or not valid_type(key[2]):
            raise ValueError("INVALID_MAPPING_KEY")
        if key in seen:
            raise ValueError("DUPLICATE_MAPPING_TUPLE")
        seen.add(key)
        category, fields, available = row["category"], row["fields"], row["available_fields"]
        if not isinstance(fields, list) or not isinstance(available, list):
            raise ValueError("INVALID_FIELD_SELECTION")
        if not all(valid_label(item) for item in available + fields):
            raise ValueError("INVALID_FIELD_LABEL")
        if category is None and not fields:
            continue
        if (category not in CATEGORIES or not fields or len(fields) != len(set(fields))
                or not set(fields) <= set(available)):
            raise ValueError("INVALID_CATEGORY_OR_FIELDS")
        mapping[key] = FormRule(category, tuple(fields))
    if not mapping and not allow_empty:
        raise ValueError("NO_FIELDS_APPROVED")
    return mapping


def write_private_new(path, document):
    """Publish a complete UTF-8 file with mode 0600, never replace an existing path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd, name = tempfile.mkstemp(dir=path.parent)
    pending = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as tmp:
            json.dump(document, tmp, ensure_ascii=False, indent=2, allow_nan=False)
            tmp.write("\n")
            tmp.flush()
            os.fsync(tmp.fileno())
        if os.name == "nt":
            # On Windows rename fails if the destination already exists.
            os.rename(pending, path)
        else:
            os.link(pending, path)
    finally:
        pending.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--database", type=Path, help="원내 Development 진료공통서식 DB")
    operation.add_argument("--check-reviewed", type=Path, help="확정한 JSON의 범주·필드 검사")
    parser.add_argument("--output", type=Path, help="새 서버 내부 검토 JSON")
    parser.add_argument("--study-codes", action="store_true", help="매핑표에서 연구 대상으로 정한 서식 코드만 조회")
    parser.add_argument("--code", action="append", default=[], help="정확한 서식 코드 (반복 가능)")
    parser.add_argument("--name", action="append", default=[], help="서식명 일부 (반복 가능)")
    args = parser.parse_args()
    if args.study_codes and (args.code or args.name or args.check_reviewed):
        parser.error("--study-codes requires --database without other filters")
    try:
        if args.check_reviewed:
            if args.output or args.code or args.name:
                parser.error("--check-reviewed cannot be combined with search or output options")
            load_allowlist(args.check_reviewed)
            status = "APPROVED_MAPPING_FORMAT_CHECKED"
        else:
            if not args.output:
                parser.error("--output is required")
            with readonly_database(args.database) as db:
                document = make_catalog(db, tuple(KNOWN) if args.study_codes else args.code, args.name)
            write_private_new(args.output, document)
            status = "INTERNAL_METADATA_REVIEW_READY"
    except (OSError, ValueError, TypeError, sqlite3.Error) as exc:
        recognized = {"INVALID_SEARCH_TERM", "NO_FORM_METADATA_MATCH", "NO_FIELDS_APPROVED",
                      "CLINICAL_FORM_TABLE_UNAVAILABLE", "CLINICAL_FORM_METADATA_COLUMNS_UNAVAILABLE"}
        status = (str(exc) if isinstance(exc, ValueError) and str(exc) in recognized
                  else "OUTPUT_ALREADY_EXISTS" if isinstance(exc, FileExistsError)
                  else "SOURCE_MAPPING_OR_FILE_REQUIRES_REVIEW")
        print("[forms.catalog] " + json.dumps({"status": status}))
        return 2
    print("[forms.catalog] " + json.dumps({"status": status, "names_counts_or_text_stdout": False}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
