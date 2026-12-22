"""추가 진료서식을 수술 에피소드의 각 POD 텍스트로 변환한다(서버 전용).

form_date는 병원 달력 기준의 문서일 대리변수다. 서명·열람 가능일이나
과거 문서 버전이 확인된 것으로 해석하지 않는다. 서식 인스턴스 키가 없어
episode·원래 문서일·작성 진료과·정확한 서식별로 필드를 묶는다.
이 일별 묶음에는 여러 차례 작성된 관찰이 들어갈 수 있다.
"""
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from typing import NamedTuple

from catalog import check_table
from form_episodes import Episode, LAST_POD, classify, document_clock, normalize_patient, parse_record_time


# 버전별 정적 스키마에서 개별 문서 키가 확인될 때만 지정한다.
# 2607에는 해당 키가 없다. form_code나 SQLite rowid는 후보가 아니다.
DOCUMENT_INSTANCE_COLUMN = None
DOCUMENT_GROUPING = "verified_instance_else_episode_document_day_department_exact_form"

FAMILY_LABELS = {
    "OPERATION": "수술기록",
    "INPATIENT_INITIAL": "입원초진",
    "INPATIENT_PROGRESS": "입원경과",
    "OUTPATIENT_INITIAL": "외래초진",
    "OUTPATIENT_PROGRESS": "외래경과",
}


def _index(episodes):
    patients = defaultdict(list)
    keys = {}
    used_keys = set()
    for entry in episodes:
        item = Episode(entry.patient, entry.surgery_date, entry.admission_date,
                       entry.discharge_date, entry.surgery_group)
        if (not isinstance(item.patient, str) or normalize_patient(item.patient) != item.patient
                or type(item.surgery) is not date or type(item.admission) is not date
                or type(item.discharge) is not date or item.group not in LAST_POD
                or item.surgery > item.discharge or item.admission > item.discharge):
            raise ValueError("INVALID_MULTIRECORD_EPISODE")
        if not isinstance(entry.key, str) or not entry.key or entry.key in used_keys:
            raise ValueError("INVALID_OR_DUPLICATE_EPISODE_KEY")
        if (item.patient, item.surgery) in keys:
            raise ValueError("DUPLICATE_PATIENT_SURGERY")
        patients[item.patient].append(item)
        keys[item.patient, item.surgery] = entry.key
        used_keys.add(entry.key)
    if not keys:
        raise ValueError("EMPTY_EPISODE_INDEX")
    return patients, keys


class DocumentField(NamedTuple):
    clock: str
    name: str
    value: str
    department: str = ""

    def render(self):
        first, *rest = self.value.splitlines(keepends=True)
        # 원문의 빈 줄, 줄바꿈 종류, 원래 들여쓰기와 마지막 줄을 보존한다.
        continuation = "".join(("    " if line.strip() else "") + line for line in rest)
        return f"- {self.name}: {first}{continuation}"


@dataclass(frozen=True, repr=False)
class FormDocument:
    family: str
    form_code: str
    form_name: str
    form_type: str | None
    relative_day: int
    fields: tuple[DocumentField, ...]
    source_document_id: str | int | None = None

    def render(self, *, body_spans=None):
        when = f"수술 전 {abs(self.relative_day)}일" if self.relative_day < 0 else f"POD{self.relative_day}"
        family = FAMILY_LABELS[self.family]
        form = self.form_code if self.form_name == family else f"{self.form_code} · {self.form_name}"
        title = [family, when, form]
        departments = {field.department for field in self.fields}
        if len(departments) == 1 and self.fields[0].department:
            title.append(self.fields[0].department)
        lines = ["[" + " | ".join(title) + "]"]
        position = len(lines[0]) + 1
        previous = None
        for field in self.fields:
            section = (field.clock, field.department)
            if section != previous:
                labels = []
                if field.clock:
                    labels.append(field.clock)
                elif len(self.fields) > 1:
                    labels.append("문서 시각 미상 · 목록 순서와 발생 순서 무관")
                if len(departments) > 1:
                    labels.append(field.department or "진료과 미상")
                if labels:
                    lines.append("[" + " | ".join(labels) + "]")
                    position += len(lines[-1]) + 1
                previous = section
            block = field.render()
            if body_spans is not None:
                start = position
                body_spans.append((start + len(f"- {field.name}: "), start + len(block)))
            lines.append(block)
            position += len(block) + 1
        return "\n".join(lines)


def build_form_documents(connection, episodes, approved_fields, *, coverage=None, require_any=True):
    """원내 연결키는 바깥 딕셔너리에만 둔다. 2607 매핑에는 문서 인스턴스 키가 없다."""
    columns = check_table(connection)
    if "form_department" not in columns:
        raise ValueError("FORM_DEPARTMENT_COLUMN_REQUIRED")
    instance = DOCUMENT_INSTANCE_COLUMN
    instance_sql = "NULL"
    if instance is not None:
        if instance not in columns or instance in {"form_code", "patient_id", "rowid"}:
            raise ValueError("UNVERIFIED_DOCUMENT_INSTANCE_COLUMN")
        instance_sql = 'src."' + instance.replace('"', '""') + '"'
    patients, keys = _index(episodes)
    field_order = {}
    for (code, name, kind), rule in approved_fields.items():
        if rule.category not in FAMILY_LABELS:
            raise ValueError("UNKNOWN_APPROVED_FAMILY")
        for order, field in enumerate(rule.fields):
            field_order[code, name, kind, field] = (rule.category, order)
    if not field_order:
        raise ValueError("EMPTY_APPROVED_FIELD_SET")
    codes = sorted({key[0] for key in field_order})
    grouped = {key: defaultdict(list) for key in keys.values()}

    @lru_cache(maxsize=65536)
    def link(patient, family, stamp):
        candidates = patients.get(normalize_patient(patient))
        if not candidates:
            return None
        day, _ = parse_record_time(stamp)
        status, episode, relative_day = classify(candidates, family, day)
        if status != "MATCHED":
            return None
        # POD0 stores historical text once. Document date is never rewritten.
        return keys[episode.patient, episode.surgery], relative_day

    def allowed(code, name, kind, field, patient, stamp):
        rule = field_order.get((code, name, kind, field))
        return int(rule is not None and link(patient, rule[0], stamp) is not None)

    # Apply the exact approved tuple AND patient/episode/calendar window before
    # projecting any field_value to Python. No rowid or EAV instance key needed.
    function_name = "eras_multirecord_allowed_v1"
    connection.create_function(function_name, 6, allowed)
    linked_families = set()
    instance_days = {}
    try:
        for start in range(0, len(codes), 500):
            batch = codes[start:start + 500]
            binds = ",".join("?" for _ in batch)
            sql = f"""
                SELECT CAST(form_code AS TEXT), form_name, form_type, field_name,
                       patient_id, form_date, field_value, src.form_department, {instance_sql}
                  FROM main.clinical_form AS src
                 WHERE typeof(form_code) IN ('integer','text')
                   AND CAST(form_code AS TEXT) COLLATE BINARY IN ({binds})
                   AND eras_multirecord_allowed_v1(CAST(form_code AS TEXT),
                       form_name, form_type, field_name, patient_id, form_date)
            """
            cursor = connection.execute(sql, batch)
            try:
                for code, name, kind, field, patient, stamp, value, department, instance_id in cursor:
                    if not isinstance(value, (str, int, float)):
                        continue
                    value = str(value)
                    if not value.strip():
                        continue
                    family, order = field_order[code, name, kind, field]
                    key, relative_day = link(patient, family, stamp)
                    # 단일 테이블 스캔, 겹치지 않는 코드 배치, 원천 행당 한 번의 emit.
                    # 같은 표현이나 같은 시각의 서로 다른 원천 행은 모두 남긴다.
                    if instance_id is not None and type(instance_id) not in (int, str):
                        raise ValueError("INVALID_DOCUMENT_INSTANCE_KEY")
                    if isinstance(instance_id, str) and not instance_id.strip():
                        instance_id = None
                    department = "" if department is None else str(department)
                    if instance_id is not None:
                        scope = key, code, name, kind, instance_id
                        if instance_days.setdefault(scope, relative_day) != relative_day:
                            raise ValueError("CONFLICTING_DOCUMENT_DATES")
                    # 원본의 정수·문자 키와 NULL을 구분하며 정렬용 타입 표지는 모델에 넣지 않는다.
                    group = (relative_day, family, code, name, kind is not None, kind or "",
                             type(instance_id).__name__, instance_id, department if instance_id is None else "")
                    observation = DocumentField(document_clock(stamp), field, value, department)
                    grouped[key][group].append((order, observation))
                    linked_families.add(family)
            finally:
                cursor.close()
    finally:
        connection.create_function(function_name, 6, None)
        link.cache_clear()

    if coverage is not None:
        mapped_families = {rule.category for rule in approved_fields.values()}
        for family in FAMILY_LABELS:
            if family in linked_families:
                coverage[family] = "LINKED"
            elif family in mapped_families:
                coverage[family] = "NO_ELIGIBLE_TEXT"
            else:
                coverage[family] = "NOT_MAPPED"
    if require_any and not linked_families:
        raise ValueError("NO_ELIGIBLE_FORM_TEXT_IN_COHORT")
    documents = {}
    for key in keys.values():
        groups = grouped.pop(key)
        ordered = []
        for (day, family, code, name, has_type, kind, _, identifier, _dept), observations in sorted(groups.items()):
            observations.sort(key=lambda item: (not item[1].clock, item[1].clock, item[1].department, item[0]))
            fields = tuple(field for _, field in observations)
            ordered.append(FormDocument(family, code, name, kind if has_type else None,
                                        day, fields, identifier))
        documents[key] = tuple(ordered)
    return documents


def form_days(documents, omit=None):
    """서식 머리말이나 본문을 파싱하지 않고 문서의 종류로 가린 다음 POD에 배치한다."""
    days = [[] for _ in range(7)]
    for doc in documents:
        if doc.family != omit:
            days[max(0, doc.relative_day)].append(doc.render())
    return tuple("\n\n".join(blocks) for blocks in days)


def build_form_days(connection, episodes, approved_fields, **options):
    """기존 일별 텍스트 호출자도 같은 문서 생성기를 사용한다."""
    documents = build_form_documents(connection, episodes, approved_fields, **options)
    return {key: form_days(items) for key, items in documents.items()}
