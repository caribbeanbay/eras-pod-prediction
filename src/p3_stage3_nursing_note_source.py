"""연구자 실행용 nursing_note 연결. import 시 DB나 파일에 접근하지 않는다.

사용자가 확인한 컬럼만 조회한다. 테이블에는 수술일/문서 버전/서명 시각이
없으므로 이를 만들어 내지 않는다. 환자번호＋수술일로 확정한 episode의
입원일 00:00부터 퇴원일 다음 날 00:00 미만까지 기록 작성일시를 연결한다.
입원일이 수술일보다 늦어도 사용자가 확정한 episode를 유지하며 기록된
입원 기간을 그대로 사용한다. 입원일이나 수술일을 보정하지 않는다.
같은 입원 기간의 여러 수술은 별도 episode로 같은 입원 기록을 연결한다.
서로 다른 입원 기간이 겹쳐 기록 소속이 모호하면 자동 배정하지 않고 중단한다.

이 모듈을 실제 DB에 실행하는 것은 연구자의 역할이다. Codex 검사는 합성
SQLite :memory: 연결만 사용한다. 필수 컬럼의 LIMIT 0 계약 검사 외에 전체
스키마 조회, 원문 출력 및 파일 저장은 없다.
"""
from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path
import re
import sqlite3
from typing import Protocol, Sequence
from zoneinfo import ZoneInfo

from p3_newdb_preparation_v3_1 import PreparationBlocked, require


HOSPITAL_TIMEZONE = ZoneInfo("Asia/Seoul")
PATIENT_BATCH_SIZE = 100
SURGERY_GROUPS = frozenset({"DG_PPG", "TG_PG"})
SOURCE_TIME_METADATA = {
    "time_basis": "간호기록 작성일시",
    "source_timezone": "Asia/Seoul",
    "modification_history_available": False,
    "signature_history_available": False,
    "document_version_history_available": False,
    "recorded_time_is_not_verified_version_availability": True,
    "episode_link_basis": "patient_surgery_admission_period",
    "admission_precision": "calendar_date_inclusive_admission_and_discharge",
    "same_admission_multiple_surgeries": "retain_records_for_each_episode",
    "model_pod_filter_applied_in_source": False,
    "admission_after_surgery_policy": "keep_episode_use_recorded_admission_window",
}

# 제공된 정적 스키마에서 사용하는 컬럼만 명시한다. 간호기록 작성일자는
# 시간 정보가 없으므로 작성일시의 대체값으로 사용하지 않는다.
SOURCE_COLUMNS = (
    "환자번호", "간호기록 작성일시", "기록종류", "작성부서",
    "항목명", "항목값", "Entity", "Attribute",
)

DEFAULT_SOURCE_SCHEMA = "korean_export_v1"
NORMALIZED_SOURCE_SCHEMA = "normalized_nursing_note_v1"
NORMALIZED_SOURCE_COLUMNS = (
    "patient_id", "note_datetime", "department", "statement_name",
    "statement_attribute_name", "statement_attribute_value", "pre_note", "post_note",
    "entity", "attribute",
)
SOURCE_SCHEMA_COLUMNS = {
    DEFAULT_SOURCE_SCHEMA: SOURCE_COLUMNS,
    NORMALIZED_SOURCE_SCHEMA: NORMALIZED_SOURCE_COLUMNS,
}


def _source_columns(source_schema: str) -> tuple[str, ...]:
    require(isinstance(source_schema, str) and source_schema in SOURCE_SCHEMA_COLUMNS,
            "NURSING_SOURCE_SCHEMA_UNSUPPORTED")
    return SOURCE_SCHEMA_COLUMNS[source_schema]


def get_source_time_metadata(source_schema: str = DEFAULT_SOURCE_SCHEMA) -> dict[str, object]:
    """설정으로 선택한 정적 스키마 설명. DB를 조회하거나 스키마를 추측하지 않는다."""
    columns = _source_columns(source_schema)
    normalized = source_schema == NORMALIZED_SOURCE_SCHEMA
    return {
        **SOURCE_TIME_METADATA,
        "source_schema": source_schema,
        "time_basis": columns[1],
        "patient_column": columns[0],
        "body_columns": list(columns[3:8]) if normalized else ["항목명", "항목값"],
        "body_presence_columns": [columns[index] for index in (3, 5, 6, 7)]
        if normalized else ["항목값"],
        "nonempty_body_rule": "statement_or_value_or_pre_post_note"
        if normalized else "nonempty_item_value",
        "item_value_field": columns[5],
        "field_name_does_not_override_recorded_time": True,
    }


class SurgicalEpisode(Protocol):
    """기존 Episode와 Train 전용 투영이 공통으로 제공하는 필드."""

    patient: str
    surgery_date: date
    surgery_group: str
    admission_date: date
    discharge_date: date

    @property
    def key(self) -> str: ...


@dataclass(frozen=True, repr=False)
class NursingRecordedNote:
    """실제 작성일시가 있는 한 원시 행. 원문·식별자를 repr에 표시하지 않는다."""

    patient: str
    episode_key: str
    recorded_at: datetime
    text: str


def parse_recorded_at(value: object) -> datetime:
    """명시된 작성일시 형식만 해석한다. 날짜만 있으면 자정을 추정하지 않는다.

    허용: ISO YYYY-MM-DD HH:MM[:SS[.fraction]][offset], T 구분자,
    YYYYMMDDHHMMSS. 시간대가 없는 원본은 병원 시간대 Asia/Seoul로 해석한다.
    시간대가 명시된 값은 같은 병원 시간대로 변환한다.
    """
    require(isinstance(value, str) and bool(value.strip()),
            "NURSING_RECORD_TIMESTAMP_MISSING")
    raw = value.strip()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}|\d{8}", raw):
        raise PreparationBlocked("NURSING_RECORD_TIMESTAMP_DATE_ONLY")
    try:
        if re.fullmatch(r"\d{14}", raw):
            parsed = datetime.strptime(raw, "%Y%m%d%H%M%S")
        else:
            require(bool(re.fullmatch(
                r"\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}"
                r"(?::\d{2}(?:\.\d{1,6})?)?(?:Z|[+-]\d{2}:\d{2})?", raw)),
                "NURSING_RECORD_TIMESTAMP_FORMAT_INVALID")
            parsed = datetime.fromisoformat(raw[:-1] + "+00:00" if raw.endswith("Z") else raw)
    except PreparationBlocked:
        raise
    except ValueError:
        raise PreparationBlocked("NURSING_RECORD_TIMESTAMP_FORMAT_INVALID") from None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=HOSPITAL_TIMEZONE)
    return parsed.astimezone(HOSPITAL_TIMEZONE)


def _episode_windows(episodes: Sequence[SurgicalEpisode]) -> dict[str, list[tuple[SurgicalEpisode, datetime, datetime]]]:
    by_patient: dict[str, list[tuple[SurgicalEpisode, datetime, datetime]]] = {}
    seen: set[str] = set()
    for episode in episodes:
        require(all(hasattr(episode, name) for name in ("key", "patient", "surgery_date", "surgery_group")),
                "EPISODE_PROJECTION_REQUIRED")
        require(isinstance(episode.key, str) and bool(episode.key)
                and isinstance(episode.patient, str) and bool(episode.patient)
                and episode.patient == episode.patient.strip()
                and type(episode.surgery_date) is date, "EPISODE_PROJECTION_INVALID")
        require(episode.key not in seen, "DUPLICATE_EPISODE_KEY")
        require(episode.surgery_group in SURGERY_GROUPS, "SURGERY_GROUP_INVALID")
        require(hasattr(episode, "admission_date") and hasattr(episode, "discharge_date")
                and type(episode.admission_date) is date and type(episode.discharge_date) is date,
                "INPUT_DATES_REQUIRED")
        # 사용자가 확정한 수술 후 입원 기록도 같은 Train episode로 유지한다.
        # 날짜 보정·입원 창 확장·대상 제외 없이 퇴원일의 모순만 거절한다.
        require(episode.admission_date <= episode.discharge_date
                and episode.surgery_date <= episode.discharge_date,
                "ADMISSION_SURGERY_DISCHARGE_ORDER_INVALID")
        seen.add(episode.key)
        start = datetime.combine(episode.admission_date, time(), tzinfo=HOSPITAL_TIMEZONE)
        end = datetime.combine(episode.discharge_date, time(), tzinfo=HOSPITAL_TIMEZONE) + timedelta(days=1)
        by_patient.setdefault(episode.patient, []).append((episode, start, end))
    return by_patient


def _cell_text(value: object) -> str:
    return "" if value is None else str(value)


def _render_text(row: Sequence[object], *, source_schema: str = DEFAULT_SOURCE_SCHEMA) -> str:
    """명시한 스키마의 본문과 표시 메타데이터를 결합한다.

    원시 행을 삭제하거나 중복 제거하지 않는다. 한글 스키마는 기존 항목값
    조건을 유지하고 영문은 statement/value/pre/post 본문을 보존한다. 본문
    없는 행의 부서·Entity·Attribute·항목명만 모델 신호가 되지 않게 한다.
    """
    if source_schema == NORMALIZED_SOURCE_SCHEMA:
        # 값이 있는 본문 필드 모두를 원문 그대로 보존한다. statement만 있는
        # 행도 본문이며 pre/post 이름으로 별도 작성시각을 만들어 내지 않는다.
        # 항목명만 있는 행은 빈 입력으로 두고 실제 본문이 있을 때 문맥으로 붙인다.
        if not any(_cell_text(row[index]).strip() for index in (3, 5, 6, 7)):
            return ""
        body = [f"{NORMALIZED_SOURCE_COLUMNS[index]}: {_cell_text(row[index])}"
                for index in range(3, 8) if _cell_text(row[index]).strip()]
        metadata = [f"{name}: {_cell_text(row[index])}"
                    for name, index in (("department", 2), ("entity", 8), ("attribute", 9))
                    if _cell_text(row[index]).strip()]
        return (("[" + " | ".join(metadata) + "]\n") if metadata else "") + "\n".join(body)
    value = _cell_text(row[5])
    if not value.strip():
        return ""
    metadata = []
    for name, index in (("기록종류", 2), ("작성부서", 3), ("Entity", 6), ("Attribute", 7)):
        content = _cell_text(row[index])
        if content.strip():
            metadata.append(f"{name}: {content}")
    item = _cell_text(row[4])
    body = f"{item}: {value}" if item.strip() else value
    return ("[" + " | ".join(metadata) + "]\n" if metadata else "") + body


class _SourceCoverage:
    """연구자용 집계. 식별자는 내부 집합에만 보관하고 집계에 반환하지 않는다."""

    def __init__(self, episodes: Sequence[SurgicalEpisode], *, source_schema: str) -> None:
        self.episodes = tuple(episodes)
        self.source_schema = source_schema
        self.matched_patients: set[str] = set()
        self.admission_episodes: set[str] = set()
        self.text_episodes: set[str] = set()
        self.pod_text_episodes: set[str] = set()
        self.rows = {
            "patient_matched_source_rows": 0,
            "source_rows_with_nonempty_item_value": 0,
            "source_rows_with_nonempty_body_fields": 0,
            "source_rows_inside_admission": 0,
            "source_rows_inside_admission_with_nonempty_text": 0,
            "episode_note_rows_constructed": 0,
            "episode_note_rows_with_nonempty_text": 0,
            "episode_note_rows_with_nonempty_text_in_model_pod_window": 0,
        }

    def observe(self, row: Sequence[object], recorded_at: datetime,
                matches: Sequence[tuple[SurgicalEpisode, datetime, datetime]],
                text: str) -> None:
        self.matched_patients.add(str(row[0]))
        self.rows["patient_matched_source_rows"] += 1
        if _cell_text(row[5]).strip():
            self.rows["source_rows_with_nonempty_item_value"] += 1
        body_indices = (3, 5, 6, 7) if self.source_schema == NORMALIZED_SOURCE_SCHEMA else (5,)
        if any(_cell_text(row[index]).strip() for index in body_indices):
            self.rows["source_rows_with_nonempty_body_fields"] += 1
        if matches:
            self.rows["source_rows_inside_admission"] += 1
            if text.strip():
                self.rows["source_rows_inside_admission_with_nonempty_text"] += 1
        for episode, _, _ in matches:
            self.admission_episodes.add(episode.key)
            self.rows["episode_note_rows_constructed"] += 1
            if not text.strip():
                continue
            self.text_episodes.add(episode.key)
            self.rows["episode_note_rows_with_nonempty_text"] += 1
            # 진단만 수행한다. 반환 notes에서 수술 전·모델 창 이후 행을 제거하지 않는다.
            pod = (recorded_at.date() - episode.surgery_date).days
            last_pod = 4 if episode.surgery_group == "DG_PPG" else 6
            if 0 <= pod <= last_pod:
                self.pod_text_episodes.add(episode.key)
                self.rows["episode_note_rows_with_nonempty_text_in_model_pod_window"] += 1

    def summary(self) -> dict[str, object]:
        reasons: dict[str, int] = {}
        for episode in self.episodes:
            if episode.patient not in self.matched_patients:
                reason = "NO_PATIENT_MATCH"
            elif episode.key not in self.admission_episodes:
                reason = "NO_RECORD_IN_ADMISSION_WINDOW"
            elif episode.key not in self.text_episodes:
                reason = ("NO_NONEMPTY_BODY_FIELDS_IN_ADMISSION_WINDOW"
                          if self.source_schema == NORMALIZED_SOURCE_SCHEMA
                          else "NO_NONEMPTY_ITEM_VALUE_IN_ADMISSION_WINDOW")
            elif episode.key not in self.pod_text_episodes:
                reason = "NO_NONEMPTY_TEXT_IN_MODEL_POD_WINDOW"
            else:
                reason = "AVAILABLE"
            reasons[reason] = reasons.get(reason, 0) + 1
        patients = {episode.patient for episode in self.episodes}
        return {
            "source_schema": self.source_schema,
            "item_value_field": _source_columns(self.source_schema)[5],
            "source_time_metadata": get_source_time_metadata(self.source_schema),
            "query_scope": "requested_train_patients_only",
            "patient_match_rule": "trim_cast_text_exact_match",
            "requested_patients": len(patients),
            "requested_episodes": len(self.episodes),
            "matched_patients": len(self.matched_patients),
            "unmatched_patients": len(patients - self.matched_patients),
            "episodes_with_matched_patient": sum(
                episode.patient in self.matched_patients for episode in self.episodes),
            "episodes_with_admission_records": len(self.admission_episodes),
            "episodes_with_nonempty_admission_text": len(self.text_episodes),
            "episodes_with_nonempty_model_pod_text": len(self.pod_text_episodes),
            "patients_with_nonempty_model_pod_text": len({
                episode.patient for episode in self.episodes
                if episode.key in self.pod_text_episodes}),
            **self.rows,
            "episode_reason_counts": reasons,
            "source_rows_counted_once_episode_rows_counted_per_surgery": True,
        }


def load_nursing_notes_from_connection(
    connection: sqlite3.Connection, episodes: Sequence[SurgicalEpisode],
    *, diagnostics: dict[str, object] | None = None,
    source_schema: str = DEFAULT_SOURCE_SCHEMA,
) -> tuple[NursingRecordedNote, ...]:
    """대상 환자의 기록을 해당 수술 episode의 입원~퇴원 기간에 연결한다.

    작성일시 형식에 대한 SQL 추측을 피하기 위해 환자별 기록을 읽고 Python에서
    명시 형식을 파싱한다. 입원 기간 밖 행은 반환하지 않는다. 입원 중 수술 전
    기록과 모델 POD 창 이후 기록도 추출하고 모델 시점 제한은 다음 단계에 맡긴다.
    같은 시각/동일내용의 여러 행도 원본 그대로 유지하며 문서 ID나 버전 ID를
    임의 생성하지 않는다. 입퇴원 정보는 날짜 정밀도이며 실제 입퇴원 시각이 아니다.
    diagnostics를 주면 기존 쿼리를 통과한 자료의 탈락 단계 집계만 저장한다.
    대상이 있으면 필수 컬럼 SELECT ... LIMIT 0으로 컬럼 계약만 검사한다.
    SQLite의 double-quoted string fallback을 피하도록 고정 식별자에 []를
    사용한다. 컬럼 누락을 매칭 0건으로 오인하지 않으며 자동 매핑은 하지 않는다.
    성공 시에만 집계를 반환하며 환자번호·수술일·일지 원문은 포함하지 않는다.
    """
    columns = _source_columns(source_schema)
    windows = _episode_windows(episodes)
    patients = list(windows)
    notes: list[NursingRecordedNote] = []
    coverage = _SourceCoverage(episodes, source_schema=source_schema) if diagnostics is not None else None
    # SQLite는 없는 "컬럼명"을 문자열 리터럴로 취급할 수 있다(DQS).
    # [] 식별자는 컬럼이 없으면 오류를 내므로 조용한 0건 매칭을 방지한다.
    source_fields = [f'[{name}]' for name in columns]
    if patients:
        try:
            with closing(connection.execute(
                    'SELECT ' + ', '.join(source_fields) + ' FROM [nursing_note] LIMIT 0')):
                pass
        except sqlite3.OperationalError as exc:
            if str(exc).startswith("no such column:"):
                raise PreparationBlocked("NURSING_SOURCE_COLUMNS_MISSING") from None
            raise PreparationBlocked("NURSING_SOURCE_QUERY_FAILED") from None
        except sqlite3.Error:
            raise PreparationBlocked("NURSING_SOURCE_QUERY_FAILED") from None
    fields = list(source_fields)
    # patient_id는 문자열로 투영하고 바깥 공백만 제거한다. 정수형 저장값에
    # 임의의 0을 붙이지 않으며 문자열에 있던 선행 0은 보존한다.
    fields[0] = 'TRIM(CAST(' + source_fields[0] + ' AS TEXT))'
    fields[1] = 'CAST(' + source_fields[1] + ' AS TEXT)'
    for offset in range(0, len(patients), PATIENT_BATCH_SIZE):
        batch = patients[offset:offset + PATIENT_BATCH_SIZE]
        query = (
            'SELECT ' + ', '.join(fields) + ' FROM [nursing_note] '
            'WHERE ' + fields[0] + ' COLLATE BINARY IN ('
            + ','.join('?' for _ in batch) + ')'
        )
        try:
            with closing(connection.execute(query, batch)) as cursor:
                for row in cursor:
                    patient = row[0]
                    require(patient in windows, "NURSING_SOURCE_PATIENT_MISMATCH")
                    recorded_at = parse_recorded_at(row[1])
                    matches = [(episode, start, end) for episode, start, end in windows[patient]
                               if start <= recorded_at < end]
                    require(len({(start, end) for _, start, end in matches}) <= 1,
                            "EPISODE_WINDOW_AMBIGUOUS")
                    rendered = _render_text(row, source_schema=source_schema) if matches else ""
                    if coverage is not None:
                        coverage.observe(row, recorded_at, matches, rendered)
                    for matched_episode, _, _ in matches:
                        notes.append(NursingRecordedNote(
                            patient, matched_episode.key, recorded_at, rendered))
        except sqlite3.Error:
            raise PreparationBlocked("NURSING_SOURCE_QUERY_FAILED") from None
    episode_order = {episode.key: index for index, episode in enumerate(episodes)}
    # 최신 token 절단이 DB 반환 순서에 좌우되지 않도록 동시각 행도 고정 순서로
    # 정렬한다. 동일 원문/시각 행은 삭제하지 않는다.
    notes.sort(key=lambda note: (episode_order[note.episode_key], note.recorded_at, note.text))
    if diagnostics is not None and coverage is not None:
        diagnostics.clear()
        diagnostics.update(coverage.summary())
    return tuple(notes)


def load_nursing_notes(
    database: Path, episodes: Sequence[SurgicalEpisode],
    *, diagnostics: dict[str, object] | None = None,
    source_schema: str = DEFAULT_SOURCE_SCHEMA,
) -> tuple[NursingRecordedNote, ...]:
    """연구자용 읽기 전용 진입점. DB 존재/크기를 별도 조회하지 않는다."""
    require(isinstance(database, Path), "NURSING_DATABASE_PATH_REQUIRED")
    _source_columns(source_schema)
    # 잘못된 episode 입력은 DB를 열기 전에 거절한다.
    if not _episode_windows(episodes):
        if diagnostics is not None:
            diagnostics.clear()
            diagnostics.update(_SourceCoverage(episodes, source_schema=source_schema).summary())
        return ()
    uri = database.absolute().as_uri() + "?mode=ro"
    try:
        with closing(sqlite3.connect(uri, uri=True)) as connection:
            if diagnostics is None and source_schema == DEFAULT_SOURCE_SCHEMA:
                return load_nursing_notes_from_connection(connection, episodes)
            return load_nursing_notes_from_connection(
                connection, episodes, diagnostics=diagnostics, source_schema=source_schema)
    except sqlite3.Error:
        raise PreparationBlocked("NURSING_SOURCE_OPEN_FAILED") from None
