"""수술 에피소드 CSV와 진료서식 날짜를 연결하는 달력일 기준 감사 함수."""
from __future__ import annotations

import calendar
import csv
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path


class EpisodeError(ValueError):
    """공유 가능한 고정식 오류 코드만 포함한다."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


@dataclass(frozen=True, repr=False)
class Episode:
    patient: str
    surgery: date
    admission: date | None
    discharge: date | None
    group: str | None


RAW_GROUP_COLUMN = "B_Type of operations(1)"
COLUMNS = {
    "patient": ("patient_id", "환자번호"),
    "surgery": ("index_surgery_date", "surgery_date", "수술일"),
    "admission": ("admission_date", "입원일"),
    "discharge": ("discharge_date", "퇴원일"),
    "group": ("surgery_group", RAW_GROUP_COLUMN),
}
LAST_POD = {"DG_PPG": 4, "TG_PG": 6}
OUTPATIENT = frozenset(("OUTPATIENT_PROGRESS", "OUTPATIENT_INITIAL"))
INPATIENT = frozenset(("OPERATION", "INPATIENT_INITIAL", "INPATIENT_PROGRESS"))
KST = timezone(timedelta(hours=9))


def _index_patient(value: object) -> str | None:
    # 기존 p0_episode.normalize_patient_id처럼 문자열 표기와 선행 0을 보존한다.
    if not isinstance(value, str) or not value or value != value.strip():
        return None
    return value


def normalize_patient(value: object) -> str | None:
    """DB 쪽만 Stage 3의 TRIM(CAST(... AS TEXT))와 같이 정수와 공백을 처리한다."""
    if type(value) is int:
        return str(value)
    if isinstance(value, str):
        # SQLite TRIM의 기본 제거 문자는 ASCII 공백이다. 선행 0은 보존한다.
        return _index_patient(value.strip(" "))
    return None


def _document_stamp(value: object) -> date | datetime | None:
    """문법상 시각 포함 여부를 분리한다. '00:00'도 가용 시각의 증빙은 아니다."""
    if isinstance(value, datetime):
        local = value.astimezone(KST) if value.tzinfo is not None else value
        return local
    if isinstance(value, date):
        return value
    if not isinstance(value, str):
        return None
    token = value.strip()
    try:
        if re.fullmatch(r"[0-9]{8}", token):
            return datetime.strptime(token, "%Y%m%d").date()
        if re.fullmatch(r"[0-9]{14}", token):
            return datetime.strptime(token, "%Y%m%d%H%M%S")
        matched = re.fullmatch(
            r"([0-9]{4})([-./])([0-9]{1,2})\2([0-9]{1,2})(.*)", token
        )
        if matched:
            day = date(int(matched[1]), int(matched[3]), int(matched[4]))
            suffix = matched[5]
            if not suffix:
                return day
            if re.fullmatch(
                r"[T ][0-9]{2}:[0-9]{2}(?::[0-9]{2}(?:\.[0-9]+)?)?"
                r"(?:Z|[+-][0-9]{2}:?[0-9]{2})?", suffix
            ):
                parsed = datetime.fromisoformat(day.isoformat() + suffix.replace("Z", "+00:00"))
                return _document_stamp(parsed)
    except (ValueError, OverflowError):
        pass
    return None


def parse_record_time(value: object) -> tuple[date | None, str]:
    stamp = _document_stamp(value)
    if isinstance(stamp, datetime):
        return stamp.date(), "DATETIME"
    return (stamp, "DATE_ONLY") if stamp is not None else (None, "UNUSABLE")


def document_clock(value: object) -> str:
    stamp = _document_stamp(value)
    return stamp.time().isoformat() if isinstance(stamp, datetime) else ""


def _column_index(header, field, explicit):
    choices = (explicit,) if explicit is not None else COLUMNS[field]
    indices = [i for i, name in enumerate(header) if name in choices]
    if len(indices) > 1:
        raise EpisodeError("AMBIGUOUS_" + field.upper() + "_HEADER")
    if not indices and (explicit is not None or field in ("patient", "surgery")):
        raise EpisodeError("MISSING_" + field.upper() + "_HEADER")
    return indices[0] if indices else None


def _group(label: str, header: str) -> str | None:
    label = label.strip()
    if header == RAW_GROUP_COLUMN:
        # 기존 v3.1의 'raw_integer_code'에만 이 원내 숫자 매핑을 적용한다.
        match = re.fullmatch(r"0*([1-4])(?:\.0+)?", label)
        if match:
            return "DG_PPG" if match[1] in ("1", "4") else "TG_PG"
        return None
    canonical = label.replace("/", "_")
    return canonical if canonical in LAST_POD else None


def _read_csv_index(path, codec, explicit):
    unique = {}
    with Path(path).open("r", encoding=codec, newline="") as stream:
        rows = csv.reader(stream, strict=True)
        header = next(rows, None)
        if not header:
            raise EpisodeError("EPISODE_CSV_HEADER_REQUIRED")
        header[0] = header[0].lstrip("\ufeff")
        cols = {field: _column_index(header, field, name) for field, name in explicit.items()}
        present = [i for i in cols.values() if i is not None]
        if len(set(present)) != len(present):
            raise EpisodeError("EPISODE_CSV_COLUMN_REUSED")
        for row in rows:
            if not row:
                continue
            if len(row) != len(header):
                raise EpisodeError("EPISODE_CSV_ROW_WIDTH_INVALID")
            patient = _index_patient(row[cols["patient"]])
            surgery, _ = parse_record_time(row[cols["surgery"]])
            if patient is None or surgery is None:
                raise EpisodeError("EPISODE_KEY_INVALID")
            admission = parse_record_time(row[cols["admission"]])[0] if cols["admission"] is not None else None
            discharge = parse_record_time(row[cols["discharge"]])[0] if cols["discharge"] is not None else None
            gi = cols["group"]
            group = _group(row[gi], header[gi]) if gi is not None else None
            episode = Episode(patient, surgery, admission, discharge, group)
            key = patient, surgery
            if key in unique and episode != unique[key]:
                raise EpisodeError("CONFLICTING_DUPLICATE_EPISODE")
            unique[key] = episode
    if not unique:
        raise EpisodeError("EPISODE_CSV_EMPTY")
    patients = defaultdict(list)
    for episode in unique.values():
        patients[episode.patient].append(episode)
    return dict(patients)


def load_episodes(path, *, patient_col=None, surgery_col=None, admission_col=None,
                  discharge_col=None, group_col=None, encoding=None) -> dict[str, list[Episode]]:
    """행을 한 줄씩 읽고 연결에 필요한 항목만 메모리에 보관한다."""
    explicit = dict(patient=patient_col, surgery=surgery_col, admission=admission_col,
                    discharge=discharge_col, group=group_col)
    for codec in ((encoding,) if encoding else ("utf-8-sig", "cp949")):
        try:
            return _read_csv_index(path, codec, explicit)
        except UnicodeDecodeError:
            continue
        except (OSError, csv.Error, LookupError):
            raise EpisodeError("EPISODE_CSV_READ_ERROR") from None
    raise EpisodeError("EPISODE_CSV_ENCODING_UNREADABLE")


def three_months_before(day: date) -> date:
    month = day.month - 3
    year = day.year
    if month < 1:
        month += 12
        year -= 1
    if year < 1:
        return date.min
    return date(year, month, min(day.day, calendar.monthrange(year, month)[1]))


def in_development_review_window(episode: Episode, day: date) -> bool:
    """개발 수술에 연관된 기간의 서식 메타데이터만 찾는다. 본문 연결은 classify에서 별도로 판정한다."""
    if episode.admission is None or episode.discharge is None:
        return False
    earliest = min(three_months_before(episode.surgery), episode.admission)
    return earliest <= day <= episode.discharge


def _within(episode: Episode, family: str, day: date) -> bool | None:
    """True는 날짜 기준 후보, None은 연결에 필요한 필드가 불충분함을 뜻한다."""
    surgery = episode.surgery
    if family in OUTPATIENT:
        if not (three_months_before(surgery) <= day < surgery):
            return False
        return True if episode.group in LAST_POD else None

    # 개별 수술 연결 키가 없어, 입원 중 뒤늦게 작성된 다른 수술기록을 가져오지 않는다.
    if family == "OPERATION" and day != surgery:
        return False
    admission, discharge = episode.admission, episode.discharge
    # Stage 3와 같이 수술 후 입원일도 그대로 사용하고 퇴원일의 모순만 구분한다.
    if discharge is not None and (discharge < surgery or (admission is not None and discharge < admission)):
        return None
    if (admission is not None and day < admission) or (discharge is not None and day > discharge):
        return False
    if admission is None or discharge is None or episode.group not in LAST_POD:
        return None
    return True


def classify(episodes: list[Episode], family: str, record_day: date | None
             ) -> tuple[str, Episode | None, int | None]:
    if family not in OUTPATIENT and family not in INPATIENT:
        return "UNSUPPORTED_FAMILY", None, None
    if record_day is None:
        return "RECORD_DATE_UNUSABLE", None, None
    if not episodes:
        return "PATIENT_NOT_IN_INDEX", None, None
    matched = None
    uncertain = False
    for episode in episodes:
        fits = _within(episode, family, record_day)
        if fits is None:
            uncertain = True
        if fits:
            if matched is not None:
                return "AMBIGUOUS_EPISODE", None, None
            matched = episode
    if uncertain:
        return "EPISODE_CONTEXT_UNCONFIRMED", None, None
    if matched is not None:
        relative = (record_day - matched.surgery).days
        # 입원 중복 여부를 먼저 확인한다. 관찰 POD가 지난 수술도 경쟁 episode일 수 있다.
        if relative > LAST_POD[matched.group]:
            return "OUTSIDE_WINDOW", None, None
        return "MATCHED", matched, relative
    return "OUTSIDE_WINDOW", None, None
