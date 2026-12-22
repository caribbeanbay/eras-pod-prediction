"""서식명 열을 위한 폐쇄형 사전. 원문·서식 값 및 임의의 DB 라벨을 출력하지 않는다."""

import re
from functools import lru_cache


CATEGORIES = (
    "OPERATION",
    "INPATIENT_PROGRESS",
    "INPATIENT_INITIAL",
    "OUTPATIENT_PROGRESS",
    "OUTPATIENT_INITIAL",
)

SOURCE_LABEL_COLUMNS = {
    "clinical_form": ("form_name", "form_type"),
    "surgery_anesthesia_record": ("surgery_record_name", "surgery_record_name_detail"),
}

# 수술명·마취기록·수술 전후 처방은 수술기록지의 서식명이 아니다.
# '외래기록' 같이 초진/경과를 구별할 수 없는 명칭에는 단독으로 유형을 부여하지 않는다.
_LABELS = {
    "OPERATION": (
        "수술기록", "수술기록지", "수술기록서", "수술기록부", "수술소견기록",
        "수술소견기록지", "수술소견서", "수술기록 일반", "일반수술기록지",
        "Operative note", "Operative report", "Operation note", "Operation record",
        "Operative record", "Operation report", "OP note", "Surgical operative report",
        "수술보고서", "수술진료기록지", "수술기록 양식", "수술기록 서식",
    ),
    "INPATIENT_INITIAL": (
        "입원초진", "입원초진기록", "입원초진기록지", "입원초진기록서",
        "입원시초진기록", "입원초기진료기록지",
        "입원초기평가 의사", "입원초기평가 의사용",
        "Admission note", "Admission history and physical", "Inpatient admission note",
        "Inpatient initial note", "Initial admission note", "Inpatient initial assessment",
    ),
    "INPATIENT_PROGRESS": (
        "입원경과", "입원경과기록", "입원경과기록지", "입원경과기록서",
        "입원진료경과기록", "입원진료경과기록지",
        "Inpatient progress note", "Inpatient progress record", "Ward progress note",
    ),
    "OUTPATIENT_INITIAL": (
        "외래초진", "외래초진기록", "외래초진기록지", "외래초진기록서",
        "외래초진진료기록", "외래초진진료기록지", "외래신환기록지",
        "Outpatient initial note", "Initial outpatient note", "Outpatient initial visit note",
        "Outpatient first visit note", "New patient clinic note",
    ),
    "OUTPATIENT_PROGRESS": (
        "외래경과", "외래경과기록", "외래경과기록지", "외래경과기록서",
        "외래재진", "외래재진기록", "외래재진기록지", "외래재진기록서",
        "외래재진진료기록", "외래재진진료기록지",
        "Outpatient progress note", "Outpatient progress record",
        "Outpatient follow-up note", "Follow-up clinic note",
    ),
    "INITIAL": (
        "초진", "초진기록", "초진기록지", "초진기록서", "초진진료기록지",
        "Initial visit note", "Initial note",
    ),
    "PROGRESS": (
        "경과", "경과기록", "경과기록지", "경과기록서", "진료경과기록지",
        "Progress note", "Progress record",
    ),
    "FOLLOWUP": ("재진", "재진기록", "재진기록지", "재진진료기록지", "Follow-up note", "Follow-up"),
    "INPATIENT": ("입원", "병동", "입원서식", "입원진료", "입원기록지", "Inpatient", "IPD", "Ward"),
    "OUTPATIENT": ("외래", "외래서식", "외래진료", "외래진료기록지", "Outpatient", "OPD"),
    "NEUTRAL": ("서식", "진료기록", "진료기록지", "의무기록", "임상서식", "진료서식",
                "의사기록", "의사기록지", "기록지", "의무기록서식", "Clinical form",
                "Clinical note", "Physician note", "Clinical record", "Medical record", "EMR"),
}

_DEPARTMENTS = (
    "외과", "일반외과", "위장관외과", "상부위장관외과", "위장관", "위암센터",
    "위장관외과분과", "위암외과", "위외과", "GS", "General Surgery", "GI Surgery",
    "Upper GI Surgery", "Gastrointestinal Surgery",
)
_FORM_QUALIFIERS = ("성인", "일반", "공통", "의사", "의사용", "위암", "ERAS",
                    "표준", "본원", "서식", "양식", "Adult", "Common", "Standard", "Template")
_ALLOWED = re.compile(r"[가-힣A-Za-z(\[][가-힣A-Za-z ()\[\]_./-]{0,119}\Z")
_SEPARATORS = re.compile(r"[ ()\[\]_./-]+")
_PAIRS = {")": "(", "]": "["}
# 명시적으로 괄호 안에 적힌 짧은 버전만 찾는다. 일반 숫자, 날짜, 접수번호는 제거하지 않는다.
_VERSION_TAG = r"(?:v|ver|version)\.?\s*[0-9]{1,2}(?:\.[0-9]{1,2}){0,2}"
_VERSION_SUFFIX = re.compile(r"(?:\(\s*" + _VERSION_TAG + r"\s*\)|\[\s*" +
                             _VERSION_TAG + r"\s*\])\Z", re.IGNORECASE | re.ASCII)


def _key(label):
    return _SEPARATORS.sub("", label).lower()


def _label_map():
    mapping = {_key(name): kind for kind, names in _LABELS.items() for name in names}
    for setting in ("INPATIENT", "OUTPATIENT"):
        for visit in ("INITIAL", "PROGRESS", "FOLLOWUP"):
            if visit == "FOLLOWUP" and setting == "INPATIENT":
                continue
            category = setting + "_" + ("PROGRESS" if visit == "FOLLOWUP" else visit)
            for context in _LABELS[setting]:
                for title in _LABELS[visit]:
                    mapping[_key(context + title)] = category
                    mapping[_key(title + context)] = category
    for modifier in (*_DEPARTMENTS, *_FORM_QUALIFIERS):
        mapping.setdefault(_key(modifier), "NEUTRAL")
    return mapping


_KINDS = _label_map()
_MODIFIERS = tuple(sorted({_key(s) for s in (*_DEPARTMENTS, *_FORM_QUALIFIERS)},
                          key=lambda k: (-len(k), k)))


@lru_cache(maxsize=4096)
def _resolve_key(key):
    """양끝의 기지 접사만 제거한다. 서로 다른 유형으로 해석되면 미분류한다."""
    if key in _KINDS:
        return _KINDS[key]
    seen = set()
    # 모든 단계에서 문자열이 짧아지며 허용 길이는 120자이다.
    for modifier in _MODIFIERS:
        if key.startswith(modifier):
            seen.add(_resolve_key(key[len(modifier):]))
        if key.endswith(modifier):
            seen.add(_resolve_key(key[:-len(modifier)]))
    seen.discard(None)
    return next(iter(seen)) if len(seen) == 1 else None


def _known(raw):
    if not isinstance(raw, str) or len(raw) > 120:
        return None, None
    label = raw.strip(" ")
    if not label.isprintable():
        return None, None
    version = _VERSION_SUFFIX.search(label)
    if version:
        label = label[:version.start()].rstrip(" ")
    if _ALLOWED.fullmatch(label) is None:
        return None, None
    brackets = []
    for char in label:
        if char in "([":
            brackets.append(char)
        elif char in _PAIRS:
            if not brackets or brackets.pop() != _PAIRS[char]:
                return None, None
    if brackets:
        return None, None
    kind = _resolve_key(_key(label))
    if kind and version:
        label += " [버전 생략]"
    return (kind, label) if kind else (None, None)


def classify_label(raw):
    """한 열만으로 확정되는 유형과 표시할 수 있는 실제 서식명을 돌려준다."""
    kind, label = _known(raw)
    return (kind, label) if kind in CATEGORIES else None


def recognized_context_label(raw):
    """두 열을 함께 쓰는 경우에 한해 사전에서 검증된 서식 유형을 돌려준다."""
    return _known(raw)[1]


_EXCLUDED = ("간호", "마취", "동의", "교육", "처방", "투약", "안내문", "협진", "퇴원",
             "응급", "체크리스트", "신청서", "의뢰", "미작성", "취소", "nursing", "nurse",
             "anesth", "anaesth", "consent", "education", "prescription", "checklist",
             "discharge", "referral", "consultation", "emergency")
_HINTS = {
    "INPATIENT": ("입원", "병동", "inpatient", "admission", "ward"),
    "OUTPATIENT": ("외래", "outpatient"),
    "INITIAL": ("초진", "신환", "초기진료", "initial", "firstvisit"),
    "PROGRESS": ("경과", "재진", "progress", "followup"),
    "OPERATION": ("수술기록", "수술소견", "수술보고", "operativenote", "operativereport",
                  "operationrecord", "operationnote"),
}


def _veto_hints(value):
    """양식 사전에 없는 보조 분류의 명시적 모순만 감지한다. 양성 판정에는 쓰지 않는다."""
    if not isinstance(value, str):
        return set()
    key = _key(value)
    hints = {tag for tag, names in _HINTS.items() if any(name in key for name in names)}
    if re.search(r"(?<![A-Za-z])IPD(?![A-Za-z])", value, re.IGNORECASE | re.ASCII):
        hints.add("INPATIENT")
    if re.search(r"(?<![A-Za-z])OPD(?![A-Za-z])", value, re.IGNORECASE | re.ASCII):
        hints.add("OUTPATIENT")
    return hints


def _parts(kind):
    if kind in (None, "NEUTRAL"):
        return set()
    return set(kind.split("_")) if kind != "FOLLOWUP" else {"PROGRESS", "FOLLOWUP"}


def _conflicting(parts):
    return ({"INPATIENT", "OUTPATIENT"} <= parts or
            {"INITIAL", "PROGRESS"} <= parts or
            {"INPATIENT", "FOLLOWUP"} <= parts or
            ("OPERATION" in parts and bool(parts.intersection(("INITIAL", "PROGRESS")))))


@lru_cache(maxsize=2048)
def clinical_pair(name, form_type):
    """고정 유형·판정 근거와 폐쇄 사전에서 안전한 양쪽 원래 표기를 반환한다."""
    named, name_label = _known(name)
    typed, type_label = _known(form_type)
    labels = (name_label, type_label)
    parts = _parts(named) | _parts(typed)
    hints = set()
    for raw, kind in ((name, named), (form_type, typed)):
        if kind is None and isinstance(raw, str):
            if len(raw) > 160 or any(not c.isprintable() for c in raw):
                return None, "UNKNOWN_QUALIFIER", *labels
            key = _key(raw)
            if any(token in key for token in _EXCLUDED):
                return None, "EXCLUDED_DOCUMENT_TYPE", *labels
            hints.update(_veto_hints(raw))
    if _conflicting(parts | hints):
        return None, "CONFLICTING_LABELS", *labels
    # 미승인 제목의 서식에는 구체적인 form_type만으로 유형을 부여하지 않는다.
    if named is None and name is not None and not (isinstance(name, str) and not name.strip(" ")):
        return None, "UNKNOWN_QUALIFIER" if parts or hints else "UNRECOGNIZED_PAIR", *labels
    if named in CATEGORIES:
        return named, "FORM_NAME", *labels
    if typed in CATEGORIES:
        return typed, "FORM_TYPE", *labels
    setting = parts.intersection(("INPATIENT", "OUTPATIENT"))
    visit = parts.intersection(("INITIAL", "PROGRESS"))
    if setting and visit:
        return setting.pop() + "_" + visit.pop(), "FORM_NAME_AND_TYPE", *labels
    if visit:
        return None, "MISSING_SETTING", *labels
    if setting:
        return None, "MISSING_VISIT_KIND", *labels
    return None, "UNRECOGNIZED_PAIR", *labels


def classify_form(name, form_type):
    """기존의 (유형, 표시명) 인터페이스를 유지한다."""
    category, _, safe_name, safe_type = clinical_pair(name, form_type)
    if category is None:
        return None
    return category, (safe_name or safe_type)


def accepts_category(name, form_type, category):
    """공식 매핑도 철자에서 이미 분명한 축·다른 기록 유형과 충돌하면 거절한다."""
    if category not in CATEGORIES:
        return False
    existing, reason, _, _ = clinical_pair(name, form_type)
    if existing:
        return existing == category
    if reason in ("EXCLUDED_DOCUMENT_TYPE", "CONFLICTING_LABELS"):
        return False
    parts = _parts(category)
    for raw in (name, form_type):
        kind, _ = _known(raw)
        parts.update(_parts(kind) if kind else _veto_hints(raw))
    return not _conflicting(parts)


_SIGNALS = (
    "수술기록", "수술소견", "입원기록", "입원초", "경과", "초진", "재진", "외래기록",
    "진료기록", "operationnote", "operativenote", "operativereport", "admission",
    "inpatient", "outpatient", "progressnote", "initialvisit", "opnote",
)


def looks_relevant(raw):
    """폐쇄형 사전에 없는 후보가 있는지만 표시한다. 입력 문자열은 돌려주지 않는다."""
    if not isinstance(raw, str):
        return False
    key = _key(raw[:180])
    return any(signal in key for signal in _SIGNALS)
