"""C 전용 조립기. 원래 작성 시각으로 정렬된 필드와 A의 일별 간호 문자열을 받는다."""
from collections import OrderedDict
from copy import copy

from documents import combine_days
from records import FAMILY_LABELS


def physician_text(doc):
    family = FAMILY_LABELS[doc.family]
    when = f"수술 전 {-doc.relative_day}일" if doc.relative_day < 0 else f"POD{doc.relative_day}"
    form = doc.form_code if doc.form_name == family else f"{doc.form_code} · {doc.form_name}"
    title = [family, when, form]
    departments = {field.department for field in doc.fields}
    if len(departments) == 1 and doc.fields[0].department:
        title.append(doc.fields[0].department)
    lines = ["[" + " | ".join(title) + "]"]
    previous = None
    for field in doc.fields:
        if len(departments) > 1 and field.department != previous:
            lines.append(f"[{field.department or '진료과 미상'}]")
        previous = field.department
        lines.append(field.render())
    return "\n".join(lines)


def c_provider(documents):
    nursing = documents.token_provider(mode="nursing")
    provider = copy(nursing)
    provider._cache = OrderedDict()
    combined = []
    for days, forms in zip(nursing._daily_texts, documents.documents, strict=True):
        if not forms:
            combined.append(days)
            continue
        physician = [[] for _ in days]
        for doc in forms:
            physician[max(0, doc.relative_day)].append(physician_text(doc))
        combined.append(combine_days(days, ("\n\n".join(group) for group in physician)))
    provider._daily_texts = tuple(combined)
    return provider
