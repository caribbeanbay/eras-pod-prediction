"""원내 문서와 POD 입력 사이의 공통 경로. 원문·키·문서 ID를 직렬화해 저장하지 않는다."""
from collections import OrderedDict
from copy import copy
from hashlib import sha256
import json

from records import FAMILY_LABELS, form_days

NURSING = "NURSING"
MODES = ("nursing", "physician", "both")
RECORD_TYPES = (NURSING, *FAMILY_LABELS)


def combine_days(nursing, physician):
    return tuple("\n\n".join(part for part in pair if part) for pair in zip(nursing, physician, strict=True))


class _PODTexts:
    """기존 DailyNoteTokenizer가 episode 단위로 요청할 때 문서를 선택하고 그 뒤에 조립한다."""

    def __init__(self, nursing_days, documents, omit):
        self.nursing_days = nursing_days
        self.documents = documents
        self.omit = omit

    def __len__(self):
        return len(self.documents)

    def __getitem__(self, index):
        nursing = self.nursing_days[index]
        docs = self.documents[index]
        return combine_days(nursing, form_days(docs, self.omit)) if docs else nursing


class DocumentInputs:
    def __init__(self, episodes, nursing_rows, documents, tokenizer, *, max_length=512, cache_episodes=128):
        keys = [e.key for e in episodes]
        if len(keys) != len(documents) or set(keys) != set(documents):
            raise ValueError("DOCUMENT_EPISODE_SET_CHANGED")
        self.episodes = episodes
        self.nursing_rows = nursing_rows  # NursingRecordedNote 한 행의 원래 작성 시각·본문을 그대로 유지
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.cache_episodes = cache_episodes
        self.documents = tuple(documents[key] for key in keys)
        self._nursing_views = {}

    def digest(self):
        # 이전 평가와 문서 경계·원래 항목까지 대조한다. 간호 원천과 순서는 기존 input_signature가 결속한다.
        digest = sha256()
        for episode in self.documents:
            digest.update(len(episode).to_bytes(8, "big"))
            for doc in episode:
                raw = json.dumps([doc.family, doc.form_code, doc.form_name, doc.form_type, doc.relative_day,
                                  doc.source_document_id, doc.fields], ensure_ascii=False,
                                 separators=(",", ":")).encode("utf-8")
                digest.update(len(raw).to_bytes(8, "big"))
                digest.update(raw)
        return digest.hexdigest()

    def _nursing_view(self, omit_nursing):
        from p3_stage3_pod_text import DailyNoteTokenizer

        if omit_nursing not in self._nursing_views:
            rows = () if omit_nursing else self.nursing_rows
            self._nursing_views[omit_nursing] = DailyNoteTokenizer(
                self.episodes, rows, self.tokenizer, max_length=self.max_length, cache_episodes=self.cache_episodes)
        return self._nursing_views[omit_nursing]

    def token_provider(self, omit=None, *, mode="both", lazy=False):
        if omit is not None and omit not in RECORD_TYPES:
            raise ValueError("UNKNOWN_RECORD_TYPE")
        if mode not in MODES:
            raise ValueError("UNKNOWN_INPUT_MODE")
        base = self._nursing_view(mode == "physician" or omit == NURSING)
        if mode == "nursing":
            return base
        provider = copy(base)
        provider._cache = OrderedDict()  # 전체/각 마스크 간 청크나 availability가 섞이지 않는다.
        days = _PODTexts(base._daily_texts, self.documents, omit)
        # 여러 epoch에서 쓰는 전체 입력만 한 번 조립한다. XAI는 한 배치씩 읽는다.
        provider._daily_texts = days if lazy or omit is not None else tuple(days)
        provider.form_present = tuple(any(doc.family != omit for doc in docs) for docs in self.documents)
        return provider

    def source_audit(self, index, provider, *, linked_fields=None, retained_fields=None):
        """결합 텍스트의 본문 문자 구간과 실제 KLUE 청크의 payload token ID를 대조한다."""
        nursing = self._nursing_view(False)._daily_texts[index]
        by_day = [[] for _ in range(7)]
        for doc in self.documents[index]:
            by_day[max(0, doc.relative_day)].append(doc)
        chunks = provider._episode_chunks(index)
        actual_days = provider._daily_texts[index]
        for pod, docs in enumerate(by_day):
            parts, spans = [], []
            offset = 0
            if nursing[pod]:
                parts.append(nursing[pod])
                offset = len(nursing[pod])
                spans.append((0, offset, NURSING, None))
            for doc in docs:
                fields = []
                block = doc.render(body_spans=fields)
                offset += 2 if parts else 0
                for (a, b), field in zip(fields, doc.fields, strict=True):
                    key = (doc.form_code, doc.form_name, doc.form_type, field.name)
                    spans.append((offset + a, offset + b, doc.family, key))
                    if linked_fields is not None:
                        linked_fields.add(key)
                parts.append(block)
                offset += len(block)
            text = "\n\n".join(parts)
            if text != actual_days[pod]:
                raise ValueError("AUDIT_TEXT_DIFFERS_FROM_MODEL")
            linked = {source for _, _, source, _ in spans}
            remaining = set()
            if text:
                encoding = self.tokenizer(text, add_special_tokens=False, truncation=False,
                                          return_offsets_mapping=True, verbose=False)
                actual = [int(t) for chunk in chunks[pod] for t in chunk[1:-1]]
                if actual != list(encoding["input_ids"]):
                    raise ValueError("AUDIT_TOKEN_TAIL_CHANGED")
                j = 0
                for (left, right), _ in zip(encoding["offset_mapping"], actual, strict=True):
                    while j < len(spans) and spans[j][1] <= left:
                        j += 1
                    k = j
                    while k < len(spans) and spans[k][0] < right:
                        a, b, source, field_key = spans[k]
                        if text[max(a, left):min(b, right)].strip():
                            remaining.add(source)
                            if retained_fields is not None and field_key is not None:
                                retained_fields.add(field_key)
                        k += 1
            yield linked, remaining, len(chunks[pod]), sum(len(c)-2 for c in chunks[pod])

    def presence(self, provider=None):
        import numpy as np

        flags = {family: np.zeros((len(self.episodes), 7), dtype=bool) for family in RECORD_TYPES}
        provider = self.token_provider() if provider is None else provider
        for i in range(len(self.episodes)):
            for pod, (_, retained, _, _) in enumerate(self.source_audit(i, provider)):
                for family in retained:
                    flags[family][i, pod] = True
        return {family: np.logical_or.accumulate(days, axis=1) for family, days in flags.items()}


def klue_input_scope(provider):
    payload = chunks = longest = 0
    for i in range(len(provider._daily_texts)):
        for day in provider._episode_chunks(i):
            length = sum(len(chunk)-2 for chunk in day)
            payload += length
            chunks += len(day)
            longest = max(longest, length)
    return {"model":"klue/bert-base", "chunk_limit":provider.max_length, "payload_tokens":payload,
            "chunks":chunks, "max_day_tokens":longest, "truncation":False}
