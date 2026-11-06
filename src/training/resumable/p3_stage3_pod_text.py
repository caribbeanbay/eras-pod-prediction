"""POD 당일 간호일지의 손실 없는 토큰 청크. 파일·DB·모델 IO가 없다.

환자번호＋수술일 episode에 이미 연결된 NursingRecordedNote만 받는다.
입퇴원 기간 중 POD 당일의 기록만 시간순으로 연결하고 수술 전 기록은
사용하지 않는다. 이전 POD의 표현을 기억하는 것은 상위 causal Transformer의
역할이며 이 모듈은 이전 날짜 원문을 다음 POD에 다시 넣지 않는다.

512는 BERT의 한 청크 길이이며 한 POD 전체 길이 제한이 아니다. 원문 토큰을
전부 비중첩 청크로 분할하고 청크 수를 제한하지 않는다. 반환 Tensor는 CPU에
있으며 학습기는 필요한 청크를 GPU 미니배치로 인코딩할 수 있다.
"""
from __future__ import annotations

from collections import OrderedDict
from datetime import date, datetime, time, timedelta
from numbers import Integral
from typing import Any, Mapping, Sequence, TYPE_CHECKING

import numpy as np

from p3_newdb_preparation_v3_1 import episode_key, require
from p3_stage3_nursing_note_source import HOSPITAL_TIMEZONE, NursingRecordedNote

if TYPE_CHECKING:
    import torch
    from p3_stage3_nursing_note_source import SurgicalEpisode


POD_COUNT = 7
DAILY_TEXT_POLICY = {
    "snapshot": "same_pod_calendar_day_only",
    "time_rule": "recorded_at_strictly_before_end_of_pod",
    "admission_window": "recorded_admission_and_discharge_dates_inclusive",
    "preoperative_notes": "excluded_pod_before_zero",
    "group_last_pod": {"DG_PPG": 4, "TG_PG": 6},
    "long_text": "all_tokens_nonoverlapping_chunks_no_chunk_count_cap",
    "record_order": "recorded_at_then_text",
    "duplicate_rows": "preserved",
    "version_availability": "recorded_at_only_no_version_history_available",
}


def diagnose_daily_note_input(
    episodes: Sequence[SurgicalEpisode], notes: Sequence[NursingRecordedNote],
) -> dict:
    """토큰화 전의 기존 필터 단계를 메모리 입력만으로 집계한다.

    모델/tokenizer를 만들거나 DB·파일을 읽지 않는다. 환자번호, 날짜, 원문,
    episode별 정보는 반환하지 않는다. reason_counts는 기존 순서에서 처음
    탈락한 이유를 배타적으로 센다. 중복 기록은 원래와 같이 각각 한 행으로
    세며, 한 환자의 다른 수술은 별도 episode다. 여기서는 토큰화하지 않으므로
    nonempty 원문이 실제 토큰으로 변환되는지는 후속 검사에서 확인해야 한다.
    """
    windows = {}
    group_totals = {"DG_PPG": 0, "TG_PG": 0}
    for index, episode in enumerate(episodes):
        require(all(hasattr(episode, name) for name in
                    ("patient", "key", "surgery_date", "surgery_group",
                     "admission_date", "discharge_date")),
                "DAILY_EPISODE_PROJECTION_REQUIRED")
        require(type(episode.surgery_date) is date
                and type(episode.admission_date) is date
                and type(episode.discharge_date) is date,
                "DAILY_EPISODE_DATES_REQUIRED")
        require(episode.key == episode_key(episode.patient, episode.surgery_date),
                "DAILY_EPISODE_KEY_MISMATCH")
        require(episode.key not in windows, "DUPLICATE_EPISODE_KEY")
        require(episode.surgery_group in group_totals, "DAILY_SURGERY_GROUP_INVALID")
        require(episode.admission_date <= episode.discharge_date
                and episode.surgery_date <= episode.discharge_date,
                "ADMISSION_SURGERY_DISCHARGE_ORDER_INVALID")
        admission = datetime.combine(episode.admission_date, time(), tzinfo=HOSPITAL_TIMEZONE)
        discharge_end = (datetime.combine(episode.discharge_date, time(), tzinfo=HOSPITAL_TIMEZONE)
                         + timedelta(days=1))
        surgery_start = datetime.combine(episode.surgery_date, time(), tzinfo=HOSPITAL_TIMEZONE)
        last_pod = DAILY_TEXT_POLICY["group_last_pod"][episode.surgery_group]
        windows[episode.key] = (index, episode.patient, episode.surgery_group,
                                surgery_start, admission, discharge_end, last_pod)
        group_totals[episode.surgery_group] += 1

    reasons = {name: 0 for name in (
        "OUTSIDE_ADMISSION_WINDOW", "BEFORE_SURGERY", "AFTER_GROUP_LAST_POD",
        "EMPTY_TEXT", "ELIGIBLE",
    )}
    stages = {name: 0 for name in (
        "episode_linked_rows", "within_admission_rows", "within_model_pod_rows",
        "nonempty_eligible_rows",
    )}
    eligible_episodes: set[int] = set()
    per_pod_episodes = {(group, pod): set() for group, cutoff in
                        DAILY_TEXT_POLICY["group_last_pod"].items() for pod in range(cutoff + 1)}
    per_pod_rows = {key: 0 for key in per_pod_episodes}
    for note in notes:
        require(isinstance(note, NursingRecordedNote), "DAILY_RECORDED_NOTE_REQUIRED")
        require(note.episode_key in windows, "NOTE_OUTSIDE_DEVELOPMENT_COHORT")
        index, patient, group, surgery_start, admission, discharge_end, last_pod = windows[note.episode_key]
        require(note.patient == patient, "NOTE_EPISODE_MISMATCH")
        require(isinstance(note.recorded_at, datetime)
                and note.recorded_at.utcoffset() is not None,
                "TIMEZONE_AWARE_NOTE_REQUIRED")
        require(isinstance(note.text, str), "DAILY_NOTE_TEXT_INVALID")
        stages["episode_linked_rows"] += 1
        recorded = note.recorded_at.astimezone(HOSPITAL_TIMEZONE)
        if not admission <= recorded < discharge_end:
            reasons["OUTSIDE_ADMISSION_WINDOW"] += 1
            continue
        stages["within_admission_rows"] += 1
        pod = (recorded.date() - surgery_start.date()).days
        if pod < 0:
            reasons["BEFORE_SURGERY"] += 1
            continue
        if pod > last_pod:
            reasons["AFTER_GROUP_LAST_POD"] += 1
            continue
        stages["within_model_pod_rows"] += 1
        if not note.text.strip():
            reasons["EMPTY_TEXT"] += 1
            continue
        day_start = surgery_start + timedelta(days=pod)
        require(day_start <= recorded < day_start + timedelta(days=1),
                "DAILY_NOTE_POD_BOUNDARY_INVALID")
        stages["nonempty_eligible_rows"] += 1
        reasons["ELIGIBLE"] += 1
        eligible_episodes.add(index)
        per_pod_episodes[(group, pod)].add(index)
        per_pod_rows[(group, pod)] += 1

    return {
        "scope": "provided_episode_linked_notes_before_tokenization",
        "total_episodes": len(episodes),
        "total_note_rows": stages["episode_linked_rows"],
        "eligible_pod_note_rows": stages["nonempty_eligible_rows"],
        "episodes_with_eligible_pod_text": len(eligible_episodes),
        "episodes_without_eligible_pod_text": len(episodes) - len(eligible_episodes),
        "stage_counts": stages,
        "reason_counts": reasons,
        "reason_count_rule": "first_exclusion_in_existing_filter_order",
        "group_pod_coverage": [
            {"group": group, "pod": pod, "episodes": group_totals[group],
             "episodes_with_text": len(per_pod_episodes[(group, pod)]),
             "episodes_without_text": group_totals[group] - len(per_pod_episodes[(group, pod)]),
             "eligible_note_rows": per_pod_rows[(group, pod)]}
            for group, pod in per_pod_episodes
        ],
    }


class DailyNoteTokenizer:
    """합성 입력 또는 연구자가 적재한 메모리 입력만 처리하는 callable.

    indices는 episodes의 전역 위치이고 반환 episode_index는 현재 배치의
    지역 위치다. 같은 환자의 서로 다른 수술 episode는 별도로 유지한다.
    텍스트가 없는 episode도 availability의 한 행으로 유지한다.
    LRU는 최대로 보관하는 episode 수만 제한하며 입력 내용은 자르지 않는다.
    캐시 토큰은 Python 정수별 객체 대신 연속 int32 배열로 보관한다. 큰
    토큰 ID에는 int64를 사용하며 반환 input_ids는 기존과 같은 torch.long이다.
    """

    def __init__(
        self, episodes: Sequence[SurgicalEpisode], notes: Sequence[NursingRecordedNote],
        tokenizer: Any, *, max_length: int = 512, cache_episodes: int = 128,
    ) -> None:
        require(type(max_length) is int and 4 <= max_length <= 512,
                "DAILY_TOKEN_LENGTH_INVALID")
        require(type(cache_episodes) is int and cache_episodes >= 0,
                "DAILY_CACHE_SIZE_INVALID")
        require(isinstance(getattr(tokenizer, "pad_token_id", None), Integral)
                and not isinstance(tokenizer.pad_token_id, bool)
                and tokenizer.pad_token_id >= 0, "DAILY_PAD_TOKEN_REQUIRED")
        # 고정 KLUE-BERT 단일 문서 계약: [CLS] + 원문 청크 + [SEP].
        # 일부 tokenizer backend는 build_inputs_with_special_tokens를 제공하지
        # 않으므로 그 helper에 의존하지 않는다. 원문 토큰은 모두 보존한다.
        special_ids = (getattr(tokenizer, "cls_token_id", None),
                       getattr(tokenizer, "sep_token_id", None))
        require(all(isinstance(value, Integral) and not isinstance(value, bool)
                    and value >= 0 for value in special_ids),
                "DAILY_BERT_SPECIAL_TOKENS_REQUIRED")
        require(special_ids[0] != special_ids[1]
                and all(value != tokenizer.pad_token_id for value in special_ids),
                "DAILY_BERT_SPECIAL_TOKEN_LAYOUT_INVALID")
        self.max_length = max_length
        self.cache_episodes = cache_episodes
        self.tokenizer = tokenizer
        self._cls_token_id, self._sep_token_id = map(int, special_ids)
        self._special_count = 2
        self._payload_length = max_length - self._special_count
        self._cache: OrderedDict[int, tuple] = OrderedDict()
        self._episode_count = len(episodes)

        index_by_key: dict[str, int] = {}
        windows: list[tuple[str, datetime, datetime, datetime, int]] = []
        for index, episode in enumerate(episodes):
            require(all(hasattr(episode, field) for field in
                        ("patient", "key", "surgery_date", "surgery_group",
                         "admission_date", "discharge_date")),
                    "DAILY_EPISODE_PROJECTION_REQUIRED")
            require(type(episode.surgery_date) is date
                    and type(episode.admission_date) is date
                    and type(episode.discharge_date) is date,
                    "DAILY_EPISODE_DATES_REQUIRED")
            require(episode.key == episode_key(episode.patient, episode.surgery_date),
                    "DAILY_EPISODE_KEY_MISMATCH")
            require(episode.key not in index_by_key, "DUPLICATE_EPISODE_KEY")
            require(episode.surgery_group in ("DG_PPG", "TG_PG"),
                    "DAILY_SURGERY_GROUP_INVALID")
            require(episode.admission_date <= episode.discharge_date
                    and episode.surgery_date <= episode.discharge_date,
                    "ADMISSION_SURGERY_DISCHARGE_ORDER_INVALID")
            index_by_key[episode.key] = index
            admission = datetime.combine(episode.admission_date, time(), tzinfo=HOSPITAL_TIMEZONE)
            discharge_end = datetime.combine(episode.discharge_date, time(), tzinfo=HOSPITAL_TIMEZONE)
            discharge_end += timedelta(days=1)
            surgery_start = datetime.combine(episode.surgery_date, time(), tzinfo=HOSPITAL_TIMEZONE)
            last_pod = 4 if episode.surgery_group == "DG_PPG" else 6
            windows.append((episode.patient, surgery_start, admission, discharge_end, last_pod))

        grouped: list[list[list[tuple[datetime, str]]]] = [
            [[] for _ in range(POD_COUNT)] for _ in episodes
        ]
        for note in notes:
            require(isinstance(note, NursingRecordedNote), "DAILY_RECORDED_NOTE_REQUIRED")
            require(note.episode_key in index_by_key, "NOTE_OUTSIDE_DEVELOPMENT_COHORT")
            index = index_by_key[note.episode_key]
            patient, surgery_start, admission, discharge_end, last_pod = windows[index]
            require(note.patient == patient, "NOTE_EPISODE_MISMATCH")
            require(isinstance(note.recorded_at, datetime)
                    and note.recorded_at.utcoffset() is not None,
                    "TIMEZONE_AWARE_NOTE_REQUIRED")
            require(isinstance(note.text, str), "DAILY_NOTE_TEXT_INVALID")
            recorded = note.recorded_at.astimezone(HOSPITAL_TIMEZONE)
            # 입원일이 수술 후이면 그 전 POD는 빈 입력으로 남는다. episode는 유지한다.
            if not admission <= recorded < discharge_end:
                continue
            pod = (recorded.date() - surgery_start.date()).days
            if not 0 <= pod <= last_pod or not note.text.strip():
                continue
            day_start = surgery_start + timedelta(days=pod)
            require(day_start <= recorded < day_start + timedelta(days=1),
                    "DAILY_NOTE_POD_BOUNDARY_INVALID")
            grouped[index][pod].append((recorded, note.text))

        # 완전히 같은 시각·원문인 행도 삭제하지 않는다. 메타데이터나 원문 변경 없음.
        self._daily_texts = tuple(
            tuple("\n\n".join(text for _, text in sorted(day, key=lambda row: (row[0], row[1])))
                  for day in episode_days)
            for episode_days in grouped
        )

    def _episode_chunks(self, index: int) -> tuple:
        if index in self._cache:
            self._cache.move_to_end(index)
            return self._cache[index]
        days = []
        for text in self._daily_texts[index]:
            if not text:
                days.append(())
                continue
            # 아직 분할 전인 전체 토큰화 단계다. BERT에는 아래 512 이하 청크만
            # 전달하므로 이 호출의 원문 길이 안내만 끄고 전역 경고는 건드리지 않는다.
            encoded = self.tokenizer(text, add_special_tokens=False, truncation=False,
                                     return_attention_mask=False, return_token_type_ids=False,
                                     verbose=False)
            require(isinstance(encoded, Mapping) and "input_ids" in encoded,
                    "DAILY_TOKENIZER_OUTPUT_INVALID")
            tokens = encoded["input_ids"]
            require(isinstance(tokens, (list, tuple))
                    and all(isinstance(token, Integral) and not isinstance(token, bool)
                            and token >= 0 for token in tokens), "DAILY_TOKEN_IDS_INVALID")
            chunks = []
            for offset in range(0, len(tokens), self._payload_length):
                payload = [int(token) for token in tokens[offset:offset + self._payload_length]]
                chunk = [self._cls_token_id, *payload, self._sep_token_id]
                require(isinstance(chunk, (list, tuple))
                        and len(chunk) == len(payload) + self._special_count
                        and len(chunk) <= self.max_length
                        and all(isinstance(token, Integral) and not isinstance(token, bool)
                                and token >= 0 for token in chunk),
                        "DAILY_SPECIAL_TOKEN_LAYOUT_INVALID")
                # 전체 episode 캐시를 켜도 토큰마다 Python 정수 객체를 계속
                # 보관하지 않도록 압축한다. 원래 토큰 값과 순서는 그대로다.
                # KLUE vocab은 int32 범위지만 합성/custom 입력의 큰 ID도 보존한다.
                dtype = np.int32 if max(chunk) <= np.iinfo(np.int32).max else np.int64
                chunks.append(np.asarray(chunk, dtype=dtype))
            days.append(tuple(chunks))
        result = tuple(days)
        if self.cache_episodes:
            self._cache[index] = result
            self._cache.move_to_end(index)
            while len(self._cache) > self.cache_episodes:
                self._cache.popitem(last=False)
        return result

    def __call__(self, indices: np.ndarray) -> dict[str, torch.Tensor]:
        """가변 C개 청크와 B개 episode의 존재 여부를 CPU Tensor로 반환한다.

        input_ids/attention_mask: [C,L], episode_index/pod_index/chunk_index: [C],
        availability: [B,7]. C=0이어도 B개 대상과 고정 7-POD 축은 보존된다.
        """
        import torch

        indices = np.asarray(indices)
        require(indices.ndim == 1 and indices.dtype.kind in "iu",
                "DAILY_BATCH_INDICES_INVALID")
        require(bool(np.all((indices >= 0) & (indices < self._episode_count))),
                "DAILY_BATCH_INDEX_OUT_OF_RANGE")
        rows: list[np.ndarray] = []
        episode_indices: list[int] = []
        pod_indices: list[int] = []
        chunk_indices: list[int] = []
        availability = torch.zeros((len(indices), POD_COUNT), dtype=torch.bool)
        for batch_index, global_index in enumerate(indices):
            for pod, chunks in enumerate(self._episode_chunks(int(global_index))):
                availability[batch_index, pod] = bool(chunks)
                for chunk_index, chunk in enumerate(chunks):
                    rows.append(chunk)
                    episode_indices.append(batch_index)
                    pod_indices.append(pod)
                    chunk_indices.append(chunk_index)
        ids = torch.full((len(rows), self.max_length), int(self.tokenizer.pad_token_id),
                         dtype=torch.long)
        mask = torch.zeros_like(ids)
        for index, row in enumerate(rows):
            ids[index, :len(row)] = torch.from_numpy(row)
            mask[index, :len(row)] = 1
        return {
            "input_ids": ids,
            "attention_mask": mask,
            "episode_index": torch.tensor(episode_indices, dtype=torch.long),
            "pod_index": torch.tensor(pod_indices, dtype=torch.long),
            "chunk_index": torch.tensor(chunk_indices, dtype=torch.long),
            "availability": availability,
        }
