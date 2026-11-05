"""Stage 3 개발 전용 텍스트 계약. 파일·DB·모델·네트워크에 접근하지 않는다.

기존 2016–2023 개발군과 저장된 inner fold 투영만 입력받는다. 간호일지는
실제 episode 연결과 버전별 작성/수정/서명 시각이 확인된 투영이어야 한다.
아래 코드는 연구 설계와 입력 선별을 구현하며 학습·모델 선택을 실행하지 않는다.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, time, timedelta
from typing import Mapping, Sequence
from zoneinfo import ZoneInfo

from p3_newdb_preparation_v3_1 import Episode, OUTCOME_VERSION, _index, require

HOSPITAL_TIMEZONE = ZoneInfo("Asia/Seoul")
CHANNELS = frozenset({"clinical", "nursing"})
COMPARISONS = ("structured_only", "structured_clinical", "structured_clinical_nursing")


def validate_comparison_plan(plan: Mapping) -> None:
    """비교 대상·결측 처리·시간 기준·선택 범위를 학습 전에 고정한다."""
    required = {
        "outcome_version": OUTCOME_VERSION,
        "development_start": "2016-01-01", "development_end": "2023-12-31",
        "fold_source": "existing_patient_grouped_inner_folds", "n_splits": 5,
        "comparisons": list(COMPARISONS),
        "primary_population": "same_structured_ready_development_episodes_at_same_cutoff",
        "missing_text_policy": "keep_episode_empty_branch_with_branch_availability",
        "secondary_population": "same_episodes_with_both_text_channels_at_cutoff",
        "selection_scope": "development_inner_folds_only",
        "preprocessing_fit_scope": "inner_training_only",
        "time_rule": "max_created_modified_signed_version_available_strictly_before_cutoff",
        "landmark_source": "locked_stage2_actual_update_times",
        "text_snapshot_rule": "signed_version_as_of_cutoff_only",
        "model_selection_metric": "pooled_inner_oof_average_precision_failure",
        "validation_2024_2025_for_selection": False,
        "test_2026_for_selection": False,
        "generate_new_folds": False,
    }
    require(dict(plan.get("comparison", {})) == required, "STAGE3_COMPARISON_PLAN_CHANGED")


@dataclass(frozen=True, repr=False)
class InnerFoldPartition:
    fold: int
    training_keys: tuple[str, ...]
    validation_keys: tuple[str, ...]


def existing_inner_partitions(episodes: Sequence[Episode], locked_folds: Mapping[str, int],
                              held_out_patients: Sequence[str]) -> tuple[InnerFoldPartition, ...]:
    """저장된 fold에 따라 적합/선택 입력을 분리한다. 외부 검증군은 포함할 수 없다."""
    validate_development_folds(episodes, locked_folds, held_out_patients)
    return tuple(InnerFoldPartition(
        fold, tuple(e.key for e in episodes if e.inner_fold != fold),
        tuple(e.key for e in episodes if e.inner_fold == fold),
    ) for fold in range(5))


def _timestamp(value: object) -> bool:
    return isinstance(value, datetime) and value.tzinfo is not None and value.utcoffset() is not None


def validate_development_folds(episodes: Sequence[Episode], locked_folds: Mapping[str, int],
                               held_out_patients: Sequence[str]) -> None:
    """모든 episode를 보존하고 기존 환자별 fold만 검증한다. 새 split은 만들지 않는다."""
    _index(episodes)
    require(bool(episodes), "DEVELOPMENT_EMPTY")
    require(all(e.role == "development" and 2016 <= e.surgery_date.year <= 2023
                and e.eligible and e.canonical_label is not None for e in episodes),
            "DEVELOPMENT_COHORT_REQUIRED")
    patients = {e.patient for e in episodes}
    require(not patients.intersection(held_out_patients), "HELD_OUT_PATIENT_OVERLAP")
    require(set(locked_folds) == patients, "LOCKED_FOLD_PATIENT_SET_MISMATCH")
    require(all(type(f) is int and 0 <= f < 5 for f in locked_folds.values())
            and set(locked_folds.values()) == set(range(5)), "LOCKED_INNER_FOLDS_INCOMPLETE")
    require(all(type(e.inner_fold) is int and e.inner_fold == locked_folds[e.patient] for e in episodes),
            "PATIENT_FOLD_CHANGED")


@dataclass(frozen=True, repr=False)
class NoteVersion:
    patient: str
    episode_key: str
    document_id: str
    version_id: str
    channel: str
    text: str
    created_at: datetime | None
    modified_at: datetime | None
    signed_at: datetime | None
    version_available_at: datetime | None
    exact_episode_link_verified: bool
    timestamps_verified: bool
    signature_matches_version: bool


@dataclass(frozen=True, repr=False)
class LandmarkInput:
    """일반 repr에 키·날짜·원문을 포함하지 않는 내부 모델 입력."""
    episode_key: str
    inner_fold: int
    cutoff: datetime
    clinical: tuple[str, ...]
    nursing: tuple[str, ...]

    @property
    def clinical_available(self) -> bool:
        return bool(self.clinical)

    @property
    def nursing_available(self) -> bool:
        return bool(self.nursing)


def available_notes_at(episode: Episode, cutoff: datetime,
                       notes: Sequence[NoteVersion]) -> tuple[NoteVersion, ...]:
    """마감 시각 미만에서 이용 가능했던 문서의 최신 버전만 선택한다.

    사후 수정된 현재 원문에 과거 작성일만 붙여서 쓰지 않는다. 과거 버전이
    없으면 해당 시점에는 제외한다. 누락 시각을 자정/POD로 추정하지 않는다.
    """
    require(episode.role == "development" and 2016 <= episode.surgery_date.year <= 2023,
            "TEXT_DEVELOPMENT_ONLY")
    require(_timestamp(cutoff), "TIMEZONE_AWARE_CUTOFF_REQUIRED")
    require(episode.surgery_group in {"DG_PPG", "TG_PG"}, "SURGERY_GROUP_INVALID")
    start = datetime.combine(episode.surgery_date, time(), tzinfo=HOSPITAL_TIMEZONE)
    last_pod = 4 if episode.surgery_group == "DG_PPG" else 6
    require(start < cutoff <= start + timedelta(days=last_pod + 1), "LANDMARK_OUTSIDE_LOCKED_HORIZON")
    seen: set[tuple[str, str, str]] = set()
    identities: dict[str, tuple[str, str]] = {}
    eligible: dict[str, list[tuple[datetime, NoteVersion]]] = {}
    for note in notes:
        require(isinstance(note, NoteVersion), "NOTE_VERSION_PROJECTION_REQUIRED")
        require(note.channel in CHANNELS and isinstance(note.text, str), "NOTE_CHANNEL_OR_TEXT_INVALID")
        require(bool(note.document_id) and isinstance(note.document_id, str)
                and bool(note.version_id) and isinstance(note.version_id, str), "NOTE_VERSION_ID_REQUIRED")
        # 승인된 episode 연결 이외에 환자번호나 POD만으로 추정하는 fallback은 없다.
        require(note.exact_episode_link_verified is True, "NOTE_EPISODE_LINK_UNVERIFIED")
        require(note.patient == episode.patient and note.episode_key == episode.key,
                "NOTE_EPISODE_MISMATCH")
        identity = (note.episode_key, note.channel)
        require(identities.setdefault(note.document_id, identity) == identity, "NOTE_DOCUMENT_ID_AMBIGUOUS")
        token = (note.document_id, note.version_id, note.channel)
        require(token not in seen, "DUPLICATE_NOTE_VERSION")
        seen.add(token)
        if note.timestamps_verified is not True or note.signature_matches_version is not True:
            continue
        stamps = (note.created_at, note.modified_at, note.signed_at, note.version_available_at)
        if not all(_timestamp(t) for t in stamps):
            continue
        if any(t < note.created_at for t in stamps[1:]):
            continue
        available_at = max(stamps)
        # 기록 수정 후 재서명되지 않은 현재 버전은 이용 가능한 확정 원문으로 보지 않는다.
        if note.signed_at < note.modified_at or available_at >= cutoff:
            continue
        eligible.setdefault(note.document_id, []).append((available_at, note))
    selected = []
    for versions in eligible.values():
        latest = max(t for t, _ in versions)
        winners = [n for t, n in versions if t == latest]
        require(len(winners) == 1, "NOTE_VERSION_TIME_AMBIGUOUS")
        selected.append((latest, winners[0]))
    selected.sort(key=lambda pair: (pair[0], pair[1].document_id))
    return tuple(note for _, note in selected)


def build_common_landmark_inputs(
    episodes: Sequence[Episode], locked_folds: Mapping[str, int],
    held_out_patients: Sequence[str], cutoffs: Mapping[str, datetime],
    notes: Sequence[NoteVersion],
) -> tuple[LandmarkInput, ...]:
    """세 모델에 동일한 episode·시점·fold를 제공한다. 텍스트 결측은 탈락 기준이 아니다."""
    validate_development_folds(episodes, locked_folds, held_out_patients)
    index = _index(episodes)
    require(set(cutoffs) == set(index), "COMMON_LANDMARK_COHORT_MISMATCH")
    grouped: dict[str, list[NoteVersion]] = {key: [] for key in index}
    for note in notes:
        require(isinstance(note, NoteVersion), "NOTE_VERSION_PROJECTION_REQUIRED")
        require(note.episode_key in grouped, "NOTE_OUTSIDE_DEVELOPMENT_COHORT")
        grouped[note.episode_key].append(note)
    result = []
    for episode in episodes:
        selected = available_notes_at(episode, cutoffs[episode.key], grouped[episode.key])
        # 빈 최신 버전은 과거 텍스트로 되돌리지 않고 결측 branch로 처리한다.
        clinical = tuple(n.text for n in selected if n.channel == "clinical" and n.text.strip())
        nursing = tuple(n.text for n in selected if n.channel == "nursing" and n.text.strip())
        result.append(LandmarkInput(episode.key, locked_folds[episode.patient],
                                    cutoffs[episode.key], clinical, nursing))
    return tuple(result)


def model_text_inputs(row: LandmarkInput, comparison: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """입력 ablation만 분기한다. 임베딩·모델 학습과 원문 출력은 수행하지 않는다."""
    require(comparison in COMPARISONS, "COMPARISON_NOT_LOCKED")
    if comparison == "structured_only":
        return (), ()
    if comparison == "structured_clinical":
        return row.clinical, ()
    return row.clinical, row.nursing


def common_text_available_subset(rows: Sequence[LandmarkInput]) -> tuple[LandmarkInput, ...]:
    """보조 비교는 해당 시점에 두 텍스트가 모두 존재하는 동일 subset으로 제한한다."""
    return tuple(row for row in rows if row.clinical_available and row.nursing_available)
