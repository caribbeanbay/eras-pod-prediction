"""Stage3 Train 개발 연결부. 실제 파일 로더는 검토된 adapter로만 주입한다.

import 또는 --help는 DB/CSV/모델을 읽지 않는다. run_development는 연구자 실행용.
Codex 로컬 검사는 합성 TrainingInput과 가짜 encoder만 사용한다.
"""
from __future__ import annotations

import argparse
import csv
import importlib
import json
import re
import sys
import tomllib
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from p3_newdb_preparation_v3_1 import Episode, PreparationBlocked, OUTCOME_VERSION, episode_key, require
from p3_stage3_text_contract_v3_1 import (
    COMPARISONS, HOSPITAL_TIMEZONE, NoteVersion, available_notes_at, existing_inner_partitions,
    validate_comparison_plan,
)

FIRST_NURSING_COMPARISONS = ("structured_only", "structured_nursing")


@dataclass(frozen=True, repr=False)
class TrainingEpisode:
    """기존 Train canonical 결과의 투영. 이미 확정된 outcome을 재판정하지 않는다."""
    patient: str
    surgery_date: date
    surgery_group: str
    canonical_label: int
    inner_fold: int
    admission_date: date | None = None
    discharge_date: date | None = None
    role: str = "development"
    eligible: bool = True
    outcome_version: str = OUTCOME_VERSION

    @property
    def key(self) -> str:
        return episode_key(self.patient, self.surgery_date)


def validate_training_identity(inputs) -> None:
    """기존 환자별 fold를 그대로 검사하며 새로운 분할/관찰완결 조건은 만들지 않는다."""
    rows = inputs.episodes
    require(bool(rows), "DEVELOPMENT_EMPTY")
    require(all(isinstance(e, (Episode, TrainingEpisode)) for e in rows), "TRAIN_EPISODE_REQUIRED")
    require(all(e.role == "development" and e.eligible and 2016 <= e.surgery_date.year <= 2023
                and e.outcome_version == OUTCOME_VERSION and type(e.canonical_label) is int
                and e.canonical_label in (0, 1) and e.surgery_group in ("DG_PPG", "TG_PG")
                for e in rows), "DEVELOPMENT_COHORT_REQUIRED")
    require(len({e.key for e in rows}) == len(rows), "DUPLICATE_EPISODE_KEY")
    patients = {e.patient for e in rows}
    require(not patients.intersection(inputs.held_out_patients), "HELD_OUT_PATIENT_OVERLAP")
    require(set(inputs.locked_folds) == patients, "LOCKED_FOLD_PATIENT_SET_MISMATCH")
    require(set(inputs.locked_folds.values()) == set(range(5)) and
            all(type(v) is int for v in inputs.locked_folds.values()), "LOCKED_INNER_FOLDS_INCOMPLETE")
    require(all(type(e.inner_fold) is int and e.inner_fold == inputs.locked_folds[e.patient]
                for e in rows), "PATIENT_FOLD_CHANGED")


def validate_development_plan(config: dict) -> tuple[str, ...]:
    """첫 간호일지 모델은 사용자 제공 schema에 맞는 작성시각 계약을 명시한다."""
    if config.get("input_policy", {}).get("name") != "nursing_note_recorded_at_v1":
        validate_comparison_plan(config)
        return COMPARISONS
    comparison = config.get("comparison", {})
    require(comparison.get("comparisons") == list(FIRST_NURSING_COMPARISONS), "COMPARISON_INVALID")
    expected = {
        "time_rule": "recorded_at_strictly_before_end_of_pod",
        "landmark_source": "locked_stage2_end_of_pod_daily_policy",
        "text_snapshot_rule": "recorded_rows_no_version_history_available",
        "secondary_population": "same_episodes_with_nursing_at_cutoff",
    }
    require(all(comparison.get(k) == v for k, v in expected.items()), "NURSING_TIME_POLICY_CHANGED")
    # 공통 outcome/환자분할/선택 범위는 기존 계약의 검사 함수를 재사용한다.
    original = dict(comparison)
    original.update(comparisons=list(COMPARISONS),
                    time_rule="max_created_modified_signed_version_available_strictly_before_cutoff",
                    landmark_source="locked_stage2_actual_update_times",
                    text_snapshot_rule="signed_version_as_of_cutoff_only",
                    secondary_population="same_episodes_with_both_text_channels_at_cutoff")
    validate_comparison_plan({"comparison": original})
    require(config["input_policy"].get("source_table") == "nursing_note", "NURSING_TABLE_CHANGED")
    require(config["input_policy"].get("version_history_verified") is False,
            "UNSUPPORTED_VERSION_HISTORY_CLAIM")
    from p3_stage3_nursing_note_source import get_source_time_metadata
    source_time = get_source_time_metadata(
        config.get("source", {}).get("nursing_note_schema", "korean_export_v1"))
    require(config["input_policy"].get("source_timezone") == "Asia/Seoul"
            and config["input_policy"].get("timestamp_column") == source_time["time_basis"]
            and config["input_policy"].get("episode_linkage") ==
            "patient_surgery_key_and_index_admission_discharge_dates"
            and config["input_policy"].get("admission_window_precision") == "calendar_date_inclusive",
            "NURSING_SOURCE_POLICY_CHANGED")
    require(config["input_policy"].get("admission_after_surgery_policy") ==
            "keep_episode_use_recorded_admission_window", "ADMISSION_POLICY_CHANGED")
    return FIRST_NURSING_COMPARISONS


@dataclass(repr=False)
class TrainingInput:
    """기존 outcome/fold에서 선정한 Train만 전달. 원문/식별자를 repr에 노출하지 않는다.

    registry: 기존 Registry+DB 추출 컬럼, episode_key 포함, 추가적인 결측 탈락 금지.
    event_cutoffs: 기존 정형 일별 집계의 POD 종료 시각. 실제 측정 timestamp가 아니다.
    held_out_patients: 기존 분할의 제외 대상 식별자만; Val/Test 특성/label은 전달하지 않는다.
    """
    episodes: Sequence[Episode | TrainingEpisode]
    locked_folds: Mapping[str, int]
    held_out_patients: Sequence[str]
    registry: pd.DataFrame
    notes: Sequence[Any]
    event_cutoffs: Mapping[str, Mapping[int, datetime]]
    admission_window_summary: Mapping[str, Any] | None = None
    nursing_source_summary: Mapping[str, Any] | None = None


@dataclass(repr=False)
class PreparedFold:
    x_static: np.ndarray
    event_values: np.ndarray
    event_pod_indices: np.ndarray
    event_lengths: np.ndarray
    static_state: dict
    dynamic_state: Any


def aligned_registry(inputs: TrainingInput) -> pd.DataFrame:
    """episode 키로만 연결하고 기존 Train 순서를 보존한다."""
    validate_training_identity(inputs)
    frame = inputs.registry
    require(frame.columns.is_unique and "episode_key" in frame, "REGISTRY_COLUMNS_INVALID")
    require(frame["episode_key"].is_unique, "REGISTRY_EPISODE_DUPLICATE")
    keys = [e.key for e in inputs.episodes]
    require(set(frame["episode_key"]) == set(keys), "TRAIN_REGISTRY_MEMBERSHIP_MISMATCH")
    require(set(inputs.event_cutoffs) == set(keys), "TRAIN_CUTOFF_MEMBERSHIP_MISMATCH")
    frame = frame.set_index("episode_key", drop=False).loc[keys].reset_index(drop=True).copy()
    # 실제 source 컬럼의 이름과 값 해석은 기존 strict/feature 함수가 담당한다.
    return frame


def prepare_fold(frame: pd.DataFrame, groups: Sequence[str], train_index: np.ndarray,
                 *, strict: Any, features: Any, stage2: Any) -> PreparedFold:
    """복사 구현 없이 기존 Stage1/2의 순수 전처리 함수를 호출한다."""
    x_preop = strict.strict_numeric_features(frame)
    intraop = features.parse_intraoperative(frame)
    raw = features.build_dynamic_raw(frame)
    static_state = stage2.fit_static_state(x_preop, intraop, groups, train_index, strict=strict)
    dynamic_state = features.fit_dynamic_scaler(raw, train_index, groups)
    x_static = stage2.transform_static(x_preop, intraop, groups, static_state)
    events = features.transform_dynamic_events(raw, dynamic_state, groups)
    return PreparedFold(x_static, events.values, events.pod_indices, events.lengths,
                        static_state, dynamic_state)


def daily_event_cutoffs(episodes: Sequence, frame: pd.DataFrame, *, features: Any) -> dict:
    """기존 Stage2 일별 집계의 event/POD 종료 시점. 측정 원시시각을 추정하지 않는다."""
    raw = features.build_dynamic_raw(frame)
    _, observed = features._causal_locf(raw, [e.surgery_group for e in episodes], landmark_index=None)
    result = {}
    for row, episode in enumerate(episodes):
        start = datetime.combine(episode.surgery_date, time(), tzinfo=HOSPITAL_TIMEZONE)
        result[episode.key] = {int(pod): start + timedelta(days=int(pod) + 1)
                               for pod in np.flatnonzero(observed[row].any(axis=1))}
    return result


def load_nursing_training_inputs(config: dict) -> TrainingInput:
    """연구자 실행 전용. 기존 Train 묶음과 같은 DB의 nursing_note만 연결한다."""
    validate_development_plan(config)
    from p3_stage3_existing_train_source import load_existing_train
    from p3_stage3_nursing_note_source import load_nursing_notes
    features = importlib.import_module("p3_stage2_feature_contract_v3_1")
    existing = load_existing_train(config)
    episodes = [TrainingEpisode(patient=row["patient"], surgery_date=row["surgery_date"],
                                surgery_group=row["surgery_group"], canonical_label=row["canonical_label"],
                                inner_fold=row["inner_fold"], admission_date=row["admission_date"],
                                discharge_date=row["discharge_date"]) for row in existing["episode_rows"]]
    locked_folds = {}
    for episode in episodes:
        previous = locked_folds.setdefault(episode.patient, episode.inner_fold)
        require(previous == episode.inner_fold, "PATIENT_FOLD_CHANGED")
    frame = existing["registry"]
    inputs = TrainingInput(episodes, locked_folds, existing["held_out_patients"], frame, [], {},
                           admission_window_summary=existing.get("admission_window_summary"))
    if inputs.admission_window_summary:
        accepted = int(inputs.admission_window_summary["admission_after_surgery_episodes"])
        if accepted:
            print(f"[stage3.admission] status=NOTICE admission_after_surgery_kept={accepted} "
                  "policy=keep_episode_use_recorded_admission_window", flush=True)
    validate_training_identity(inputs)
    inputs.event_cutoffs = daily_event_cutoffs(episodes, frame, features=features)
    aligned_registry(inputs)
    database = Path(config["source"]["database"])
    if not database.is_absolute():
        database = Path(__file__).absolute().parents[1] / database
    source_summary = {}
    inputs.notes = load_nursing_notes(
        database, episodes, diagnostics=source_summary,
        source_schema=config["source"].get("nursing_note_schema", "korean_export_v1"))
    inputs.nursing_source_summary = source_summary
    return inputs


def event_text_snapshots(inputs: TrainingInput, pods: np.ndarray,
                         lengths: np.ndarray) -> list[list[tuple[str, str]]]:
    """각 정형 event의 POD 종료 전에 작성된 텍스트를 누적한다.

    nursing_note는 해당 입원 기간의 작성일시로 연결하며 수정 이력을 추정하지
    않는다. 별도 NoteVersion 입력에만 기존 문서 버전 선택 규칙을 적용한다.

    텍스트만 있는 날에 GRU event를 새로 생성하지 않는다. 이후 POD 표시는 기존
    Stage2 carry 함수를 사용한다. 텍스트 없는 수술건도 같은 비교 대상에 남는다.
    """
    require(pods.shape == (len(inputs.episodes), 7), "EVENT_SHAPE_INVALID")
    require(lengths.shape == (len(inputs.episodes),), "EVENT_LENGTH_INVALID")
    from p3_stage3_nursing_note_source import NursingRecordedNote
    by_key = {e.key: [] for e in inputs.episodes}
    for note in inputs.notes:
        require(isinstance(note, (NoteVersion, NursingRecordedNote)), "NOTE_PROJECTION_REQUIRED")
        require(note.episode_key in by_key, "NOTE_OUTSIDE_DEVELOPMENT_COHORT")
        by_key[note.episode_key].append(note)
    snapshots = []
    for row, episode in enumerate(inputs.episodes):
        length = int(lengths[row])
        require(0 < length <= 7, "NO_STRUCTURED_UPDATE_EVENT")
        active = [int(v) for v in pods[row, :length]]
        last = 4 if episode.surgery_group == "DG_PPG" else 6
        require(active == sorted(set(active)) and all(0 <= p <= last for p in active),
                "EVENT_POD_INVALID")
        require(set(inputs.event_cutoffs[episode.key]) == set(active), "EVENT_CUTOFF_MISMATCH")
        require(np.all(pods[row, length:] == -1), "EVENT_PADDING_INVALID")
        texts = []
        previous = None
        for pod in active:
            cutoff = inputs.event_cutoffs[episode.key][pod]
            require(isinstance(cutoff, datetime) and cutoff.utcoffset() is not None,
                    "TIMEZONE_AWARE_CUTOFF_REQUIRED")
            require(previous is None or previous < cutoff, "EVENT_CUTOFF_ORDER_INVALID")
            day_start = datetime.combine(episode.surgery_date, time(), tzinfo=HOSPITAL_TIMEZONE)
            require(day_start + timedelta(days=pod) < cutoff <= day_start + timedelta(days=pod + 1),
                    "EVENT_CUTOFF_POD_MISMATCH")
            # 기존 시각을 검사할 뿐 날짜만 보고 새 시각을 채우지는 않는다.
            versions = [n for n in by_key[episode.key] if isinstance(n, NoteVersion)]
            selected = available_notes_at(episode, cutoff, versions)
            recorded = [n for n in by_key[episode.key] if isinstance(n, NursingRecordedNote)]
            require(all(n.patient == episode.patient for n in recorded), "NOTE_EPISODE_MISMATCH")
            require(all(n.recorded_at.utcoffset() is not None for n in recorded),
                    "TIMEZONE_AWARE_NOTE_REQUIRED")
            if recorded:
                admission = getattr(episode, "admission_date", None)
                discharge = getattr(episode, "discharge_date", None)
                # 사용자 결정: 늦게 기록된 입원일은 그대로 사용한다. 해당 시점 전
                # 간호일지는 빈 분기로 처리하고 수술건을 제외하지 않는다.
                require(type(admission) is date and type(discharge) is date
                        and admission <= discharge and episode.surgery_date <= discharge,
                        "ADMISSION_DATES_REQUIRED")
                stay_start = datetime.combine(admission, time(), tzinfo=HOSPITAL_TIMEZONE)
                stay_end = datetime.combine(discharge + timedelta(days=1), time(), tzinfo=HOSPITAL_TIMEZONE)
            else:
                stay_start, stay_end = day_start, cutoff
            nursing_text = "\n\n".join(n.text for n in sorted(recorded, key=lambda n: (n.recorded_at, n.text))
                                       if stay_start <= n.recorded_at < min(cutoff, stay_end) and n.text.strip())
            pair = tuple("\n\n".join(n.text for n in selected
                                         if n.channel == channel and n.text.strip())
                               for channel in ("clinical", "nursing"))
            require(not (pair[1] and nursing_text), "MIXED_NURSING_TIMESTAMP_POLICIES")
            texts.append((pair[0], pair[1] or nursing_text))
            previous = cutoff
        snapshots.append(texts + [("", "")] * (7 - length))
    return snapshots


class EventTokenizer:
    """fold間で学習しない固定tokenizer。原文・tokenをファイル保存しない。"""
    def __init__(self, snapshots: list, tokenizer: Any, *, max_length: int = 512,
                 comparison: str = "structured_clinical_nursing"):
        require(comparison in (*COMPARISONS, "structured_nursing"), "COMPARISON_INVALID")
        require(type(max_length) is int and 4 <= max_length <= 512, "TOKEN_LENGTH_INVALID")
        require(tokenizer.truncation_side == "left", "TOKEN_TRUNCATION_POLICY_CHANGED")
        self.snapshots, self.tokenizer = snapshots, tokenizer
        self.max_length, self.comparison = max_length, comparison

    def __call__(self, indices: np.ndarray) -> tuple:
        if self.comparison == "structured_only":
            return None, None, None
        import torch
        shape = (len(indices), 7, 2, self.max_length)
        ids = torch.full(shape, int(self.tokenizer.pad_token_id), dtype=torch.long)
        mask = torch.zeros(shape, dtype=torch.long)
        available = torch.zeros(shape[:3], dtype=torch.bool)
        positions, texts = [], []
        channels = ((0,) if self.comparison == "structured_clinical" else
                    (1,) if self.comparison == "structured_nursing" else (0, 1))
        for b, index in enumerate(indices):
            for t, pair in enumerate(self.snapshots[int(index)]):
                for c in channels:
                    if pair[c].strip():
                        positions.append((b, t, c))
                        texts.append(pair[c])
        if texts:
            encoded = self.tokenizer(texts, padding="max_length", truncation=True,
                                     max_length=self.max_length, return_tensors="pt")
            for j, position in enumerate(positions):
                ids[position] = encoded["input_ids"][j]
                mask[position] = encoded["attention_mask"][j]
                available[position] = True
        return ids, mask, available


def aggregate_pod_metrics(episodes: Sequence[Episode], y: np.ndarray,
                          probability: np.ndarray, *, stage2: Any,
                          min_patients: int = 10, subset: np.ndarray | None = None) -> list[dict]:
    """Train inner OOF의 수술군×POD 집계. 소표본은 동일 규칙으로 억제한다."""
    rows = []
    groups = np.array([e.surgery_group for e in episodes])
    patients = np.array([e.patient for e in episodes])
    for group, last in (("overall", 6), ("DG_PPG", 4), ("TG_PG", 6)):
        for pod in range(last + 1):
            cohort = np.ones(len(y), dtype=bool) if group == "overall" else groups == group
            if pod > 4:
                cohort &= groups == "TG_PG"
            active = cohort & np.isfinite(probability[:, pod])
            if subset is not None:
                active &= subset[:, pod]
            row = {"group": group, "pod": pod,
                   "clinical_priority": (group == "DG_PPG" and pod == 2)
                       or (group == "TG_PG" and pod in (3, 4))}
            patient_count = len(set(patients[active]))
            class_counts = [len(set(patients[active & (y == label)])) for label in (0, 1)]
            if patient_count < min_patients or min(class_counts) < min_patients:
                row["status"] = "SUPPRESSED_INSUFFICIENT_CLASS_SUPPORT"
            else:
                row.update(status="AVAILABLE", episodes=int(active.sum()), patients=patient_count,
                           **stage2._metrics(y[active], probability[active, pod]))
            rows.append(row)
    return rows


def common_text_subset(snapshots: list, pods: np.ndarray, lengths: np.ndarray,
                       groups: Sequence[str], channels: tuple[int, ...] = (0, 1)) -> np.ndarray:
    """지정한 텍스트 채널이 있던 직전 event 여부를 기존 POD 표시 구간에 전달한다."""
    subset = np.zeros(pods.shape, dtype=bool)
    for row, length in enumerate(lengths):
        stop = 5 if groups[row] == "DG_PPG" else 7
        for event in range(int(length)):
            start = int(pods[row, event])
            end = int(pods[row, event + 1]) if event + 1 < length else stop
            subset[row, start:end] = all(snapshots[row][event][c].strip() for c in channels)
    return subset


def run_development(inputs: TrainingInput, config: dict, *, model_factory: Any = None,
                    tokenizer: Any = None, strict: Any = None,
                    features: Any = None, stage2: Any = None,
                    progress_callback: Any = None) -> dict:
    """연구자가 호출할 Train 내부 5-fold 개발. Val/Test 학습·평가 경로는 없다."""
    comparisons_to_run = validate_development_plan(config)
    frame = aligned_registry(inputs)
    from p3_stage3_gru_klue_model import Stage3GRUKLUEModel, Stage3ModelConfig, load_klue_encoder
    from p3_stage3_gru_klue_training import TrainingSettings, fit_fold
    if strict is None:
        strict = importlib.import_module("p3_stage1_logistic_strict")
    if features is None:
        features = importlib.import_module("p3_stage2_feature_contract_v3_1")
    if stage2 is None:
        stage2 = importlib.import_module("p3_stage2_structured_dynamic_development_v3_1")
    encoder = config["encoder"]
    require(encoder["model_name"] == "klue/bert-base", "ENCODER_MODEL_CHANGED")
    require(bool(re.fullmatch(r"[0-9a-f]{40}", encoder["revision"])), "ENCODER_REVISION_REQUIRED")
    if tokenizer is None:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            encoder["model_name"], revision=encoder["revision"],
            local_files_only=True, truncation_side="left")
    training = TrainingSettings(**config["training"])
    groups = np.array([e.surgery_group for e in inputs.episodes])
    patients = np.array([e.patient for e in inputs.episodes])
    folds = np.array([e.inner_fold for e in inputs.episodes])
    # 기존 Episode.canonical_label: 1=성공, 0=실패. 모델 양성은 실패다.
    y = 1 - np.array([e.canonical_label for e in inputs.episodes], dtype=np.int64)
    results = {c: {"folds": [], "oof": np.full((len(y), 7), np.nan)} for c in comparisons_to_run}
    common_subset = None
    for fold in range(5):
        train_index, val_index = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        prepared = prepare_fold(frame, groups, train_index,
                                strict=strict, features=features, stage2=stage2)
        snapshots = event_text_snapshots(inputs, prepared.event_pod_indices, prepared.event_lengths)
        current_subset = common_text_subset(snapshots, prepared.event_pod_indices,
                                            prepared.event_lengths, groups,
                                            channels=(1,) if comparisons_to_run == FIRST_NURSING_COMPARISONS else (0, 1))
        if common_subset is None:
            common_subset = current_subset
        else:
            require(np.array_equal(common_subset, current_subset), "FOLD_TEXT_COHORT_CHANGED")
        for comparison in comparisons_to_run:
            settings = Stage3ModelConfig(ablation=comparison, **config["model"])
            def factory():
                if model_factory is not None:
                    return model_factory(settings)
                bert = None if comparison == "structured_only" else load_klue_encoder(
                    encoder["model_name"], revision=encoder["revision"], local_files_only=True)
                return Stage3GRUKLUEModel(settings, bert=bert)
            provider = EventTokenizer(snapshots, tokenizer, max_length=encoder["max_length"],
                                      comparison=comparison)
            def progress(info):
                if progress_callback is not None:
                    progress_callback({"comparison": comparison, **info})
            fitted = fit_fold(
                x_static=prepared.x_static, event_values=prepared.event_values,
                event_pod_indices=prepared.event_pod_indices, event_lengths=prepared.event_lengths,
                labels_failure=y, groups=groups, patient_ids=patients,
                train_index=train_index, validation_index=val_index, token_provider=provider,
                model_factory=factory, settings=training, fold=fold, stage2=stage2,
                progress_callback=progress)
            results[comparison]["oof"][val_index] = fitted.dense_probability
            results[comparison]["folds"].append({"fold": fold, "best_epoch": fitted.best_epoch,
                                                 "metrics": fitted.metrics})
            del fitted  # fold checkpoint는 final model이 아니며 디스크 저장하지 않는다.
    comparisons = {}
    cutoff = np.array([4 if g == "DG_PPG" else 6 for g in groups])
    for name, result in results.items():
        pred = result["oof"]
        final_probability = pred[np.arange(len(y)), cutoff]
        require(np.isfinite(final_probability).all(), "OOF_INCOMPLETE")
        comparisons[name] = {"folds": result["folds"],
                             "group_cutoff_oof": stage2._metrics(y, final_probability),
                             "pod_metrics": aggregate_pod_metrics(inputs.episodes, y, pred, stage2=stage2),
                             "available_text_subset_pod_metrics": aggregate_pod_metrics(
                                 inputs.episodes, y, pred, stage2=stage2, subset=common_subset)}
    selected = max(comparisons_to_run, key=lambda c: comparisons[c]["group_cutoff_oof"]["failure_average_precision"])
    return {"status": "TRAIN_INNER5_COMPLETE", "population": "2016_2023_train_only",
            "positive_class": "ERAS_failure", "config": config,
            "comparisons": comparisons, "selected_comparison": selected,
            "selection_metric": "pooled_inner_oof_average_precision_failure",
            "evaluation_kind": "inner_oof_development_selection_not_external_validation",
            "text_time_basis": config["comparison"]["time_rule"],
            "admission_window_summary": inputs.admission_window_summary,
            "version_history_verified": config.get("input_policy", {}).get("version_history_verified", False),
            "validation_evaluated": False, "test_evaluated": False,
            "final_refit_complete": False, "row_level_output": False}


def check_admission_only(config: dict, review_path: Path) -> int:
    """연구자 전용 날짜 연결 점검. 간호일지 DB·BERT·학습은 호출하지 않는다.

    문제가 있을 때만 연구자가 서버에서 볼 CSV 한 개를 만든다. 환자별 내용은
    터미널에 표시하지 않고 기존 입력이나 결과를 덮어쓰지 않는다.
    """
    from p3_stage3_existing_train_source import (
        ADMISSION_REVIEW_COLUMNS, AdmissionWindowError, load_existing_train,
    )
    if review_path.exists():
        print("[stage3.admission] status=NOT_STARTED code=REVIEW_EXISTS files_written=0")
        return 2
    try:
        existing = load_existing_train(config)
    except AdmissionWindowError as exc:
        print("[stage3.admission] " + json.dumps(exc.safe_summary, ensure_ascii=False))
        review_path.parent.mkdir(parents=True, exist_ok=True)
        with review_path.open("x", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=ADMISSION_REVIEW_COLUMNS)
            writer.writeheader()
            writer.writerows(exc.review_rows)
        print(f"[stage3.admission] status=REVIEW_REQUIRED review={review_path} "
              "files_written=1 nursing_db=NOT_OPENED training=NOT_RUN")
        return 2
    print(f"[stage3.admission] status=PASS episodes={len(existing['episode_rows'])} "
          "files_written=0 nursing_db=NOT_OPENED training=NOT_RUN")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage3 GRU+KLUE-BERT Train 개발 (연구자 실행)")
    parser.add_argument("--config", required=True)
    parser.add_argument("--input-adapter", default="p3_stage3_gru_klue_development:load_nursing_training_inputs",
                        help="검토 완료된 모듈:함수. 함수(config)->TrainingInput")
    parser.add_argument("--output", required=True, help="집계 JSON 파일 한 개. 기존 파일 덮어쓰기 금지")
    parser.add_argument("--check-admission-only", action="store_true",
                        help="입퇴원일 연결만 점검. 문제 행만 output 폴더의 admission_window_review.csv에 저장; 학습 미실행")
    args = parser.parse_args(argv)
    # 기존 Train 입력과 nursing_note를 연결하는 기본 adapter를 연구자가 실행한다.
    stage = "CONFIG"
    try:
        config = tomllib.loads(Path(args.config).read_text(encoding="utf-8"))
        validate_development_plan(config)
        output = Path(args.output)
        if args.check_admission_only:
            require(args.input_adapter == "p3_stage3_gru_klue_development:load_nursing_training_inputs",
                    "ADMISSION_REVIEW_REQUIRES_DEFAULT_ADAPTER")
            stage = "CHECK_ADMISSION_DATES"
            return check_admission_only(config, output.parent / "admission_window_review.csv")
        if output.exists():
            print("[stage3] status=NOT_STARTED code=OUTPUT_EXISTS")
            return 2
        module, function = args.input_adapter.split(":", 1)
        stage = "INPUT_ADAPTER"
        loader = getattr(importlib.import_module(module), function)
        inputs = loader(config)
        require(isinstance(inputs, TrainingInput), "TRAINING_INPUT_REQUIRED")
        stage = "TRAIN_INNER5"
        def print_progress(info):
            if info["epoch"] == 1 or info["epoch"] % 5 == 0:
                print(f"[stage3] comparison={info['comparison']} fold={info['fold']} "
                      f"epoch={info['epoch']} inner_ap={info['selection_score']:.6f}", flush=True)
        report = run_development(inputs, config, progress_callback=print_progress)
        stage = "WRITE_AGGREGATE"
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
        print("[stage3] status=TRAIN_INNER5_COMPLETE validation=NOT_RUN test=NOT_RUN")
        return 0
    except Exception as exc:
        # DB/라이브러리 예외에 포함될 수 있는 환자 값·원문·경로를 표시하지 않는다.
        from p3_stage3_gru_klue_training import TrainingContractError
        from p3_stage3_existing_train_source import AdmissionWindowError, ExistingTrainSourceError
        if isinstance(exc, AdmissionWindowError):
            print("[stage3.admission] " + json.dumps(exc.safe_summary, ensure_ascii=False))
        code = "UNEXPECTED_ERROR"
        if isinstance(exc, (PreparationBlocked, TrainingContractError, ExistingTrainSourceError)):
            if re.fullmatch(r"[A-Z][A-Z0-9_]{1,100}", str(exc)):
                code = str(exc)
        print(f"[stage3] status=INCOMPLETE stage={stage} code={code} error_type={type(exc).__name__}")
        return 2


if __name__ == "__main__":
    # adapter가 이름으로 import해도 TrainingInput 클래스가 두 개 생기지 않게 한다.
    sys.modules.setdefault("p3_stage3_gru_klue_development", sys.modules[__name__])
    raise SystemExit(main())
