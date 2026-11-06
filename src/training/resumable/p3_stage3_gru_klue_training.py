"""Stage3 Train 내부 fold 학습 엔진.

기본 호출은 파일·DB를 읽거나 쓰지 않는다. checkpoint_path를 지정한 연구자 실행만
epoch 상태를 저장·복원한다. 호출자가 기존 Train episode와 고정 inner fold를
선택하고, 해당 fold의 학습 부분에서만 전처리를 적합한 배열을 전달한다.
실제 자료를 사용하는 호출은 연구자가 서버에서 수행한다.

정형 Stage2의 episode별 event 평균 BCE, POD 전달 함수와 성능 함수를 재사용한다.
Stage3 체크포인트 선택 지표는 Train 내부 held fold의 실패 AP이다.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from p3_stage3_training_checkpoint import TrainingCheckpoint, training_binding


class TrainingContractError(ValueError):
    """환자 값이 포함되지 않는 고정 오류 코드만 제공한다."""


@dataclass(frozen=True)
class TrainingSettings:
    max_epochs: int = 100
    early_stopping_patience: int = 20
    scheduler_patience: int = 8
    scheduler_factor: float = 0.5
    seed: int = 42
    batch_size: int = 16
    bert_learning_rate: float = 2e-5
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    gradient_clip_norm: float = 1.0
    require_cuda: bool = True
    expected_device_contains: str = "RTX 5090"
    selection_metric: str = "failure_average_precision"


@dataclass(repr=False)
class FoldResult:
    """개별 예측·가중치를 repr에 표시하지 않는다. 상태 저장은 명시한 체크포인트만 사용한다."""

    dense_probability: np.ndarray = field(repr=False)
    validation_index: np.ndarray = field(repr=False)
    best_state: Mapping[str, Any] = field(repr=False)
    best_epoch: int
    metrics: dict[str, float]
    epochs_completed: int
    validation_episodes: int
    training_episodes: int
    training_curve: list[dict[str, Any]] = field(default_factory=list, repr=False)

    def __repr__(self) -> str:
        return (
            f"FoldResult(best_epoch={self.best_epoch}, "
            f"epochs_completed={self.epochs_completed}, "
            "individual_outputs=HIDDEN)"
        )


def _check_settings(settings: TrainingSettings) -> None:
    integers = (
        settings.max_epochs,
        settings.early_stopping_patience,
        settings.batch_size,
    )
    if any(not isinstance(value, int) or isinstance(value, bool) or value < 1 for value in integers):
        raise TrainingContractError("TRAINING_SETTINGS_INVALID")
    if (
        not isinstance(settings.scheduler_patience, int)
        or settings.scheduler_patience < 0
        or not isinstance(settings.seed, int)
        or isinstance(settings.seed, bool)
        or settings.seed < 0
        or not 0.0 < settings.scheduler_factor < 1.0
        or not math.isfinite(settings.scheduler_factor)
        or settings.selection_metric != "failure_average_precision"
    ):
        raise TrainingContractError("TRAINING_SETTINGS_INVALID")
    for value in (settings.bert_learning_rate, settings.learning_rate, settings.gradient_clip_norm):
        if not math.isfinite(value) or value <= 0:
            raise TrainingContractError("TRAINING_SETTINGS_INVALID")
    if not math.isfinite(settings.weight_decay) or settings.weight_decay < 0:
        raise TrainingContractError("TRAINING_SETTINGS_INVALID")


def _indices(value: Any, n: int) -> np.ndarray:
    array = np.asarray(value)
    if (
        array.ndim != 1
        or not np.issubdtype(array.dtype, np.integer)
        or not len(array)
        or len(np.unique(array)) != len(array)
        or np.any(array < 0)
        or np.any(array >= n)
    ):
        raise TrainingContractError("INNER_FOLD_INDEX_INVALID")
    return array.astype(np.int64, copy=True)


def _validate_arrays(
    x_static: Any,
    event_values: Any,
    event_pod_indices: Any,
    event_lengths: Any,
    labels_failure: Any,
    groups: Sequence[str],
    patient_ids: Sequence[str],
    train_index: Any,
    validation_index: Any,
    group_cutoffs: Mapping[str, int],
) -> tuple[Any, ...]:
    try:
        static = np.asarray(x_static, dtype=np.float32)
        dynamic = np.asarray(event_values, dtype=np.float32)
        raw_pods = np.asarray(event_pod_indices)
        raw_lengths = np.asarray(event_lengths)
        labels = np.asarray(labels_failure)
        group_array = np.asarray(groups, dtype=object)
        identifiers = np.asarray(patient_ids, dtype=object)
    except (TypeError, ValueError) as exc:
        raise TrainingContractError("TRAINING_ARRAY_INVALID") from None
    if static.ndim != 2 or dynamic.ndim != 3:
        raise TrainingContractError("TRAINING_ARRAY_INVALID")
    n, time_steps, _ = dynamic.shape
    if (
        n < 2
        or time_steps != 7
        or static.shape[0] != n
        or static.shape[1] < 1
        or dynamic.shape[2] < 1
        or raw_pods.shape != dynamic.shape[:2]
        or raw_lengths.shape != (n,)
        or labels.shape != (n,)
        or group_array.shape != (n,)
        or identifiers.shape != (n,)
        or not np.issubdtype(raw_pods.dtype, np.integer)
        or not np.issubdtype(raw_lengths.dtype, np.integer)
        or not np.isfinite(static).all()
        or not np.isfinite(dynamic).all()
        or not np.isin(labels, [0, 1]).all()
    ):
        raise TrainingContractError("TRAINING_ARRAY_INVALID")
    pods = raw_pods.astype(np.int64, copy=False)
    lengths = raw_lengths.astype(np.int64, copy=False)
    train = _indices(train_index, n)
    held = _indices(validation_index, n)
    if np.intersect1d(train, held).size:
        raise TrainingContractError("INNER_FOLD_INDEX_OVERLAP")
    selected = np.concatenate([train, held])
    # 이 엔진은 무관측 episode를 자동 제외하지 않는다. 기존 대상 범위를 보존한다.
    if np.any(lengths[selected] < 1) or np.any(lengths[selected] > time_steps):
        raise TrainingContractError("NO_UPDATE_EVENT_OR_INVALID_LENGTH")
    if any(
        not isinstance(value, str) or not value.strip()
        for value in identifiers[selected]
    ):
        raise TrainingContractError("PATIENT_IDENTITY_INVALID")
    if set(identifiers[train]).intersection(identifiers[held]):
        raise TrainingContractError("INNER_FOLD_PATIENT_OVERLAP")
    if set(np.unique(labels[train])) != {0, 1} or set(np.unique(labels[held])) != {0, 1}:
        raise TrainingContractError("INNER_FOLD_CLASS_SUPPORT_INVALID")
    for row in selected:
        group = str(group_array[row])
        if group not in group_cutoffs:
            raise TrainingContractError("SURGERY_GROUP_INVALID")
        length = int(lengths[row])
        active_pods = pods[row, :length]
        if (
            np.any(active_pods < 0)
            or np.any(active_pods > int(group_cutoffs[group]))
            or np.any(np.diff(active_pods) <= 0)
            or np.any(pods[row, length:] != -1)
        ):
            raise TrainingContractError("EVENT_POD_AXIS_INVALID")
    return static, dynamic, pods, lengths, labels.astype(np.float32), group_array, train, held


def fit_fold(
    *,
    x_static: Any,
    event_values: Any,
    event_pod_indices: Any,
    event_lengths: Any,
    labels_failure: Any,
    groups: Sequence[str],
    patient_ids: Sequence[str],
    train_index: Any,
    validation_index: Any,
    token_provider: Callable[[np.ndarray], tuple[Any, Any, Any]] | None,
    model_factory: Callable[[], Any],
    settings: TrainingSettings,
    fold: int,
    stage2: Any,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    checkpoint_path: Path | None = None,
    resume: bool = False,
    checkpoint_context: dict | None = None,
) -> FoldResult:
    """기존 Train 내부 한 fold를 학습하고 해당 held fold의 POD 예측을 반환한다.

    token_provider는 global array index를 받아 event 정렬된 토큰 3개를 반환한다:
    ids[B,T,2,L], attention_mask[B,T,2,L], availability[B,T,2]. 정형 단독은
    provider=None 또는 (None,None,None)을 사용한다. 전체 temporal Val/Test를
    이 API에 전달하지 않는 책임은 기존 분할을 읽는 상위 연결부에 있다.

    stage2는 이미 정적 검토한 기존 개발 모듈이며 세 개의 순수 함수를 제공한다:
    _set_determinism, _metrics, _carry_event_predictions_to_pods.
    checkpoint_path 지정 시 매 완료 epoch를 저장한다. 진행 중 epoch에서 중단되면
    부분 업데이트를 버리고 마지막 완료 epoch 다음부터 재개한다.
    """

    _check_settings(settings)
    if not isinstance(fold, int) or isinstance(fold, bool) or fold < 0:
        raise TrainingContractError("INNER_FOLD_NUMBER_INVALID")
    try:
        group_cutoffs = stage2.features.GROUP_LAST_INDEX
    except AttributeError:
        raise TrainingContractError("STAGE2_SOURCE_API_INVALID") from None
    static, dynamic, pods, lengths, labels, group_array, train, held = _validate_arrays(
        x_static, event_values, event_pod_indices, event_lengths, labels_failure,
        groups, patient_ids, train_index, validation_index, group_cutoffs,
    )
    import torch
    from torch import nn

    if settings.require_cuda and not torch.cuda.is_available():
        raise TrainingContractError("CUDA_REQUIRED")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if settings.require_cuda and settings.expected_device_contains:
        if settings.expected_device_contains not in torch.cuda.get_device_name(0):
            raise TrainingContractError("CUDA_DEVICE_MISMATCH")
    stage2._set_determinism(settings.seed + fold, torch)
    model = model_factory().to(device)
    bert = getattr(model, "bert", None)
    bert_ids = {id(value) for value in bert.parameters()} if bert is not None else set()
    bert_parameters = []
    other_parameters = []
    for parameter in model.parameters():
        if not parameter.requires_grad:
            continue
        (bert_parameters if id(parameter) in bert_ids else other_parameters).append(parameter)
    parameter_groups = []
    if other_parameters:
        parameter_groups.append({"params": other_parameters, "lr": settings.learning_rate})
    if bert_parameters:
        parameter_groups.append({"params": bert_parameters, "lr": settings.bert_learning_rate})
    if not parameter_groups:
        raise TrainingContractError("NO_TRAINABLE_PARAMETERS")
    optimizer = torch.optim.Adam(parameter_groups, weight_decay=settings.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=settings.scheduler_factor,
        patience=settings.scheduler_patience,
    )
    criterion = nn.BCEWithLogitsLoss(reduction="none")
    generator = torch.Generator().manual_seed(settings.seed + fold)
    time_steps = dynamic.shape[1]
    cutoffs = np.asarray([group_cutoffs[str(group)] for group in group_array[held]], dtype=np.int64)

    def forward_batch(indices: np.ndarray) -> Any:
        tensors = (None, None, None) if token_provider is None else token_provider(indices.copy())
        if not isinstance(tensors, (tuple, list)) or len(tensors) != 3:
            raise TrainingContractError("TOKEN_PROVIDER_CONTRACT_INVALID")
        if any(value is None for value in tensors) and not all(value is None for value in tensors):
            raise TrainingContractError("TOKEN_PROVIDER_CONTRACT_INVALID")
        if tensors[0] is not None:
            ids, attention, availability = tuple(torch.as_tensor(value) for value in tensors)
            if (
                ids.ndim != 4
                or ids.shape[:3] != (len(indices), time_steps, 2)
                or attention.shape != ids.shape
                or availability.shape != ids.shape[:3]
            ):
                raise TrainingContractError("TOKEN_PROVIDER_CONTRACT_INVALID")
            tensors = (ids.to(device), attention.to(device), availability.to(device))
        logits = model(
            torch.from_numpy(static[indices]).to(device),
            torch.from_numpy(dynamic[indices]).to(device),
            torch.from_numpy(lengths[indices]).to(device),
            *tensors,
        )
        if logits.shape != (len(indices), time_steps) or not bool(torch.isfinite(logits).all()):
            raise TrainingContractError("MODEL_OUTPUT_INVALID")
        return logits

    def predict() -> tuple[np.ndarray, dict[str, float]]:
        event_probability = np.full((len(held), time_steps), np.nan, dtype=float)
        model.eval()
        with torch.no_grad():
            for start in range(0, len(held), settings.batch_size):
                batch_indices = held[start:start + settings.batch_size]
                values = torch.sigmoid(forward_batch(batch_indices)).cpu().numpy().astype(float)
                for position, length in enumerate(lengths[batch_indices]):
                    event_probability[start + position, :int(length)] = values[position, :int(length)]
        dense = stage2._carry_event_predictions_to_pods(
            event_probability, pods[held], lengths[held], group_array[held],
        )
        probability = dense[np.arange(len(held)), cutoffs]
        if not np.isfinite(probability).all():
            raise TrainingContractError("HELD_FOLD_PREDICTION_UNAVAILABLE")
        metrics = stage2._metrics(labels[held], probability)
        if settings.selection_metric not in metrics or not all(math.isfinite(value) for value in metrics.values()):
            raise TrainingContractError("HELD_FOLD_METRICS_INVALID")
        return dense, metrics

    best_metric = -math.inf
    best_state = None
    best_metrics = None
    best_epoch = 0
    epochs_without_improvement = 0
    epoch = 0
    curve = []
    checkpoint = TrainingCheckpoint(
        path=checkpoint_path, resume=resume, torch=torch, model=model,
        optimizer=optimizer, scheduler=scheduler, shuffle_generator=generator,
        binding=training_binding(
            engine="gru_event_v1", settings=settings, fold=fold,
            train_index=train, validation_index=held,
            array_shapes={"static": static.shape, "dynamic": dynamic.shape},
            runtime={"device_type": device.type, "text_enabled": token_provider is not None},
            context=checkpoint_context))
    restored = checkpoint.restore()
    completed = False
    if restored is not None:
        epoch = restored["last_completed_epoch"]
        best_state, best_metric = restored["best_state"], restored["best_score"]
        best_epoch, epochs_without_improvement = restored["best_epoch"], restored["stale_count"]
        best_metrics, curve = restored["best_metrics"], restored["curve"]
        completed = restored["completed"]
        if progress_callback is not None:
            progress_callback({
                "stage": "CHECKPOINT_COMPLETED_REUSED" if completed else "CHECKPOINT_RESUMED",
                "fold": fold, "epoch": epoch, "best_epoch": best_epoch,
                "next_epoch": None if completed else epoch + 1,
                "early_stopping_patience": settings.early_stopping_patience,
                "stale_epochs": epochs_without_improvement,
            })
    else:
        checkpoint.save_initial()
    for epoch in range(epoch + 1, settings.max_epochs + 1) if not completed else ():
        epoch_started = time.monotonic()
        model.train()
        order = torch.randperm(len(train), generator=generator).numpy()
        for start in range(0, len(train), settings.batch_size):
            batch_indices = train[order[start:start + settings.batch_size]]
            optimizer.zero_grad(set_to_none=True)
            logits = forward_batch(batch_indices)
            target = torch.from_numpy(labels[batch_indices]).to(device)[:, None].expand_as(logits)
            raw_loss = criterion(logits, target)
            length_batch = torch.from_numpy(lengths[batch_indices]).to(device)
            valid = torch.arange(time_steps, device=device)[None, :] < length_batch[:, None]
            episode_loss = (raw_loss * valid).sum(dim=1) / length_batch
            loss = episode_loss.mean()
            if not bool(torch.isfinite(loss)):
                raise TrainingContractError("TRAINING_LOSS_NONFINITE")
            loss.backward()
            try:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), settings.gradient_clip_norm,
                    error_if_nonfinite=True,
                )
            except RuntimeError:
                raise TrainingContractError("TRAINING_GRADIENT_NONFINITE") from None
            optimizer.step()
        _, validation_metrics = predict()
        score = validation_metrics[settings.selection_metric]
        scheduler.step(score)
        if score > best_metric + 1e-7:
            best_metric = score
            best_epoch = epoch
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
            best_metrics = dict(validation_metrics)
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        early_stopped = epochs_without_improvement >= settings.early_stopping_patience
        completed = early_stopped or epoch == settings.max_epochs
        stop_reason = "EARLY_STOPPED" if early_stopped else (
            "MAX_EPOCHS_REACHED" if completed else None)
        entry = {
                "stage": stop_reason or "EPOCH_COMPLETE",
                "fold": fold,
                "epoch": epoch,
                "best_epoch": best_epoch,
                "selection_metric": settings.selection_metric,
                "selection_score": float(score),
                "early_stopping_patience": settings.early_stopping_patience,
                "stale_epochs": epochs_without_improvement,
                "patience_remaining": max(0, settings.early_stopping_patience - epochs_without_improvement),
                "epoch_duration_seconds": round(time.monotonic() - epoch_started, 3),
                **validation_metrics,
            }
        curve.append(entry)
        checkpoint.save_epoch(
            last_completed_epoch=epoch, best_state=best_state, best_score=best_metric,
            best_epoch=best_epoch, stale_count=epochs_without_improvement,
            curve=curve, completed=completed, stop_reason=stop_reason,
            best_metrics=best_metrics)
        if progress_callback is not None:
            progress_callback({**entry, "checkpoint_saved": checkpoint_path is not None})
        if early_stopped:
            break
    if best_state is None or best_epoch < 1:
        raise TrainingContractError("TRAINING_FAILED")
    model.load_state_dict(best_state)
    dense_probability, metrics = predict()
    return FoldResult(
        dense_probability=dense_probability,
        validation_index=held.copy(),
        best_state=best_state,
        best_epoch=best_epoch,
        metrics=metrics,
        epochs_completed=epoch,
        validation_episodes=len(held),
        training_episodes=len(train),
        training_curve=curve,
    )
