"""연구자 실행용 epoch 경계 체크포인트. import 시 파일/자료에 접근하지 않는다.

마지막 완료 epoch의 학습 상태와 선택된 최고 가중치를 한 파일에 따로 보관한다.
중단된 epoch의 부분 optimizer 상태는 저장하지 않으며 이전 완료 epoch부터 재개한다.
체크포인트에는 모델 상태가 포함되므로 실제 자료 실행 결과와 같은 접근 제한을 적용한다.
"""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import random
from typing import Any, Mapping
import uuid

import numpy as np


class CheckpointContractError(ValueError):
    """원자료나 식별자가 없는 고정 오류 코드."""


def training_binding(*, engine: str, settings: Any, fold: int,
                     train_index: Any, validation_index: Any,
                     array_shapes: Mapping[str, Any], runtime: Mapping[str, Any],
                     context: dict | None) -> dict:
    """연구자 실행 중 전달된 fold/설정의 일치 여부만 결속한다. 파일 해시를 읽지 않는다."""
    if context is not None and not isinstance(context, dict):
        raise CheckpointContractError("CHECKPOINT_CONTEXT_INVALID")
    indices = {}
    for key, value in (("train", train_index), ("held", validation_index)):
        array = np.asarray(value, dtype=np.int64)
        indices[key] = hashlib.sha256(array.astype("<i8", copy=False).tobytes()).hexdigest()
    binding = {
        "engine": engine, "settings": asdict(settings), "fold": fold,
        "index_digest": indices, "array_shapes": dict(array_shapes),
        "runtime": dict(runtime), "context": context or {},
    }
    try:
        return json.loads(json.dumps(binding, sort_keys=True, allow_nan=False))
    except (TypeError, ValueError):
        raise CheckpointContractError("CHECKPOINT_CONTEXT_INVALID") from None


def _cpu_copy(value: Any, torch: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _cpu_copy(item, torch) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_cpu_copy(item, torch) for item in value)
    if isinstance(value, list):
        return [_cpu_copy(item, torch) for item in value]
    return value


def atomic_torch_save(payload: Any, path: Path | str) -> None:
    """연구자 실행 중 자체 생성 상태를 한 파일로 원자적으로 교체한다."""
    import torch

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temporary.open("xb") as handle:
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def load_checkpoint_payload(path: Path | str) -> Any:
    """현재 실험이 직접 저장한 신뢰된 상태 전용. 외부 출처 파일에는 사용하지 않는다."""
    import torch

    try:
        return torch.load(Path(path), map_location="cpu", weights_only=False)
    except Exception:
        raise CheckpointContractError("CHECKPOINT_LOAD_FAILED") from None


def capture_rng_state() -> dict:
    import torch

    numpy_state = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (numpy_state[0], numpy_state[1].tolist(),
                  numpy_state[2], numpy_state[3], numpy_state[4]),
        "torch": torch.get_rng_state().cpu(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng_state(state: dict) -> None:
    import torch

    random.setstate(state["python"])
    value = state["numpy"]
    np.random.set_state((value[0], np.asarray(value[1], dtype=np.uint32),
                         value[2], value[3], value[4]))
    torch.set_rng_state(state["torch"])
    if state["cuda"]:
        if not torch.cuda.is_available() or len(state["cuda"]) != torch.cuda.device_count():
            raise CheckpointContractError("CHECKPOINT_CUDA_STATE_MISMATCH")
        torch.cuda.set_rng_state_all(state["cuda"])


class TrainingCheckpoint:
    """학습 단계 하나의 마지막 완료 epoch를 원자적으로 저장·복원한다."""

    VERSION = 1

    def __init__(self, *, path: Path | str | None, resume: bool, torch: Any,
                 model: Any, optimizer: Any, scheduler: Any,
                 shuffle_generator: Any, binding: dict):
        if type(resume) is not bool or (resume and path is None):
            raise CheckpointContractError("CHECKPOINT_RESUME_ARGUMENT_INVALID")
        self.path = Path(path) if path is not None else None
        self.resume = resume
        self.torch = torch
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.shuffle_generator = shuffle_generator
        self.binding = binding
        self.binding["model_state_schema"] = {
            key: {"shape": list(value.shape), "dtype": str(value.dtype)}
            for key, value in model.state_dict().items()
        }

    def _rng_state(self) -> dict:
        state = capture_rng_state()
        state["shuffle_generator"] = self.shuffle_generator.get_state().cpu()
        return state

    def _restore_rng(self, state: dict) -> None:
        restore_rng_state(state)
        self.shuffle_generator.set_state(state["shuffle_generator"])

    def restore(self) -> dict | None:
        if self.path is None:
            return None
        if not self.path.exists():
            if self.resume:
                raise CheckpointContractError("CHECKPOINT_NOT_FOUND")
            return None
        if not self.resume:
            raise CheckpointContractError("CHECKPOINT_ALREADY_EXISTS")
        try:
            payload = self.torch.load(self.path, map_location="cpu", weights_only=True)
        except Exception:
            raise CheckpointContractError("CHECKPOINT_LOAD_FAILED") from None
        if not isinstance(payload, dict) or payload.get("version") != self.VERSION:
            raise CheckpointContractError("CHECKPOINT_FORMAT_INVALID")
        if payload.get("binding") != self.binding:
            raise CheckpointContractError("CHECKPOINT_BINDING_MISMATCH")
        required = {"model_state", "optimizer_state", "scheduler_state", "rng_state",
                    "last_completed_epoch", "best_state", "best_score", "best_epoch",
                    "stale_count", "curve", "completed", "stop_reason", "best_metrics"}
        if not required.issubset(payload):
            raise CheckpointContractError("CHECKPOINT_FORMAT_INVALID")
        epoch = payload["last_completed_epoch"]
        if (type(epoch) is not int or epoch < 0 or type(payload["completed"]) is not bool
                or not isinstance(payload["curve"], list)
                or len(payload["curve"]) != epoch
                or not 0 <= payload["best_epoch"] <= epoch
                or not 0 <= payload["stale_count"] <= epoch
                or (epoch > 0 and payload["best_state"] is None)
                or (payload["completed"] and epoch < 1)):
            raise CheckpointContractError("CHECKPOINT_FORMAT_INVALID")
        try:
            self.model.load_state_dict(payload["model_state"], strict=True)
            self.optimizer.load_state_dict(payload["optimizer_state"])
            self.scheduler.load_state_dict(payload["scheduler_state"])
            self._restore_rng(payload["rng_state"])
        except CheckpointContractError:
            raise
        except Exception:
            raise CheckpointContractError("CHECKPOINT_STATE_INVALID") from None
        return payload

    def save_epoch(self, *, last_completed_epoch: int, best_state: Any,
                   best_score: float, best_epoch: int, stale_count: int,
                   curve: list, completed: bool, stop_reason: str | None,
                   best_metrics: dict | None = None) -> None:
        if self.path is None:
            return
        payload = {
            "version": self.VERSION, "binding": self.binding,
            "model_state": _cpu_copy(self.model.state_dict(), self.torch),
            "optimizer_state": _cpu_copy(self.optimizer.state_dict(), self.torch),
            "scheduler_state": _cpu_copy(self.scheduler.state_dict(), self.torch),
            "rng_state": self._rng_state(),
            "last_completed_epoch": last_completed_epoch,
            "best_state": _cpu_copy(best_state, self.torch),
            "best_score": float(best_score), "best_epoch": best_epoch,
            "stale_count": stale_count, "curve": _cpu_copy(curve, self.torch),
            "completed": completed, "stop_reason": stop_reason,
            "best_metrics": _cpu_copy(best_metrics, self.torch),
        }
        atomic_torch_save(payload, self.path)

    def save_initial(self) -> None:
        self.save_epoch(last_completed_epoch=0, best_state=None, best_score=-float("inf"),
                        best_epoch=0, stale_count=0, curve=[], completed=False,
                        stop_reason=None)
