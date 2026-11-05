"""연구자가 실행할 Stage3 재개 저장소. import 시 파일·자료 접근 없음.

모든 저장 내용은 서버 내부 전용이다. 원문/토큰을 저장하지 않으며,
완료 fold에는 재학습을 피하기 위한 배열 예측이 들어 있다.
Codex는 이 모듈을 실제 자료로 실행하거나 저장 파일을 열지 않는다.
"""
from __future__ import annotations

from dataclasses import asdict, is_dataclass
import hashlib
from importlib.metadata import version, PackageNotFoundError
import json
import os
from pathlib import Path
import sys

import numpy as np


class RunCheckpointError(ValueError):
    pass


def _digest_update(digest, value):
    """이미 메모리에 적재된 입력만 순서·내용까지 결속한다. 값은 출력하지 않는다."""
    if is_dataclass(value):
        value = asdict(value)
    if isinstance(value, dict):
        digest.update(b"dict")
        for key in sorted(value, key=str):
            _digest_update(digest, key)
            _digest_update(digest, value[key])
    elif isinstance(value, (list, tuple)):
        digest.update(str(len(value)).encode() + b"[")
        for item in value:
            _digest_update(digest, item)
    elif isinstance(value, np.ndarray):
        digest.update(str((value.shape, str(value.dtype))).encode())
        if value.dtype.hasobject:
            for item in value.flat:
                _digest_update(digest, item)
        else:
            digest.update(np.ascontiguousarray(value).tobytes())
    else:
        encoded = (type(value).__name__ + ":" + str(value)).encode("utf-8")
        digest.update(str(len(encoded)).encode() + b":" + encoded)


def input_signature(inputs, frame):
    """환자 키, fold, outcome, 입퇴원창, 간호일지, Registry 내용 변경을 탐지한다."""
    digest = hashlib.sha256()
    _digest_update(digest, inputs.episodes)
    _digest_update(digest, inputs.notes)
    for name in ("event_cutoffs", "locked_folds", "held_out_patients"):
        _digest_update(digest, getattr(inputs, name, None))
    _digest_update(digest, list(frame.columns))
    _digest_update(digest, frame.to_numpy())
    return digest.hexdigest()


def source_signature():
    """재개와 직접 관련된 소스 변경 시 예전 checkpoint 재사용을 차단한다."""
    root = Path(__file__).parent
    names = (
        "p3_stage3_run_checkpoint.py", "p3_stage3_training_checkpoint.py",
        "p3_stage3_fusion_experiments.py", "p3_stage3_fusion_training.py",
        "p3_stage3_gru_klue_training.py", "p3_stage3_transformer_development.py",
        "p3_stage3_fusion_models.py", "p3_stage3_transformer_model.py",
        "p3_stage3_gru_klue_model.py", "p3_stage3_pod_text.py",
        "p3_stage3_gru_klue_development.py", "p3_stage3_existing_train_source.py",
        "p3_stage3_nursing_note_source.py", "p3_stage2_feature_contract_v3_1.py",
        "p3_stage2_structured_dynamic_development_v3_1.py", "p3_stage1_logistic_strict.py",
    )
    digest = hashlib.sha256()
    for name in names:
        _digest_update(digest, name)
        path = root / name
        if not path.is_file():
            path = root.parent / name
        digest.update(path.read_bytes() if path.is_file() else b"ABSENT")
    return digest.hexdigest()


def atomic_json_save(payload, path, *, overwrite=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.flush()
        os.fsync(handle.fileno())
    if overwrite:
        os.replace(temporary, path)
    else:
        try:
            os.link(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


class RunCheckpointStore:
    """한 실행 디렉터리에 manifest·fold 완료본·phase별 최신 상태만 유지한다."""
    def __init__(self, directory, *, config, selected_folds, input_digest, resume):
        self.directory = Path(directory)
        self.resume = resume
        self._lock_handle = None
        self.manifest_path = self.directory / "run.json"
        versions = {"python": sys.version.split()[0]}
        for name in ("torch", "numpy", "transformers"):
            try:
                versions[name] = version(name)
            except PackageNotFoundError:
                versions[name] = "ABSENT"
        self.binding = {"schema": "stage3_run_v1", "config": config,
                        "folds": selected_folds, "input_digest": input_digest,
                        "source_digest": source_signature(), "versions": versions}
        if resume and not self.manifest_path.exists():
            raise RunCheckpointError("RESUME_CHECKPOINT_MANIFEST_MISSING")
        self.directory.mkdir(parents=True, exist_ok=True)
        self._lock_handle = (self.directory / "run.lock").open("a+b")
        try:
            if os.name == "nt":
                import msvcrt
                self._lock_handle.seek(0)
                if not self._lock_handle.read(1):
                    self._lock_handle.write(b"0")
                    self._lock_handle.flush()
                self._lock_handle.seek(0)
                msvcrt.locking(self._lock_handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self._lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.close()
            raise RunCheckpointError("CHECKPOINT_RUN_ALREADY_ACTIVE") from None
        if self.manifest_path.exists():
            if not resume:
                raise RunCheckpointError("CHECKPOINT_DIRECTORY_EXISTS_USE_RESUME")
            try:
                saved = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            except (ValueError, OSError):
                raise RunCheckpointError("CHECKPOINT_MANIFEST_INVALID") from None
            if saved != self.binding:
                raise RunCheckpointError("CHECKPOINT_CONFIG_SOURCE_OR_INPUT_CHANGED")
        else:
            if resume:
                raise RunCheckpointError("RESUME_CHECKPOINT_MANIFEST_MISSING")
            if any(p.name != "run.lock" for p in self.directory.iterdir()):
                raise RunCheckpointError("CHECKPOINT_DIRECTORY_NOT_EMPTY")
            atomic_json_save(self.binding, self.manifest_path)

    def close(self):
        if getattr(self, "_lock_handle", None) is not None:
            self._lock_handle.close()
            self._lock_handle = None

    def __del__(self):
        self.close()

    def fold_directory(self, fold):
        return self.directory / ("fold_" + str(fold))

    def load_fold(self, fold):
        from p3_stage3_training_checkpoint import load_checkpoint_payload
        path = self.fold_directory(fold) / "complete.pt"
        if not self.resume or not path.exists():
            return None
        payload = load_checkpoint_payload(path)
        if payload.get("binding") != self.binding or payload.get("fold") != fold:
            raise RunCheckpointError("FOLD_CHECKPOINT_BINDING_INVALID")
        return payload

    def save_fold(self, fold, result):
        from p3_stage3_training_checkpoint import atomic_torch_save
        atomic_torch_save({"binding": self.binding, "fold": fold,
                           "probabilities": result.probabilities,
                           "summaries": result.summaries},
                          self.fold_directory(fold) / "complete.pt")
