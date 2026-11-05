"""연구자 실행 전용: 기존 Stage3 Test의 고정 5-fold 모델을 읽기 복원한다.

import 시 파일·자료·모델 접근이 없다. 실제 입력과 checkpoint는 연구자가
load_context/load_fold를 호출할 때만 읽는다. 원본 checkpoint 디렉터리에
lock/상태 파일을 쓰지 않는다. 모델 학습·선택·보정 적합은 하지 않는다.
전처리는 기존 Validation/Test helper가 원 Train subset에서 했던 것과
동일하게 재구성한다. 설명 기준도 해당 Train subset에서만 정한다.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import importlib
from importlib.metadata import version, PackageNotFoundError
import json
from pathlib import Path
import sys
from typing import Any, Callable


MODELS = ("structured_gru", "nursing_transformer", "late_logistic")
PANELS = (("DG_PPG", 2), ("TG_PG", 3), ("TG_PG", 4))


class XaiSourceError(ValueError):
    """환자 값이 없는 고정 오류 코드만 전달한다."""


def require(condition, code):
    if not condition:
        raise XaiSourceError(code)


def set_code_paths(root):
    """기존 Test 실행기와 같은 소스 우선순위를 사용한다."""
    root = Path(root)
    paths = (root / "src/stage3_clinical_metrics_20261022",
             root / "src/stage3_test_20261017",
             root / "src/stage3_validation_20261017",
             root / "src/stage3_resumable_20261016", root / "src")
    for path in paths:
        while str(path) in sys.path:
            sys.path.remove(str(path))
    sys.path[:0] = [str(path) for path in paths]


def _read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise XaiSourceError("REQUIRED_JSON_UNAVAILABLE") from None


def verify_predictions(expected, current, *, indices=None, pods=None, atol=2e-5):
    """저장된 Test 확률과 재추론 확률을 순수 배열 연산으로 대조한다.

atol은 절대 확률 오차이며 모델·설명 성능에 따라 자동 조정하지 않는다.
두 입력 모두 {model: [episode, POD]}이며 indices/pods는 비교할 범위다.
환자별 차이를 출력하거나 반환하지 않는다.
"""
    import numpy as np
    require(set(expected) == set(current) == set(MODELS), "REPLAY_MODEL_SET_CHANGED")
    require(isinstance(atol, (float, int)) and 0 < atol <= 1e-4,
            "REPLAY_TOLERANCE_INVALID")
    maximum = 0.0
    for name in MODELS:
        a, b = (np.asarray(v, dtype=float) for v in (expected[name], current[name]))
        require(a.ndim == b.ndim == 2 and a.shape == b.shape and a.shape[1] == 7,
                "REPLAY_PREDICTION_SHAPE_CHANGED")
        if indices is not None:
            a, b = a[indices], b[indices]
        if pods is not None:
            a, b = a[:, pods], b[:, pods]
        require(np.array_equal(np.isfinite(a), np.isfinite(b)), "REPLAY_POD_MASK_CHANGED")
        require(not np.isinf(a).any() and not np.isinf(b).any(), "REPLAY_INFINITY")
        valid = np.isfinite(a)
        require(valid.any(), "REPLAY_NO_VALID_PREDICTION")
        require(((a[valid] >= 0) & (a[valid] <= 1)).all()
                and ((b[valid] >= 0) & (b[valid] <= 1)).all(),
                "REPLAY_PROBABILITY_INVALID")
        maximum = max(maximum, float(np.max(np.abs(a[valid] - b[valid]))))
    require(maximum <= atol, "SAVED_TEST_PREDICTION_NOT_REPRODUCED")
    return {"status": "PASS", "maximum_absolute_probability_difference": maximum,
            "absolute_tolerance": float(atol)}


def build_static_interventions(prepared_train, train_indices):
    """원 Train 기준의 값만 만든다. 수술군 원핫은 설명에서도 고정한다.

수치 입력은 기존 결측 대체에 사용된 Train median으로 치환한다. EUS와
수술접근법/동반절제 원핫은 그룹 전체를 Train 최빈 범주로 치환한다.
이것은 XAI의 비교 기준이며 원래 전처리나 실제 예측값을 수정하지 않는다.
"""
    import numpy as np
    state = prepared_train.static_state
    x = np.asarray(prepared_train.x_static)
    idx = np.asarray(train_indices, dtype=int)
    require(x.ndim == 2 and len(idx) > 0 and (idx >= 0).all() and (idx < len(x)).all(),
            "TRAIN_REFERENCE_SHAPE_INVALID")
    names = list(state["numeric_columns"])
    reference = ((np.asarray(state["medians"]) - np.asarray(state["means"]))
                 / np.asarray(state["scales"]))
    require(reference.shape == (len(names),) and np.isfinite(reference).all(),
            "TRAIN_STATIC_REFERENCE_INVALID")
    result = [{"name": str(name), "indices": [i], "replacement": [float(reference[i])],
               "reference": "original_fold_train_median"}
              for i, name in enumerate(names)]
    cursor = len(names)
    groups = [(str(state["eus_column"]), 5)]
    groups += [(" / ".join(map(str, group)), len(group))
               for group in state["categorical_groups"]]
    for name, width in groups:
        indices = list(range(cursor, cursor + width))
        values = x[idx][:, indices]
        require(np.isin(values, (0, 1)).all() and np.all(values.sum(axis=1) == 1),
                "TRAIN_CATEGORICAL_REFERENCE_INVALID")
        mode = int(np.argmax(values.sum(axis=0)))
        replacement = [float(i == mode) for i in range(width)]
        result.append({"name": name, "indices": indices, "replacement": replacement,
                       "reference": "original_fold_train_mode"})
        cursor += width
    require(cursor + len(state["surgery_group_levels"]) == x.shape[1],
            "STATIC_FEATURE_ORDER_CHANGED")
    return result


def build_dynamic_interventions(prepared_train):
    """13개 값 채널: 0은 원 Train 관측값 평균을 표준화한 값이다.

관측/시차 mask는 모델 입력에 없다. 사건 POD와 길이·패딩은 보존하며
LOCF를 포함한 해당 사건의 누적 상태를 설명한다. 직접 측정 원기록의
인과적 효과 또는 원자료를 다시 전처리한 효과로 해석하지 않는다.
"""
    import numpy as np
    state = prepared_train.dynamic_state
    names = tuple(state.feature_names)
    values = np.asarray(prepared_train.event_values)
    require(values.ndim == 3 and values.shape[-1] == len(names) == 13,
            "DYNAMIC_FEATURE_ORDER_CHANGED")
    return [{"name": str(name), "index": i, "replacement": 0.0,
             "reference": "original_fold_observed_train_mean"}
            for i, name in enumerate(names)]


@dataclass(repr=False)
class FoldBundle:
    fold: int
    structured: Any
    text: Any
    head: Any
    prepared_test: Any
    prepared_train: Any
    train_indices: Any
    static_interventions: list
    dynamic_interventions: list
    selected_epochs: dict


@dataclass(repr=False)
class XaiContext:
    root: Path
    test_dir: Path
    checkpoint_dir: Path
    config: dict
    binding: dict
    inputs: Any
    episodes: tuple
    groups: Any
    provider: Any
    device: Any
    stored_fold_predictions: dict
    stored_ensemble_predictions: dict
    selected_epochs: list
    train_frame: Any = field(repr=False)
    train_groups: Any = field(repr=False)
    train_folds: Any = field(repr=False)
    modules: dict = field(repr=False)
    progress: Callable = field(repr=False)

    def load_fold(self, fold):
        """완료된 원 fold의 best_state와 고정 fusion만 복원한다. 쓰기 없음."""
        require(type(fold) is int and fold in range(5), "FOLD_INVALID")
        m, cfg = self.modules, self.config
        shared = m["shared"]
        load = m["load_checkpoint_payload"]
        fold_dir = self.checkpoint_dir / ("fold_" + str(fold))
        complete = load(fold_dir / "complete.pt")
        require(isinstance(complete, dict) and complete.get("binding") == self.binding["training_binding"]
                and complete.get("fold") == fold, "TRAIN_FOLD_COMPLETION_BINDING_CHANGED")
        del complete
        train, calibration, held = m["partitions"](self.train_folds, fold)
        self.progress({"stage": "RESTORE_ORIGINAL_TRAIN_PREPROCESSING", "fold": fold})
        prepared_train, prepared_test = shared.transform_validation(
            self.train_frame, self.train_groups, self.inputs.registry, self.groups, train,
            strict=m["strict"], features=m["features"], stage2=m["stage2"],
            prepare_fold=m["prepare_fold"])
        structured = m["StructuredGRUWrapper"](m["Stage3ModelConfig"](
            ablation="structured_only", **cfg["structured_model"]))
        enc = cfg["encoder"]
        text = m["NursingOnlyTransformer"](m["Stage3TransformerConfig"](
            ablation="structured_nursing_transformer", **cfg["text_model"]),
            bert=m["load_klue_encoder"](enc["model_name"], revision=enc["revision"],
                                       local_files_only=True))
        head = m["LogisticFusion"]()
        epochs = {"fold": fold}
        for phase, model in zip(MODELS, (structured, text, head)):
            expected = shared.phase_binding(phase, fold, cfg, self.binding["training_binding"],
                train, calibration, held, prepared_train,
                binding_factory=m["training_binding"], settings_factory=m["TrainingSettings"],
                fusion_settings_factory=m["FusionSettings"], model=model)
            payload = load(fold_dir / (phase + ".pt"))
            epoch = shared.restore_completed_model(model, payload, expected, phase=phase)
            del payload
            if epoch is not None:
                epochs[phase] = epoch
            model.to(self.device)
        saved = next(item for item in self.selected_epochs if item["fold"] == fold)
        require(epochs == saved, "TEST_SELECTED_EPOCHS_CHANGED")
        self.progress({"stage": "FROZEN_FOLD_READY", **epochs})
        return FoldBundle(fold, structured, text, head, prepared_test, prepared_train, train,
            build_static_interventions(prepared_train, train),
            build_dynamic_interventions(prepared_train), epochs)

    def verify_predictions(self, fold, predictions, *, indices=None, pods=None, atol=2e-5):
        require(fold in self.stored_fold_predictions, "FOLD_INVALID")
        return verify_predictions(self.stored_fold_predictions[fold], predictions,
                                  indices=indices, pods=pods, atol=atol)

    def batch(self, bundle, indices):
        """요청된 위치 순서로 기존 tensor 배치를 복사한다. 원본 배열을 공유하지 않는다.

        연구자 실행기는 원 Test의 배치 경계를 그대로 전달한다. 이 함수는
        배치를 정렬·중복제거·POD 절단하지 않으며 환자 ID/원문을 반환하지 않는다.
        """
        import numpy as np
        import torch
        indices = np.asarray(indices)
        require(indices.ndim == 1 and indices.size > 0 and indices.dtype.kind in "iu",
                "BATCH_INDICES_INVALID")
        require(bool(((indices >= 0) & (indices < len(self.episodes))).all()),
                "BATCH_INDEX_OUT_OF_RANGE")
        p = bundle.prepared_test
        return {
            "static": torch.as_tensor(np.array(p.x_static[indices], copy=True),
                                      dtype=torch.float32, device=self.device),
            "dynamic": torch.as_tensor(np.array(p.event_values[indices], copy=True),
                                       dtype=torch.float32, device=self.device),
            "lengths": torch.as_tensor(np.array(p.event_lengths[indices], copy=True),
                                       dtype=torch.int64, device=self.device),
            "pods": torch.as_tensor(np.array(p.event_pod_indices[indices], copy=True),
                                    dtype=torch.int64, device=self.device),
        }

    def episode_batch(self, bundle, index):
        """단일 episode 호환 API. 원래 배치가 필요하면 batch를 사용한다."""
        require(type(index) is int and 0 <= index < len(self.episodes), "EPISODE_INDEX_INVALID")
        return self.batch(bundle, [index])


def load_context(root, test_dir, checkpoint_dir, training_report, *, progress=None):
    """연구자 실행 시에만 기존 입력/고정 모델 바인딩에 접근한다.

Train 간호일지는 원 학습 입력 signature 대조 때문에 기존 loader가 읽는다.
대조 직후 해제하고 Train 텍스트를 토큰화하거나 다시 학습하지 않는다.
"""
    import numpy as np
    import torch
    root, test_dir, checkpoint_dir = (Path(p).resolve() for p in (root, test_dir, checkpoint_dir))
    set_code_paths(root)
    progress = progress or (lambda value: None)
    from clinical_source import validate_completed_contract
    import p3_stage3_validate_ensemble as shared
    from p3_stage3_test_ensemble import validate_resume_state
    from p3_stage3_training_checkpoint import load_checkpoint_payload, training_binding
    from p3_stage3_run_checkpoint import input_signature, source_signature
    from p3_stage3_fusion_experiments import (
        validate_config, source_config, load_nursing_training_inputs, aligned_registry,
        partitions, prepare_fold, CoverageProvider)
    from p3_stage3_gru_klue_model import Stage3ModelConfig, load_klue_encoder
    from p3_stage3_transformer_model import Stage3TransformerConfig
    from p3_stage3_fusion_models import StructuredGRUWrapper, NursingOnlyTransformer, LogisticFusion
    from p3_stage3_fusion_training import FusionSettings, _extract
    from p3_stage3_gru_klue_training import TrainingSettings
    from p3_stage3_pod_text import DailyNoteTokenizer
    from p3_stage3_test_source import load_test_inputs
    from transformers import AutoTokenizer

    progress({"stage": "VERIFY_COMPLETED_TEST_AND_TRAIN_BINDINGS"})
    manifest = _read_json(checkpoint_dir / "run.json")
    train_report = _read_json(training_report)
    shared.validate_training_report(train_report, manifest)
    report = _read_json(test_dir / "test.json")
    state = load_checkpoint_payload(test_dir / "inference_state.pt")
    binding = validate_completed_contract(report, state)
    require(binding["training_binding"] == manifest, "TEST_TRAINING_MANIFEST_CHANGED")
    versions = {"python": sys.version.split()[0]}
    for name in ("torch", "numpy", "transformers"):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = "ABSENT"
    require(manifest.get("versions") == versions, "TRAIN_RUNTIME_VERSIONS_CHANGED")
    require(manifest.get("source_digest") == source_signature(), "TRAIN_SOURCE_CHANGED")
    cfg = manifest["config"]
    validate_config(cfg)
    progress({"stage": "VERIFY_ORIGINAL_TRAIN_INPUTS", "model_training": "NOT_RUN"})
    train_inputs = load_nursing_training_inputs(source_config(cfg))
    train_frame = aligned_registry(train_inputs)
    require(manifest.get("input_digest") == input_signature(train_inputs, train_frame),
            "TRAIN_INPUT_BINDING_CHANGED")
    train_groups = np.asarray([e.surgery_group for e in train_inputs.episodes])
    train_folds = np.asarray([e.inner_fold for e in train_inputs.episodes])
    train_patients = {e.patient for e in train_inputs.episodes}
    del train_inputs, train_report
    strict = importlib.import_module("p3_stage1_logistic_strict")
    features = importlib.import_module("p3_stage2_feature_contract_v3_1")
    stage2 = importlib.import_module("p3_stage2_structured_dynamic_development_v3_1")
    temporal = importlib.import_module("p3_stage2_structured_dynamic_temporal_validation_v3_1")
    progress({"stage": "VERIFY_ORIGINAL_TEST_INPUTS"})
    inputs = load_test_inputs(cfg, root=root, run_name=binding["run_name"],
        data_as_of=binding["data_as_of"], strict=strict, stage2=stage2,
        temporal=temporal, features=features)
    require(inputs.test_metadata == binding["test_metadata"], "TEST_METADATA_CHANGED")
    require(input_signature(inputs, inputs.registry) == binding["test_digest"],
            "TEST_INPUT_BINDING_CHANGED")
    episodes = tuple(inputs.episodes)
    require(not train_patients.intersection(e.patient for e in episodes), "TRAIN_TEST_PATIENT_OVERLAP")
    del train_patients
    groups = np.asarray([e.surgery_group for e in episodes])
    complete, selections = validate_resume_state(state, binding, len(episodes))
    require(set(complete) == set(range(5)) and len(selections) == 5,
            "FIVE_COMPLETED_TEST_FOLDS_REQUIRED")
    probabilities = shared.equal_probability_mean(complete)
    del report, state
    device = torch.device("cuda" if cfg["text_training"]["require_cuda"] else "cpu")
    require(device.type != "cuda" or torch.cuda.is_available(), "CUDA_REQUIRED")
    if device.type == "cuda":
        require(cfg["text_training"]["expected_device_contains"] in torch.cuda.get_device_name(device),
                "TRAIN_GPU_POLICY_MISMATCH")
    stage2._set_determinism(cfg["text_training"]["seed"], torch)
    enc = cfg["encoder"]
    progress({"stage": "LOAD_LOCAL_TOKENIZER", "model_training": "NOT_RUN"})
    tokenizer = AutoTokenizer.from_pretrained(enc["model_name"], revision=enc["revision"],
        local_files_only=True, trust_remote_code=False)
    provider = CoverageProvider(DailyNoteTokenizer(episodes, inputs.notes, tokenizer,
        max_length=enc["max_length"], cache_episodes=enc["cache_episodes"]), episodes)
    modules = {name: value for name, value in locals().items() if name in {
        "shared", "load_checkpoint_payload", "partitions", "prepare_fold", "strict", "features",
        "stage2", "Stage3ModelConfig", "Stage3TransformerConfig", "StructuredGRUWrapper",
        "NursingOnlyTransformer", "LogisticFusion", "load_klue_encoder", "training_binding",
        "TrainingSettings", "FusionSettings", "_extract"}}
    progress({"stage": "XAI_INPUT_CONTEXT_READY", "ensemble_members": 5,
              "model_training": "NOT_RUN", "calibration_refit": False})
    return XaiContext(root, test_dir, checkpoint_dir, cfg, binding, inputs, episodes, groups,
        provider, device, complete, probabilities, selections, train_frame, train_groups,
        train_folds, modules, progress)
