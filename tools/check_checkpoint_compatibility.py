"""연구자 실행 전용: 환자 입력을 열지 않는 5-fold 체크포인트 제한 검사.

연구 산출물 중 run.json과 15개 phase .pt만 읽는다. 추가로 현재 TOML,
서명 대상 소스와 로컬 공개 BERT config를 읽는다. DB/CSV/fold 입력/보고서/
complete.pt/환자별 예측은 읽지 않는다. 학습·forward·다운로드·저장은 없다.
이 모듈의 import 자체는 표준 라이브러리 정의만 적재한다.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from copy import deepcopy
import gc
import importlib
from importlib.metadata import PackageNotFoundError, version
import io
import json
import logging
import os
from pathlib import Path
import re
import sys
import tomllib
import warnings

ROOT = Path(__file__).resolve().parents[1]
PHASES = ("structured_gru", "nursing_transformer", "late_logistic")
PATH_FIELDS = ("database", "strict_stage1_config_path")
PROJECT_PREFIXES = ("p0_", "p1_", "p2_", "p3_", "clinical_", "xai_")
STATUS = {"PASS", "FAIL", "NOT_CHECKED", "MATCH", "DIFFERENT", "PATH_FIELDS_ONLY",
          "NONPATH_DIFFERENCE", "STARTED", "LIMITED_CHECK_COMPLETE", "INCOMPLETE"}
CODES = {"ARGUMENT_INVALID", "MANIFEST_INVALID", "CONFIG_INVALID", "RUNTIME_UNAVAILABLE",
         "MIXED_PROJECT_IMPORT", "ENCODER_CONFIG_UNAVAILABLE", "SAFE_LOAD_REJECTED_OR_UNAVAILABLE",
         "PHASE_METADATA_INVALID", "PHASE_NOT_COMPLETE", "MODEL_STATE_MISSING", "MODEL_STATE_INVALID",
         "MODEL_SCHEMA_DIFFERENT", "STORED_MODEL_SCHEMA_DIFFERENT", "MODEL_WEIGHTS_NONFINITE",
         "MODEL_BUILD_OR_STRICT_LOAD_FAILED", "PROVENANCE_UNAVAILABLE"}


class CheckError(ValueError):
    pass


class SafeArgumentParser(argparse.ArgumentParser):
    def error(self, message):
        # argparse의 기본 오류는 사용자가 넣은 경로/인수를 그대로 표시한다.
        raise CheckError("ARGUMENT_INVALID")


def require(condition, code):
    if not condition:
        raise CheckError(code)


def emit(section, status, *, fold=None, phase=None, count=None, code=None):
    """임의 payload·오류·경로를 출력하지 않는 고정 스키마."""
    sections = {"scope", "manifest", "current_config", "source_exact", "environment_exact",
                "config_exact", "config_difference_kind", "safe_load", "phase_metadata",
                "strict_model_load", "stored_model_schema", "phase_file_count", "summary",
                "patient_input_binding", "full_phase_binding", "preprocessing_reproduction",
                "training_report_selection", "fold_prediction_completion", "prediction_reproduction",
                "gpu_runtime", "runtime_dependencies", "encoder_config", "package_imports"}
    require(section in sections and status in STATUS, "OUTPUT_CONTRACT_INVALID")
    row = {"section": section, "status": status}
    if fold is not None:
        require(type(fold) is int and fold in range(5), "OUTPUT_CONTRACT_INVALID")
        row["fold"] = fold
    if phase is not None:
        require(phase in PHASES, "OUTPUT_CONTRACT_INVALID")
        row["phase"] = phase
    if count is not None:
        require(type(count) is int and 0 <= count <= 15, "OUTPUT_CONTRACT_INVALID")
        row["count"] = count
    if code is not None:
        require(code in CODES, "OUTPUT_CONTRACT_INVALID")
        row["code"] = code
    print("[checkpoint.compat] " + json.dumps(row, ensure_ascii=False), flush=True)


def fixed_code(exc, fallback):
    """자체 고정 코드만 전달한다. 외부 예외의 str/repr는 만들지 않는다."""
    if type(exc) is CheckError and len(exc.args) == 1 and exc.args[0] in CODES:
        return exc.args[0]
    return fallback


@contextmanager
def quiet_dependencies():
    """라이브러리 경고/예외 원문이 stdout 또는 stderr로 유출되지 않게 한다."""
    previous = logging.root.manager.disable
    logging.disable(logging.CRITICAL)
    try:
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            yield
    finally:
        logging.disable(previous)


def validate_config_shape(config):
    require(type(config) is dict, "CONFIG_INVALID")
    required = ("structured_model", "text_model", "encoder", "structured_training",
                "text_training", "fusion_training", "runtime", "source")
    require(all(type(config.get(k)) is dict for k in required), "CONFIG_INVALID")
    enc = config["encoder"]
    require(enc.get("model_name") == "klue/bert-base" and
            type(enc.get("revision")) is str and
            re.fullmatch(r"[0-9a-f]{40}", enc["revision"]) is not None,
            "ENCODER_CONTRACT_INVALID")
    require(type(config["text_training"].get("require_cuda")) is bool,
            "CONFIG_INVALID")


def validate_manifest(manifest):
    require(type(manifest) is dict and manifest.get("schema") == "stage3_run_v1",
            "MANIFEST_INVALID")
    require(manifest.get("folds") == list(range(5)) and
            all(type(v) is int for v in manifest["folds"]), "FIVE_FOLDS_REQUIRED")
    for key in ("source_digest", "input_digest"):
        require(type(manifest.get(key)) is str and
                re.fullmatch(r"[0-9a-f]{64}", manifest[key]) is not None,
                "MANIFEST_INVALID")
    require(type(manifest.get("versions")) is dict and
            set(manifest["versions"]) == {"python", "torch", "numpy", "transformers"} and
            all(type(v) is str for v in manifest["versions"].values()), "MANIFEST_INVALID")
    validate_config_shape(manifest.get("config"))


def compare_config(current, saved):
    if current == saved:
        return "MATCH", "MATCH"
    left, right = deepcopy(current), deepcopy(saved)
    for config in (left, right):
        for name in PATH_FIELDS:
            config.get("source", {}).pop(name, None)
    return "DIFFERENT", "PATH_FIELDS_ONLY" if left == right else "NONPATH_DIFFERENCE"


def check_phase_metadata(payload, manifest, fold, phase):
    """저장 메타데이터의 내부 정합성만 확인한다. 입력 digest는 재계산하지 않는다."""
    require(phase in PHASES and type(fold) is int and fold in range(5), "PHASE_INVALID")
    require(type(payload) is dict and payload.get("completed") is True, "PHASE_NOT_COMPLETE")
    binding = payload.get("binding")
    require(type(binding) is dict and type(binding.get("fold")) is int and
            binding.get("fold") == fold, "PHASE_METADATA_INVALID")
    config = manifest["config"]
    text = phase == "nursing_transformer"
    if phase == "late_logistic":
        expected_engine = phase
        expected_context = manifest
        expected_settings = config["fusion_training"]
        expected_runtime = {**config["runtime"],
                            "structured_training": config["structured_training"],
                            "text_training": config["text_training"]}
        require(type(payload.get("epoch")) is int and payload["epoch"] >= 0,
                "PHASE_METADATA_INVALID")
        state = payload.get("model")
    else:
        expected_engine = "transformer_calendar_pod_v1" if text else "gru_event_v1"
        expected_context = {"run": manifest, "phase": phase, "fold": fold}
        expected_settings = config["text_training" if text else "structured_training"]
        expected_runtime = {"device_type": "cuda" if config["text_training"]["require_cuda"] else "cpu",
                            "text_enabled": text}
        if text:
            expected_runtime.update(config["runtime"])
        require(type(payload.get("version")) is int and payload["version"] == 1 and
                type(payload.get("best_epoch")) is int and
                type(payload.get("last_completed_epoch")) is int and
                1 <= payload["best_epoch"] <= payload["last_completed_epoch"],
                "PHASE_METADATA_INVALID")
        require(type(binding.get("model_state_schema")) is dict, "PHASE_METADATA_INVALID")
        state = payload.get("best_state")
    require(binding.get("engine") == expected_engine and
            binding.get("context") == expected_context and
            binding.get("settings") == expected_settings and
            binding.get("runtime") == expected_runtime, "PHASE_METADATA_INVALID")
    require(type(binding.get("array_shapes")) is dict and
            type(binding.get("index_digest")) is dict and
            set(binding["index_digest"]) == {"train", "held"} and
            all(type(v) is str and re.fullmatch(r"[0-9a-f]{64}", v)
                for v in binding["index_digest"].values()), "PHASE_METADATA_INVALID")
    require(isinstance(state, dict) and bool(state), "MODEL_STATE_MISSING")
    return state


def verify_package_imports():
    """원래 프로젝트의 같은 이름 모듈과 공개 초안 모듈이 섞이면 실패한다."""
    for name, module in tuple(sys.modules.items()):
        if name.startswith(PROJECT_PREFIXES):
            filename = getattr(module, "__file__", None)
            require(type(filename) is str and Path(filename).resolve().is_relative_to(ROOT / "src"),
                    "MIXED_PROJECT_IMPORT")


class Runtime:
    def __init__(self):
        # 현재 프로세스에만 적용. 네트워크 fallback과 모델 cache 쓰기를 요구하지 않는다.
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        sys.dont_write_bytecode = True
        verify_package_imports()
        paths = [str(ROOT / "src/stage3_resumable_20261016"), str(ROOT / "src")]
        sys.path[:] = paths + [p for p in sys.path if p not in paths]
        self.torch = importlib.import_module("torch")
        self.models = importlib.import_module("p3_stage3_fusion_models")
        self.gru = importlib.import_module("p3_stage3_gru_klue_model")
        self.transformer = importlib.import_module("p3_stage3_transformer_model")
        self.run_checkpoint = importlib.import_module("p3_stage3_run_checkpoint")
        self.hf = importlib.import_module("transformers")
        verify_package_imports()
        expected_modules = (
            (self.models, ROOT / "src/p3_stage3_fusion_models.py"),
            (self.gru, ROOT / "src/p3_stage3_gru_klue_model.py"),
            (self.transformer, ROOT / "src/p3_stage3_transformer_model.py"),
            (self.run_checkpoint, ROOT / "src/stage3_resumable_20261016/p3_stage3_run_checkpoint.py"),
        )
        require(all(Path(m.__file__).resolve() == p.resolve() for m, p in expected_modules),
                "MIXED_PROJECT_IMPORT")
        self.encoder_config = None

    def versions(self):
        found = {"python": sys.version.split()[0]}
        for name in ("torch", "numpy", "transformers"):
            try:
                found[name] = version(name)
            except PackageNotFoundError:
                found[name] = "ABSENT"
        return found

    def source_signature(self):
        # 기존 16개 소스의 순서·framing·인접/부모 검색 규칙을 그대로 재사용한다.
        return self.run_checkpoint.source_signature()

    def load_encoder_config(self, config):
        enc = config["encoder"]
        value = self.hf.AutoConfig.from_pretrained(enc["model_name"], revision=enc["revision"],
                    local_files_only=True, trust_remote_code=False)
        require(getattr(value, "model_type", None) == "bert", "ENCODER_CONFIG_INVALID")
        self.encoder_config = value

    def build_model(self, phase, config):
        if phase == "structured_gru":
            return self.models.StructuredGRUWrapper(self.gru.Stage3ModelConfig(
                ablation="structured_only", **config["structured_model"]))
        if phase == "late_logistic":
            return self.models.LogisticFusion()
        require(self.encoder_config is not None, "ENCODER_CONFIG_UNAVAILABLE")
        # 구조만 생성한다. from_pretrained 모델 가중치 로더는 호출하지 않는다.
        bert = self.hf.AutoModel.from_config(deepcopy(self.encoder_config),
                    trust_remote_code=False, add_pooling_layer=False)
        return self.models.NursingOnlyTransformer(self.transformer.Stage3TransformerConfig(
            ablation="structured_nursing_transformer", **config["text_model"]), bert=bert)

    def safe_load(self, path):
        # allowlist 추가, weights_only=False 및 예외 후 unsafe 재시도는 허용하지 않는다.
        return self.torch.load(path, map_location="cpu", weights_only=True)

    def strict_load(self, model, state, stored_schema=None):
        require(all(type(k) is str and self.torch.is_tensor(v) for k, v in state.items()),
                "MODEL_STATE_INVALID")
        actual = {k: {"shape": list(v.shape), "dtype": str(v.dtype)} for k, v in state.items()}
        expected = {k: {"shape": list(v.shape), "dtype": str(v.dtype)}
                    for k, v in model.state_dict().items()}
        require(actual == expected, "MODEL_SCHEMA_DIFFERENT")
        require(all(not (v.is_floating_point() or v.is_complex()) or
                    bool(self.torch.isfinite(v).all()) for v in state.values()),
                "MODEL_WEIGHTS_NONFINITE")
        if stored_schema is not None:
            require(actual == stored_schema, "STORED_MODEL_SCHEMA_DIFFERENT")
        model.load_state_dict(state, strict=True)
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        # forward/추론은 하지 않는다.


def not_checked_sections():
    for section in ("patient_input_binding", "full_phase_binding", "preprocessing_reproduction",
                    "training_report_selection", "fold_prediction_completion", "prediction_reproduction",
                    "gpu_runtime"):
        emit(section, "NOT_CHECKED")


def run(args, *, runtime_factory=Runtime):
    emit("scope", "STARTED")
    not_checked_sections()
    try:
        # 연구 산출물은 run.json 하나와 아래 고정 phase명 15개만 읽는다.
        manifest = json.loads((Path(args.checkpoint_dir) / "run.json").read_text(encoding="utf-8"))
        validate_manifest(manifest)
    except Exception:
        emit("manifest", "FAIL", code="MANIFEST_INVALID")
        emit("summary", "INCOMPLETE")
        return 2
    emit("manifest", "PASS")
    try:
        config = tomllib.loads(Path(args.config).read_text(encoding="utf-8-sig"))
        validate_config_shape(config)
    except Exception:
        emit("current_config", "FAIL", code="CONFIG_INVALID")
        emit("summary", "INCOMPLETE")
        return 2
    emit("current_config", "PASS")
    exact, difference = compare_config(config, manifest["config"])
    emit("config_exact", exact)
    emit("config_difference_kind", difference)
    try:
        with quiet_dependencies():
            runtime = runtime_factory()
    except Exception as exc:
        emit("runtime_dependencies", "FAIL", code=fixed_code(exc, "RUNTIME_UNAVAILABLE"))
        emit("summary", "INCOMPLETE")
        return 2
    emit("package_imports", "PASS")
    provenance_skipped = False
    try:
        with quiet_dependencies():
            source_match = runtime.source_signature() == manifest["source_digest"]
            env_match = runtime.versions() == manifest["versions"]
        emit("source_exact", "MATCH" if source_match else "DIFFERENT")
        emit("environment_exact", "MATCH" if env_match else "DIFFERENT")
    except Exception:
        provenance_skipped = True
        emit("source_exact", "NOT_CHECKED", code="PROVENANCE_UNAVAILABLE")
        emit("environment_exact", "NOT_CHECKED", code="PROVENANCE_UNAVAILABLE")
    encoder_ready = False
    try:
        with quiet_dependencies():
            runtime.load_encoder_config(config)
        encoder_ready = True
        emit("encoder_config", "PASS")
    except Exception:
        emit("encoder_config", "NOT_CHECKED", code="ENCODER_CONFIG_UNAVAILABLE")
    checked, failed, skipped = 0, False, provenance_skipped
    for fold in range(5):
        for phase in PHASES:
            payload = model = state = None
            try:
                with quiet_dependencies():
                    payload = runtime.safe_load(Path(args.checkpoint_dir) / f"fold_{fold}" / f"{phase}.pt")
                checked += 1
                emit("safe_load", "PASS", fold=fold, phase=phase)
            except Exception:
                failed = True
                emit("safe_load", "FAIL", fold=fold, phase=phase, code="SAFE_LOAD_REJECTED_OR_UNAVAILABLE")
                emit("strict_model_load", "NOT_CHECKED", fold=fold, phase=phase)
                continue
            try:
                state = check_phase_metadata(payload, manifest, fold, phase)
                emit("phase_metadata", "PASS", fold=fold, phase=phase)
            except Exception as exc:
                failed = True
                emit("phase_metadata", "FAIL", fold=fold, phase=phase,
                     code=fixed_code(exc, "PHASE_METADATA_INVALID"))
                emit("strict_model_load", "NOT_CHECKED", fold=fold, phase=phase)
                payload = None
                continue
            if phase == "nursing_transformer" and not encoder_ready:
                skipped = True
                emit("strict_model_load", "NOT_CHECKED", fold=fold, phase=phase)
                payload = state = None
                continue
            try:
                with quiet_dependencies():
                    model = runtime.build_model(phase, config)
                    runtime.strict_load(model, state, payload["binding"].get("model_state_schema"))
                    verify_package_imports()
                emit("strict_model_load", "PASS", fold=fold, phase=phase)
            except Exception as exc:
                failed = True
                emit("strict_model_load", "FAIL", fold=fold, phase=phase,
                     code=fixed_code(exc, "MODEL_BUILD_OR_STRICT_LOAD_FAILED"))
            finally:
                payload = model = state = None
                gc.collect()
    emit("phase_file_count", "PASS" if checked == 15 else "FAIL", count=checked)
    # 전체 호환 PASS가 아니다. 출처 불일치와 구조 검사 결과는 별도로 보고한다.
    emit("summary", "INCOMPLETE" if failed or skipped else "LIMITED_CHECK_COMPLETE")
    return 2 if failed or skipped else 0


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = SafeArgumentParser(description="연구자 실행용: 환자 입력 없이 체크포인트의 제한된 호환성 검사")
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--config", default=str(ROOT / "src/stage3_resumable_20261016/p3_stage3_fusion_resumable_v1.toml"))
    try:
        args = parser.parse_args(argv)
        return run(args)
    except KeyboardInterrupt:
        emit("summary", "INCOMPLETE")
        return 130
    except Exception:
        emit("summary", "INCOMPLETE")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
