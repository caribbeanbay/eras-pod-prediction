"""EXAONE 4.0 32B-AWQ의 고정 청크 인코더와 원내 GPU 합성 벤치마크."""
import argparse
import json
import math
import os
import re
import sys
import tempfile
import time
from hashlib import sha256
from importlib import metadata
from pathlib import Path

MODEL_ID = "LGAI-EXAONE/EXAONE-4.0-32B-AWQ"
REVISION = "1ce84bc0d0ea5a18e49b163584214cf5b74f34d2"
HIDDEN_SIZE = 5120
CHUNK_TOKENS = 512
BATCH_SIZE = 1
PODS = 7
# Transformers용 이름과 GPTQModel 레이어의 식별자는 표기 순서가 다르다.
AWQ_BACKEND = "torch_awq"
AWQ_QUANT_TYPE = "awq_torch"
CUBLAS_WORKSPACE = ":4096:8"


class EncoderError(RuntimeError):
    def __init__(self, code, *, synthetic_checks=None):
        self.code = code
        self.synthetic_checks = synthetic_checks
        super().__init__(code)


def need(condition, code):
    if not condition:
        raise EncoderError(code)


def offline():
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")


def package_version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def runtime_contract():
    offline()
    import torch
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != CUBLAS_WORKSPACE:
        need(not torch.cuda.is_initialized(), "CUBLAS_CONFIG_REQUIRES_FRESH_PROCESS")
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = CUBLAS_WORKSPACE
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.benchmark = False
    need(torch.cuda.is_available(), "CUDA_UNAVAILABLE")
    gpu = torch.cuda.get_device_properties(0)
    need("RTX 5090" in gpu.name and (gpu.major, gpu.minor) == (12, 0), "RTX_5090_REQUIRED")
    packages = ("torch", "transformers", "accelerate", "safetensors", "huggingface-hub",
                "tokenizers", "gptqmodel", "autoawq", "autoawq-kernels", "triton", "numpy")
    return {"model_id": MODEL_ID, "revision": REVISION, "chunk_tokens": CHUNK_TOKENS,
            "batch_size": BATCH_SIZE, "embedding_dim": HIDDEN_SIZE, "pod_count": PODS,
            "quantization": "AWQ_INT4_GEMM_GROUP128", "awq_backend": AWQ_BACKEND,
            "awq_layer_type": AWQ_QUANT_TYPE,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "determinism_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
            "compute_dtype": "float16", "attention": "sdpa",
            "document_format": "C_daily_string_without_prompt_or_added_special_tokens",
            "pooling": "last_token_l2_then_cumulative_mean_of_all_chunks", "device": gpu.name,
            "capability": [gpu.major, gpu.minor], "device_total_bytes": int(gpu.total_memory),
            "cuda_build": str(torch.version.cuda), "packages": {p: package_version(p) for p in packages},
            "encoder_sha256": sha256(Path(__file__).read_bytes()).hexdigest()}


def snapshot():
    import public_model_cache as cache
    need((MODEL_ID, REVISION) == (cache.MODEL_ID, cache.REVISION), "SNAPSHOT_REVISION_MISMATCH")
    try:
        path = cache.cached_snapshot()
    except cache.CacheIssue as error:
        raise EncoderError(error.code) from error
    except OSError as error:
        raise EncoderError(cache.error_code(error)) from error
    need(path.name == REVISION, "SNAPSHOT_REVISION_MISMATCH")
    cfg = json.loads((path/"config.json").read_text(encoding="utf-8"))
    quant = cfg.get("quantization_config", {})
    need(cfg.get("model_type") == "exaone4" and cfg.get("hidden_size") == HIDDEN_SIZE
         and cfg.get("num_hidden_layers") == 64 and cfg.get("architectures") == ["Exaone4ForCausalLM"]
         and quant.get("quant_method") == "awq" and quant.get("bits") == 4
         and quant.get("group_size") == 128 and quant.get("version") == "gemm"
         and quant.get("zero_point") is True, "WRONG_MODEL_CONFIG")
    return path


def model_load_kwargs(transformers_version, torch):
    release = re.match(r"^(\d+)\.(\d+)", transformers_version)
    need(release is not None, "TRANSFORMERS_VERSION_UNRECOGNIZED")
    version = tuple(map(int, release.groups()))
    need(version >= (4, 54), "TRANSFORMERS_EXAONE4_SUPPORT_REQUIRED")
    dtype_key = "dtype" if version >= (4, 56) else "torch_dtype"
    return {"local_files_only": True, "trust_remote_code": False, "use_safetensors": True,
            "device_map": {"": 0}, dtype_key: torch.float16, "attn_implementation": "sdpa"}


def _ignore_stage(stage):
    pass


class Embedder:
    """동결한 EXAONE의 일별 토큰 청크를 한 번씩 읽어, POD별 누적 특성을 CPU에 만든다."""
    def __init__(self, mark_stage=_ignore_stage):
        offline()
        runtime_contract()
        mark_stage("TRANSFORMERS_IMPORT")
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer, AwqConfig
        mark_stage("SNAPSHOT_CONFIG")
        path = snapshot()
        mark_stage("TOKENIZER_LOAD")
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        mark_stage("MODEL_LOAD")
        model = AutoModelForCausalLM.from_pretrained(
            path, quantization_config=AwqConfig(backend=AWQ_BACKEND),
            **model_load_kwargs(transformers.__version__, torch),
        )
        mark_stage("DECODER_CHECK")
        # Only the native decoder is retained; the vocabulary projection is never evaluated.
        self.decoder = model.model.requires_grad_(False).eval()
        need(model.config.model_type == "exaone4" and len(self.decoder.layers) == 64,
             "DECODER_ARCHITECTURE_CHANGED")
        need(bool(getattr(model, "is_quantized", False)), "QUANTIZED_BACKEND_REQUIRED")
        for value in self.decoder.parameters():
            need(value.device.type == "cuda" and value.device.index == 0, "GPU_WEIGHTS_REQUIRED")
        quant_layers = [layer for layer in self.decoder.modules() if hasattr(layer, "qweight")]
        need(quant_layers, "AWQ_WEIGHTS_REQUIRED")
        need(all(getattr(layer, "QUANT_TYPE", None) == AWQ_QUANT_TYPE for layer in quant_layers),
             "AWQ_BACKEND_MISMATCH")
        need(all(layer.qweight.device == torch.device("cuda:0") for layer in quant_layers),
             "GPU_WEIGHTS_REQUIRED")
        self.stats = {}
        del model

    def chunk_vector(self, tokens):
        import torch
        need(0 < len(tokens) <= CHUNK_TOKENS, "INVALID_CHUNK_LENGTH")
        ids = torch.tensor([tokens], device="cuda:0", dtype=torch.long)
        with torch.inference_mode():
            # batch=1 without padding: last position is always the last content token.
            h = self.decoder(input_ids=ids, use_cache=False, output_hidden_states=False,
                             output_attentions=False, return_dict=True).last_hidden_state
            last = h[0, -1].float()
            norm = last.norm()
            need(bool(torch.isfinite(norm).item()) and norm.item() > 0, "INVALID_EMBEDDING")
            return (last / norm).cpu().numpy()

    def embed_days(self, days):
        import numpy as np
        vectors = np.zeros((len(days), PODS, HIDDEN_SIZE), dtype=np.float32)
        payload_tokens = forwarded_tokens = chunks = full_chunks = 0
        for i, episode in enumerate(days):
            need(len(episode) == PODS, "WRONG_POD_AXIS")
            total = np.zeros(HIDDEN_SIZE, dtype=np.float32)
            count = 0
            for pod, day in enumerate(episode):
                if day:
                    ids = self.tokenizer(day, add_special_tokens=False, truncation=False,
                                         verbose=False)["input_ids"]
                    payload_tokens += len(ids)
                    for start in range(0, len(ids), CHUNK_TOKENS):
                        chunk = ids[start:start + CHUNK_TOKENS]
                        total += self.chunk_vector(chunk)
                        count += 1
                        chunks += 1
                        forwarded_tokens += len(chunk)
                        full_chunks += int(len(chunk) == CHUNK_TOKENS)
                if count:
                    vectors[i,pod] = total / count
        need(payload_tokens == forwarded_tokens, "TOKEN_COVERAGE_CHANGED")
        self.stats = {"tokens": forwarded_tokens, "chunks": chunks, "full_chunks": full_chunks}
        return vectors


def check_short_prefix(cold, before, short, after):
    """동일 합성 문서의 반복 변동, 빈 POD의 승계, 미래 기록 추가 효과를 따로 기록한다."""
    import numpy as np

    need(all(a.shape == (1, PODS, HIDDEN_SIZE) and np.isfinite(a).all()
             for a in (cold, before, short, after)), "INVALID_PREFIX_PROBE")
    rtol, atol = 1e-4, 1e-5

    def difference(observed, reference):
        outside = ~np.isclose(observed, reference, rtol=rtol, atol=atol)
        return {"outside_tolerance": int(np.count_nonzero(outside)),
                "max_abs_difference": float(np.max(np.abs(observed - reference)))}

    checks = {
        "rtol": rtol, "atol": atol,
        "empty_pod_exact": bool(np.array_equal(short[0, 1], short[0, 0])),
        "cold_to_warm_same_input": difference(before[0, 0], cold[0, 0]),
        "warm_same_input_repeat": difference(after[0, 0], before[0, 0]),
        "future_vs_warm_before": difference(short[0, 0], before[0, 0]),
        "future_vs_warm_after": difference(short[0, 0], after[0, 0]),
        "original_cold_comparison": difference(short[0, 0], cold[0, 0]),
    }
    if not checks["empty_pod_exact"]:
        raise EncoderError("EMPTY_POD_CARRY_FORWARD_CHANGED", synthetic_checks=checks)
    for name, code in (("warm_same_input_repeat", "SAME_INPUT_REPEAT_MISMATCH"),
                       ("cold_to_warm_same_input", "SAME_INPUT_WARMUP_MISMATCH"),
                       ("future_vs_warm_before", "END_TO_END_PREFIX_MISMATCH"),
                       ("future_vs_warm_after", "END_TO_END_PREFIX_MISMATCH"),
                       ("original_cold_comparison", "END_TO_END_PREFIX_MISMATCH")):
        if checks[name]["outside_tolerance"]:
            raise EncoderError(code, synthetic_checks=checks)
    return checks


def benchmark(mark_stage=_ignore_stage):
    mark_stage("RUNTIME_CHECK")
    import numpy as np
    offline()
    import torch
    contract = runtime_contract()
    torch.cuda.synchronize(0)
    free_before, total = torch.cuda.mem_get_info(0)
    torch.cuda.reset_peak_memory_stats(0)
    begin = time.perf_counter()
    encoder = Embedder(mark_stage)
    torch.cuda.synchronize(0)
    load_seconds = time.perf_counter() - begin
    load_peak = torch.cuda.max_memory_allocated(0)
    load_reserved = torch.cuda.max_memory_reserved(0)
    free_loaded, _ = torch.cuda.mem_get_info(0)

    mark_stage("SHORT_WARMUP")
    warmup = "SYNTHETIC 가상 입력 점검 example. "
    prefix_only = [(warmup,) + ("",) * 6]
    first = encoder.embed_days(prefix_only)
    need(np.isfinite(first).all() and first.shape == (1, 7, HIDDEN_SIZE), "WARMUP_FAILED")
    # AWQ/attention may compile additional kernels for a full-length chunk.
    # Pay that first-use cost before either measured workload.
    mark_stage("FULL_CHUNK_WARMUP")
    warm_ids = encoder.tokenizer(warmup * CHUNK_TOKENS, add_special_tokens=False,
                                 truncation=False, verbose=False)["input_ids"][:CHUNK_TOKENS]
    need(len(warm_ids) == CHUNK_TOKENS, "FULL_CHUNK_WARMUP_INCOMPLETE")
    full = encoder.chunk_vector(warm_ids)
    need(full.shape == (HIDDEN_SIZE,) and np.isfinite(full).all(), "FULL_CHUNK_WARMUP_FAILED")
    mark_stage("PREFIX_REFERENCE")
    before = encoder.embed_days(prefix_only)
    torch.cuda.synchronize(0)
    workloads = {}
    short = [(warmup, "", "SYNTHETIC day two.", "", "", "", "")]
    long = [tuple(("가상 기록 SYNTHETIC 도식 기호 example. " * (200 + 2*p)) for p in range(7))]
    for name, days in (("short", short), ("long", long)):
        mark_stage("MEASURE_" + name.upper())
        torch.cuda.synchronize(0)
        torch.cuda.reset_peak_memory_stats(0)
        begin = time.perf_counter()
        result = encoder.embed_days(days)
        torch.cuda.synchronize(0)
        seconds = time.perf_counter() - begin
        peak = torch.cuda.max_memory_allocated(0)
        reserved = torch.cuda.max_memory_reserved(0)
        free, _ = torch.cuda.mem_get_info(0)
        need(result.shape == (1, PODS, HIDDEN_SIZE) and np.isfinite(result).all()
             and np.linalg.norm(result[0,-1]) > 0 and seconds > 0 and math.isfinite(seconds),
             "BENCHMARK_NUMERIC_FAILURE")
        if name == "long":
            need(encoder.stats["full_chunks"] >= 7, "LONG_PROBE_INCOMPLETE")
        rate = encoder.stats["tokens"] / seconds
        workloads[name] = {**encoder.stats, "seconds": round(seconds, 6), "tokens_per_second": round(rate, 4),
                           "seconds_per_million_tokens": round(1e6 / rate, 2),
                           "peak_allocated_bytes": peak, "peak_reserved_bytes": reserved,
                           "free_bytes_after": free}
        if name == "short":
            # 추가 반복은 속도·메모리·청크 집계를 기록한 뒤에만 수행한다.
            mark_stage("CHECK_SHORT_PREFIX")
            after = encoder.embed_days(prefix_only)
            prefix_checks = check_short_prefix(first, before, result, after)
    return {"status": "PASS", "contract": contract, "workloads": workloads, "synthetic_checks": prefix_checks,
            "load_seconds": round(load_seconds, 3), "device_total_bytes": total,
            "free_bytes_before_loading": free_before, "free_bytes_after_loading": free_loaded,
            "load_peak_allocated_bytes": load_peak, "load_peak_reserved_bytes": load_reserved,
            "input": "SYNTHETIC_ONLY", "training": "NOT_RUN"}


def write_receipt(path, value):
    path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as placeholder:
        tmp = Path(placeholder.name)
    try:
        with tmp.open("w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def cli():
    from runtime_diagnostics import describe_error, versions
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("benchmark",))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    stage = "RUNTIME_CHECK"

    def mark_stage(current):
        nonlocal stage
        stage = current

    try:
        result = benchmark(mark_stage)
        mark_stage("BENCHMARK_OUTPUT")
        write_receipt(args.output, result)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
        return 0
    except Exception as error:
        details = describe_error(error, stage)
        if isinstance(error, EncoderError):
            details["code"] = error.code
            if error.synthetic_checks is not None:
                details["synthetic_checks"] = error.synthetic_checks
        print(json.dumps({"status":"FAILED", **details, "requested_awq_backend":AWQ_BACKEND,
                          "packages":versions(), "input":"SYNTHETIC_ONLY"}))
        return 2


if __name__ == "__main__":
    sys.exit(cli())
