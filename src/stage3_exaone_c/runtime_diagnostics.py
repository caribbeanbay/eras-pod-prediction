"""합성 벤치의 오류를 소프트웨어 버전, 단계, 공개 라이브러리의 코드 위치로 요약한다."""
import errno
from importlib import import_module, metadata
import json
import re


PACKAGES = ("transformers", "torch", "accelerate", "autoawq", "autoawq-kernels",
            "gptqmodel", "safetensors", "triton", "numpy", "tokenizers", "requests", "Pillow",
            "torchvision")
PUBLIC_MODULES = {"transformers", "torch", "accelerate", "awq", "gptqmodel", "safetensors",
                  "triton", "tokenizers", "huggingface_hub"}
PUBLIC_IMPORTS = PUBLIC_MODULES | {"requests", "PIL", "PIL.Image", "urllib3", "certifi",
                                   "idna", "charset_normalizer", "chardet", "torchao",
                                   "torchvision", "torchvision.transforms", "torchvision.transforms.functional"}


def versions():
    installed = {}
    for package in PACKAGES:
        try:
            value = metadata.version(package)
            installed[package] = value if re.fullmatch(r"[0-9][0-9a-zA-Z.+_-]{0,63}", value) else "CUSTOM"
        except metadata.PackageNotFoundError:
            installed[package] = None
        except (OSError, ValueError):
            installed[package] = "UNAVAILABLE"
    return installed


def failure_code(exc):
    msg = str(exc).lower()
    if type(exc).__name__ == "OutOfMemoryError" or "cuda out of memory" in msg:
        return "CUDA_OUT_OF_MEMORY"
    if "cublas_workspace_config" in msg and "deterministic" in msg:
        return "CUBLAS_DETERMINISM_UNAVAILABLE"
    if "does not have a deterministic implementation" in msg:
        return "DETERMINISTIC_OPERATOR_UNAVAILABLE"
    if "autoawq" in msg and "module quantization skipping" in msg:
        return "AUTOAWQ_MODULE_SKIP_UNAVAILABLE"
    if "requires" in msg or "require " in msg or "no module named" in msg:
        for token, code in (("accelerate", "ACCELERATE_REQUIRED"), ("gptqmodel", "GPTQMODEL_REQUIRED"),
                            ("autoawq", "AUTOAWQ_REQUIRED")):
            if token in msg:
                return code
    if "no kernel image is available" in msg or "invalid device function" in msg:
        return "CUDA_KERNEL_DEVICE_INCOMPATIBLE"
    if "undefined symbol" in msg:
        return "EXTENSION_SYMBOL_UNRESOLVED"
    if "sdpa" in msg and ("does not support" in msg or "not supported" in msg):
        return "SDPA_UNSUPPORTED"
    if "exaone4" in msg and ("does not recognize" in msg or "unrecognized" in msg or "could not find" in msg):
        return "EXAONE4_ARCHITECTURE_UNAVAILABLE"
    if "invalid backend" in msg and ("awq" in msg or "gemm" in msg):
        return "AWQ_BACKEND_UNSUPPORTED"
    if isinstance(exc, OSError):
        return {errno.ENOSPC: "DISK_FULL", errno.EACCES: "PERMISSION_DENIED",
                errno.EROFS: "READ_ONLY_FILESYSTEM", errno.ENOENT: "FILE_MISSING"}.get(exc.errno)
    return None


def describe_error(error, stage):
    # 오류 원문, 파일 경로 및 프레임의 로컬 변수는 공유 출력에 싣지 않는다.
    code, origin, missing = None, None, None
    visited = set()
    exc = error
    while exc is not None and id(exc) not in visited:
        visited.add(id(exc))
        if isinstance(exc, ModuleNotFoundError) and exc.name in PUBLIC_IMPORTS:
            missing = exc.name
        code = code or failure_code(exc)
        tb = exc.__traceback__
        while tb is not None:
            mod = tb.tb_frame.f_globals.get("__name__", "")
            if mod.split(".")[0] in PUBLIC_MODULES and re.fullmatch(r"[A-Za-z0-9_.]+", mod):
                origin = {"module": mod, "line": tb.tb_lineno}
            tb = tb.tb_next
        exc = exc.__cause__ or (None if exc.__suppress_context__ else exc.__context__)
    if missing == "requests":
        code = "REQUESTS_REQUIRED"
    elif missing in {"torchvision", "torchvision.transforms", "torchvision.transforms.functional"}:
        code = "TORCHVISION_IMPORT_UNAVAILABLE"
    return {"stage": stage, "code": code or (stage + "_FAILED"),
            "error_type": type(error).__name__, "library_site": origin, "missing_module": missing}


def check_awq_imports():
    # 사용자가 전용 환경에서 실행하는 import 검사. 모델이나 토크나이저를 생성하지 않는다.
    stage = "AWQ_IMPORT_CHECK"
    for name in ("requests", "PIL.Image", "torchvision.transforms.functional",
                 "gptqmodel.utils.image", "gptqmodel.utils.model"):
        try:
            import_module(name)
        except Exception as error:
            print(json.dumps({"status": "FAILED", "checking": name, **describe_error(error, stage)}))
            return 2
    print(json.dumps({"status": "PASS", "stage": stage}))
    return 0


if __name__ == "__main__":
    raise SystemExit(check_awq_imports())
