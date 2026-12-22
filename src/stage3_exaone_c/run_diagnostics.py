"""고정된 EXAONE 실행기에 원내 연구자용 오류 상태 출력만 연결한다."""
from importlib.metadata import PackageNotFoundError, version
import io
import re
import sys
import warnings


# 예외 문자열에는 행 값이 있을 수 있다. 전체 일치하는 상수만 코드로 변환한다.
REASONS = {
    "canonical input emitted unsafe diagnostics": "CANONICAL_READER_DIAGNOSTICS",
    "preflight input emitted unsafe diagnostics": "INPUT_READER_DIAGNOSTICS",
    "preflight input could not be loaded safely": "INPUT_READ_FAILED",
    "pickle input contains a prohibited object": "RESTRICTED_PICKLE_GLOBAL",
    "pickle input is not an approved DataFrame": "RESTRICTED_PICKLE_STRUCTURE",
    "pickle input lacks explicit integrity approval": "PICKLE_APPROVAL_REQUIRED",
    "pickle input integrity mismatch": "PICKLE_INTEGRITY_MISMATCH",
    "canonical artifact SHA mismatch": "CANONICAL_INTEGRITY_MISMATCH",
    "canonical input directory permissions invalid": "CANONICAL_DIRECTORY_PERMISSIONS",
    "canonical input file permissions invalid": "CANONICAL_FILE_PERMISSIONS",
    "canonical input bundle unavailable": "CANONICAL_BUNDLE_UNAVAILABLE",
    "preflight selected columns missing or ambiguous": "INPUT_COLUMNS",
    "Stage 1 fold input emitted unsafe diagnostics": "FOLD_READER_DIAGNOSTICS",
    "Stage 1 fold artifact SHA mismatch": "FOLD_INTEGRITY_MISMATCH",
    "Stage 1 fold lineage mismatch": "FOLD_LINEAGE_MISMATCH",
}
SOURCE_MODULES = frozenset((
    "compare", "train", "p1_preflight", "p1_preflight_audit", "p2_finalize_canonical",
    "p2_finalize_nested_folds", "p2_v3_reconciliation", "p3_stage1_logistic_strict",
    "p3_stage3_existing_train_source", "p3_stage3_gru_klue_development",
    "p3_stage2_structured_dynamic_development_v3_1", "p3_stage1_logistic_smoke",
))
CAUSE_TYPES = (ModuleNotFoundError, ImportError, AttributeError, ValueError,
               PermissionError, FileNotFoundError, TypeError, OSError)


def stream_presence(stream):
    if type(stream) is not io.StringIO or stream.closed:
        return "UNKNOWN"
    position = stream.tell()
    try:
        return "PRESENT" if stream.seek(0, io.SEEK_END) else "ABSENT"
    finally:
        stream.seek(position)


def canonical_channels(frame):
    # 제한 로더의 기록 채널 메타데이터만 사용한다. 경고 메시지·위치·버퍼 본문은 읽지 않는다.
    local = frame.f_locals
    captured = local.get("captured_warnings")
    categories = set()
    warning_state = "UNKNOWN"
    if type(captured) is list:
        warning_state = "PRESENT" if captured else "ABSENT"
        for item in captured:
            category = item.category if type(item) is warnings.WarningMessage else None
            module = getattr(category, "__module__", None) if isinstance(category, type) else None
            package = module.partition(".")[0] if type(module) is str else None
            if package in ("pandas", "numpy"):
                # 경고 클래스의 정의 패키지. 메시지를 실제로 낸 코드 위치를 추정하지 않는다.
                categories.add("PANDAS_DEFINED" if package == "pandas" else "NUMPY_DEFINED")
            elif category in (DeprecationWarning, PendingDeprecationWarning, FutureWarning,
                              RuntimeWarning, UserWarning, ImportWarning):
                categories.add(category.__name__)
            else:
                categories.add("OTHER")
    return {"warnings": warning_state, "warning_categories": sorted(categories),
            "stdout": stream_presence(local.get("captured_stdout")),
            "stderr": stream_presence(local.get("captured_stderr"))}


def details(exc):
    frames = []
    code = "UNCLASSIFIED"
    if len(exc.args) == 1 and type(exc.args[0]) is str:
        code = REASONS.get(exc.args[0], code)
    channels = None
    tb = exc.__traceback__
    while tb is not None:
        module = tb.tb_frame.f_globals.get("__name__")
        if module in SOURCE_MODULES:
            frames.append({"module": module, "line": tb.tb_lineno})
        if (tb.tb_next is None and code == "CANONICAL_READER_DIAGNOSTICS"
                and module == "p2_finalize_nested_folds"
                and tb.tb_frame.f_code.co_name == "load_verified_canonical_bundle"):
            channels = canonical_channels(tb.tb_frame)
        tb = tb.tb_next
    cause = exc.__cause__
    if cause is None and not exc.__suppress_context__:
        cause = exc.__context__
    cause_type = "NONE" if cause is None else "OTHER"
    for known in CAUSE_TYPES:
        if isinstance(cause, known):
            cause_type = known.__name__
            break
    packages = {}
    for name in ("pandas", "numpy"):
        try:
            installed = version(name)
        except PackageNotFoundError:
            installed = "MISSING"
        packages[name] = installed if installed == "MISSING" or re.fullmatch(
            r"[0-9]+(?:\.[0-9]+){1,3}", installed) else "OTHER_VERSION"
    result = {"reason": code, "source": frames[-3:], "cause_type": cause_type, "packages": packages}
    if channels is not None:
        result["channels"] = channels
    return result


def with_diagnostics(run):
    def wrapped(args, root, out, emit):
        try:
            return run(args, root, out, emit)
        except Exception as exc:
            if type(exc).__name__ == "PreflightBlocked":
                try:
                    emit("PREFLIGHT_DETAIL", **details(exc))
                except Exception:
                    # 진단 자체의 실패도 기존 검사 예외를 대체하지 않게 한다.
                    pass
            raise
    return wrapped


if __name__ == "__main__":
    import compare
    # compare.py 자체는 기존 실행 계획에 해시로 고정돼 있다.
    compare.run = with_diagnostics(compare.run)
    try:
        sys.exit(compare.main())
    except Exception as exc:
        import json
        print(json.dumps({"stage": "INCOMPLETE", "code": compare.safe_error(exc)}))
        sys.exit(2)
