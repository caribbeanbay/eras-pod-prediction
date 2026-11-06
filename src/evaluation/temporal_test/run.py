"""연구자가 실행하는 Stage3 고정 앙상블 2026 Test 진입점."""
from pathlib import Path
import sys


def main(argv=None):
    here = Path(__file__).resolve().parent
    original_src = here.parent
    project = original_src.parent
    paths = (here, original_src / "stage3_validation_20261017",
             original_src / "stage3_resumable_20261016", original_src)
    for index, path in enumerate(paths):
        value = str(path)
        if value in sys.path:
            sys.path.remove(value)
        sys.path.insert(index, value)
    args = list(sys.argv[1:] if argv is None else argv)
    # 명시적 root는 기본 입출력 경로에도 일관되게 적용한다.
    for index, arg in enumerate(args):
        if arg == "--root" and index + 1 < len(args):
            project = Path(args[index + 1])
        elif arg.startswith("--root="):
            project = Path(arg.split("=", 1)[1])
    defaults = {
        "--root": project,
        "--checkpoint-dir": project / "outputs/stage3_fusion_resumable_v1/checkpoints",
        "--training-report": project / "outputs/stage3_fusion_resumable_v1/experiments.json",
        "--output": project / "outputs/stage3_test_20261017/test.json",
    }
    for flag, value in defaults.items():
        if not any(arg == flag or arg.startswith(flag + "=") for arg in args):
            args += [flag, str(value)]
    from p3_stage3_test_ensemble import main as run
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
