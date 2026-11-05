"""연구자가 실행하는 고정 Stage3 앙상블 Validation 진입점."""
from pathlib import Path
import sys


def main(argv=None):
    here = Path(__file__).resolve().parent
    original_src = here.parent
    project = original_src.parent
    for index, path in enumerate((here, original_src / "stage3_resumable_20261016", original_src)):
        value = str(path)
        if value in sys.path:
            sys.path.remove(value)
        sys.path.insert(index, value)
    args = list(sys.argv[1:] if argv is None else argv)
    defaults = {
        "--checkpoint-dir": project / "outputs/stage3_fusion_resumable_v1/checkpoints",
        "--training-report": project / "outputs/stage3_fusion_resumable_v1/experiments.json",
        "--output": project / "outputs/stage3_validation_20261017/validation.json",
    }
    for flag, value in defaults.items():
        if not any(arg == flag or arg.startswith(flag + "=") for arg in args):
            args += [flag, str(value)]
    from p3_stage3_validate_ensemble import main as run
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
