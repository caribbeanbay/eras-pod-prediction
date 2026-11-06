"""Stage3 수정본 실행 진입점. 연구자가 ERAS 루트에서 직접 실행한다."""
from pathlib import Path
import sys


def main(argv=None):
    source = Path(__file__).resolve().parent
    # 수정본을 먼저, 기존 공통 전처리/모델 모듈을 그 다음에 찾는다.
    for position, directory in enumerate((source, source.parent)):
        text = str(directory)
        if text in sys.path:
            sys.path.remove(text)
        sys.path.insert(position, text)
    args = list(sys.argv[1:] if argv is None else argv)
    if not any(x == "--config" or x.startswith("--config=") for x in args):
        args += ["--config", str(source / "p3_stage3_fusion_resumable_v1.toml")]
    if "--check-text-only" not in args and not any(
            x == "--output" or x.startswith("--output=") for x in args):
        args += ["--output", "outputs/stage3_fusion_resumable_v1/experiments.json"]
    from p3_stage3_fusion_experiments import main as run
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
