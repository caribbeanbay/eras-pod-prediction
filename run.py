"""Launch a research workflow without importing it into the dispatcher.

Listing commands and showing launcher help use only the standard library and
static text. They do not inspect project files or import research workflows.
Researchers explicitly launch workflows in their own configured environment.
"""
from pathlib import Path
import subprocess
import sys


WORKFLOWS = {
    "train": (
        "src/stage3_resumable_20261016/run.py",
        "Run the resumable Stage 3 training workflow.",
    ),
    "validate": (
        "src/stage3_validation_20261017/run.py",
        "Evaluate the fixed Stage 3 ensemble on temporal validation data.",
    ),
    "test": (
        "src/stage3_test_20261017/run.py",
        "Evaluate the fixed Stage 3 ensemble on the independent temporal test.",
    ),
    "clinical": (
        "src/stage3_clinical_metrics_20261022/run.py",
        "Calculate clinical metrics from completed test predictions.",
    ),
    "figure1": (
        "src/figures/p3_jamia_figure1.py",
        "Draw the static study and model architecture diagram.",
    ),
    "figure2": (
        "src/figures/p3_jamia_figure2.py",
        "Draw Figure 2 from an existing test report.",
    ),
    "figure3": (
        "src/figures/p3_jamia_figure3.py",
        "Draw Figure 3 ROC and precision-recall curves.",
    ),
    "figure4": (
        "src/figures/p3_jamia_figure4.py",
        "Run the Figure 4 threshold or confusion-matrix workflow.",
    ),
    "figure5": (
        "src/figures/p3_jamia_figure5.py",
        "Draw Figure 5 from existing calibration aggregates.",
    ),
    "xai": (
        "src/stage3_xai_20261026/run.py",
        "Run grouped-occlusion sensitivity analysis for the fixed ensemble.",
    ),
}


def repository_root():
    """Locate the repository from this source file, independently of cwd."""
    return Path(__file__).resolve().parent


def print_commands():
    """Print a static catalog; do not probe workflow files or dependencies."""
    print("  list       List available workflows without running them.")
    for name, (_, description) in WORKFLOWS.items():
        print(f"  {name:<10} {description}")


def print_help(command=None):
    if command == "list":
        print("Usage: python run.py list")
        print("List available workflows without inspecting files or running them.")
        return
    if command is None:
        print("Usage: python run.py <command> [--] [workflow arguments]")
        print()
        print_commands()
        print()
        print("python run.py <command> --help       Show static launcher help.")
        print("python run.py <command> -- --help    Run the workflow's own help.")
    else:
        script, description = WORKFLOWS[command]
        print(f"Usage: python run.py {command} [--] [workflow arguments]")
        print()
        print(description)
        print(f"Entry point: {script}")
        print()
        print(f"python run.py {command} -- --help")
        print("The command above executes the workflow to show its own CLI help.")
    print()
    print("Workflow arguments are passed unchanged; an initial -- is removed.")
    print("Without that separator, -h or --help shows static launcher help.")
    print("Workflows run with the current Python interpreter from the repository root.")


def command_error(code):
    """Use fixed messages so invalid arguments are never echoed."""
    print("run.py: error: " + code, file=sys.stderr)
    return 2


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in {"-h", "--help"}:
        print_help()
        return 0

    command, forwarded = args[0], args[1:]
    if command == "list":
        if forwarded in (["-h"], ["--help"]):
            print_help(command)
            return 0
        if forwarded:
            return command_error("LIST_ACCEPTS_NO_ARGUMENTS")
        print_commands()
        return 0
    if command not in WORKFLOWS:
        return command_error("UNKNOWN_COMMAND_USE_LIST_OR_HELP")

    if forwarded and forwarded[0] == "--":
        forwarded = forwarded[1:]
    elif any(value in {"-h", "--help"} for value in forwarded):
        print_help(command)
        return 0

    root = repository_root()
    script = root / WORKFLOWS[command][0]
    try:
        completed = subprocess.run(
            [sys.executable, "-B", str(script), *forwarded],
            cwd=root,
            shell=False,
            check=False,
        )
    except OSError:
        return command_error("WORKFLOW_PROCESS_COULD_NOT_START")
    except KeyboardInterrupt:
        print("run.py: WORKFLOW_INTERRUPTED", file=sys.stderr)
        return 130
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
