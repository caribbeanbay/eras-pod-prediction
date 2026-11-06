"""Restore the source-only legacy layout, then launch an unchanged research runner.

Listing workflows and displaying launcher help use only the standard library.
Actual workflows are run only when a researcher explicitly selects one. This
launcher does not inspect data, model artifacts, or results. Selecting a workflow
first verifies and restores only the allowlisted legacy source files.
"""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import subprocess
import sys


PACKAGE_ROOT = Path(__file__).absolute().parents[1]
WORKFLOWS = {
    "train": "src/training/resumable/run.py",
    "validation": "src/validation/ensemble/run.py",
    "test": "src/evaluation/temporal_test/run.py",
    "metrics": "src/evaluation/clinical_metrics/run.py",
    "xai": "src/explainability/run.py",
    "figure1": "src/figures/p3_jamia_figure1.py",
    "figure2": "src/figures/p3_jamia_figure2.py",
    "figure3": "src/figures/p3_jamia_figure3.py",
    "figure4": "src/figures/p3_jamia_figure4.py",
    "figure5": "src/figures/p3_jamia_figure5.py",
}
LEGACY_ENTRYPOINTS = {
    "train": "src/stage3_resumable_20261016/run.py",
    "validation": "src/stage3_validation_20261017/run.py",
    "test": "src/stage3_test_20261017/run.py",
    "metrics": "src/stage3_clinical_metrics_20261022/run.py",
    "xai": "src/stage3_xai_20261026/run.py",
}


def prepare_sources():
    """Load only the standard-library source-restoration helper, never research modules."""
    path = PACKAGE_ROOT / "tools" / "restore_legacy_layout.py"
    spec = importlib.util.spec_from_file_location("eras_source_layout", path)
    helper = importlib.util.module_from_spec(spec)
    # Dataclass annotation handling consults sys.modules during execution.
    # Register before loading and preserve the previous module on any failure.
    module_name = spec.name
    previous = sys.modules.get(module_name)
    sys.modules[module_name] = helper
    try:
        spec.loader.exec_module(helper)
        return helper.restore_layout(PACKAGE_ROOT)
    except BaseException:
        if previous is None:
            sys.modules.pop(module_name, None)
        else:
            sys.modules[module_name] = previous
        raise


class LauncherParser(argparse.ArgumentParser):
    """Do not echo arbitrary user arguments in launcher error messages."""

    def error(self, message):
        self.print_usage(sys.stderr)
        self.exit(2, f"{self.prog}: error: invalid workflow or launcher arguments\n")


def build_parser():
    parser = LauncherParser(
        prog="run_workflow.py",
        description="Restore legacy source paths and run an unchanged ERAS workflow.",
        epilog=(
            "Examples: python tools/run_workflow.py --list; "
            "python tools/run_workflow.py test --help. "
            "Canonical source locations are shown by --list; execution uses restored legacy paths. "
            "Arguments after a workflow are passed to its existing runner. "
            "An optional first '--' separator is consumed by argparse; later separators are preserved. "
            "Selecting a workflow may access research data: researchers must run it in an authorized environment."
        ),
    )
    parser.add_argument("--list", action="store_true", help="List workflow names and source entry points; do not execute them.")
    parser.add_argument("workflow", nargs="?", choices=tuple(WORKFLOWS), help="Existing workflow to execute.")
    parser.add_argument("runner_args", nargs=argparse.REMAINDER, help="Arguments forwarded to the existing runner.")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(list(sys.argv[1:] if argv is None else argv))
    if args.list:
        for name, entry in WORKFLOWS.items():
            print(f"{name:10} {entry}")
        return 0
    if args.workflow is None:
        parser.print_help()
        return 0

    try:
        prepare_sources()
    except (ValueError, OSError):
        print("run_workflow.py: error: source layout is missing, changed, or conflicting; run tools/restore_legacy_layout.py --check-only", file=sys.stderr)
        return 1

    command = [sys.executable]
    if sys.dont_write_bytecode:
        command.append("-B")
    command.append(str(PACKAGE_ROOT / LEGACY_ENTRYPOINTS.get(args.workflow, WORKFLOWS[args.workflow])))
    # REMAINDER already removes the optional first '--'. Do not strip another:
    # it may be a deliberate argument for the selected runner.
    command.extend(args.runner_args)
    try:
        completed = subprocess.run(command, shell=False, check=False)
    except KeyboardInterrupt:
        return 130
    except OSError:
        print("run_workflow.py: error: unable to start the selected workflow", file=sys.stderr)
        return 1
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
