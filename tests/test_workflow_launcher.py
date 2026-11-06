"""Synthetic launcher checks: child execution is mocked in every test.

Only the launcher source is loaded. No research modules, datasets, checkpoints,
results, or logs are imported, opened, or inspected.
"""
from contextlib import redirect_stderr, redirect_stdout
import importlib.util
import io
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch


SOURCE = Path(__file__).absolute().parents[1] / "tools" / "run_workflow.py"
SPEC = importlib.util.spec_from_file_location("synthetic_workflow_launcher", SOURCE)
launcher = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(launcher)

EXPECTED_WORKFLOWS = {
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
EXPECTED_LEGACY = {
    "train": "src/stage3_resumable_20261016/run.py",
    "validation": "src/stage3_validation_20261017/run.py",
    "test": "src/stage3_test_20261017/run.py",
    "metrics": "src/stage3_clinical_metrics_20261022/run.py",
    "xai": "src/stage3_xai_20261026/run.py",
}


class WorkflowLauncherTests(unittest.TestCase):
    def setUp(self):
        self.output = io.StringIO()
        self.errors = io.StringIO()
        self.enterContext(redirect_stdout(self.output))
        self.enterContext(redirect_stderr(self.errors))
        self.child = self.enterContext(patch.object(launcher.subprocess, "run", return_value=SimpleNamespace(returncode=0)))
        self.prepare = self.enterContext(patch.object(launcher, "prepare_sources", return_value={"status": "LEGACY_SOURCE_READY"}))
        self.enterContext(patch.object(launcher.sys, "executable", "/synthetic/python"))
        self.enterContext(patch.object(launcher.sys, "dont_write_bytecode", False))
        # The launcher must not test the existence or metadata of any input or
        # target file. Its static path construction does not require these APIs.
        for name in ("exists", "is_file", "is_dir", "stat", "lstat", "read_text", "read_bytes"):
            self.enterContext(patch.object(Path, name, side_effect=AssertionError("Filesystem inspection is prohibited in launcher checks")))

    def expected_command(self, workflow, *arguments, bytecode=False):
        command = ["/synthetic/python"]
        if bytecode:
            command.append("-B")
        entry = EXPECTED_LEGACY.get(workflow, EXPECTED_WORKFLOWS[workflow])
        return command + [str(launcher.PACKAGE_ROOT / entry), *arguments]

    def test_entry_point_mapping_is_exact(self):
        self.assertEqual(launcher.WORKFLOWS, EXPECTED_WORKFLOWS)
        self.assertEqual(launcher.LEGACY_ENTRYPOINTS, EXPECTED_LEGACY)
        self.child.assert_not_called()

    def test_no_arguments_prints_help_without_child(self):
        self.assertEqual(launcher.main([]), 0)
        self.assertIn("usage:", self.output.getvalue())
        self.child.assert_not_called()

    def test_launcher_help_without_child(self):
        for flag in ("-h", "--help"):
            with self.subTest(flag=flag), self.assertRaises(SystemExit) as error:
                launcher.main([flag])
            self.assertEqual(error.exception.code, 0)
        self.child.assert_not_called()

    def test_list_without_child(self):
        self.assertEqual(launcher.main(["--list"]), 0)
        for name, entry in EXPECTED_WORKFLOWS.items():
            self.assertIn(name, self.output.getvalue())
            self.assertIn(entry, self.output.getvalue())
        self.child.assert_not_called()
        self.prepare.assert_not_called()

    def test_unknown_workflow_is_fixed_error_without_child(self):
        with self.assertRaises(SystemExit) as error:
            launcher.main(["synthetic-sensitive-argument"])
        self.assertEqual(error.exception.code, 2)
        self.assertIn("invalid workflow or launcher arguments", self.errors.getvalue())
        self.assertNotIn("synthetic-sensitive-argument", self.errors.getvalue())
        self.child.assert_not_called()

    def test_unknown_launcher_option_is_fixed_error_without_child(self):
        with self.assertRaises(SystemExit) as error:
            launcher.main(["--synthetic-unknown-option"])
        self.assertEqual(error.exception.code, 2)
        self.assertNotIn("--synthetic-unknown-option", self.errors.getvalue())
        self.child.assert_not_called()

    def test_all_workflows_forward_to_original_entry(self):
        for name in EXPECTED_WORKFLOWS:
            with self.subTest(workflow=name):
                self.child.reset_mock()
                self.prepare.reset_mock()
                self.assertEqual(launcher.main([name]), 0)
                self.child.assert_called_once_with(self.expected_command(name), shell=False, check=False)
                self.prepare.assert_called_once_with()

    def test_layout_conflict_blocks_research_execution(self):
        self.prepare.side_effect = ValueError("synthetic-sensitive-path")
        self.assertEqual(launcher.main(["train"]), 1)
        self.child.assert_not_called()
        self.assertIn("source layout", self.errors.getvalue())
        self.assertNotIn("synthetic-sensitive-path", self.errors.getvalue())

    def test_layout_io_error_blocks_research_execution(self):
        self.prepare.side_effect = OSError("synthetic-sensitive-path")
        self.assertEqual(launcher.main(["xai"]), 1)
        self.child.assert_not_called()
        self.assertNotIn("synthetic-sensitive-path", self.errors.getvalue())

    def test_preparation_finishes_before_the_child_starts(self):
        events = []
        self.prepare.side_effect = lambda: events.append("source-only-prepare")
        self.child.side_effect = lambda *args, **kwargs: (events.append("child") or SimpleNamespace(returncode=0))
        self.assertEqual(launcher.main(["test"]), 0)
        self.assertEqual(events, ["source-only-prepare", "child"])

    def test_top_level_help_does_not_restore_sources(self):
        with self.assertRaises(SystemExit):
            launcher.main(["--help"])
        self.prepare.assert_not_called()

    def test_arguments_preserve_order_values_and_literal_shell_characters(self):
        values = ["--root", "synthetic folder", "--flag=value", "literal;$value", "--output", "synthetic.json"]
        argv = ["test", *values]
        original = list(argv)
        self.assertEqual(launcher.main(argv), 0)
        self.assertEqual(argv, original)
        self.child.assert_called_once_with(self.expected_command("test", *values), shell=False, check=False)

    def test_one_optional_leading_separator_is_removed(self):
        self.assertEqual(launcher.main(["train", "--", "--resume", "--config", "synthetic.toml"]), 0)
        self.child.assert_called_once_with(self.expected_command("train", "--resume", "--config", "synthetic.toml"), shell=False, check=False)

    def test_second_separator_is_preserved(self):
        self.assertEqual(launcher.main(["train", "--", "--", "literal"]), 0)
        self.child.assert_called_once_with(self.expected_command("train", "--", "literal"), shell=False, check=False)

    def test_separator_inside_forwarded_arguments_is_preserved(self):
        values = ["--custom", "one", "--", "two"]
        self.assertEqual(launcher.main(["train", *values]), 0)
        self.child.assert_called_once_with(self.expected_command("train", *values), shell=False, check=False)

    def test_runner_help_is_forwarded_to_child(self):
        self.assertEqual(launcher.main(["test", "--help"]), 0)
        self.child.assert_called_once_with(self.expected_command("test", "--help"), shell=False, check=False)

    def test_runner_list_is_forwarded_to_child(self):
        self.assertEqual(launcher.main(["test", "--list"]), 0)
        self.child.assert_called_once_with(self.expected_command("test", "--list"), shell=False, check=False)

    def test_no_cwd_environment_or_stream_overrides(self):
        self.assertEqual(launcher.main(["metrics"]), 0)
        self.assertEqual(self.child.call_args.kwargs, {"shell": False, "check": False})

    def test_child_nonzero_exit_code_is_returned(self):
        self.child.return_value = SimpleNamespace(returncode=23)
        self.assertEqual(launcher.main(["xai"]), 23)

    def test_keyboard_interrupt_returns_130(self):
        self.child.side_effect = KeyboardInterrupt
        self.assertEqual(launcher.main(["train"]), 130)
        self.assertEqual(self.errors.getvalue(), "")

    def test_spawn_failure_does_not_echo_exception_details(self):
        self.child.side_effect = OSError("synthetic-sensitive-error")
        self.assertEqual(launcher.main(["train"]), 1)
        self.assertIn("unable to start the selected workflow", self.errors.getvalue())
        self.assertNotIn("synthetic-sensitive-error", self.errors.getvalue())

    def test_bytecode_policy_is_forwarded_when_enabled(self):
        with patch.object(launcher.sys, "dont_write_bytecode", True):
            self.assertEqual(launcher.main(["test", "--resume"]), 0)
        self.child.assert_called_once_with(self.expected_command("test", "--resume", bytecode=True), shell=False, check=False)

    def test_bytecode_policy_is_not_added_when_disabled(self):
        self.assertEqual(launcher.main(["test"]), 0)
        self.assertNotIn("-B", self.child.call_args.args[0])

    def test_default_argv_is_not_modified(self):
        original = ["synthetic-launcher.py", "figure2", "--style", "classic"]
        with patch.object(launcher.sys, "argv", list(original)):
            self.assertEqual(launcher.main(), 0)
            self.assertEqual(launcher.sys.argv, original)
        self.child.assert_called_once_with(self.expected_command("figure2", "--style", "classic"), shell=False, check=False)


if __name__ == "__main__":
    unittest.main()
