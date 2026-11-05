"""Dispatcher checks using synthetic arguments and mocked subprocesses only."""
from contextlib import ExitStack, redirect_stderr, redirect_stdout
import importlib.util
import io
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch


LAUNCHER_PATH = Path(__file__).resolve().parents[1] / "run.py"
SPEC = importlib.util.spec_from_file_location("public_workflow_launcher", LAUNCHER_PATH)
launcher = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(launcher)


EXPECTED_WORKFLOWS = {
    "train": "src/stage3_resumable_20261016/run.py",
    "validate": "src/stage3_validation_20261017/run.py",
    "test": "src/stage3_test_20261017/run.py",
    "clinical": "src/stage3_clinical_metrics_20261022/run.py",
    "figure1": "src/figures/p3_jamia_figure1.py",
    "figure2": "src/figures/p3_jamia_figure2.py",
    "figure3": "src/figures/p3_jamia_figure3.py",
    "figure4": "src/figures/p3_jamia_figure4.py",
    "figure5": "src/figures/p3_jamia_figure5.py",
    "xai": "src/stage3_xai_20261026/run.py",
}


class WorkflowLauncherTests(unittest.TestCase):
    def invoke(self, args):
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = launcher.main(args)
        return code, stdout.getvalue(), stderr.getvalue()

    def test_import_has_no_project_imports_or_top_level_io(self):
        # Read and compile only this dispatcher source before blocking all I/O.
        code = compile(LAUNCHER_PATH.read_text(encoding="utf-8"), "synthetic_launcher.py", "exec")
        real_import = __import__

        def standard_library_import(name, *args, **kwargs):
            if name not in {"pathlib", "subprocess", "sys"}:
                raise AssertionError("Unexpected import during dispatcher import")
            return real_import(name, *args, **kwargs)

        with ExitStack() as stack:
            for method in ("resolve", "open", "read_text", "read_bytes", "exists",
                           "is_file", "is_dir", "stat", "iterdir", "glob", "rglob"):
                stack.enter_context(patch.object(Path, method, side_effect=AssertionError("File I/O")))
            for target in ("builtins.open", "os.stat", "os.scandir", "os.listdir",
                           "subprocess.run", "subprocess.Popen"):
                stack.enter_context(patch(target, side_effect=AssertionError("I/O or execution")))
            stack.enter_context(patch("builtins.__import__", side_effect=standard_library_import))
            exec(code, {"__name__": "synthetic_launcher", "__file__": "synthetic_launcher.py"})

    def test_list_and_all_help_paths_do_not_probe_files_or_launch_workflows(self):
        cases = [[], ["-h"], ["--help"], ["list"], ["list", "-h"], ["list", "--help"]]
        for command in EXPECTED_WORKFLOWS:
            cases.extend(([command, "-h"], [command, "--help"],
                          [command, "--synthetic-option", "synthetic-value", "--help"]))
        with ExitStack() as stack:
            for method in ("resolve", "open", "read_text", "read_bytes", "exists",
                           "is_file", "is_dir", "stat", "iterdir", "glob", "rglob"):
                stack.enter_context(patch.object(Path, method, side_effect=AssertionError("File I/O")))
            process = stack.enter_context(patch.object(launcher.subprocess, "run"))
            root = stack.enter_context(patch.object(launcher, "repository_root"))
            for args in cases:
                with self.subTest(args=args):
                    code, stdout, stderr = self.invoke(args)
                    self.assertEqual(code, 0)
                    self.assertTrue(stdout)
                    self.assertEqual(stderr, "")
            process.assert_not_called()
            root.assert_not_called()

    def test_list_is_complete_and_does_not_claim_an_unimplemented_summary_cli(self):
        code, stdout, stderr = self.invoke(["list"])
        self.assertEqual(code, 0)
        self.assertEqual(stderr, "")
        self.assertEqual({line.split()[0] for line in stdout.splitlines()},
                         {"list", *EXPECTED_WORKFLOWS})
        self.assertNotIn("xai-summary", stdout)

    def test_each_command_uses_current_python_and_the_exact_entry_point(self):
        root = Path("synthetic-repository")
        with patch.object(launcher, "repository_root", return_value=root), \
                patch.object(launcher.sys, "executable", "synthetic-python"), \
                patch.object(launcher.subprocess, "run", return_value=SimpleNamespace(returncode=7)) as process:
            for command, relative_path in EXPECTED_WORKFLOWS.items():
                with self.subTest(command=command):
                    process.reset_mock()
                    code, stdout, stderr = self.invoke([command])
                    self.assertEqual((code, stdout, stderr), (7, "", ""))
                    process.assert_called_once_with(
                        ["synthetic-python", "-B", str(root / relative_path)],
                        cwd=root, shell=False, check=False,
                    )

    def test_arguments_are_preserved_without_shell_interpretation(self):
        forwarded = ["--root", "synthetic root with spaces", "--flag=value", "--flag", "again",
                     "$(synthetic-command); & synthetic-command", "--", "--last"]
        root = Path("synthetic-repository")
        with patch.object(launcher, "repository_root", return_value=root), \
                patch.object(launcher.subprocess, "run", return_value=SimpleNamespace(returncode=0)) as process:
            code, stdout, stderr = self.invoke(["test", *forwarded])
        self.assertEqual((code, stdout, stderr), (0, "", ""))
        process.assert_called_once_with(
            [sys.executable, "-B", str(root / EXPECTED_WORKFLOWS["test"]), *forwarded],
            cwd=root, shell=False, check=False,
        )

    def test_only_the_initial_separator_is_removed_and_downstream_help_is_explicit(self):
        root = Path("synthetic-repository")
        cases = [("--help",), ("-h",), ("--", "--help"), ("--flag", "synthetic-value", "--")]
        with patch.object(launcher, "repository_root", return_value=root), \
                patch.object(launcher.subprocess, "run", return_value=SimpleNamespace(returncode=0)) as process:
            for forwarded in cases:
                with self.subTest(forwarded=forwarded):
                    process.reset_mock()
                    code, stdout, stderr = self.invoke(["train", "--", *forwarded])
                    self.assertEqual((code, stdout, stderr), (0, "", ""))
                    process.assert_called_once_with(
                        [sys.executable, "-B", str(root / EXPECTED_WORKFLOWS["train"]), *forwarded],
                        cwd=root, shell=False, check=False,
                    )

    def test_repository_and_cwd_come_from_the_launcher_file(self):
        repository = LAUNCHER_PATH.parent / "synthetic repository"
        other = LAUNCHER_PATH.parent / "unrelated working directory"
        # Both locations are invented. Neither directory is created or probed.
        with patch.object(launcher, "__file__", str(repository / "run.py")), \
                patch.object(os, "getcwd", return_value=str(other)), \
                patch.object(Path, "resolve", autospec=True, side_effect=lambda value: value), \
                patch.object(launcher.subprocess, "run", return_value=SimpleNamespace(returncode=0)) as process:
            code, _, _ = self.invoke(["figure1"])
        self.assertEqual(code, 0)
        process.assert_called_once_with(
            [sys.executable, "-B", str(repository / EXPECTED_WORKFLOWS["figure1"])],
            cwd=repository, shell=False, check=False,
        )

    def test_unknown_commands_and_root_options_are_not_echoed_or_executed(self):
        token = "SYNTHETIC_PRIVATE_ARGUMENT"
        cases = [[token], ["--" + token], ["../" + token], ["xai-summary"], ["list", token]]
        with patch.object(launcher.subprocess, "run") as process, \
                patch.object(launcher, "repository_root") as root:
            for args in cases:
                with self.subTest(args=args):
                    code, stdout, stderr = self.invoke(args)
                    self.assertEqual(code, 2)
                    self.assertEqual(stdout, "")
                    self.assertNotIn(token, stderr)
                    self.assertIn("run.py: error: ", stderr)
            process.assert_not_called()
            root.assert_not_called()

    def test_process_start_failure_does_not_echo_exception_or_arguments(self):
        token = "SYNTHETIC_PRIVATE_ARGUMENT"
        with patch.object(launcher, "repository_root", return_value=Path("synthetic-repository")), \
                patch.object(launcher.subprocess, "run", side_effect=OSError(token)):
            code, stdout, stderr = self.invoke(["train", "--output", token])
        self.assertEqual((code, stdout), (2, ""))
        self.assertEqual(stderr, "run.py: error: WORKFLOW_PROCESS_COULD_NOT_START\n")

    def test_interruption_returns_conventional_status(self):
        with patch.object(launcher, "repository_root", return_value=Path("synthetic-repository")), \
                patch.object(launcher.subprocess, "run", side_effect=KeyboardInterrupt):
            code, stdout, stderr = self.invoke(["train"])
        self.assertEqual((code, stdout, stderr), (130, "", "run.py: WORKFLOW_INTERRUPTED\n"))

    def test_main_uses_supplied_arguments_without_mutation_and_supports_sys_argv(self):
        args = ["list"]
        self.invoke(args)
        self.assertEqual(args, ["list"])
        with patch.object(launcher.sys, "argv", ["run.py", "list"]):
            code, stdout, stderr = self.invoke(None)
        self.assertEqual(code, 0)
        self.assertIn("figure5", stdout)
        self.assertEqual(stderr, "")


if __name__ == "__main__":
    unittest.main()
