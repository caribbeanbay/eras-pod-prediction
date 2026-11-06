"""Exercise the real source-restoration helper with a fully synthetic checkout.

The launcher and its standard-library helper are the only repository modules
loaded. Research execution is mocked; synthetic source files are never imported.
No databases, checkpoints, model artifacts, predictions, or results are read.
"""
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "synthetic_workflow_restore_launcher", ROOT / "tools" / "run_workflow.py"
)
launcher = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(launcher)
HELPER_SOURCE = ROOT / "tools" / "restore_legacy_layout.py"
HELPER_NAME = "eras_source_layout"


class WorkflowRestoreIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.previous_helper = sys.modules.get(HELPER_NAME)
        self.addCleanup(self.restore_module)
        self.output, self.errors = io.StringIO(), io.StringIO()
        self.enterContext(redirect_stdout(self.output))
        self.enterContext(redirect_stderr(self.errors))
        self.child = self.enterContext(patch.object(
            launcher.subprocess, "run", return_value=SimpleNamespace(returncode=0)
        ))
        self.enterContext(patch.object(launcher.sys, "executable", "/synthetic/python"))
        self.enterContext(patch.object(launcher.sys, "dont_write_bytecode", True))

    def restore_module(self):
        if self.previous_helper is None:
            sys.modules.pop(HELPER_NAME, None)
        else:
            sys.modules[HELPER_NAME] = self.previous_helper

    def make_checkout(self, directory):
        root = Path(directory)
        (root / "tools").mkdir()
        # Copy only the reviewed, standard-library source helper, not research code.
        (root / "tools" / "restore_legacy_layout.py").write_bytes(HELPER_SOURCE.read_bytes())
        sources = [
            ("src/training/resumable/run.py", "src/stage3_resumable_20261016/run.py",
             b'raise AssertionError("Synthetic runner must never execute")\n'),
            ("src/training/resumable/synthetic.toml", "src/stage3_resumable_20261016/synthetic.toml",
             b'[synthetic]\nvalue = 17\n'),
        ]
        entries = []
        for source, legacy, payload in sources:
            path = root / source
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)
            entries.append({"source_path": source, "legacy_path": legacy,
                            "sha256": hashlib.sha256(payload).hexdigest()})
        (root / "tools" / "legacy_source_layout.json").write_text(
            json.dumps({"version": 1, "files": entries}), encoding="utf-8"
        )
        return root, sources

    def test_actual_helper_restores_bytes_before_mocked_child(self):
        with TemporaryDirectory(prefix="synthetic_launcher_restore_") as directory:
            root, sources = self.make_checkout(directory)

            def inspect_at_spawn(command, **kwargs):
                for _, legacy, payload in sources:
                    self.assertEqual((root / legacy).read_bytes(), payload)
                self.assertEqual(command, ["/synthetic/python", "-B",
                    str(root / "src/stage3_resumable_20261016/run.py"),
                    "--resume", "--checkpoint-dir", "synthetic-placeholder"])
                self.assertEqual(kwargs, {"shell": False, "check": False})
                return SimpleNamespace(returncode=0)

            self.child.side_effect = inspect_at_spawn
            with patch.object(launcher, "PACKAGE_ROOT", root):
                code = launcher.main(["train", "--resume", "--checkpoint-dir", "synthetic-placeholder"])
            self.assertEqual(code, 0)
            self.child.assert_called_once()
            self.assertIn(HELPER_NAME, sys.modules)

    def test_conflicting_source_blocks_child_and_preserves_files(self):
        with TemporaryDirectory(prefix="synthetic_launcher_conflict_") as directory:
            root, sources = self.make_checkout(directory)
            target = root / sources[0][1]
            target.parent.mkdir(parents=True)
            target.write_bytes(b"# Existing synthetic source must remain unchanged\n")
            prior = ModuleType(HELPER_NAME)
            sys.modules[HELPER_NAME] = prior
            with patch.object(launcher, "PACKAGE_ROOT", root):
                self.assertEqual(launcher.main(["train"]), 1)
            self.child.assert_not_called()
            self.assertEqual(target.read_bytes(), b"# Existing synthetic source must remain unchanged\n")
            self.assertFalse((root / sources[1][1]).exists())
            self.assertIs(sys.modules[HELPER_NAME], prior)
            self.assertNotIn(str(root), self.errors.getvalue())

    def test_failed_helper_import_restores_previous_module(self):
        with TemporaryDirectory(prefix="synthetic_launcher_import_") as directory:
            root, _ = self.make_checkout(directory)
            (root / "tools" / "restore_legacy_layout.py").write_text(
                'raise ValueError("Synthetic import failure")\n', encoding="utf-8"
            )
            prior = ModuleType(HELPER_NAME)
            sys.modules[HELPER_NAME] = prior
            with patch.object(launcher, "PACKAGE_ROOT", root):
                self.assertEqual(launcher.main(["train"]), 1)
            self.assertIs(sys.modules[HELPER_NAME], prior)
            self.child.assert_not_called()

    def test_failed_helper_import_removes_new_module(self):
        with TemporaryDirectory(prefix="synthetic_launcher_import_") as directory:
            root, _ = self.make_checkout(directory)
            (root / "tools" / "restore_legacy_layout.py").write_text(
                'raise ValueError("Synthetic import failure")\n', encoding="utf-8"
            )
            sys.modules.pop(HELPER_NAME, None)
            with patch.object(launcher, "PACKAGE_ROOT", root):
                self.assertEqual(launcher.main(["train"]), 1)
            self.assertNotIn(HELPER_NAME, sys.modules)
            self.child.assert_not_called()


if __name__ == "__main__":
    unittest.main()
