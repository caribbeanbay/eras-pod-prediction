"""Verify legacy source restoration with temporary synthetic sources only.

No research module, checkpoint, data file, prediction, or study output is loaded.
The digest test reproduces only a basename/source-byte lookup using dummy text.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from restore_legacy_layout import LayoutError, restore_layout


class LegacyLayoutTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="synthetic_layout_")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / "repository"
        (self.root / "tools").mkdir(parents=True)
        self.manifest = self.root / "tools/legacy_source_layout.json"
        self.entries = []

    def add_source(self, legacy="src/example.py", source="src/common/example.py",
                   content=b"# Synthetic source only\r\nVALUE = 1\r\n"):
        path = self.root / source
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        entry = {"legacy_path": legacy, "source_path": source,
                 "sha256": hashlib.sha256(content).hexdigest()}
        self.entries.append(entry)
        self.save_manifest()
        return entry, content

    def save_manifest(self, version=1):
        self.manifest.write_text(json.dumps({"version": version, "files": self.entries}),
                                 encoding="utf-8")

    def snapshot(self):
        """Enumerate the temporary synthetic fixture, never a study directory."""
        return {str(path.relative_to(self.root)): path.read_bytes()
                for path in self.root.rglob("*") if path.is_file()}

    def assert_rejected_without_changes(self):
        before = self.snapshot()
        with self.assertRaises(LayoutError):
            restore_layout(self.root)
        self.assertEqual(before, self.snapshot())

    def test_restores_exact_bytes_and_reports_counts(self):
        entry, content = self.add_source()
        result = restore_layout(self.root)
        self.assertEqual((self.root / entry["legacy_path"]).read_bytes(), content)
        self.assertEqual(result["status"], "LEGACY_LAYOUT_READY")
        self.assertEqual(result["restored_files"], 1)
        self.assertEqual(result["source_files"], 1)
        self.assertEqual(result["patient_data"], "NOT_ACCESSED")

    def test_restore_is_idempotent(self):
        self.add_source()
        restore_layout(self.root)
        before = self.snapshot()
        result = restore_layout(self.root)
        self.assertEqual(before, self.snapshot())
        self.assertEqual(result["restored_files"], 0)
        self.assertEqual(result["existing_files"], 1)

    def test_check_only_does_not_create_legacy_files_or_directories(self):
        self.add_source("src/old_directory/example.py")
        before = self.snapshot()
        result = restore_layout(self.root, check_only=True)
        self.assertEqual(result["status"], "SOURCE_LAYOUT_CHECK_PASS")
        self.assertEqual(result["missing_files"], 1)
        self.assertEqual(result["restored_files"], 0)
        self.assertEqual(before, self.snapshot())
        self.assertFalse((self.root / "src/old_directory").exists())

    def test_check_only_accepts_identical_existing_sources(self):
        self.add_source()
        restore_layout(self.root)
        before = self.snapshot()
        result = restore_layout(self.root, check_only=True)
        self.assertEqual(result["existing_files"], 1)
        self.assertEqual(result["missing_files"], 0)
        self.assertEqual(before, self.snapshot())

    def test_configuration_bytes_are_preserved(self):
        entry, content = self.add_source(
            "src/legacy_training/settings.toml", "src/training/settings.toml",
            b'[synthetic]\r\nseed = 123\r\nname = "not-a-study-run"\r\n')
        restore_layout(self.root)
        self.assertEqual((self.root / entry["legacy_path"]).read_bytes(), content)
        self.assertEqual(hashlib.sha256((self.root / entry["legacy_path"]).read_bytes()).hexdigest(),
                         entry["sha256"])

    def test_later_conflict_prevents_any_earlier_publication(self):
        first, _ = self.add_source("src/a.py", "src/common/a.py")
        second, _ = self.add_source("src/z.py", "src/common/z.py")
        (self.root / second["legacy_path"]).write_bytes(b"# Different synthetic source")
        self.assert_rejected_without_changes()
        self.assertFalse((self.root / first["legacy_path"]).exists())

    def test_conflicting_existing_source_is_not_overwritten(self):
        entry, _ = self.add_source()
        target = self.root / entry["legacy_path"]
        target.write_bytes(b"# Preserve this synthetic local change")
        self.assert_rejected_without_changes()

    def test_check_only_rejects_conflict(self):
        entry, _ = self.add_source()
        (self.root / entry["legacy_path"]).write_bytes(b"# Different synthetic source")
        with self.assertRaises(LayoutError):
            restore_layout(self.root, check_only=True)

    def test_missing_source_prevents_all_writes(self):
        self.add_source("src/a.py", "src/common/a.py")
        entry, _ = self.add_source("src/z.py", "src/common/z.py")
        (self.root / entry["source_path"]).unlink()
        self.assert_rejected_without_changes()

    def test_source_hash_mismatch_prevents_all_writes(self):
        self.add_source("src/a.py", "src/common/a.py")
        entry, _ = self.add_source("src/z.py", "src/common/z.py")
        (self.root / entry["source_path"]).write_bytes(b"# Edited synthetic source")
        self.assert_rejected_without_changes()

    def test_invalid_digest_is_rejected(self):
        self.add_source()
        for digest in ("", "not-a-digest", "g" * 64, 123, None):
            with self.subTest(digest=digest):
                self.entries[0]["sha256"] = digest
                self.save_manifest()
                self.assert_rejected_without_changes()

    def test_unsupported_manifest_version_is_rejected(self):
        self.add_source()
        self.save_manifest(version=999)
        self.assert_rejected_without_changes()

    def test_duplicate_legacy_path_is_rejected(self):
        self.add_source()
        self.entries.append(dict(self.entries[0]))
        self.save_manifest()
        self.assert_rejected_without_changes()

    def test_case_colliding_legacy_paths_are_rejected(self):
        self.add_source()
        duplicate = dict(self.entries[0])
        duplicate["legacy_path"] = "src/EXAMPLE.py"
        self.entries.append(duplicate)
        self.save_manifest()
        self.assert_rejected_without_changes()

    def test_source_cannot_equal_legacy_target(self):
        entry, _ = self.add_source()
        entry["legacy_path"] = entry["source_path"]
        self.save_manifest()
        self.assert_rejected_without_changes()

    def test_one_target_cannot_overwrite_another_canonical_source(self):
        first, _ = self.add_source("src/a.py", "src/common/a.py")
        second, _ = self.add_source("src/b.py", "src/common/b.py")
        first["legacy_path"] = second["source_path"]
        self.save_manifest()
        self.assert_rejected_without_changes()

    def test_invalid_paths_are_rejected_before_lookup(self):
        self.add_source()
        invalid = ("../escape.py", "src/../../escape.py", "/tmp/escape.py",
                   "C:/escape.py", "src\\escape.py", "src//escape.py",
                   "src/./escape.py", "data/example.py", "src/model.pt",
                   "src/notes.csv", "src/example.py/")
        original = dict(self.entries[0])
        for field in ("legacy_path", "source_path"):
            for path in invalid:
                with self.subTest(field=field, path=path):
                    self.entries[0] = dict(original, **{field: path})
                    self.save_manifest()
                    self.assert_rejected_without_changes()

    def test_destination_directory_is_not_replaced(self):
        entry, _ = self.add_source()
        (self.root / entry["legacy_path"]).mkdir()
        self.assert_rejected_without_changes()

    def test_destination_parent_file_is_not_replaced(self):
        self.add_source("src/old_directory/example.py")
        (self.root / "src/old_directory").write_bytes(b"# Synthetic file blocks directory")
        self.assert_rejected_without_changes()

    def test_symbolic_source_is_rejected(self):
        entry, _ = self.add_source()
        self.assert_link_metadata_rejected(self.root / entry["source_path"])

    def test_symbolic_target_parent_is_rejected(self):
        self.add_source("src/old_directory/example.py")
        parent = self.root / "src/old_directory"
        parent.mkdir()
        self.assert_link_metadata_rejected(parent)

    def test_windows_junction_is_rejected(self):
        entry, _ = self.add_source()
        self.assert_link_metadata_rejected((self.root / entry["source_path"]).parent,
                                           junction=True)

    def test_concurrent_conflicting_target_is_preserved(self):
        entry, _ = self.add_source()
        competing_content = b"# Concurrent synthetic source must survive"
        def concurrent_publication(temporary, target, *args, **kwargs):
            Path(target).write_bytes(competing_content)
            raise FileExistsError("Synthetic concurrent publication")
        publish_function = "rename" if os.name == "nt" else "link"
        with patch("restore_legacy_layout.os." + publish_function,
                   side_effect=concurrent_publication):
            with self.assertRaises(LayoutError):
                restore_layout(self.root)
        self.assertEqual((self.root / entry["legacy_path"]).read_bytes(), competing_content)
        self.assertEqual(list((self.root / "src").glob(".legacy-source-*.tmp")), [])

    def test_write_failure_does_not_publish_partial_target(self):
        entry, _ = self.add_source()
        before = self.snapshot()
        with patch("restore_legacy_layout.os.fsync", side_effect=OSError("Synthetic write failure")):
            with self.assertRaises(OSError):
                restore_layout(self.root)
        self.assertFalse((self.root / entry["legacy_path"]).exists())
        self.assertEqual(before, self.snapshot())

    def assert_link_metadata_rejected(self, target, junction=False):
        original_lstat = Path.lstat
        def fake_lstat(path, *args, **kwargs):
            if path == target:
                return SimpleNamespace(
                    st_mode=stat.S_IFDIR if junction else stat.S_IFLNK,
                    st_file_attributes=0x400 if junction else 0)
            return original_lstat(path, *args, **kwargs)
        before = self.snapshot()
        with patch.object(Path, "lstat", fake_lstat):
            with self.assertRaises(LayoutError):
                restore_layout(self.root)
        self.assertEqual(before, self.snapshot())

    def test_synthetic_source_digest_and_relative_roots_match_legacy_layout(self):
        names = (
            "p3_stage3_run_checkpoint.py", "p3_stage3_training_checkpoint.py",
            "p3_stage3_fusion_experiments.py", "p3_stage3_fusion_training.py",
            "p3_stage3_gru_klue_training.py", "p3_stage3_transformer_development.py",
            "p3_stage3_fusion_models.py", "p3_stage3_transformer_model.py",
            "p3_stage3_gru_klue_model.py", "p3_stage3_pod_text.py",
            "p3_stage3_gru_klue_development.py", "p3_stage3_existing_train_source.py",
            "p3_stage3_nursing_note_source.py", "p3_stage2_feature_contract_v3_1.py",
            "p3_stage2_structured_dynamic_development_v3_1.py", "p3_stage1_logistic_strict.py",
        )
        training_names = set(names[:6]) | {"p3_stage3_pod_text.py"}
        expected = hashlib.sha256()
        for index, name in enumerate(names):
            training = name in training_names
            old_dir = "src/stage3_resumable_20261016" if training else "src"
            new_dir = "src/training/stage3" if training else "src/common"
            content = ("# Entirely synthetic source " + str(index) + "\r\n").encode()
            self.add_source(old_dir + "/" + name, new_dir + "/" + name, content)
            self.add_digest_name(expected, name)
            expected.update(content)
        restore_layout(self.root)
        legacy_training = self.root / "src/stage3_resumable_20261016"
        actual = hashlib.sha256()
        for name in names:
            self.add_digest_name(actual, name)
            candidate = legacy_training / name
            if not candidate.is_file():
                candidate = legacy_training.parent / name
            actual.update(candidate.read_bytes() if candidate.is_file() else b"ABSENT")
        self.assertEqual(actual.hexdigest(), expected.hexdigest())
        self.assertEqual((legacy_training / names[0]).resolve().parents[2], self.root)
        self.assertEqual((self.root / "src/p3_stage1_logistic_strict.py").resolve().parents[1], self.root)

    @staticmethod
    def add_digest_name(digest, name):
        """Mirror only the original string-tag framing with synthetic bytes."""
        encoded = ("str:" + name).encode("utf-8")
        digest.update(str(len(encoded)).encode() + b":" + encoded)


if __name__ == "__main__":
    unittest.main()
