"""Check release file boundaries and overwrite protection using temporary synthetic sources."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from prepare_public_release import ReleaseError, collect_sources, validate_name, write_archive, require_plain_path


class ReleaseManifestTests(unittest.TestCase):
    def test_rejects_data_and_escape_before_filesystem_lookup(self):
        for name in ("data/hidden.py", "src/data/hidden.py", "../outside.py",
                     "/absolute.py", "src\\private.py", "src/model.pt", "src/arbitrary.sh", "tools/run.sh", ".env", "src//a.py"):
            with self.subTest(name=name), self.assertRaises(ReleaseError):
                validate_name(name)

    def test_explicit_approved_source_names(self):
        for name in ("README.md", "src/model.py", "src/multirecord_compare/run.sh", "src/stage3_note_scope/launch.sh", "configs/example.toml", "docs/README.md"):
            validate_name(name)

    def test_archive_rejects_path_traversal_names_without_touching_output(self):
        with self.assertRaises(ReleaseError):
            write_archive({"../escape.py": b""}, Path("synthetic.zip"), Path("synthetic-root"))

    def test_invalid_manifest_never_opens_data(self):
        with patch("prepare_public_release._read_source", return_value=b"SOURCE_MANIFEST.txt\ndata/private.py\n") as reader:
            with self.assertRaises(ReleaseError):
                collect_sources(Path("synthetic-root"))
            reader.assert_called_once_with(Path("synthetic-root"), "SOURCE_MANIFEST.txt")

    def test_duplicate_and_case_collision_rejected(self):
        with patch("prepare_public_release._read_source", return_value=b"SOURCE_MANIFEST.txt\nREADME.md\nreadme.md\n"):
            with self.assertRaisesRegex(ReleaseError, "DUPLICATE"):
                collect_sources(Path("synthetic-root"))

    def test_only_allowlisted_sources_in_zip_and_existing_file_preserved(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            root = base / "source"
            root.mkdir()
            (root / "SOURCE_MANIFEST.txt").write_text("SOURCE_MANIFEST.txt\nREADME.md\n", encoding="utf-8")
            (root / "README.md").write_text("# Synthetic UTF-8 document: α", encoding="utf-8")
            (root / "unlisted.txt").write_text("synthetic excluded", encoding="utf-8")
            payload = collect_sources(root)
            target = base / "source.zip"
            self.assertEqual(len(write_archive(payload, target, root)), 64)
            with zipfile.ZipFile(target) as archive:
                self.assertEqual(set(archive.namelist()), {
                    "eras-public-code/SOURCE_MANIFEST.txt", "eras-public-code/README.md"})
            original = target.read_bytes()
            with self.assertRaises(FileExistsError):
                write_archive(payload, target, root)
            self.assertEqual(original, target.read_bytes())

    def test_linked_source_rejected(self):
        with patch.object(Path, "lstat", return_value=SimpleNamespace(st_mode=0o120777)):
            with self.assertRaisesRegex(ReleaseError, "LINKED"):
                require_plain_path(Path("synthetic-source"))

    def test_windows_reparse_point_is_rejected_without_is_junction_api(self):
        metadata = SimpleNamespace(st_mode=0o040755, st_file_attributes=0x400)
        with patch.object(Path, "lstat", return_value=metadata):
            with self.assertRaisesRegex(ReleaseError, "LINKED"):
                require_plain_path(Path("synthetic-junction"))

    def test_dotdot_cannot_place_archive_inside_source_root(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "source"
            root.mkdir()
            destination = root.parent / "unused" / ".." / "source" / "release.zip"
            with self.assertRaisesRegex(ReleaseError, "OUTSIDE_SOURCE"):
                write_archive({}, destination, root)

    def test_regex_declaration_is_not_a_personal_path(self):
        declaration = b'PATTERN = r"/home/[^anything]"'
        mapping = {"SOURCE_MANIFEST.txt": b"SOURCE_MANIFEST.txt\nsrc/scanner.py\n", "src/scanner.py": declaration}
        with patch("prepare_public_release._read_source", side_effect=lambda root, name: mapping[name]):
            self.assertEqual(len(collect_sources(Path("synthetic-root"))), 2)

    def test_secret_pattern_fails_without_echoing_token(self):
        token = "ghp_" + "a" * 30
        mapping = {"SOURCE_MANIFEST.txt": b"SOURCE_MANIFEST.txt\nREADME.md\n", "README.md": token.encode()}
        with patch("prepare_public_release._read_source", side_effect=lambda root, name: mapping[name]):
            with self.assertRaises(ReleaseError) as context:
                collect_sources(Path("synthetic-root"))
        self.assertIn("TOKEN", str(context.exception))
        self.assertNotIn(token, str(context.exception))


if __name__ == "__main__":
    unittest.main()
