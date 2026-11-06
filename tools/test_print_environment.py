"""Synthetic tests for the environment tool without querying the installed environment."""
from importlib.metadata import PackageNotFoundError
import unittest

from print_environment import PACKAGES, build_report, installed_versions, requirements_lines


class EnvironmentMetadataTests(unittest.TestCase):
    def test_only_explicit_packages_are_queried(self):
        called = []
        def reader(package):
            called.append(package)
            return "2.0.1+cu000"
        report = build_report(reader, {"python": "3.11.0", "os": "SYNTHETIC"})
        self.assertEqual(called, list(PACKAGES))
        self.assertEqual(report["files_written"], 0)
        self.assertEqual(report["historical_training_environment"], "NOT_VERIFIED")

    def test_missing_and_private_metadata_are_not_echoed(self):
        def reader(package):
            if package == "numpy":
                raise PackageNotFoundError("SYNTHETIC_PRIVATE_PATH")
            if package == "pandas":
                raise RuntimeError("SYNTHETIC_PRIVATE_PATH")
            return "file:///SYNTHETIC_PRIVATE_PATH"
        result = installed_versions(reader)
        self.assertEqual(result["numpy"], "NOT_INSTALLED")
        self.assertEqual(result["pandas"], "METADATA_UNAVAILABLE")
        self.assertEqual(result["torch"], "VERSION_NOT_PRINTED")
        self.assertNotIn("SYNTHETIC_PRIVATE_PATH", str(result))

    def test_requirements_snapshot_excludes_unavailable_versions(self):
        result = installed_versions(lambda _: "1.2.3")
        result["torch"] = "NOT_INSTALLED"
        text = "\n".join(requirements_lines(result))
        self.assertIn("numpy==1.2.3", text)
        self.assertIn("# torch: NOT_INSTALLED", text)
        self.assertNotIn("torch==", text)


if __name__ == "__main__":
    unittest.main()
