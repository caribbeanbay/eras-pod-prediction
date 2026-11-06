"""Source-only layout checks; plotting modules are parsed, never imported.

These checks prevent a plotting move from changing its default project root or
breaking sibling helper lookup. They do not open research inputs or make figures.
"""
import ast
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
NAMES = tuple(f"p3_jamia_figure{i}.py" for i in range(1, 6))


def parse_source(path):
    return ast.parse(path.read_text(encoding="utf-8-sig"), filename=path.name)


class FigureLayoutTests(unittest.TestCase):
    def test_all_five_generators_are_in_one_folder_without_old_duplicates(self):
        for name in NAMES:
            with self.subTest(name=name):
                self.assertTrue((ROOT / "src" / "figures" / name).is_file())
                self.assertFalse((ROOT / "src" / name).exists())

    def test_manifest_lists_relocated_sources_only(self):
        entries = set((ROOT / "SOURCE_MANIFEST.txt").read_text(encoding="utf-8").splitlines())
        for name in NAMES:
            self.assertIn(f"src/figures/{name}", entries)
            self.assertNotIn(f"src/{name}", entries)

    def test_root_defaults_still_resolve_to_repository(self):
        for number in (3, 4, 5):
            path = ROOT / "src" / "figures" / f"p3_jamia_figure{number}.py"
            tree = parse_source(path)
            assignments = [node for node in tree.body if isinstance(node, ast.Assign)
                           and any(isinstance(t, ast.Name) and t.id == "DEFAULT_ROOT" for t in node.targets)]
            self.assertEqual(len(assignments), 1)
            # Inspect the expression rather than executing the source module.
            wanted = ast.parse("str(Path(__file__).resolve().parents[2])", mode="eval").body
            self.assertEqual(ast.dump(assignments[0].value), ast.dump(wanted))
            self.assertEqual(path.resolve().parents[2], ROOT)

    def test_sibling_helper_remains_local_for_figures_four_and_five(self):
        for number in (4, 5):
            path = ROOT / "src" / "figures" / f"p3_jamia_figure{number}.py"
            imports = [node.module for node in ast.walk(parse_source(path))
                       if isinstance(node, ast.ImportFrom)]
            self.assertIn("p3_jamia_figure3", imports)
            self.assertTrue((path.parent / "p3_jamia_figure3.py").is_file())

    def test_core_sources_do_not_import_plotting_entry_points(self):
        # Only allowlisted source files are inspected; no directory traversal.
        manifest = (ROOT / "SOURCE_MANIFEST.txt").read_text(encoding="utf-8").splitlines()
        plot_names = {Path(name).stem for name in NAMES}
        for relative in manifest:
            if not (relative.startswith("src/") and relative.endswith(".py")):
                continue
            if relative.startswith("src/figures/"):
                continue
            for node in ast.walk(parse_source(ROOT / relative)):
                modules = []
                if isinstance(node, ast.Import):
                    modules = [item.name for item in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    modules = [node.module]
                elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                      and node.func.attr == "import_module" and node.args
                      and isinstance(node.args[0], ast.Constant)
                      and isinstance(node.args[0].value, str)):
                    modules = [node.args[0].value]
                self.assertFalse(plot_names.intersection(modules), relative)


if __name__ == "__main__":
    unittest.main()
