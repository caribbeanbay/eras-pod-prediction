"""Check source-only plotting paths without importing plotting or study modules."""
import ast
from importlib.machinery import PathFinder
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "src" / "figures"


class FigureLayoutTests(unittest.TestCase):
    def test_five_plot_modules_resolve_in_one_directory_without_execution(self):
        for number in range(1, 6):
            name = f"p3_jamia_figure{number}"
            spec = PathFinder.find_spec(name, [str(FIGURES)])
            self.assertIsNotNone(spec)
            self.assertEqual(Path(spec.origin), FIGURES / f"{name}.py")

    def test_default_roots_account_for_the_new_directory_level(self):
        for number in (3, 4, 5):
            path = FIGURES / f"p3_jamia_figure{number}.py"
            tree = ast.parse(path.read_text(encoding="utf-8-sig"))
            assignments = [node for node in tree.body if isinstance(node, ast.Assign)
                           and any(isinstance(t, ast.Name) and t.id == "DEFAULT_ROOT"
                                   for t in node.targets)]
            self.assertEqual(len(assignments), 1)
            expected = ast.parse("str(Path(__file__).resolve().parents[2])", mode="eval").body
            self.assertEqual(ast.dump(assignments[0].value), ast.dump(expected))
            self.assertEqual(path.resolve().parents[2], ROOT.resolve())

    def test_shared_plot_helper_remains_a_sibling(self):
        for number in (4, 5):
            path = FIGURES / f"p3_jamia_figure{number}.py"
            tree = ast.parse(path.read_text(encoding="utf-8-sig"))
            imports = [n for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)
                       and n.module == "p3_jamia_figure3"]
            self.assertTrue(imports)
            self.assertIsNotNone(PathFinder.find_spec("p3_jamia_figure3", [str(path.parent)]))


if __name__ == "__main__":
    unittest.main()
