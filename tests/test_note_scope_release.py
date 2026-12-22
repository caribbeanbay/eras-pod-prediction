"""CPU-only checks for the note comparison. No checkpoint loading or study IO."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
spec = importlib.util.spec_from_file_location("note_stats", SRC / "multirecord_compare/stats.py")
stats = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stats)


def pure_function(path, name):
    """Load only the named pure computation, excluding the Linux/GPU runner imports."""
    module = ast.parse((SRC / path).read_text(encoding="utf-8-sig"))
    fn, = (n for n in module.body if isinstance(n, ast.FunctionDef) and n.name == name)
    env = dict(stats=stats, np=np, check=stats.check)
    exec(compile(ast.Module(body=[fn], type_ignores=[]), path, "exec"), env)
    return env[name]


class NoteComparison(unittest.TestCase):
    def test_direction_and_paired_draws(self):
        increment = pure_function("stage3_note_scope/scope_metrics.py", "increment")
        base = np.array([.1, .3, .4])
        both = np.array([.3, .2, .4])
        np.testing.assert_allclose(increment(base, both), [.2, -.1, 0])
        self.assertEqual(stats.paired_test(.2, [.2, .2, np.nan], minimum=3), (2, None))
        self.assertEqual(stats.paired_test(.2, [.2, .2, -.1], minimum=3), (3, .5))

    def test_six_tests_per_encoder_including_missing_estimates(self):
        adjust = pure_function("stage3_exaone_fusion/comparison.py", "adjust")
        def family():
            return [dict(metric=stats.AP, cohort=c, group=g, pod=p)
                    for c in stats.COHORTS for g, p in stats.PANELS]
        first, second = family(), family()
        first[0]["difference"] = {"p": .004}
        first[3]["difference"] = {"p": .021}
        second[0]["difference"] = {"p": .08}
        adjust(first)
        adjust(second)
        self.assertAlmostEqual(first[0]["difference"]["p_holm"], .024)
        self.assertAlmostEqual(first[3]["difference"]["p_holm"], .105)
        self.assertAlmostEqual(second[0]["difference"]["p_holm"], .48)
        self.assertNotIn("difference", first[1])
        with self.assertRaises(stats.Contract):
            adjust(first[:-1])
        with self.assertRaises(stats.Contract):
            adjust(first + second)

    def test_complementary_suppression(self):
        release = pure_function("stage3_note_scope/scope_metrics.py", "panel_release")
        axis = dict(patient=np.arange(80), failure=np.arange(80) % 2,
                    group=np.repeat(["DG_PPG", "TG_PG"], 40), evaluable=np.ones((80, 7), dtype=bool))
        self.assertEqual(release(axis, [True]*3), [True]*3)
        axis["evaluable"][-1, 4] = False
        self.assertEqual(release(axis, [True]*3), [True, False, False])

    def test_withheld_calibration_bin_has_no_values(self):
        spec = importlib.util.spec_from_file_location("calibration_panels", SRC / "calibration_panels.py")
        panels = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(panels)
        hidden = dict(status="SMALL_BIN", mean_predicted_probability=None, observed_failure_rate=None,
                      ci_lower=None, ci_upper=None)
        visible = dict(status="AVAILABLE", bin_index=2, mean_predicted_probability=.5,
                       observed_failure_rate=.45, ci_lower=None, ci_upper=None,
                       ci_status="INSUFFICIENT_VALID_REPLICATES")
        rows = panels.public_bins([hidden, visible])
        self.assertEqual([row["bin_index"] for row in rows], [2])
        self.assertIsNone(rows[0]["lower"])
        with self.assertRaisesRegex(panels.CheckFailed, "VALUE_ON_WITHHELD_BIN"):
            panels.public_bins([dict(hidden, observed_failure_rate=.5)])

    def test_bootstrap_and_calibration_function_signatures(self):
        """Recompute only source-code bindings, without importing the research entry points."""
        mapping = json.loads((ROOT / "tools/legacy_source_layout.json").read_text(encoding="utf-8"))
        lookup = {i["legacy_path"]: i["source_path"] for i in mapping["files"]}
        allowed = {line.strip() for line in (ROOT / "SOURCE_MANIFEST.txt").read_text().splitlines()}
        for script in ("table23_bootstrap.py", "table4_calibration_backend.py"):
            tree = ast.parse((SRC / script).read_text(encoding="utf-8-sig"))
            calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
                     and isinstance(n.func, ast.Name) and n.func.id == "_functions"]
            self.assertEqual(len(calls), 3)
            for n in calls:
                path, names, signature = n.args[:3]
                parts = []
                while isinstance(path, ast.BinOp) and isinstance(path.op, ast.Div):
                    parts.insert(0, ast.literal_eval(path.right))
                    path = path.left
                self.assertEqual(ast.unparse(path), "src")
                relative = "/".join(["src", *parts])
                name = lookup.get(relative, relative)
                self.assertIn(name, allowed)
                self.assertTrue(name.startswith("src/") and name.endswith(".py") and ".." not in name)
                text = (ROOT / name).read_text(encoding="utf-8-sig")
                code = {f.name: f for f in ast.parse(text).body if isinstance(f, ast.FunctionDef)}
                joined = "\n".join(ast.get_source_segment(text, code[k]) for k in ast.literal_eval(names))
                self.assertEqual(hashlib.sha256(joined.encode()).hexdigest(), ast.literal_eval(signature), name)


if __name__ == "__main__":
    unittest.main()
