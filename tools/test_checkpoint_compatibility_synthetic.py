"""Tests for the compatibility tool using only the standard library and synthetic objects.

Does not import or inspect real project modules, torch, models, or data.
Temporary files are limited to synthetic run.json and TOML files created by these tests.
"""
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import check_checkpoint_compatibility as target


def config():
    return {"structured_model": {}, "text_model": {},
            "encoder": {"model_name": "klue/bert-base", "revision": "0" * 40},
            "structured_training": {"require_cuda": True},
            "text_training": {"require_cuda": True}, "fusion_training": {},
            "runtime": {"precision": "bfloat16", "accumulation_steps": 4},
            "source": {"database": "SYNTHETIC_ONLY.db", "strict_stage1_config_path": "SYNTHETIC_ONLY.toml"}}


def manifest():
    return {"schema": "stage3_run_v1", "folds": list(range(5)), "config": config(),
            "input_digest": "1" * 64, "source_digest": "2" * 64,
            "versions": {k: "SYNTHETIC" for k in ("python", "torch", "numpy", "transformers")}}


def phase_payload(fold, phase, binding=None):
    run = binding or manifest()
    cfg = run["config"]
    text = phase == "nursing_transformer"
    late = phase == "late_logistic"
    context = run if late else {"run": run, "phase": phase, "fold": fold}
    runtime = ({**cfg["runtime"], "structured_training": cfg["structured_training"],
                "text_training": cfg["text_training"]} if late else
               {"device_type": "cuda", "text_enabled": text, **(cfg["runtime"] if text else {})})
    settings = cfg["fusion_training" if late else "text_training" if text else "structured_training"]
    value = {"completed": True, "binding": {"fold": fold, "engine": phase if late else
             "transformer_calendar_pod_v1" if text else "gru_event_v1", "context": context,
             "runtime": runtime, "settings": settings, "array_shapes": {},
             "index_digest": {"train": "3" * 64, "held": "4" * 64}}}
    if late:
        value.update({"epoch": 1, "model": {"SYNTHETIC": "best"}})
    else:
        value["binding"]["model_state_schema"] = {}
        value.update({"version": 1, "best_epoch": 2, "last_completed_epoch": 3,
                      "best_state": {"SYNTHETIC": "best"}, "model_state": {"SYNTHETIC": "last"}})
    return value


TOML = '''
[structured_model]
[text_model]
[encoder]
model_name="klue/bert-base"
revision="0000000000000000000000000000000000000000"
[structured_training]
require_cuda=true
[text_training]
require_cuda=true
[fusion_training]
[runtime]
precision="bfloat16"
accumulation_steps=4
[source]
database="SYNTHETIC_ONLY.db"
strict_stage1_config_path="SYNTHETIC_ONLY.toml"
'''


class FakeRuntime:
    source_diff = False
    env_diff = False
    fail_load = False
    no_encoder = False

    def __init__(self):
        self.loaded = []
        self.strict_calls = []

    def versions(self):
        value = manifest()["versions"]
        return {**value, "python": "DIFFERENT"} if self.env_diff else value

    def source_signature(self):
        return "9" * 64 if self.source_diff else "2" * 64

    def load_encoder_config(self, value):
        if self.no_encoder:
            raise RuntimeError("PRIVATE_VALUE_SHOULD_NEVER_PRINT")

    def safe_load(self, path):
        self.loaded.append(path)
        if self.fail_load:
            raise RuntimeError("PRIVATE_VALUE_SHOULD_NEVER_PRINT")
        return phase_payload(int(path.parent.name.split('_')[1]), path.stem)

    def build_model(self, phase, value):
        return phase

    def strict_load(self, model, state, schema=None):
        self.strict_calls.append(model)


class CompatibilityTests(unittest.TestCase):
    def execute(self, runtime=None, toml=TOML):
        runtime = runtime or FakeRuntime()
        with TemporaryDirectory(prefix="synthetic_compat_") as directory:
            root = Path(directory)
            (root / "run.json").write_text(json.dumps(manifest()), encoding="utf-8")
            (root / "config.toml").write_text(toml, encoding="utf-8")
            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                code = target.run(SimpleNamespace(checkpoint_dir=root, config=root / "config.toml"),
                                  runtime_factory=lambda: runtime)
        text = out.getvalue()
        self.assertNotIn("PRIVATE_VALUE", text + err.getvalue())
        self.assertNotIn(str(root), text + err.getvalue())
        self.assertNotIn("1" * 64, text)
        rows = [json.loads(line.split(' ', 1)[1]) for line in text.splitlines()]
        return code, rows, runtime

    def test_config_exact(self):
        self.assertEqual(target.compare_config(config(), config()), ("MATCH", "MATCH"))

    def test_path_difference_does_not_mean_architecture_failure(self):
        saved = config()
        saved["source"]["database"] = "different/SYNTHETIC_ONLY.db"
        self.assertEqual(target.compare_config(config(), saved), ("DIFFERENT", "PATH_FIELDS_ONLY"))

    def test_nonpath_difference(self):
        saved = config()
        saved["runtime"]["accumulation_steps"] = 8
        self.assertEqual(target.compare_config(config(), saved), ("DIFFERENT", "NONPATH_DIFFERENCE"))

    def test_manifest_bool_fold_rejected(self):
        value = manifest()
        value["folds"][0] = False
        with self.assertRaises(target.CheckError):
            target.validate_manifest(value)

    def test_best_state_not_last_state(self):
        payload = phase_payload(0, "structured_gru")
        selected = target.check_phase_metadata(payload, manifest(), 0, "structured_gru")
        self.assertEqual(selected, {"SYNTHETIC": "best"})

    def test_phase_wrong_context_rejected(self):
        payload = phase_payload(0, "nursing_transformer")
        payload["binding"]["context"]["phase"] = "structured_gru"
        with self.assertRaises(target.CheckError):
            target.check_phase_metadata(payload, manifest(), 0, "nursing_transformer")

    def test_base_version_bool_rejected(self):
        payload = phase_payload(0, "structured_gru")
        payload["version"] = True
        with self.assertRaises(target.CheckError):
            target.check_phase_metadata(payload, manifest(), 0, "structured_gru")

    def test_late_selected_state(self):
        self.assertEqual(target.check_phase_metadata(phase_payload(4, "late_logistic"),
                         manifest(), 4, "late_logistic"), {"SYNTHETIC": "best"})

    def test_late_zero_iterations_is_valid(self):
        payload = phase_payload(0, 'late_logistic')
        payload['epoch'] = 0
        self.assertEqual(target.check_phase_metadata(payload, manifest(), 0, 'late_logistic'),
                         {'SYNTHETIC': 'best'})

    def test_fifteen_phases_only_and_no_full_pass(self):
        code, rows, runtime = self.execute()
        self.assertEqual(code, 0)
        self.assertEqual(len(runtime.loaded), 15)
        self.assertEqual(len(runtime.strict_calls), 15)
        self.assertEqual({p.name for p in runtime.loaded}, {p + '.pt' for p in target.PHASES})
        self.assertEqual(rows[-1]["status"], "LIMITED_CHECK_COMPLETE")
        self.assertIn({"section": "full_phase_binding", "status": "NOT_CHECKED"}, rows)
        self.assertIn({"section": "patient_input_binding", "status": "NOT_CHECKED"}, rows)

    def test_safe_load_failure_never_falls_back(self):
        runtime = FakeRuntime()
        runtime.fail_load = True
        code, rows, runtime = self.execute(runtime)
        self.assertEqual(code, 2)
        self.assertEqual(len(runtime.loaded), 15)
        self.assertEqual(len(runtime.strict_calls), 0)
        self.assertEqual(rows[-1]["status"], "INCOMPLETE")

    def test_encoder_unavailable_is_not_checked(self):
        runtime = FakeRuntime()
        runtime.no_encoder = True
        code, rows, runtime = self.execute(runtime)
        self.assertEqual(code, 2)
        self.assertEqual(len(runtime.strict_calls), 10)
        self.assertIn({"section": "encoder_config", "status": "NOT_CHECKED",
                       "code": "ENCODER_CONFIG_UNAVAILABLE"}, rows)

    def test_provenance_difference_separate_from_strict_load(self):
        runtime = FakeRuntime()
        runtime.source_diff = runtime.env_diff = True
        code, rows, runtime = self.execute(runtime)
        self.assertEqual(code, 0)
        self.assertEqual(len(runtime.strict_calls), 15)
        self.assertIn({"section": "source_exact", "status": "DIFFERENT"}, rows)
        self.assertIn({"section": "environment_exact", "status": "DIFFERENT"}, rows)

    def test_current_config_difference_separate(self):
        code, rows, runtime = self.execute(toml=TOML.replace('accumulation_steps=4', 'accumulation_steps=8'))
        self.assertEqual(code, 0)
        self.assertEqual(len(runtime.strict_calls), 15)
        self.assertIn({"section": "config_difference_kind", "status": "NONPATH_DIFFERENCE"}, rows)

    def test_safe_loader_arguments(self):
        calls = []
        runtime = object.__new__(target.Runtime)
        runtime.torch = SimpleNamespace(load=lambda *args, **kwargs: calls.append((args, kwargs)))
        runtime.safe_load(Path('SYNTHETIC_ONLY.pt'))
        self.assertEqual(calls[0][1], {"map_location": "cpu", "weights_only": True})

    def test_cli_error_does_not_print_argument(self):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = target.main(['--unknown', 'PRIVATE_VALUE_SHOULD_NEVER_PRINT'])
        self.assertEqual(code, 2)
        self.assertNotIn('PRIVATE_VALUE', out.getvalue() + err.getvalue())

    def test_output_contract_rejects_untrusted_phase(self):
        with self.assertRaises(target.CheckError):
            target.emit('strict_model_load', 'PASS', phase='PRIVATE_VALUE')

    def test_strict_load_calls_actual_strict_flag(self):
        class Tensor:
            shape = (2, 3)
            dtype = 'float32'
            def is_floating_point(self): return True
            def is_complex(self): return False
        class Model:
            def state_dict(self): return {'weight': Tensor()}
            def load_state_dict(self, state, *, strict): self.strict = strict
            def eval(self): self.evaluated = True
            def parameters(self): return []
        runtime = object.__new__(target.Runtime)
        runtime.torch = SimpleNamespace(is_tensor=lambda v: isinstance(v, Tensor),
            isfinite=lambda v: SimpleNamespace(all=lambda: True))
        model = Model()
        runtime.strict_load(model, {'weight': Tensor()})
        self.assertIs(model.strict, True)
        self.assertIs(model.evaluated, True)

    def test_nonfinite_weights_rejected(self):
        class Tensor:
            shape = (2, 3)
            dtype = 'float32'
            def is_floating_point(self): return True
            def is_complex(self): return False
        runtime = object.__new__(target.Runtime)
        runtime.torch = SimpleNamespace(is_tensor=lambda v: True,
            isfinite=lambda v: SimpleNamespace(all=lambda: False))
        model = SimpleNamespace(state_dict=lambda: {'weight': Tensor()})
        with self.assertRaisesRegex(target.CheckError, 'MODEL_WEIGHTS_NONFINITE'):
            runtime.strict_load(model, {'weight': Tensor()})

    def test_provenance_exception_marks_incomplete(self):
        runtime = FakeRuntime()
        runtime.source_signature = lambda: (_ for _ in ()).throw(RuntimeError('PRIVATE_VALUE'))
        code, rows, runtime = self.execute(runtime)
        self.assertEqual(code, 2)
        self.assertEqual(rows[-1]['status'], 'INCOMPLETE')

    def test_external_exception_text_not_used(self):
        self.assertEqual(target.fixed_code(RuntimeError('PRIVATE_VALUE'), 'MANIFEST_INVALID'),
                         'MANIFEST_INVALID')


if __name__ == '__main__':
    sys.dont_write_bytecode = True
    unittest.main(verbosity=2)
