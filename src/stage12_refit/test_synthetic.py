"""Local synthetic fixtures; no cohort loaders, actual reports or accelerators."""
import dataclasses
import io
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd

import p3_stage1_temporal_validation_v2 as s1
import p3_stage2_structured_dynamic_temporal_validation_v3_1 as s2
import p3_stage2_feature_contract_v3_1 as features
import p3_stage2_structured_dynamic_development_v3_1 as dev
from stage12_refit import compare, explain, models
from stage12_refit.core import ATOL, ContractError
from stage12_refit_xai import dispatch


def logistic_fixture():
    rng = np.random.default_rng(31)
    x = pd.DataFrame(rng.normal(size=(90, len(s1.strict.FEATURE_COLUMNS))), columns=s1.strict.FEATURE_COLUMNS)
    x[s1.strict.EUS_N_COLUMN] = rng.choice([-1, 0, 1, 2, 3], len(x))
    x.iloc[::7, 0] = np.nan
    y = np.tile([0, 1], len(x)//2)
    data = {k:NS(x=x.iloc[a:b], y=y[a:b], patients=np.arange(b-a)) for k,a,b in
            (("development",0,40), ("validation",40,64), ("test",64,90))}
    settings = s1.validate_config(s1._read_toml_snapshot(s1.DEFAULT_CONFIG)[0])
    return NS(data=data, s1=settings, modules=NS(stage1=s1, strict=s1.strict))


class Synthetic(unittest.TestCase):
    def test_original_logistic_and_reloaded_pipeline(self):
        ctx = logistic_fixture()
        data = ctx.data
        original = s1._fit_comparator(data["development"].x, pd.Series(data["development"].y),
                                      data["validation"].x, settings=ctx.s1)
        with TemporaryDirectory() as directory:
            out = Path(directory)
            result = models.fit_logistic(ctx, out, {})
            np.testing.assert_array_equal(original, result.scores["validation"])
            self.assertTrue(np.array_equal(joblib.load(out / "logistic.joblib").classes_, [0, 1]))
            for key in ("validation", "test"):
                rows = explain.logistic(result, data[key])
                self.assertEqual(rows["identity"], "PASS")
                self.assertEqual(len(rows["rows"]),len(s1.strict.FEATURE_COLUMNS))
                self.assertTrue(all(r["status"] == "PUBLISHED" for r in rows["rows"]))

    @patch.dict(os.environ, {"CUBLAS_WORKSPACE_CONFIG":":4096:8", "CUDA_VISIBLE_DEVICES":""})
    def test_original_gru_21_epochs_and_reload(self):
        import torch
        self.assertFalse(torch.cuda.is_available())
        torch.set_num_threads(1)
        settings = s2.validate_config(dev._read_toml(s2.DEFAULT_CONFIG))
        settings = dataclasses.replace(settings, require_cuda=False, expected_device_contains="CPU")
        rng = np.random.default_rng(73)
        static = rng.normal(size=(12,33)).astype("float32")
        y = np.tile([0,1],6)
        raw = rng.normal(size=(12,7,13))
        raw[::2, 1:4] = np.nan
        groups = ["DG_PPG","TG_PG"]*6
        scaler = features.fit_dynamic_scaler(raw, np.arange(12), groups)
        events = features.transform_dynamic_events(raw, scaler, groups)
        args = static, events, y, static, events
        expected = s2._fit_fixed_epochs(*args, settings=settings, stream=io.StringIO())
        adapted, model = models.fit_object(s2._fit_fixed_epochs,"event_probability","model",
                                           *args, settings=settings, stream=io.StringIO())
        models.identical(expected, adapted)
        with TemporaryDirectory() as directory:
            path = Path(directory)/"model.pt"
            torch.save(model.state_dict(), path)
            restored = models.new_gru(s2._fit_fixed_epochs, settings, 33, 13)
            restored.load_state_dict(torch.load(path, weights_only=True))
            actual = models.event_score(restored, static, events)
            models.identical(expected, actual)
            prefix = features.transform_dynamic_events(raw, scaler, groups, landmark_index=2)
            dense = dev._carry_event_predictions_to_pods(actual, events.pod_indices, events.lengths, groups)
            p = models.event_score(restored, static, prefix)[np.arange(12),prefix.lengths-1]
            np.testing.assert_allclose(p, dense[:,2], rtol=0, atol=1e-6)

    @patch.dict(os.environ, {"CUBLAS_WORKSPACE_CONFIG":":4096:8", "CUDA_VISIBLE_DEVICES":""})
    def test_gru_fitted_states_reload_and_xai(self):
        import torch
        self.assertFalse(torch.cuda.is_available())
        torch.set_num_threads(1)
        ctx = logistic_fixture()
        ctx.s2 = dataclasses.replace(s2.validate_config(dev._read_toml(s2.DEFAULT_CONFIG)),
                                     require_cuda=False, expected_device_contains="CPU")
        ctx.modules = NS(stage2=s2, dev=dev, features=features, strict=s1.strict)
        for part in ctx.data.values():
            n = len(part.y)
            part.groups = np.resize(["DG_PPG","DG_PPG","TG_PG","TG_PG"],n)
            fields = {name:np.arange(n, dtype=float)+1 for name in features.NON_STAGE1_SOURCE_COLUMNS}
            for mapping in features.DYNAMIC_SOURCE_MAP.values():
                fields[mapping["BT_max"]] = np.full(n,37.)
            fields[features.OP_TIME_SOURCE_COLUMN] = np.full(n,"83min")
            fields[features.APPROACH_SOURCE_COLUMN] = np.arange(n)%4
            fields[features.RESECTION_SOURCE_COLUMN] = np.arange(n)%3
            part.frame = pd.DataFrame(fields)
        with TemporaryDirectory() as directory:
            audit = {"device":{"deterministic_algorithms":True}}
            result = models.fit_gru(ctx,Path(directory),audit)
            self.assertEqual(set(audit["artifacts"]), {"gru.pt","design.json","preprocess.joblib"})
            for name in ("validation", "test"):
                xai = explain.gru(result,ctx,name)
                self.assertEqual({(r["group"],r["pod"]) for r in xai["rows"]},
                                 {("DG_PPG",2),("TG_PG",3),("TG_PG",4)})
                self.assertTrue(all(r["status"] == "SUPPRESSED_PRIVACY" for r in xai["rows"]))

    def test_mask_observation_locf_padding_and_future(self):
        raw = np.full((2,7,13), np.nan)
        raw[:,0,1] = 1.
        raw[0,1,0] = 2.
        raw[:,2,1] = 3.
        raw[1,3,0] = 4.
        scaler = features.DynamicScalerState(mean=np.zeros(13),scale=np.ones(13),
                                             observation_count=np.ones(13,dtype=int))
        ev = features.transform_dynamic_events(raw,scaler,["TG_PG","TG_PG"],landmark_index=2)
        masked, present = explain.mask_dynamic(ev,raw,0,2)
        np.testing.assert_array_equal(present,[True,False])
        np.testing.assert_array_equal(masked.lengths,ev.lengths)
        np.testing.assert_array_equal(masked.pod_indices,ev.pod_indices)
        expected = ev.values.copy()
        expected[0,1:3,0] = 0.
        np.testing.assert_array_equal(masked.values,expected)
        raw[:,3:] = 100.
        later = features.transform_dynamic_events(raw,scaler,["TG_PG","TG_PG"],landmark_index=2)
        np.testing.assert_array_equal(ev.values,later.values)

    def test_ci_comparison_uses_full_precision_and_requires_ap(self):
        name = "failure_average_precision"
        ref = {name:dict(point_estimate=.7, lower_95=.6,upper_95=.8,valid_replicates=2000,ci_status="ESTIMATED")}
        for delta, ok in ((0,True), (ATOL*3,False)):
            result = {name:dict(ref[name],point_estimate=.7+delta)}
            rows = []
            compare.metrics(rows,"overall",ref,result,[name])
            self.assertEqual(compare.passed(rows),ok)
        self.assertFalse(compare.passed([dict(key="additional",status="NO_REFERENCE")]))
        rows = []
        compare.metrics(rows,"overall",{},ref,[name])
        self.assertFalse(compare.passed(rows))

    def test_positive_class_and_scope_select_comparator_only(self):
        ctx = logistic_fixture()
        p = np.tile([.2,.8],12)
        # The tiny fixture checks wiring, not the historical 2,000-replicate loop.
        ref = {k:dict(point_estimate=.5,lower_95=.4,upper_95=.6,valid_replicates=2000,ci_status="ESTIMATED")
               for k in s1.METRIC_NAMES}
        report = dict(overall_performance={}, logistic_comparator={"performance":ref},
                      cohort=dict(temporal_validation_episodes=24,temporal_validation_patients=24,
                                  temporal_failure_episodes=12,temporal_success_episodes=12))
        with patch.object(s1,"patient_cluster_bootstrap",return_value={"comparator":ref}) as boot:
            rows = []
            compare.compare(ctx,"stage1","validation",p,report,rows,{})
            self.assertTrue(compare.passed(rows))
            self.assertEqual(boot.call_args.kwargs,dict(replicates=2000,seed=20260830,minimum_valid=1900))

    def test_pod4_scope_reference_absence_and_suppression(self):
        import p3_evaluate_locked_test_2026 as october
        part = NS(patients=np.arange(80), y=np.tile([0,1],40),
                  groups=np.repeat(["DG_PPG","TG_PG"],40))
        dense = np.tile(np.linspace(.1,.7,7),(80,1))
        ctx = NS(modules=NS(october=october,features=features,stage2=s2),s2=NS(min_cell_count=10))
        extra, ref, status = compare.extra_pod(ctx,"validation",{},part,dense,{})
        np.testing.assert_array_equal(extra["mask"],part.groups == "TG_PG")
        self.assertIsNone(ref)
        self.assertEqual(status,"NO_REFERENCE")
        rows, _ = october.build_pod_estimands(dense,part.groups,part.y,part.patients,
            features=features,stage2=s2,minimum=10,np=np,pd=pd)
        row = next(r for r in rows if (r["scope"],r["POD"]) == ("TG_PG",4))
        report = {"pod_performance":dict(positive_class="failure",prediction_clock="end_of_pod",rows=[row])}
        self.assertEqual(compare.extra_pod(ctx,"test",report,part,dense,{})[2],"COMPARABLE")
        row["eligible_patients"] = 39
        with self.assertRaisesRegex(ContractError,"DENOMINATOR"):
            compare.extra_pod(ctx,"test",report,part,dense,{})
        row["status"] = "SUPPRESSED_PRIVACY"
        self.assertEqual(compare.extra_pod(ctx,"test",report,part,dense,{}),(None,None,"SUPPRESSED_PRIVACY"))

    def test_required_intervals_cannot_pass_when_absent(self):
        metric = "failure_average_precision"
        item = dict(point_estimate=.8,lower_95=None,upper_95=None,valid_replicates=1899,
                    ci_status="NONESTIMABLE_INSUFFICIENT_VALID_REPLICATES")
        rows = []
        compare.metrics(rows,"overall",{metric:item},{metric:item},[metric])
        self.assertFalse(compare.passed(rows))

    def test_complementary_privacy(self):
        part = NS(y=np.tile([0,1],21),patients=np.arange(42))
        eligible = np.ones(42,dtype=bool)
        observed = eligible.copy()
        observed[0] = False
        row = explain.aggregate({},np.zeros(42),part,eligible,observed)
        self.assertEqual(row,{"status":"SUPPRESSED_PRIVACY"})

    def test_independent_model_gate_and_run_name_reservation(self):
        import stage12_refit_xai as runner
        from stage12_refit.core import read
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root/"src").mkdir()
            fake = root/"src/stage12_refit_xai.py"
            fake.write_text("# synthetic")
            fake_result = NS(scores={"validation":None,"test":None})
            ctx = NS(data={"validation":None,"test":None})
            def synthetic_compare(ctx, model, cohort, scores, report, rows, audit):
                rows.append(dict(key="overall.failure_average_precision.point_estimate",
                                 status="MISMATCH" if model=="stage1" else "PASS"))
            with patch.object(runner,"__file__",str(fake)), patch("stage12_refit.sources.prepare",return_value=ctx), \
                 patch("stage12_refit.sources.references",return_value=ctx.data), \
                 patch.object(models,"fit_logistic",return_value=fake_result) as one, \
                 patch.object(models,"fit_gru",return_value=fake_result) as two, \
                 patch.object(compare,"compare",side_effect=synthetic_compare), \
                 patch.object(explain,"logistic",side_effect=AssertionError), patch.object(explain,"gru",return_value={}) as xai:
                self.assertEqual(dispatch("run",root,"example"),1)
                folder = root/"outputs/stage12_refit_xai/example"
                status = read(folder/"status.json")
                self.assertEqual(status["failed_models"],["stage1"])
                self.assertEqual(status["models"]["stage1"]["xai"],"WITHHELD")
                self.assertEqual(status["models"]["stage2"]["xai"],"PASS")
                self.assertEqual(dispatch("run",root,"example"),2)
                self.assertEqual((one.call_count,two.call_count,xai.call_count),(1,1,2))
                self.assertEqual(dispatch("status",root,"example"),0)
                with self.assertRaises(ContractError):
                    dispatch("run",root,"../elsewhere")


if __name__ == "__main__":
    unittest.main()
