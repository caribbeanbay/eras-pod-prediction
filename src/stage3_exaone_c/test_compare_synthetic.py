"""로컬 합성 입력/격리된 대역만 이용하는 검증. 연구 프로젝트·캐시·GPU를 열지 않는다."""
import contextlib
from hashlib import sha256
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

spec = importlib.util.spec_from_file_location("compare", Path(__file__).with_name("compare.py"))
app = importlib.util.module_from_spec(spec)
spec.loader.exec_module(app)


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def publish(path, value):
    Path(path).write_text(json.dumps(value), encoding="utf-8")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def row():
    return {name: {"estimate": 0.2, "ci_status": "ESTIMATED", "lower_95": 0.1, "upper_95": 0.3}
            for name in app.METRICS}


def raw():
    return {app.LANDMARKS[0]: {"status": "SUPPRESSED"}, **{
        k: {"status":"AVAILABLE", "A":row(), "C":row(), "C_minus_A":row()} for k in app.LANDMARKS[1:]}}


class Checks(unittest.TestCase):
    def test_release(self):
        rows = raw()
        r = rows[app.LANDMARKS[2]]
        r["A"]["failure_auroc"]["estimate"] = 0.21
        r["C"]["failure_auroc"]["estimate"] = 0.26
        r["C_minus_A"]["failure_auroc"] = {"estimate":0.05, "lower_95":None,"upper_95":None,
                         "ci_status":"NONESTIMABLE_INSUFFICIENT_VALID_REPLICATES", "unshared":"unshared"}
        safe = app.public_rows(rows)
        self.assertEqual(safe[app.LANDMARKS[2]]["C"]["failure_auroc"]["estimate"], .21)
        self.assertEqual(safe[app.LANDMARKS[2]]["EXAONE"]["failure_auroc"]["estimate"], .26)
        self.assertEqual(safe[app.LANDMARKS[2]]["EXAONE_minus_C"]["failure_auroc"]["estimate"], .05)
        self.assertNotIn("unshared",str(safe))
        self.assertEqual(safe[app.LANDMARKS[0]], {"status":"SUPPRESSED"})
        rows[app.LANDMARKS[1]]["C"]["failure_auroc"]["lower_95"] = None
        with self.assertRaises(app.CheckError):
            app.public_rows(rows)

    def test_same_text(self):
        docs = NS(digest=lambda:"form-id")
        original = [["synthetic preoperative and POD0", "POD1"]]
        c = NS(_daily_texts=original)
        training = NS(load_documents=lambda *args, **kwargs:docs)
        with patch.dict(sys.modules, {"train":training,"c_only.inputs":NS(c_provider=lambda d:c)}):
            self.assertIs(app.get_days(None,None,{},"form-id",development=False),original)
            with self.assertRaises(app.CheckError):
                app.get_days(None,None,{},"other",development=False)

    def test_episode_axis(self):
        e = [NS(patient="synth_"+str(k),key="synthetic_op_"+str(k),surgery_group="DG_PPG",
                canonical_label=k) for k in (0,1)]
        a = np.ones((2,7))/4
        a[:,5:]=np.nan
        d = {"patient":[i.patient for i in e], "episode_key":[i.key for i in e],"failure":[1,0],
             "group":["DG_PPG"]*2,"pod":np.arange(7),"evaluable":np.isfinite(a),
             "nursing_probability":a,"augmented_probability":a.copy()}
        np.testing.assert_equal(app.check_episodes(e,d,a), a)
        for key, alternative in [("patient",["wrong","wrong"]),("failure",[0,1]),("episode_key",
                          list(reversed(d["episode_key"]))),("augmented_probability",np.ones((2,7)))]:
            with self.subTest(key=key), self.assertRaises(app.CheckError):
                app.check_episodes(e,{**d,key:alternative},a)

    def test_fit_uses_existing_five_partitions_and_resumes(self):
        patients = [NS(key=f"synth{k}",patient=f"p{k}",surgery_group="DG_PPG",inner_fold=k%5,
                       canonical_label=k%2) for k in range(10)]
        opts = {"run":"synthetic"}
        seen=[]
        def partitions(f,k):
            return (np.where((f!=k)&(f!=(k+1)%5))[0],np.where(f==(k+1)%5)[0],np.where(f==k)[0])
        class Backend:
            def __init__(self,*_): pass
            def fit(self,idx,y):
                seen.append(idx.tolist())
                return len(idx)
        def load_fold(path,binding,k):
            v=read(path)
            self.assertEqual(v["binding"],binding)
            self.assertEqual(v["fold"],k)
            return v["fitted"]
        modules = {"c_only.pipeline":NS(bind=publish,read=read),
                   "evaluation_contract":NS(checkpoint_digest=digest),
                   "p3_stage3_fusion_experiments":NS(partitions=partitions),
                   "text_estimators":NS(FoldText=Backend,save_fold=publish,load_fold=load_fold)}
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules,modules), patch.object(app,"get_days",return_value=[]), patch.object(app,"embedded_features",return_value=Backend()):
            def fit():
                return app.fit_folds(Path(tmp),NS(episodes=patients),{}, {}, {"documents":"fake","development":"synth"},opts,lambda *a,**kw:None,None,3)
            first=fit()
            self.assertEqual(seen, [partitions(np.arange(10)%5,k)[0].tolist() for k in range(5)])
            self.assertEqual(len(first["weights"]),5)
            self.assertEqual(fit(),first)
            self.assertEqual(len(seen),5)
            (Path(tmp)/"train"/"fold_0.joblib").write_text("changed")
            with self.assertRaises(app.CheckError):
                fit()

    def test_temporal_pairs_use_saved_c_and_input_scope(self):
        episodes=[NS(patient=f"p{k}",key=f"synth{k}",canonical_label=k%2,surgery_group="DG_PPG") for k in range(4)]
        a=np.full((4,7),0.25); a[:,5:]=np.nan; c=a.copy(); c[:,:5]=0.46
        def make_inputs(*args,**kwargs): return NS(episodes=episodes, registry={"episode_key":[e.key for e in episodes]})
        def ensemble(folds):
            self.assertEqual(len(folds),5)
            return np.stack(folds).mean(axis=0)
        got=[]
        def pairing(e,base,q,policy,back):
            np.testing.assert_allclose(base,c,equal_nan=True)
            np.testing.assert_allclose(q[np.isfinite(q)],0.5)
            np.testing.assert_equal(np.isfinite(base),np.isfinite(q))
            got.append(True); return raw()
        class Backend:
            def __init__(self,*args): pass
            def predict(self,head,indices,mask): return np.where(mask,head,np.nan)
        with tempfile.TemporaryDirectory() as t:
            parent=Path(t); out=parent/"new"; ref=parent/"old"
            (out/"train").mkdir(parents=True)
            weights=[]
            for k in range(5):
                p=out/"train"/f"fold_{k}.joblib"; publish(p,{"head":.5}); weights.append(digest(p))
            training={"experiment":{"synthetic":True},"weights":weights}
            publish(out/"train"/"complete.json",training)
            plan={"root":str(parent),"validation":"synth-val","test":"synth-test"}
            for cohort in app.COHORTS:
                d=ref/cohort; d.mkdir(parents=True)
                import hashlib
                pub={"binding":{"historical_input":"signed_input","documents":"formid",
                    "A_fold_sha256":[hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()]*5}}
                publish(d/"aggregate.json",pub)
                np.savez_compressed(d/"predictions.npz",patient=[e.patient for e in episodes],
                   episode_key=[e.key for e in episodes],failure=[1-e.canonical_label for e in episodes],
                   group=[e.surgery_group for e in episodes],pod=np.arange(7),evaluable=np.isfinite(a),
                   nursing_probability=a,augmented_probability=c)
            modules={"p3_stage1_logistic_strict":NS(),"p3_stage2_feature_contract_v3_1":NS(),
              "p3_stage2_structured_dynamic_development_v3_1":NS(_shared_modules=lambda:(None,None)),
              "p3_stage2_structured_dynamic_temporal_validation_v3_1":NS(),
              "c_only.pipeline":NS(publish=publish,read=read,verify_stage=lambda *a:None),
              "c_only.worker":NS(paired_landmarks=pairing),
              "evaluation_contract":NS(checkpoint_digest=digest,reference_folds=lambda *x:[a]*5),
              "p3_stage3_run_checkpoint":NS(input_signature=lambda *args:"signed_input"),
              "p3_stage3_training_checkpoint":NS(load_checkpoint_payload=lambda p:{"binding":{"run_name":"synth","data_as_of":"2050-01-01"}}),
              "text_estimators":NS(FoldText=Backend,load_fold=lambda file,b,k:read(file)["head"]),
              "p3_stage3_validation_source":NS(load_validation_inputs=make_inputs),
              "p3_stage3_test_source":NS(load_test_inputs=make_inputs),"validation":NS(ensemble=ensemble)}
            with patch.dict(sys.modules,modules), patch.object(app,"get_days",return_value=[]), patch.object(app,"embedded_features",return_value=Backend()):
                for cohort in app.COHORTS:
                    app.evaluate(out,ref,plan,{}, {}, {},training,cohort,lambda *args:None,None,3)
                    app.evaluate(out,ref,plan,{}, {}, {},training,cohort,lambda *args:None,None,3)
                    self.assertEqual(set(read(out/cohort/"aggregate.json")["landmarks"]),set(app.LANDMARKS))
                    self.assertTrue((out/cohort/"complete.json").exists())
            self.assertEqual(got,[True,True])

    def test_benchmark_gate_before_reading_cohort(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            source = folder / "fictional_encoder.py"
            source.write_text("# synthetic", encoding="utf8")
            contract = {"gpu": "synthetic", "encoder_sha256": digest(source)}
            module = NS(runtime_contract=lambda: contract, __file__=str(source))
            result = dict(tokens=9, chunks=1, seconds=.1, tokens_per_second=90., peak_allocated_bytes=2, peak_reserved_bytes=4)
            passed = {"status": "PASS", "workloads": {"short": result, "long": {**result,"tokens": 9999,"chunks":20,"full_chunks":19}}, "contract": contract}
            path = folder / "benchmark.json"
            for bad in ({**passed, "status": "FAIL"}, {**passed, "workloads": {}}, {**passed, "contract": {}},
                        {**passed, "workloads":{**passed["workloads"],"short":{"tokens":1}}}):
                publish(path, bad)
                with self.assertRaises(app.CheckError):
                    app.benchmark_contract(path, module)
            publish(path, passed)
            self.assertEqual(app.benchmark_contract(path, module), contract)
            args = NS(benchmark=folder / "absent.json")
            with patch.dict(sys.modules, {"encoder_exaone": module}):
                with self.assertRaisesRegex(app.CheckError, "BENCHMARK_REQUIRED"):
                    app.run(args, folder, folder, lambda *args:None)

    def test_head_uses_fixed_design_and_equal_episode_weights(self):
        seen = {}
        class Logistic:
            def __init__(self, **kwargs):
                seen["settings"] = kwargs
            def fit(self,x,y,sample_weight):
                self.classes_=np.array([0,1])
                seen.update(x=x,y=y,weights=sample_weight)
                return self
        with patch.dict(sys.modules,{"form_episodes":NS(LAST_POD={"DG_PPG":4,"TG_PG":6}),
                                     "sklearn.linear_model":NS(LogisticRegression=Logistic)}):
            vals=np.arange(3*7*2,dtype=np.float32).reshape(3,7,2)
            b=app.EpisodeFeatures(vals, ["DG_PPG","TG_PG","DG_PPG"])
            b.fit(np.array([1,0]),np.array([0,1,1]))
            self.assertEqual(seen["settings"],dict(C=1.0,solver="liblinear",max_iter=1000,random_state=17))
            np.testing.assert_equal(seen["x"][:7,:2],vals[1])
            np.testing.assert_equal(seen["x"][7:,:2],vals[0,:5])
            np.testing.assert_equal(seen["x"][:7,2:],np.eye(7))
            np.testing.assert_equal(seen["y"],[1]*7+[0]*5)
            np.testing.assert_allclose([sum(seen["weights"][:7]),sum(seen["weights"][7:])],[1,1])

    def test_embeddings_resume_with_verified_blocks(self):
        fake_modules = {"c_only.pipeline": NS(bind=publish,publish=publish,read=read),
                        "evaluation_contract": NS(checkpoint_digest=digest),
                        "form_episodes": NS(LAST_POD={"DG_PPG":4, "TG_PG":6})}
        class Encoder:
            calls = 0
            def embed_days(self, days):
                self.calls += 1
                return np.stack([np.full((7,3),d[0],np.float32) for d in days])
        enc = Encoder()
        groups = ["DG_PPG","TG_PG","TG_PG"]
        with tempfile.TemporaryDirectory() as temporary, patch.dict(sys.modules,fake_modules):
            path = Path(temporary)
            publish(path / "plan.json", {"fake":True})
            def features():
                return app.embedded_features(path,"validation",[(n,) for n in range(3)],groups,
                                         "frozen-fixture",lambda:enc,3,lambda *a,**k:None,block_size=2)
            backend = features()
            self.assertEqual(enc.calls,2)
            expected = backend.vectors.copy()
            np.testing.assert_array_equal(features().vectors,expected)
            self.assertEqual(enc.calls,2)
            mask = np.zeros((2,7),dtype=bool); mask[0,:5] = True; mask[1,1:7] = True
            model = NS(classes_=[0,1], predict_proba=lambda x: np.column_stack((x[:,0]*0+0.7,x[:,0]*0+0.3)))
            pred=backend.predict(model,np.array([0,1]),mask)
            np.testing.assert_array_equal(np.isfinite(pred),mask)
            np.testing.assert_allclose(pred[mask],.3)
            under = path / "internal_embeddings" / "validation" / "block_000000"
            np.save(under/"vectors.npy",np.full((2,7,3),5.0,dtype=np.float32))
            with self.assertRaisesRegex(app.CheckError, "EMBEDDING_BLOCK_CHANGED"):
                features()

    def test_published_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent=Path(tmp); publish(parent/"complete.json", {"status":"COMPLETE"})
            for cohort in app.COHORTS:
                folder=parent/cohort; folder.mkdir()
                data=app.public_rows(raw())
                publish(folder/"aggregate.json",{"cohort":cohort,"landmarks":data,"private":"FILTERED_STRING"})
                publish(folder/"complete.json", {"aggregate":digest(folder/"aggregate.json")})
            with contextlib.redirect_stdout(io.StringIO()) as output:
                app.report(parent)
            self.assertEqual(len(output.getvalue().splitlines()),6)
            self.assertNotIn("FILTERED_STRING",output.getvalue())
            publish(parent/"test"/"aggregate.json",{})
            with self.assertRaises(app.CheckError), contextlib.redirect_stdout(io.StringIO()):
                app.report(parent)


if __name__ == "__main__":
    unittest.main()
