"""CPU-only, generated fixtures. Never resolve a real run or load pretrained weights."""
from datetime import date, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np
import torch

import scope_run as app
app.configure(app.ROOT)
from archive import neutral
from c_only.inputs import c_provider, physician_text
from comparison import same_axis, split
from documents import DocumentInputs
from driver import digest, read, save
from form_episodes import Episode, classify
from frozen import probabilities
from p3_stage3_nursing_note_source import HOSPITAL_TIMEZONE, NursingRecordedNote
from records import DocumentField, FormDocument
from scope_inputs import physician_provider, text_signature
from scope_metrics import evaluate, interaction, panel_release, public_rows
import scope_models
from stage3_exaone_c.compare import EpisodeFeatures
from stage3_exaone_c.encoder_exaone import Embedder, HIDDEN_SIZE
from stats import AP, Contract
from validation import ensemble


class Tokens:
    pad_token_id, cls_token_id, sep_token_id = 0, 1, 2

    def __call__(self, text, **kwargs):
        return {"input_ids": [ord(c)+3 for c in text]}


def docs(note, future="POD3 synthetic", include_future=True):
    day = date(2020, 5, 31)
    episodes = [NS(patient=p, key=f"{p}|2020-05-31", surgery_date=day, surgery_group="TG_PG",
                   admission_date=day-timedelta(days=1), discharge_date=day+timedelta(days=7))
                for p in ("synthetic-a", "synthetic-b")]
    ns = [NursingRecordedNote(e.patient,e.key,datetime(2020,6,1,10,tzinfo=HOSPITAL_TIMEZONE),note)
          for e in episodes]
    def form(family, day, values):
        fields = tuple(DocumentField(clock, "finding", value, "synthetic-unit") for clock,value in values)
        return FormDocument(family, "sample", "synthetic form", None, day, fields)
    forms = [form("OUTPATIENT_INITIAL",-1,[("","visit")]),
             form("INPATIENT_PROGRESS",2,[("08:00","nausea"),("17:00","no nausea")])]
    if include_future:
        forms.append(form("INPATIENT_PROGRESS",3,[("",future)]))
    return DocumentInputs(episodes, ns, {episodes[0].key:forms, episodes[1].key:[]}, Tokens(), max_length=24)


def synthetic_axis():
    patients = np.repeat(np.arange(40),2)
    groups = np.where(patients < 24, "DG_PPG", "TG_PG")
    mask = np.arange(7) <= np.where(groups=="DG_PPG",4,6)[:,None]
    return dict(patient=patients, failure=patients%2, group=groups, episode_key=np.arange(len(patients)),
                fold=patients%5, pod=np.arange(7), evaluable=mask)


class ScopeTests(unittest.TestCase):
    def test_nursing_fully_absent_and_exact_mixed_physician_renderer(self):
        a, b = docs("nursing-one"), docs("different nursing"*100)
        mixed = c_provider(a)  # prime a real nursing cache first
        views = [physician_provider(d) for d in (a,b)]
        self.assertNotEqual(mixed._daily_texts, views[0]._daily_texts)
        self.assertEqual(views[0]._daily_texts, views[1]._daily_texts)
        days = views[0]._daily_texts[0]
        self.assertEqual(days[2], physician_text(a.documents[0][1]))
        self.assertEqual(days[2], mixed._daily_texts[0][2])
        self.assertIn("no nausea", days[2])
        self.assertIn("nausea", days[2])
        self.assertNotIn("08:00", days[2])
        self.assertNotEqual(a.token_provider(mode="physician")._daily_texts[0][2], days[2])
        self.assertEqual(sum("visit" in d for d in days), 1)
        self.assertIn("visit", days[0])
        ix = np.array([0,1])
        x, y = (v(ix) for v in views)
        self.assertTrue(all(torch.equal(x[k],y[k]) for k in x))
        self.assertFalse(x["availability"][1].any())
        self.assertFalse(x["availability"][0,1])
        self.assertGreater(x["chunk_index"].max().item(), 0)

    def test_future_pod_excluded_for_both_encoders(self):
        a, b = (physician_provider(docs("ignored", future=t)) for t in ("future-A","future-B"))
        x, y = (v(np.array([0,1])) for v in (a,b))
        self.assertTrue(torch.equal(x["input_ids"][x["pod_index"]<=2], y["input_ids"][y["pod_index"]<=2]))
        self.assertFalse(torch.equal(x["input_ids"], y["input_ids"]))
        encoder = object.__new__(Embedder)
        encoder.tokenizer = Tokens()
        encoder.chunk_vector = lambda ids:np.full(HIDDEN_SIZE, sum(ids),np.float32)
        u, v = (encoder.embed_days(z._daily_texts) for z in (a,b))
        np.testing.assert_array_equal(u[:,:3], v[:,:3])
        self.assertFalse(np.array_equal(u[0,3],v[0,3]))
        self.assertEqual(np.count_nonzero(u[1]), 0)

    def test_embedding_namespace_and_resume(self):
        days = physician_provider(docs("unseen"))
        axis = dict(patient=np.array(["synthetic-a","synthetic-b"]),group=np.array(["DG_PPG","TG_PG"]))
        cohort = NS(axis=axis, provider=days, text_hash="fixture-text", axis_hash="fixture-axis")
        contract = {"embedding_dim":HIDDEN_SIZE, "revision":"fixture"}
        with TemporaryDirectory() as tmp, patch("stage3_exaone_c.encoder_pipe.EncoderPipe") as pipe:
            out = Path(tmp)
            save(out/"plan.json",{"scope":"physician","fixture":True})
            def store():
                s = app.ScopeStore(out,lambda *args:None)
                s.plan_digest = digest(out/"plan.json")
                return s
            fake = pipe.return_value.__enter__.return_value
            fake.runtime_contract.return_value = contract
            fake.embed_days.return_value = np.zeros((2,7,HIDDEN_SIZE),dtype=np.float32)
            def compute():
                return scope_models.exaone_features(NS(root=out),store(),"development",cohort,contract,
                                                    lambda *args,**kw:None)
            compute()
            fake.embed_days.assert_called_once_with(days._daily_texts)
            compute()
            self.assertEqual(pipe.call_count,1)
            cohort.text_hash = "changed"
            with self.assertRaisesRegex(ValueError,"BINDING_CHANGED"):
                compute()
            self.assertEqual(pipe.call_count,1)

    def test_calendar_and_repeated_surgery(self):
        d = date(2020,5,31)
        ep = Episode("synthetic", d, d-timedelta(days=4),d+timedelta(days=6),"DG_PPG")
        classify_one = lambda family, day:classify([ep],family,day)[0]
        self.assertEqual(classify_one("OUTPATIENT_INITIAL",date(2020,2,29)), "MATCHED")
        self.assertEqual(classify_one("OUTPATIENT_INITIAL",date(2020,2,28)), "OUTSIDE_WINDOW")
        self.assertEqual(classify_one("OUTPATIENT_INITIAL",d), "OUTSIDE_WINDOW")
        self.assertEqual(classify_one("OPERATION",d+timedelta(days=1)), "OUTSIDE_WINDOW")
        self.assertEqual(classify_one("INPATIENT_INITIAL",d-timedelta(days=1)), "MATCHED")
        self.assertEqual(classify_one("INPATIENT_PROGRESS",d+timedelta(days=5)), "OUTSIDE_WINDOW")
        other = Episode(ep.patient,d+timedelta(days=2),ep.admission,ep.discharge,ep.group)
        self.assertEqual(classify([ep,other],"INPATIENT_PROGRESS",d)[0], "AMBIGUOUS_EPISODE")

    def test_wrong_fold_order_mask_or_text_binding(self):
        a = synthetic_axis()
        for key in ("fold","evaluable","episode_key","patient","failure"):
            b = dict(a)
            b[key] = a[key].copy()
            b[key][0] += 1 if b[key].dtype != bool else False
            if key == "evaluable":
                b[key][0,0] = False
            with self.assertRaisesRegex(Contract, "PAIRED_AXIS_CHANGED"):
                same_axis(a,b)
        v = physician_provider(docs("ignore"))
        self.assertNotEqual(text_signature(("a","b"),v._daily_texts),text_signature(("b","a"),v._daily_texts))

    def test_locked_patient_rotation_and_klue_training_adapter(self):
        import train
        a = synthetic_axis()
        a["patient"] = a["patient"].astype(str)
        n = len(a["patient"])
        study = NS(folds=a["fold"], dev=NS(episodes=[NS(patient=p) for p in a["patient"]]), device="cpu",
                   cfg={"runtime":{"precision":"float32"}, "text_training":{
                       "require_cuda":False, "batch_size":16, "max_epochs":1}})
        fit, cal, held = split(study, 0)
        self.assertEqual(set(a["fold"][fit]),{2,3,4})
        self.assertEqual(set(a["fold"][cal]),{1})
        self.assertEqual(set(a["fold"][held]),{0})
        study.dev.episodes[fit[0]].patient = a["patient"][cal[0]]
        with self.assertRaisesRegex(Contract,"PATIENT_OVERLAP"):
            split(study, 0)
        prep = NS(x_static=np.zeros((n,2),np.float32), event_values=np.zeros((n,7,1),np.float32),
                  event_lengths=np.ones(n,np.int64),
                  event_pod_indices=np.tile([0,-1,-1,-1,-1,-1,-1],(n,1)))
        def provider(ix):
            return {"availability":torch.tensor(a["evaluable"][ix])}
        class ToyText(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.bias = torch.nn.Parameter(torch.zeros(7))
            def forward(self, *inputs, text_batch):
                return self.bias + text_batch["availability"].float()
            def encode_features(self, *inputs, text_batch):
                score = self(*inputs, text_batch=text_batch)
                return {"logits":score, "features":score[:,:,None], "availability":text_batch["availability"]}
        with TemporaryDirectory() as tmp, patch.object(train,"build_model",side_effect=lambda cfg:ToyText()):
            store = app.ScopeStore(Path(tmp),lambda *args:None)
            store.plan_digest = "synthetic-plan"
            store.unit("klue_text_0",lambda dest:scope_models.klue_train(
                dest,study,provider,a,store,0,fit,cal,prep,lambda *args,**kwargs:None))
            saved = torch.load(store.file("klue_text_0","best.pt"),map_location="cpu",weights_only=True)
            self.assertEqual(saved["epoch"],1)
            logits = scope_models.klue_logits(study,store,0,prep,provider,cal)
            np.testing.assert_allclose(logits, saved["state_dict"]["bias"].numpy()+a["evaluable"][cal])

    def test_fold_sigmoid_precedes_mean(self):
        class Head(torch.nn.Module):
            def forward(self,x):
                return x[:,:,0]*.7 + x[:,:,1]*.9 - .3
        mask = np.ones((3,7),dtype=bool)
        mask[0,-1] = False
        logits, probs = [], []
        for k in range(5):
            g, t = np.full(mask.shape,k,np.float32), np.full(mask.shape,k-1,np.float32)
            probs.append(probabilities(g, neutral(t,mask), mask, Head(),"cpu"))
            logits.append(.7*g+.9*t-.3)
        mean = ensemble(probs)
        expected = np.mean([1/(1+np.exp(-l)) for l in logits],axis=0)
        np.testing.assert_allclose(mean[mask],expected[mask],rtol=1e-6)
        self.assertFalse(np.allclose(mean[mask],(1/(1+np.exp(-np.mean(logits,axis=0))))[mask]))
        self.assertTrue(np.isnan(mean[~mask]).all())

    def test_fold_classifier_fusion_and_resume(self):
        torch.set_num_threads(1)
        a = synthetic_axis()
        ix = np.arange(len(a["group"]))
        vector = np.random.default_rng(41).normal(size=(len(ix),7,3)).astype(np.float32)
        features = EpisodeFeatures(vector,a["group"])
        def partitions(study,k):
            f = a["fold"]
            return ix[~np.isin(f,[k,(k+1)%5])], ix[f==(k+1)%5], ix[f==k]
        study = NS(cfg={"fusion_training":{"seed":42,"late_max_iter":10,"weight_decay":.002}},device="cpu")
        dev = NS(axis=a, provider=None)
        raw = [np.where(a["evaluable"],vector[:,:,0],np.nan) for _ in range(5)]
        cal = [raw[k][partitions(study,k)[1]] for k in range(5)]
        temporal = NS(axis=a,g=raw)
        with TemporaryDirectory() as tmp, patch.object(scope_models,"split",partitions), patch.object(
                scope_models,"prepared",lambda s,k:(None,a["evaluable"][partitions(s,k)[1]])):
            out = Path(tmp)
            save(out/"plan.json",{"synthetic":True})
            def new_store():
                s = app.ScopeStore(out,lambda *args:None)
                s.plan_digest = digest(out/"plan.json")
                for name in ("embeddings_development","embeddings_validation",*(f"g_calibration_{k}" for k in range(5))):
                    s.unit(name, lambda d:save(d/"fixture.json",True))
                return s
            store = new_store()
            def run(s):
                scope_models.fit_branch(study,s,"exaone",dev,cal,features,lambda *args:None)
                return scope_models.apply_folds(study,s,"exaone","validation",temporal,features)
            p = run(store)
            with patch.object(features,"fit", side_effect=AssertionError("already frozen")):
                np.testing.assert_array_equal(p,run(new_store()))
            self.assertTrue(np.array_equal(np.isfinite(p),a["evaluable"]))
            from text_estimators import load_fold
            with self.assertRaisesRegex(ValueError,"FOLD_BINDING_CHANGED"):
                load_fold(store.file("exaone_text_1","classifier.joblib"),store.plan_digest,2)

    def test_public_suppression_and_bootstrap_delta_sign(self):
        a = synthetic_axis()
        mask, y = a["evaluable"], a["failure"]
        mixed = np.where(mask,.15+.7*y[:,None],np.nan)
        physician = np.where(mask,.85-.7*y[:,None],np.nan)
        cohort = NS(axis=a, mixed={"klue":mixed},public=[True,True,True])
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            evaluate(d,"klue","validation",cohort,physician)
            rows = read(d/"metrics.json")
            ap = next(r for r in rows if r["metric"]==AP and r["group"]=="DG_PPG")
            self.assertGreater(ap["difference"]["low"],0)
            self.assertGreaterEqual(ap["difference"]["valid"],1900)
            self.assertEqual(ap["mixed"]["estimate"],1.)
            self.assertTrue(all(r["status"]=="SUPPRESSED" for r in rows if r["group"]=="TG_PG"))
            grid = rows + [dict(r,cohort="test") for r in rows]
            for encoder in ("klue","exaone"):
                share = public_rows(grid,encoder)
                cell = next(r for r in share if r["metric"]==AP and r["status"]=="AVAILABLE")
                self.assertAlmostEqual(cell["difference"]["p_holm"],min(1.,6*cell["difference"]["p"]))
                self.assertTrue(cell["ap_holm_family"].startswith(encoder))
                self.assertNotIn("patient",cell)

    def test_interaction_uses_paired_replicates(self):
        axis = synthetic_axis()
        noise = np.linspace(-.02,.02,2000)
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            s = app.ScopeStore(out,lambda *args:None)
            s.plan_digest = "fixture"
            for stage in ("validation","test"):
                for encoder, point in (("klue",.10),("exaone",.04)):
                    def write(d):
                        np.savez(d/"private.npz",**axis,release=[True,False,False],
                                 delta_ap=np.full(3,point),delta_ap_draws=np.tile(noise+point,(3,1)))
                    s.unit(encoder+"_"+stage,write)
            s.unit("share_interaction",lambda d:interaction(d,s))
            for r in read(s.file("share_interaction","interaction.json")):
                if r["status"]=="AVAILABLE":
                    ci = r["klue_minus_exaone_delta_ap"]
                    np.testing.assert_allclose([ci["estimate"],ci["low"],ci["high"]],[.06]*3)
                else:
                    self.assertNotIn("klue_minus_exaone_delta_ap",r)

    def test_complementary_suppression(self):
        a = synthetic_axis()
        a["group"][:] = "TG_PG"
        a["evaluable"][:] = True
        a["evaluable"][0,3] = False
        self.assertEqual(panel_release(a,[True]*3),[False,False,False])

    def test_primary_report_survives_secondary_failure(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            save(out/"plan.json",{"synthetic":True})
            store = app.ScopeStore(out,lambda *args:None)
            store.plan_digest = digest(out/"plan.json")
            store.unit("share_klue",lambda d:save(d/"performance.json",[]))
            with self.assertRaisesRegex(Contract,"SIMULATED"):
                store.unit("exaone_text_0",lambda _: (_ for _ in ()).throw(Contract("SIMULATED")))
            self.assertEqual(app.report(out),{"klue":[]})
            with self.assertRaisesRegex(Contract,"DEPENDENCY_CHANGED"):
                store.unit("share_klue",lambda _:None,["share_klue"])


if __name__ == "__main__":
    unittest.main()
