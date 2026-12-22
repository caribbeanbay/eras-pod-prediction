"""격리된 임시 입력만 사용하는 CPU 합성 검사."""
from datetime import date
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import joblib
import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
import torch

import run_compare as app
app.configure(app.ROOT)
import archive
import comparison as cmp
from driver import Store, claim, digest, read, save
from frozen import fit_head, probabilities
from stats import Contract
from p3_stage3_fusion_models import LogisticFusion
from stage3_exaone_c.compare import EpisodeFeatures
from validation import ensemble


def toy_blocks(root,width=3,n=18):
    save(root/"plan.json",{"input":"synthetic"})
    folder = root/"internal_embeddings/validation"
    folder.mkdir(parents=True)
    save(folder/"binding.json",dict(axis="synthetic_order",rows=n,width=width,block=16,
                                    experiment=digest(root/"plan.json")))
    values = np.random.default_rng(99).normal(size=(n,7,width)).astype(np.float32)
    for a in range(0,n,16):
        block = folder/f"block_{a:06d}"
        block.mkdir()
        b = min(n,a+16)
        path = block/"vectors.npy"
        np.save(path,values[a:b])
        save(block/"complete.json",dict(start=a,stop=b,sha256=digest(path)))
    return values,folder


def models(backend):
    x,i,_ = backend.matrix(np.arange(len(backend.cutoffs)))
    return [LogisticRegression(solver="liblinear",random_state=17,max_iter=1000).fit(x,(i+k)%3==0)
            for k in range(5)]


class FusionChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_five_original_classifier_probabilities_and_calibration_assignment(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            vectors,_ = toy_blocks(root)
            groups = np.resize(["DG_PPG","TG_PG"], len(vectors))
            source = EpisodeFeatures(vectors,groups)
            classifiers = models(source)
            blocks = archive.Blocks(root,"validation","synthetic_order",len(vectors),3)
            restored = archive.embedded_logits(blocks,groups,classifiers)
            rows = np.arange(len(groups))
            mask = np.arange(7) <= source.cutoffs[:,None]
            mask[::4,0] = False
            expected = [source.predict(f,rows,mask) for f in classifiers]
            for k,y in enumerate(expected):
                np.testing.assert_allclose(np.where(mask,expit(restored[k]),np.nan),y,atol=1e-14,rtol=0)
            actual = ensemble([np.where(mask,expit(e),np.nan) for e in restored])
            np.testing.assert_allclose(actual,ensemble(expected),atol=1e-14,rtol=0)
            folds = rows % 5
            dev = archive.embedded_logits(blocks,groups,classifiers,folds)[0]
            np.testing.assert_allclose(dev,restored[(folds-1)%5,rows],atol=1e-14,rtol=0)

    def test_stored_classifier_cannot_exchange_folds_or_training_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp)/"fold_1.joblib"
            x = np.random.default_rng(21).normal(size=(10,archive.HIDDEN_SIZE+7)).astype("float32")
            m = LogisticRegression(solver="liblinear",max_iter=1000,random_state=17).fit(x,np.arange(10)%2)
            joblib.dump(dict(fold=1,binding={"tag":"e"},fitted=m),file)
            h = digest(file)
            self.assertEqual(archive.classifier(file,h,{"tag":"e"},1).n_features_in_,5127)
            for plan,k in (({"tag":"wrong"},1),({"tag":"e"},0)):
                with self.assertRaisesRegex(Contract,"FOLD_OR_BINDING"):
                    archive.classifier(file,h,plan,k)
            with self.assertRaisesRegex(Contract,"SHA_CHANGED"):
                archive.classifier(file,"0"*64,{"tag":"e"},1)

    def test_block_range_axis_and_hash_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _,folder = toy_blocks(root)
            with self.assertRaisesRegex(Contract,"AXIS"):
                archive.Blocks(root,"validation","different_order",18,3)
            b = archive.Blocks(root,"validation","synthetic_order",18,3)
            path = folder/"block_000000/vectors.npy"
            with path.open("ab") as f:
                f.write(b"changed")
            with self.assertRaisesRegex(Contract,"BLOCK_SHA"):
                list(b.stream())
            save(folder/"block_000016/complete.json",dict(start=0,stop=2,sha256="a"))
            with self.assertRaisesRegex(Contract,"RANGE"):
                archive.Blocks(root,"validation","synthetic_order",18,3)

    def test_missing_and_nonfinite_blocks_are_never_rebuilt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _,folder = toy_blocks(root)
            path = folder/"block_000016/vectors.npy"
            for value in (np.full((2,7,3),np.nan,dtype=np.float32),np.zeros((2,7,3)),np.zeros((2,6,3),np.float32)):
                np.save(path,value)
                save(path.parent/"complete.json",dict(start=16,stop=18,sha256=digest(path)))
                with self.assertRaisesRegex(Contract,"INVALID_SAVED"):
                    list(archive.Blocks(root,"validation","synthetic_order",18,3).stream())
            path.unlink()
            with self.assertRaises(Contract):
                list(archive.Blocks(root,"validation","synthetic_order",18,3).stream())
            self.assertFalse(path.exists())

    def test_ordered_episode_and_mask_bindings(self):
        ids = ["test-a","test-b"]
        eps = [NS(patient=p,key=p+"|2020-01-01",surgery_date=date(2020,1,1),
                  surgery_group=g,canonical_label=k,inner_fold=k) for k,(p,g) in
               enumerate(zip(ids,["DG_PPG","TG_PG"]))]
        frame = {"episode_key":[e.key for e in eps]}
        axis = cmp.axes(eps,frame)
        axis["evaluable"] = np.ones((2,7),dtype=bool)
        for key in ("episode_key","fold","patient","group","failure"):
            with self.assertRaisesRegex(Contract,"AXIS"):
                cmp.same_axis(dict(axis,**{key:axis[key][::-1]}),axis)
        with self.assertRaisesRegex(Contract,"ORDERED_EPISODE"):
            cmp.axes(eps[::-1],frame)
        with self.assertRaisesRegex(Contract,"EVALUABLE"):
            cmp.same_axis(dict(axis,evaluable=~axis["evaluable"]),axis)

    def test_archive_fold_replay_detects_wrong_rows_and_mask(self):
        g = np.linspace(-2,3,21,dtype=np.float32).reshape(3,7)
        c = g+.5
        mask = np.ones_like(g,dtype=bool)
        mask[1,:2] = False
        g[~mask] = np.nan
        gp,cp = (np.where(mask,torch.from_numpy(v).sigmoid().numpy(),np.nan) for v in (g,c))
        head = LogisticFusion().eval()
        actual = cmp.replay_fold(g,c,mask,gp,cp,head,"cpu")
        np.testing.assert_array_equal(actual,probabilities(g,c,mask,head,"cpu"))
        for raw in (g[::-1].copy(), g+.1):
            with self.assertRaisesRegex(Contract,"G_FOLD_ROW"):
                cmp.replay_fold(raw,c,mask,gp,cp,head,"cpu")
        with self.assertRaisesRegex(Contract,"C_FOLD_ROW"):
            cmp.replay_fold(g,c[::-1].copy(),mask,gp,cp,head,"cpu")
        with self.assertRaisesRegex(Contract,"MASK"):
            cmp.replay_fold(g,c,~mask,gp,cp,head,"cpu")

    def test_fuse_before_equal_weight_probability_mean(self):
        g = np.zeros((2,7),dtype=np.float32)
        mask = np.ones_like(g,dtype=bool)
        outputs = []
        for logit in (-5.,-5.,-2.,1.,8.):
            head = LogisticFusion()
            with torch.no_grad():
                head.linear.weight.zero_()
                head.linear.bias.fill_(logit)
            outputs.append(probabilities(g,g,mask,head,"cpu"))
        expected = np.mean(expit([-5.,-5.,-2.,1.,8.]))
        np.testing.assert_allclose(ensemble(outputs),expected,atol=1e-7,rtol=0)
        self.assertGreater(abs(expected-expit(np.mean([-5.,-5.,-2.,1.,8.]))),.01)

    def test_masked_logits_cannot_affect_fit(self):
        rng = np.random.default_rng(42)
        g,e = rng.normal(size=(2,10,7)).astype("float32")
        y = np.arange(10)%2
        mask = np.ones_like(g,dtype=bool)
        mask[::2,:3] = False
        cfg = {"fusion_training":dict(seed=42,late_max_iter=20,weight_decay=.01)}
        first = fit_head(g,archive.neutral(e,mask),mask,y,cfg,1,"cpu")
        e[~mask] = np.nan
        g[~mask] = np.nan
        second = fit_head(g,archive.neutral(e,mask),mask,y,cfg,1,"cpu")
        for key in first.state_dict():
            torch.testing.assert_close(first.state_dict()[key],second.state_dict()[key],rtol=0,atol=0)
        e[1,1] = np.nan
        with self.assertRaisesRegex(Contract,"MASK_MISMATCH"):
            archive.neutral(e,mask)

    def test_receipts_resume_and_source_read_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def generate(dest):
                save(dest/"binding.json",{"fold":2})
            Store(root,lambda _:None).unit("calibration_2",generate)
            before = (root/"state.json").read_bytes()
            archive.Receipts(root).file("calibration_2","binding.json")
            self.assertEqual(before,(root/"state.json").read_bytes())
            Store(root,lambda _:None).unit("calibration_2",lambda _:self.fail("duplicate"))
            with claim(root/"lock"), self.assertRaisesRegex(Contract,"WORKER"):
                with claim(root/"lock"):
                    self.fail("second worker")
            save(root/"calibration_2/binding.json",{"fold":3})
            with self.assertRaisesRegex(Contract,"DIGEST_CHANGED"):
                archive.Receipts(root).file("calibration_2","binding.json")

    def test_bound_calibration_only_is_used_by_each_fusion_head(self):
        rng = np.random.default_rng(813)
        n = 50
        folds = np.arange(n)%5
        groups = np.resize(["DG_PPG","TG_PG"],n)
        mask = np.arange(7) <= np.where(groups=="DG_PPG",4,6)[:,None]
        dev = dict(episode_key=np.array([f"synthetic-{i}" for i in range(n)]),
                   patient=np.arange(n),group=groups,fold=folds,pod=np.arange(7),failure=np.arange(n)%2,
                   evaluable=mask,E=rng.normal(size=(n,7)))
        study = NS(folds=folds,device="cpu",cfg={"fusion_training":dict(seed=42,late_max_iter=20,weight_decay=.01)})
        def partition(_study,k):
            return np.flatnonzero(~np.isin(folds,[k,(k+1)%5])),np.flatnonzero(folds==(k+1)%5),np.flatnonzero(folds==k)
        with tempfile.TemporaryDirectory() as tmp, patch.object(cmp,"split",side_effect=partition):
            folder = Path(tmp)
            store = Store(folder,lambda _:None)
            ref = archive.Receipts(folder)
            for k in range(5):
                _,cal,_ = partition(study,k)
                axis = cmp.cal_axis(dev,cal)
                g = rng.normal(size=(len(cal),7)).astype("float32")
                binding = {"fold":k,"calibration_fold":(k+1)%5,"checkpoint":"synthetic"}
                def write(dest):
                    save(dest/"binding.json",binding)
                    np.savez(dest/"G.npz",**axis,G=g)
                store.unit(f"calibration_{k}",write)
                np.testing.assert_array_equal(cmp.cached_calibration(ref,k,binding,axis),g)
                with self.assertRaisesRegex(Contract,"BINDING"):
                    cmp.cached_calibration(ref,k,dict(binding,fold=k+1),axis)
                with patch.object(cmp,"fit_head",wraps=fit_head) as fit:
                    store.unit(f"head_{k}",lambda dest:cmp.train_head(dest,study,k,dev,store,binding))
                    used_g,used_e,used_mask,used_y,_,fold,_ = fit.call_args.args
                    np.testing.assert_array_equal(used_g,g)
                    np.testing.assert_array_equal(used_e,archive.neutral(dev["E"][cal],mask[cal]))
                    np.testing.assert_array_equal(used_mask,mask[cal])
                    np.testing.assert_array_equal(used_y,dev["failure"][cal])
                    self.assertEqual(fold,k)

    def test_saved_units_reject_a_different_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            store = app.BoundStore(folder,lambda _:None)
            store.plan_digest = "first"
            store.unit("head_0",lambda path:save(path/"model.json",{"synthetic":1}))
            next_store = app.BoundStore(folder,lambda _:None)
            next_store.plan_digest = "second"
            with self.assertRaisesRegex(Contract,"UNIT_BINDING_CHANGED"):
                next_store.unit("head_0",lambda _:self.fail("unexpected new fit"))

    def test_bootstrap_full_cohort_and_public_table(self):
        # One person can have two operations. One panel is publishable.
        patients = np.repeat(np.arange(40),2)
        n = len(patients)
        target = patients%2
        groups = np.where(patients < 24,"DG_PPG","TG_PG")
        mask = np.arange(7) <= np.where(groups=="DG_PPG",4,6)[:,None]
        scores = np.where(mask,np.random.default_rng(7).uniform(.1,.9,(n,7)),np.nan)
        axis = dict(patient=patients,failure=target,group=groups,evaluable=mask)
        with patch.object(cmp.stats,"draws",wraps=cmp.stats.draws) as draws:
            rows = cmp.performance("validation",axis,scores,scores,[True,True,True])
        np.testing.assert_array_equal(draws.call_args.args[1],patients)
        estimands = draws.call_args.args[2]
        self.assertEqual(set(estimands),{("DG_PPG",2,cmp.NEW),("DG_PPG",2,cmp.OLD)})
        for item in rows:
            if item["group"] == "TG_PG":
                self.assertEqual(item["status"],"SUPPRESSED")
                self.assertNotIn("difference",item)
            else:
                d = item["difference"]
                self.assertEqual((d["estimate"],d["low"],d["high"]),(0,0,0))
                self.assertGreaterEqual(d["valid"],1900)
                if item["metric"] == cmp.stats.AP:
                    self.assertEqual(d["p"],1.)
        import copy
        all_rows = rows + [dict(copy.deepcopy(row),cohort="test") for row in rows]
        published = app.safe_rows(cmp.adjust(all_rows))
        self.assertEqual(len(published),18)
        self.assertTrue(all("patient" not in r for r in published))

    def test_holm_six_includes_suppressed_and_nonestimable(self):
        rows = [dict(cohort=s,group=g,pod=p,metric="failure_average_precision",
                     difference={"p":v}) for (s,(g,p)),v in zip(
                         ((s,gp) for s in cmp.stats.COHORTS for gp in cmp.stats.PANELS),
                         (.005,.012,.02,.4,None,None))]
        rows[-1].pop("difference")
        cmp.adjust(rows)
        self.assertEqual(rows[0]["difference"]["p_holm"],.03)
        self.assertIsNone(rows[4]["difference"]["p_holm"])
        self.assertNotIn("difference",rows[-1])
        with self.assertRaisesRegex(Contract,"FAMILY_INCOMPLETE"):
            cmp.adjust(rows[:-1])


if __name__ == "__main__":
    unittest.main()
