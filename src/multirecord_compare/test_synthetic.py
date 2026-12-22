"""합성 CPU 테스트. 실제 저장 경로, 모델 가중치, DB를 사용하지 않는다."""
from contextlib import redirect_stdout
from datetime import date
import io
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np
import torch

import analysis_steps
import driver
import frozen
import masking
import report
import stats

SRC = Path(__file__).resolve().parent.parent
sys.path.append(str(SRC))
torch.set_num_threads(1)


class Cases(unittest.TestCase):
    def test_centered_tests_and_two_separate_fixed_families(self):
        d = .125
        b = np.array([d]*1800+[0.]*100+[.25]*100+[np.nan])
        self.assertEqual(stats.paired_test(d,b),(2000,201/2001))
        self.assertEqual(stats.paired_test(d,b[:1899]),(1899,None))
        self.assertEqual(stats.paired_test(0,np.zeros(1900)),(1900,1.))
        rows = [{"p":.002},{"p":.001}]+[{} for _ in range(10)]
        stats.holm(rows,12)
        self.assertEqual([r["p_holm"] for r in rows[:2]],[.022,.012])
        check = sum(len(stats.interventions(m,p)) for m in stats.MODELS for _,p in stats.PANELS)*2
        self.assertGreater(check,12)

    def test_patient_draws_and_masked_denominator(self):
        patients = np.array([f"S{i//2}" for i in range(80)])
        y = np.arange(80)//2%2
        group = np.array(["DG_PPG"]*80)
        native = np.zeros((80,7))+.25
        altered = native.copy()
        exposed = np.zeros_like(native,dtype=bool)
        exposed[:40] = True
        altered[:40] += .1
        mask = { (m,s):altered for m in stats.MODELS for s in stats.interventions(m,4)}
        usage = {k:exposed for k in mask}
        calls = []
        def suite(y,ids,estimands,metrics,policy,backend):
            calls.append(1)
            self.assertEqual(metrics,(stats.AP,))
            self.assertEqual(len(np.unique(ids)),40)
            self.assertTrue(all(item["mask"].sum()==80 for item in estimands.values()))
            return {key:{stats.AP:(.4 if key[-1] else .6,
                            np.full(2000,.4 if key[-1] else .6))} for key in estimands}
        def ci(p,v,minimum):
            return dict(lower_95=v[0],upper_95=v[-1],valid_replicates=len(v),ci_status="ESTIMATED")
        with patch.object(stats,"draws",side_effect=suite):
            rows = stats.contributions("test",y,patients,group,dict.fromkeys(stats.MODELS,native),mask,
                                      usage,None,NS(_ci=ci))
        row = next(r for r in rows if r["model"]=="C" and r["source"]=="NURSING" and r["pod"]==2)
        np.testing.assert_allclose([row["coverage"],row["mean_change"],row["mean_abs_change"],row["estimate"]],
                                   [.5,-.1,.1,.2])
        self.assertEqual(calls,[1])
        small = exposed[:,0].copy()
        small[:] = True
        small[0] = False
        self.assertFalse(stats.share_exposure(patients,y,np.ones(80,bool),small))

    def test_original_cluster_sampler_keeps_repeated_surgeries_together(self):
        # 실제 함수 본문만 로컬에서 사용한다. Stage 2 실행 모듈/입력 경로를 로드하지 않는다.
        import ast
        import __future__
        import math
        import pandas as pd
        source = SRC/"p3_stage2_structured_dynamic_temporal_validation_v3_1.py"
        fn = next(n for n in ast.parse(source.read_text()).body if getattr(n,"name","")=="patient_cluster_bootstrap_suite")
        scope = dict(np=np,pd=pd,math=math,METRIC_NAMES=(stats.AP,),Stage2TemporalBlocked=ValueError)
        code = compile(ast.Module(body=[fn],type_ignores=[]),str(source),"exec",flags=__future__.annotations.compiler_flag)
        exec(code,scope)
        history = []
        def score(m,y,p):
            # paired observations have an identical patient code in the two operations.
            self.assertTrue(np.array_equal(p[::2],p[1::2]))
            history.append(p.copy())
            return float(p.mean())
        backend=NS(_single_metric=score)
        policy=NS(N_BOOTSTRAP=2000,MIN_VALID_BOOTSTRAP=1900,MIN_CELL_COUNT=10,BOOTSTRAP_SEED=20260830,
                  METRIC_NAMES=(stats.AP,),patient_cluster_bootstrap_suite=scope["patient_cluster_bootstrap_suite"])
        ids=np.repeat(np.arange(12),2)
        y=ids%2
        v=ids/30
        with redirect_stdout(io.StringIO()):
            result=stats.draws(y,ids,{m:dict(mask=np.ones(len(y),bool),probability=v+i/2)
                               for i,m in enumerate(("A","C"))},(stats.AP,),policy,backend)
        self.assertEqual(len(history),4002)
        for i in range(2,len(history),2):
            np.testing.assert_allclose(history[i+1]-history[i],.5)
        np.testing.assert_allclose(result["C"][stats.AP][1]-result["A"][stats.AP][1],.5)

    def test_real_calendar_model_cache_excludes_only_original_tokens(self):
        from p3_stage3_fusion_models import NursingOnlyTransformer
        from p3_stage3_transformer_model import Stage3TransformerConfig
        sys.path.insert(0,str(SRC/"stage3_xai_20261026"))
        class Encoder(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.config=NS(hidden_size=4)
                self.encoder=NS(layer=[])
                self.embeddings=torch.nn.Embedding(20,4)
            def forward(self,input_ids,attention_mask,**kwargs):
                values=self.embeddings(input_ids)*attention_mask.unsqueeze(-1)
                return NS(last_hidden_state=values+values.sum(1,keepdim=True))
        cfg=Stage3TransformerConfig(ablation="structured_nursing_transformer",static_features=1,
               dynamic_features=1,d_model=4,nhead=2,transformer_layers=1,dim_feedforward=6,
               freeze_lower_layers=0,dropout=0)
        model=NursingOnlyTransformer(cfg,bert=Encoder()).eval().requires_grad_(False)
        t=dict(input_ids=torch.tensor([[1,4,5,2],[1,6,2,0],[1,7,2,0]]),
               attention_mask=torch.tensor([[1,1,1,1],[1,1,1,0],[1,1,1,0]]),episode_index=torch.tensor([0,0,0]),
               pod_index=torch.tensor([0,0,3]),chunk_index=torch.tensor([0,1,0]),
               availability=torch.tensor([[1,0,0,1,0,0,0]],dtype=torch.bool))
        class Provider:
            tokenizer=NS(pad_token_id=0)
            def __call__(self,ix): return t
        args=(torch.zeros(1,1),torch.zeros(1,1,1),torch.tensor([1]),torch.tensor([[0]]))
        expected=model.encode_features(*args,text_batch=t)["logits"].detach().numpy()
        prep=NS(x_static=args[0].numpy(),event_values=args[1].numpy(),event_lengths=args[2].numpy(),
                event_pod_indices=args[3].numpy())
        st=NS(cfg={"runtime":{"precision":"float32"},"text_training":{"batch_size":1}},device=torch.device("cpu"))
        fold=NS(models={"A":model,"C":model},current=prep)
        data=NS(y=[1],a_provider=Provider(),c_provider=Provider())
        tags=[np.array(["NURSING","OPERATION"]),np.array(["OPERATION"]),np.array(["INPATIENT_PROGRESS"])]
        with patch.object(masking,"batch_owners",return_value=tags):
            changed,used=masking.text_masks(st,fold,data,"C",expected)
        self.assertEqual(used["INPATIENT_PROGRESS"].tolist(),[[False,False,False,True,True,True,True]])
        np.testing.assert_array_equal(changed["INPATIENT_PROGRESS"][:,:3],expected[:,:3])
        np.testing.assert_array_equal(changed["OUTPATIENT_INITIAL"],expected)
        self.assertGreater(abs(changed["OPERATION"][0,0]-expected[0,0]),1e-7)
        a_changed,_=masking.text_masks(st,fold,data,"A",expected)
        np.testing.assert_array_equal(a_changed["NURSING_POD3"][:,:3],expected[:,:3])

    def test_paired_episode_order_label_and_mask(self):
        es=[NS(patient="X",surgery_date=date(2050,1,i),key=f"X|2050-01-0{i}",inner_fold=-1,
               canonical_label=i%2,surgery_group="TG_PG") for i in (1,2)]
        keys=[e.key for e in es]
        archive=dict(patient=["X","X"],group=["TG_PG"]*2,episode_key=keys,
                     failure=[0,1],fold=[-1,-1],pod=np.arange(7))
        frozen.identity(es,{"episode_key":keys},archive)
        for change in ({"episode_key":keys[::-1]},{"failure":[1,0]},{"fold":[-1,0]}):
            with self.assertRaises(stats.Contract):
                frozen.identity(es,{"episode_key":keys},dict(archive,**change))
        with self.assertRaises(stats.Contract):
            frozen.match([np.nan,.5],[0,.5],"MASK_CHANGED",2e-5)

    def test_native_chunk_slots_cannot_backfill(self):
        text="aa\n\nbbb"
        toks=lambda *a,**k:{"input_ids":[4,5,6,7,8],"offset_mapping":[(0,1),(1,2),(4,5),(5,6),(6,7)]}
        chunks=[[101,4,5,6,102],[101,7,8,102]]
        labels=masking.token_owners(text,[("NURSING","aa"),("OPERATION","bbb")],toks,chunks)
        tokens=dict(input_ids=torch.tensor([[101,4,5,6,102],[101,7,8,102,0]]),
                    attention_mask=torch.tensor([[1,1,1,1,1],[1,1,1,1,0]]),
                    episode_index=torch.tensor([0,0]),pod_index=torch.tensor([2,2]),chunk_index=torch.tensor([0,1]),
                    availability=torch.tensor([[False,False,True,False,False,False,False]]))
        changed,keep,used=masking.mask_tokens(tokens,[labels[:3],labels[3:]],"OPERATION",0)
        self.assertEqual(keep.tolist(),[True,False])
        self.assertEqual(changed["input_ids"].tolist(),[[101,4,5,0,102],[101,0,0,102,0]])
        self.assertEqual(tokens["input_ids"][1].tolist(),[101,7,8,102,0])
        self.assertEqual(used.cumsum(1).bool().tolist(),[[False,False,True,True,True,True,True]])
        with self.assertRaisesRegex(stats.Contract,"TOKEN_LAYOUT_CHANGED"):
            masking.token_owners(text,[("NURSING","aa"),("OPERATION","bbb")],toks,chunks[:1])

    def test_fusion_order_validity_and_probability_mean(self):
        from p3_stage3_fusion_models import LogisticFusion
        torch.manual_seed(15)
        model=LogisticFusion()
        model.linear.weight.data.copy_(torch.tensor([[2.,-1.]]))
        model.linear.bias.data.zero_()
        z=np.array([[np.nan,2.,-1.]],np.float32)
        t=np.array([[8.,-1.,3.]],np.float32)
        mask=np.isfinite(z)
        p=frozen.probabilities(z,t,mask,model,"cpu")
        self.assertTrue(np.isnan(p[0,0]))
        np.testing.assert_allclose(p[0,1:],torch.tensor([5.,-5.]).sigmoid().numpy())
        second=frozen.probabilities(z,t+2,mask,model,"cpu")
        wrong=frozen.probabilities(z,t+1,mask,model,"cpu")
        self.assertFalse(np.allclose(((p+second)/2)[mask],wrong[mask]))
        with self.assertRaises(stats.Contract):
            frozen.pair_logits(z,t,np.ones_like(mask))

    def test_frozen_base_calibration_fit(self):
        n=24
        rng=np.random.default_rng(14)
        g,c = rng.normal(size=(2,n,7)).astype(np.float32)
        y = (np.arange(n)%2).astype(int)
        mask=np.ones_like(g,bool)
        mask[::3,0]=False
        g[~mask]=np.nan
        cfg={"fusion_training":{"weight_decay":.05,"seed":42,"late_max_iter":100}}
        import torch._dynamo  # torch optimizer lazy imports must survive the isolated module stub.
        def seed(s,torch): torch.manual_seed(s)
        with patch.dict(sys.modules,{"p3_stage2_structured_dynamic_development_v3_1":NS(_set_determinism=seed)}):
            head=frozen.fit_head(g,c,mask,y,cfg,0,"cpu")
        # 원래 목적함수의 gradient를 독립적으로 확인한다 (절편에도 L2).
        x=frozen.pair_logits(g,c,mask).numpy()
        p=frozen.probabilities(g,c,mask,head,"cpu")
        residual=np.where(mask,p-y[:,None],0)/mask.sum(1)[:,None]/n
        gradient=(x*residual[:,:,None]).sum(axis=(0,1))+.05*head.linear.weight.numpy().ravel()
        self.assertLess(np.max(np.abs(gradient)),2e-4)
        self.assertLess(abs(residual.sum()+.05*head.linear.bias.item()),2e-4)

    def test_replay_requires_components_and_original_fusion(self):
        from p3_stage3_fusion_models import LogisticFusion
        head=LogisticFusion().eval()
        head.linear.weight.data.copy_(torch.tensor([[.5,-.75]]))
        head.linear.bias.data.zero_()
        mask=np.ones((2,7),bool)
        mask[0,0]=False
        g=np.tile(np.arange(7,dtype=np.float32),(2,1))
        g[0,0]=np.nan
        a=np.ones((2,7),np.float32)
        c=a+1
        fold=NS(models={"G+A":head},current=None)
        study=NS(restore=lambda k,cohort:fold,device="cpu")
        g_score=torch.from_numpy(g).sigmoid().numpy()
        expected={"structured_gru":g_score,"nursing_transformer":frozen.probabilities(g,a,mask,None,"cpu"),
                  "late_logistic":frozen.probabilities(g,a,mask,head,"cpu")}
        cohort=NS(y=[0,1],mask=mask,groups=["DG_PPG","TG_PG"],a_provider=None,c_provider=None,
                  historical={0:expected},c_folds=[frozen.probabilities(g,c,mask,None,"cpu")])
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules,{"evaluation_contract":NS(pod_mask=lambda *a:mask)}):
            path=Path(tmp)
            with patch.object(analysis_steps,"extract",side_effect=[g,a,c]):
                analysis_steps.archive_raw(path,study,cohort,0)
            expected["late_logistic"]=cohort.c_folds[0]
            with patch.object(analysis_steps,"extract",side_effect=[g,a,c]), self.assertRaisesRegex(stats.Contract,"BASE_REPLAY_MISMATCH"):
                analysis_steps.archive_raw(path,study,cohort,0)

    def test_baseline_aggregate_disagreement_stops(self):
        row=dict(group="DG_PPG",pod=2,model="C",reference=None,metric=stats.AP,
                 status="ESTIMATED",estimate=.5,low=.4,high=.7)
        source=NS(c_report={"landmarks":{"DG_PPG_POD2":{"status":"AVAILABLE","C":{
            stats.AP:dict(estimate=.5,lower_95=.4,upper_95=.7)}}}})
        analysis_steps.reproduce([row],source)
        with self.assertRaisesRegex(stats.Contract,"AC_AGGREGATE_CHANGED"):
            analysis_steps.reproduce([dict(row,estimate=.501)],source)

    def test_exclusive_worker_and_restart_integrity(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            with driver.claim(root/"lock"),self.assertRaisesRegex(stats.Contract,"ALREADY_RUNNING"):
                with driver.claim(root/"lock"):
                    pass
            once=[]
            def done(path):
                once.append(1)
                driver.save(path/"head.json",{"synthetic":True})
            store=driver.Store(root,lambda s:None)
            store.unit("head_1",done)
            with self.assertRaisesRegex(RuntimeError,"interrupt"):
                store.unit("validation",lambda p:(_ for _ in ()).throw(RuntimeError("interrupt")))
            self.assertFalse((root/"validation").exists())
            driver.Store(root,lambda s:None).unit("head_1",done)
            self.assertEqual(once,[1])
            (root/"head_1/head.json").write_text("{}")
            with self.assertRaisesRegex(stats.Contract,"ARTIFACT_CHANGED"):
                driver.Store(root,lambda s:None).unit("head_1",done)

    def test_controller_stops_at_test_and_reuses_frozen_stages(self):
        from contextlib import ExitStack
        events=[]
        def pre(study,store,out):
            events.append("preflight")
            for stage in stats.COHORTS:
                for k in range(5):
                    store.unit(f"replay_{stage}_{k}",lambda dest:(dest/"raw.npz").write_bytes(b"synthetic"))
            driver.save(out/"verified.json",{})
        def fit(study,store,out):
            events.append("fit")
            for k in range(5):
                store.unit(f"head_{k}",lambda dest:(dest/"head.pt").write_bytes(b"synthetic"))
            driver.save(out/"frozen.json",{})
        fail=[True]
        def evaluate(study,store,out,stage):
            events.append(stage)
            if stage=="test" and fail:
                fail.clear()
                raise stats.Contract("SYNTHETIC_STOP")
            driver.save(out/"metrics.json",[])
        def explain(study,store,out,stage):
            events.append("xai_"+stage)
            driver.save(out/"rows.json",[])
        with tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
            dest=Path(temp)
            args=NS(command="run")
            stack.enter_context(patch.object(driver,"manifest",return_value={"archival_status":{}}))
            stack.enter_context(patch.object(frozen,"Study",return_value=object()))
            for name,fn in (("preflight",pre),("fit",fit),("evaluate",evaluate),("xai",explain)):
                stack.enter_context(patch.object(analysis_steps,name,side_effect=fn))
            stack.enter_context(patch.object(report,"tables",return_value=[]))
            stack.enter_context(patch.object(report,"figures"))
            with self.assertRaisesRegex(stats.Contract,"SYNTHETIC_STOP"):
                driver.execute(args,driver.Store(dest,lambda s:None),dest,dest/"source")
            self.assertEqual(events,["preflight","fit","validation","test"])
            self.assertFalse((dest/"share").exists())
            self.assertEqual(driver.execute(args,driver.Store(dest,lambda s:None),dest,dest/"source"),"COMPLETE")
            self.assertEqual(events,["preflight","fit","validation","test","test","xai_validation","xai_test"])
            self.assertTrue((dest/"share/complete.json").is_file())

    def test_two_figures_and_complete_suppressed_families(self):
        perf,xai=[],[]
        for t in stats.COHORTS:
            for g,p in stats.PANELS:
                for m,a in stats.CONTRASTS:
                    perf.append(dict(cohort=t,group=g,pod=p,model=m,reference=a,metric=stats.AP,status="SUPPRESSED"))
                for m in stats.MODELS:
                    for s in stats.interventions(m,p):
                        xai.append(dict(cohort=t,group=g,pod=p,model=m,source=s,status="SUPPRESSED"))
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)
            selected=report.tables(path,perf,xai)
            report.figures(path,selected,xai)
            self.assertEqual(len(selected),12)
            self.assertIn(report.MISSING,(path/"xai.csv").read_text(encoding="utf-8-sig"))
            for name in ("delta_ap.pdf","input_contributions.pdf"):
                self.assertTrue((path/name).read_bytes().startswith(b"%PDF"))


if __name__ == "__main__":
    unittest.main()
