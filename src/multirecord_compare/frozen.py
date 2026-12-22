"""기존 ac_pod01과 주분석의 원내 저장 이력 복원. import 시 IO 없음."""
from hashlib import sha256
from importlib.metadata import version
import sys
import json
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import torch

from stats import check

HIST = {"G":"structured_gru","A":"nursing_transformer","G+A":"late_logistic"}


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def match(left, right, code, atol=0.):
    left, right = np.asarray(left), np.asarray(right)
    check(left.shape == right.shape and not np.isinf(left).any() and not np.isinf(right).any()
          and np.allclose(left,right,atol=atol,rtol=0,equal_nan=True), code)


def identity(episodes, frame, archive):
    patients = np.array([e.patient for e in episodes])
    keys = [f"{e.patient}|{e.surgery_date.isoformat()}" for e in episodes]
    check(len(set(keys)) == len(keys) and keys == list(frame["episode_key"]) == [e.key for e in episodes],
          "EPISODE_LINK_CHANGED")
    labels = 1 - np.array([e.canonical_label for e in episodes])
    groups = np.array([e.surgery_group for e in episodes])
    for name,data in (("episode_key",keys), ("patient",patients), ("fold",[e.inner_fold for e in episodes]),
                      ("failure",labels), ("group",groups), ("pod",np.arange(7))):
        check(np.array_equal(archive[name],data), "ARCHIVE_IDENTITY_"+name.upper())
    return labels,patients,groups


class Study:
    def __init__(self,root,cdir):
        import train
        from catalog import load_final
        from c_only.pipeline import verify_stage, signature
        from evaluation_contract import checkpoint_digest
        self.root, self.cdir = root,cdir
        self.plan = plan = read(cdir/"plan.json")
        check(Path(plan["root"]) == root and plan["run"] == cdir.name and plan["code"] == signature(root),
              "C_SOURCE_OR_RUN_CHANGED")
        check(read(cdir/"state.json")["status"] == "TEST_COMPLETE", "AC_RUN_INCOMPLETE")
        train.configure_runtime(root)
        self.baseline = Path(plan["baseline"])
        self.cfg,self.manifest = train.load_baseline(root,self.baseline)
        self.rules,digest = load_final(Path(plan["approved"]))
        self.lock = read(cdir/"train/complete.json")
        for stage in ("train","validation","test"):
            verify_stage(cdir,stage,plan)
        b = self.lock["binding"]
        check(b["development"] == self.manifest["input_digest"] and b["baseline_source"] == self.manifest["source_digest"]
              and b["approved"] == digest == plan["approval_digest"] and b["c_source"] == plan["code"]
              and b["config_sha256"] == sha256(json.dumps(self.cfg,sort_keys=True).encode()).hexdigest(),
              "C_PRIMARY_LINEAGE_MISMATCH")
        versions = {"python":sys.version.split()[0], **{n:version(n) for n in ("torch","numpy","transformers")}}
        check(self.manifest["versions"] == versions and plan["python_version"] == versions["python"]
              and all(version(n) == v for n,v in plan["packages"].items()), "FROZEN_RUNTIME_CHANGED")
        self.dev,self.frame = train.load_development(self.cfg,self.manifest)
        self.folds = np.array([e.inner_fold for e in self.dev.episodes])
        self.groups = np.array([e.surgery_group for e in self.dev.episodes])
        from p3_stage2_structured_dynamic_development_v3_1 import _set_determinism
        _set_determinism(self.cfg["text_training"]["seed"],torch)
        self.device = torch.device("cuda" if self.cfg["text_training"]["require_cuda"] else "cpu")
        if self.device.type == "cuda":
            check(torch.cuda.is_available() and self.cfg["text_training"]["expected_device_contains"]
                  in torch.cuda.get_device_name(0),"FROZEN_GPU_POLICY_CHANGED")
        self.checkpoint_digest = checkpoint_digest

    def documents(self,inputs,expected):
        import train
        from c_only.inputs import c_provider
        docs = train.load_documents(inputs,self.cfg,self.rules,require_any=False)
        check(docs.digest() == expected,"APPROVED_DOCUMENTS_CHANGED")
        return docs,docs.token_provider(mode="nursing"),c_provider(docs)

    def cohort(self,stage):
        import p3_stage1_logistic_strict as strict
        import p3_stage2_feature_contract_v3_1 as features
        import p3_stage2_structured_dynamic_development_v3_1 as dev
        import p3_stage2_structured_dynamic_temporal_validation_v3_1 as temporal
        from p3_stage3_training_checkpoint import load_checkpoint_payload
        from p3_stage3_run_checkpoint import input_signature
        from p3_stage3_validation_source import load_validation_inputs
        from p3_stage3_test_source import load_test_inputs
        from p3_stage3_validate_ensemble import equal_probability_mean
        from evaluation_contract import reference_folds
        path = Path(self.plan[stage])
        state = load_checkpoint_payload(path)
        binding = state["binding"]
        report = read(path.with_name(stage+".json"))
        sels = sorted(state["selected_epochs"],key=lambda a:a["fold"])
        check([i["fold"] for i in sels] == list(range(5)) and sels == sorted(report["selected_epochs"],key=lambda i:i["fold"])
              and report["primary_comparison"] == binding["primary"] == "late_logistic"
              and report["finalization"] == binding["finalization"] == "five_fold_equal_probability_mean"
              and report["positive_class"] == "ERAS_failure" and report["fold_weights"] == [0.2]*5
              and report["status"] == "STAGE3_TEMPORAL_"+stage.upper()+"_COMPLETE"
              and binding["training_binding"] == self.manifest,"HISTORICAL_MODEL_MISMATCH")
        params = dict(strict=strict,features=features,stage2=dev,temporal=temporal)
        if stage == "test":
            from clinical_source import validate_completed_contract
            validate_completed_contract(report,state)
            inputs = load_test_inputs(self.cfg,root=self.root,run_name=binding["run_name"],
                                     data_as_of=binding["data_as_of"],**params)
        else:
            inputs = load_validation_inputs(self.cfg,**params)
        digest = input_signature(inputs,inputs.registry)
        a = reference_folds(state,stage,inputs,self.manifest,digest)
        c_report = read(self.cdir/stage/"aggregate.json")
        cb = c_report["binding"]
        check(cb["historical_input"] == digest and cb["A_epochs"] == [s["nursing_transformer"] for s in sels]
              and cb["A_fold_sha256"] == [sha256(np.ascontiguousarray(x).tobytes()).hexdigest() for x in a],
              "AC_HISTORICAL_FOLD_MISMATCH")
        with np.load(self.cdir/stage/"predictions.npz",allow_pickle=False) as f:
            y,ids,groups = identity(inputs.episodes,inputs.registry,f)
            mask,c,a_saved = f["evaluable"],f["augmented_probability"],f["nursing_probability"]
        hist = equal_probability_mean(state["fold_predictions"])
        full = {m:hist[n] for m,n in HIST.items()}
        match(full["A"],a_saved,"A_ARCHIVE_MISMATCH")
        full["C"] = c
        check(all(np.array_equal(mask,np.isfinite(v)) for v in full.values()),"EVALUABLE_MASK_CHANGED")
        c_folds = []
        for k in range(5):
            cached = torch.load(self.cdir/("."+stage+"_folds")/f"fold_{k}.pt",map_location="cpu",weights_only=True)
            check(cached["fold"] == k and cached["binding"] == cb,"C_FOLD_IDENTITY_CHANGED")
            c_folds.append(cached["probability"].numpy())
        match(np.mean(c_folds,axis=0),c,"C_ENSEMBLE_MISMATCH",1e-14)
        docs,a_provider,c_provider = self.documents(inputs,cb["documents"])
        return NS(stage=stage,inputs=inputs,y=y,ids=ids,groups=groups,mask=mask,full=full,report=report,
                  c_report=c_report,selections=sels,historical=state["fold_predictions"],c_folds=c_folds,
                  docs=docs,a_provider=a_provider,c_provider=c_provider)

    def restore(self,k,cohort=None):
        import train
        import p3_stage1_logistic_strict as strict
        import p3_stage2_feature_contract_v3_1 as features
        import p3_stage2_structured_dynamic_development_v3_1 as dev
        import p3_stage3_validate_ensemble as shared
        from p3_stage3_fusion_experiments import partitions,prepare_fold
        from p3_stage3_training_checkpoint import load_checkpoint_payload,training_binding
        from p3_stage3_fusion_training import FusionSettings
        from p3_stage3_gru_klue_training import TrainingSettings
        from p3_stage3_fusion_models import StructuredGRUWrapper, LogisticFusion
        from p3_stage3_gru_klue_model import Stage3ModelConfig
        fit,cal,held = partitions(self.folds,k)
        ids = np.array([e.patient for e in self.dev.episodes])
        sets = [set(ids[x]) for x in (fit,cal,held)]
        check(set(self.folds[cal]) == {(k+1)%5} and set(self.folds[held]) == {k}
              and all(sets[a].isdisjoint(sets[b]) for a,b in ((0,1),(1,2),(0,2))), "BASE_FIT_PATIENT_OVERLAP")
        args = dict(strict=strict,features=features,stage2=dev)
        if cohort is None:
            prep = current = prepare_fold(self.frame,self.groups,fit,**args)
        else:
            prep,current = shared.transform_validation(self.frame,self.groups,cohort.inputs.registry,
                                   cohort.groups,fit,prepare_fold=prepare_fold,**args)
        original = self.baseline/"checkpoints"/f"fold_{k}"
        complete = load_checkpoint_payload(original/"complete.pt")
        check(complete["binding"] == self.manifest and complete["fold"] == k,"G_A_FOLD_BINDING_MISMATCH")
        del complete
        models = {"G":StructuredGRUWrapper(Stage3ModelConfig(ablation="structured_only",**self.cfg["structured_model"])),
                  "A":train.build_model(self.cfg),"G+A":LogisticFusion()}
        for model,phase in HIST.items():
            expected = shared.phase_binding(phase,k,self.cfg,self.manifest,fit,cal,held,prep,
                binding_factory=training_binding,settings_factory=TrainingSettings,
                fusion_settings_factory=FusionSettings,model=models[model])
            epoch = shared.restore_completed_model(models[model],load_checkpoint_payload(original/(phase+".pt")),expected,phase=phase)
            if cohort and epoch is not None:
                check(epoch == cohort.selections[k][phase],"EPOCH_MISMATCH_"+model)
        cp = self.cdir/"train"/f"fold_{k}"/"best.pt"
        check(self.checkpoint_digest(cp) == self.lock["weights"][k],"C_WEIGHT_CHANGED")
        state = torch.load(cp,map_location="cpu",weights_only=True)
        check(state["binding"] == self.lock["binding"] and state["fold"] == k and state["epoch"] == self.lock["epochs"][k],
              "C_WEIGHT_BINDING_MISMATCH")
        models["C"] = train.build_model(self.cfg)
        models["C"].load_state_dict(state["state_dict"],strict=True)
        for m in models.values():
            m.to(self.device).eval().requires_grad_(False)
        return NS(models=models,prep=prep,current=current,fit=fit,cal=cal,held=held)


def extract(study,fold,kind,provider,indices,prepared=None):
    from p3_stage3_fusion_training import _extract
    structured = kind == "G"
    p = fold.current if prepared is None else prepared
    return _extract(fold.models[kind],kind="structured" if structured else "text",
        arrays=(p.x_static,p.event_values,p.event_pod_indices,p.event_lengths),
        indices=indices,batch_size=study.cfg["structured_training" if structured else "text_training"]["batch_size"],
        device=study.device,token_provider=provider,
        precision="float32" if structured else study.cfg["runtime"]["precision"])["logits"]


def pair_logits(g,t,mask):
    g,t,mask = np.asarray(g),np.asarray(t),np.asarray(mask)
    check(g.shape == t.shape == mask.shape and mask.dtype == bool and np.isfinite(g[mask]).all()
          and np.isfinite(t).all() and not np.isinf(g).any(),"FUSION_RAW_LOGITS_INVALID")
    base = np.stack((g,t),axis=-1)
    return torch.from_numpy(np.where(np.isfinite(base),base,0).astype(np.float32))


def probabilities(g,t,mask,head,device):
    with torch.no_grad():
        logits = pair_logits(g,t,mask)
        values = (head(logits.to(device)).cpu() if head is not None else logits[:,:,1])
        p = values.sigmoid().numpy().astype(float)
    p[~mask] = np.nan
    return p


def fit_head(g,c,mask,labels,cfg,k,device):
    from p3_stage3_fusion_models import LogisticFusion
    from p3_stage2_structured_dynamic_development_v3_1 import _set_determinism
    settings = cfg["fusion_training"]
    _set_determinism(settings["seed"] + k,torch)
    head = LogisticFusion().to(device)
    x = pair_logits(g,c,mask).to(device)
    valid = torch.as_tensor(mask,device=device)
    check(valid.any(1).all() and set(labels) == {0,1},"CALIBRATION_SUPPORT_INVALID")
    y = torch.as_tensor(labels,device=device,dtype=torch.float32)[:,None].expand_as(valid)
    opt = torch.optim.LBFGS(head.parameters(),lr=1.,max_iter=settings["late_max_iter"],
                            tolerance_grad=1e-7,tolerance_change=1e-9,line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad(set_to_none=True)
        raw = torch.nn.functional.binary_cross_entropy_with_logits(head(x),y,reduction="none")
        loss = ((raw*valid).sum(1)/valid.sum(1)).mean()
        loss = loss + .5*settings["weight_decay"]*sum(p.square().sum() for p in head.parameters())
        check(torch.isfinite(loss).item(),"FUSION_LOSS_INVALID")
        loss.backward()
        return loss
    opt.step(closure)
    check(all(torch.isfinite(p).all().item() for p in head.parameters()),"FUSION_COEFFICIENT_INVALID")
    return head.eval().requires_grad_(False)
