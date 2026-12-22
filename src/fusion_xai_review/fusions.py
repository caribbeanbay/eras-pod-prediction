"""Fixed fold replay, source ownership and terminal fusion probabilities."""
from copy import copy
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import torch

from analysis_steps import head_for
from archive import Blocks, REPLAY_ATOL, fold_grid, neutral
from comparison import same_axis, axes
from driver import digest, read
from frozen import extract, match, probabilities
from masking import batch_owners, mask_tokens, structured_masks, text_masks
from scope_inputs import physician_provider, text_signature
from scope_run import axis_digest
from stage3_exaone_c.compare import EpisodeFeatures
from stats import STRUCT, TEXT, check
from validation import ensemble

MODELS = ("klue_physician","klue_mixed","exaone_physician","exaone_mixed")


def sources(model):
    return (*STRUCT, *(TEXT if model.endswith("_mixed") else TEXT[1:]))


def document_parts(cohort, index, mixed):
    from c_only.inputs import physician_text
    days = [[("NURSING",s)] if mixed and s else [] for s in cohort.a_provider._daily_texts[index]]
    for doc in cohort.docs.documents[index]:
        days[max(0,doc.relative_day)].append((doc.family,physician_text(doc)))
    return days


def context(study, refs, stage):
    from scope_inputs import temporal_reference
    c, axis, g, mixed, release = temporal_reference(study,refs.parent,refs.gc,stage)
    phys = copy(c)
    phys.a_provider = c.docs._nursing_view(True)
    phys.c_provider = physician_provider(c.docs)
    h = text_signature(axis["episode_key"],phys.c_provider._daily_texts)
    check(refs.plan["collection"][stage] == {"axis":axis_digest(axis),"daily_string":h}, "PHYSICIAN_INPUT_CHANGED")
    scores = {}
    for enc in ("klue","exaone"):
        with np.load(refs.scope.file(enc+"_"+stage,"private.npz"),allow_pickle=False) as f:
            same_axis(f,axis)
            match(f["mixed"],mixed[enc],"MIXED_ENSEMBLE_CHANGED")
            scores[enc+"_physician"] = f["physician"]
            scores[enc+"_mixed"] = mixed[enc]
            check(np.array_equal(np.isfinite(f["physician"]),axis["evaluable"]), "PHYSICIAN_MASK_CHANGED")
    return NS(c=c,phys=phys,axis=axis,g=g,scores=scores,release=release,stage=stage)


def embeddings(ctx,refs,mode):
    n = len(ctx.c.y)
    stage = ctx.stage
    if mode == "mixed":
        b = ctx.c.c_report["binding"]
        blocks = Blocks(refs.ex,stage,dict(input=b["historical_input"],documents=b["documents"]),n)
        h = sha256((blocks.folder/"binding.json").read_bytes())
        for start,_,_ in blocks.receipts:
            h.update((blocks.folder/f"block_{start:06d}/complete.json").read_bytes())
        check(h.hexdigest() == refs.mixed_plan["blocks"][stage], "MIXED_BLOCKS_CHANGED")
    else:
        unit = "embeddings_"+stage
        bound = refs.plan["collection"][stage]
        blocks = Blocks(refs.scope.path,stage,dict(text=bound["daily_string"],axis=bound["axis"],
                       scope="five_physician_types"),n)
        markers = {f"block_{a:06d}":digest(blocks.folder/f"block_{a:06d}"/"complete.json")
                   for a,_,_ in blocks.receipts}
        check(markers == read(refs.scope.file(unit,"blocks.json")), "PHYSICIAN_BLOCKS_CHANGED")
    return blocks


def physician_head(refs,enc,k):
    from p3_stage3_fusion_models import LogisticFusion
    p = torch.load(refs.scope.file(f"{enc}_fusion_{k}","head.pt"),map_location="cpu",weights_only=True)
    check((p["fold"],p["calibration"],p["plan"]) == (k,(k+1)%5,refs.scope.plan_sha), "FUSION_HEAD_CHANGED")
    model = LogisticFusion()
    model.load_state_dict(p["model"],strict=True)
    return model.eval()


def heads(study,refs,k):
    if k not in refs.heads:
        cpu = NS(device="cpu")
        refs.heads[k] = {"klue_mixed":head_for(cpu,refs.gc,k), "exaone_mixed":head_for(cpu,refs.parent,k),
                         **{enc+"_physician":physician_head(refs,enc,k) for enc in ("klue","exaone")}}
    return refs.heads[k]


def fuse(g,t,mask,head):
    return probabilities(g,neutral(t,mask),mask,head,"cpu")


def replay(dest,study,refs,ctx):
    from scope_models import klue_logits
    raw, output = {}, {}
    stage = ctx.stage
    mask = ctx.axis["evaluable"]
    for mode in ("mixed","physician"):
        key = "exaone_"+mode
        logits = [[] for _ in range(5)]
        for a,b,v in embeddings(ctx,refs,mode).stream():
            feat = EpisodeFeatures(v,ctx.c.groups[a:b])
            for k,clf in enumerate(refs.clfs[mode]):
                logits[k].append(fold_grid(feat,clf,np.arange(b-a)))
        raw[key] = np.stack([np.concatenate(row) for row in logits])
    with np.load(refs.parent.file("verify_"+stage,"inputs.npz"),allow_pickle=False) as f:
        same_axis(f,ctx.axis)
        match(raw["exaone_mixed"],f["E"],"EXAONE_FOLD_LOGITS_CHANGED",1e-12)
    for k in range(5):
        with np.load(refs.gc.file(f"replay_{stage}_{k}","raw.npz"),allow_pickle=False) as f:
            raw.setdefault("klue_mixed",[]).append(f["C"])
        restored = study.restore(k,ctx.c)
        ix = np.arange(len(mask))
        match(extract(study,restored,"G",None,ix),ctx.g[k],"NATIVE_G_REPLAY_CHANGED",REPLAY_ATOL)
        match(extract(study,restored,"C",ctx.c.c_provider,ix),raw["klue_mixed"][k],
              "NATIVE_KLUE_MIXED_REPLAY_CHANGED",REPLAY_ATOL)
        prep = restored.current
        del restored
        logits = klue_logits(study,refs.scope,k,prep,ctx.phys.c_provider,ix)
        raw.setdefault("klue_physician",[]).append(logits)
        for model,head in heads(study,refs,k).items():
            p = fuse(ctx.g[k],raw[model][k],mask,head)
            output.setdefault(model,[]).append(p)
            if model.endswith("physician"):
                enc = model.split("_")[0]
                with np.load(refs.scope.file(f"{enc}_{stage}_{k}","prediction.npz"),allow_pickle=False) as f:
                    same_axis(f,ctx.axis)
                    check(f["fold_index"].item() == k,"PHYSICIAN_FOLD_CHANGED")
                    match(p,f["probability"],"FULL_FOLD_REPLAY_FAILED",REPLAY_ATOL)
            elif model == "exaone_mixed":
                with np.load(refs.parent.file(stage,"predictions.npz"),allow_pickle=False) as f:
                    match(p,f["candidate_folds"][k],"FULL_FOLD_REPLAY_FAILED",REPLAY_ATOL)
    for m in MODELS:
        match(ensemble(output[m]),ctx.scores[m],"FULL_ENSEMBLE_REPLAY_FAILED",REPLAY_ATOL)
    np.savez_compressed(dest/"logits.npz",**raw)


def observed_mixed(ctx):
    used = {s:np.zeros_like(ctx.c.mask) for s in TEXT}
    for i in range(len(ctx.c.y)):
        ix = np.array([i])
        t = ctx.c.c_provider(ix)
        for p,owners in zip(t["pod_index"].tolist(),batch_owners(ctx.c,ix,t),strict=True):
            for s in set(owners):
                used[s][i,p] = True
    return {s:np.logical_or.accumulate(v,axis=1) for s,v in used.items()}


def fixed_masks(dest,study,refs,ctx,k,raw,mixed_usage):
    stage,mask = ctx.stage,ctx.c.mask
    result,usage = {},{}
    h = heads(study,refs,k)
    fold = study.restore(k,ctx.c)
    # Native model replay was committed before any intervention.
    unit = f"masks_{stage}_{k}"
    with np.load(refs.gc.file(unit,"masked.npz"),allow_pickle=False) as prior, np.load(
            refs.gc.file(unit,"present.npz"),allow_pickle=False) as present:
        for s in TEXT:
            key = "G+C:"+s
            check(np.array_equal(present[key],mixed_usage[s]),"OLD_TEXT_DENOMINATOR_CHANGED")
            visible = present[key]
            expected = fuse(ctx.g[k],raw["klue_mixed"][k],mask,h["klue_mixed"])
            match(prior[key][~visible],expected[~visible],"HISTORICAL_MASK_FOLD_CHANGED",REPLAY_ATOL)
            result["klue_mixed:"+s],usage["klue_mixed:"+s] = prior[key],visible
        for s,z in structured_masks(study,fold,ctx.c).items():
            p = torch.from_numpy(z).sigmoid().numpy().astype(float)
            p[~mask] = np.nan
            match(p,prior["G:"+s],"OLD_G_MASK_CHANGED",REPLAY_ATOL)
            for m in MODELS:
                key = m+":"+s
                result[key] = fuse(z,raw[m][k],mask,h[m])
                usage[key] = mask
            check(np.array_equal(present["G:"+s],mask) and np.array_equal(present["G+C:"+s],mask),
                  "OLD_STRUCTURED_DENOMINATOR_CHANGED")
            match(result["klue_mixed:"+s],prior["G+C:"+s],"OLD_FUSION_MASK_CHANGED",REPLAY_ATOL)
            result["klue_mixed:"+s] = prior["G+C:"+s]
    # Preserve the physician-only chunk membership and tokenizer offsets.
    p = torch.load(refs.scope.file(f"klue_text_{k}","best.pt"),map_location="cpu",weights_only=True)
    check(p["plan"] == refs.scope.plan_sha and p["fold"] == k,"KLUE_PHYSICIAN_WEIGHT_CHANGED")
    fold.models["C"].load_state_dict(p["state_dict"],strict=True)
    del p
    changed, seen = text_masks(study,fold,ctx.phys,"C",raw["klue_physician"][k])
    check(not seen["NURSING"].any(),"PHYSICIAN_NURSING_TOKENS")
    for s in TEXT[1:]:
        key = "klue_physician:"+s
        usage[key] = seen[s]
        result[key] = fuse(ctx.g[k],changed[s],mask,h["klue_physician"])
    np.savez_compressed(dest/"prob.npz",**result)
    np.savez_compressed(dest/"used.npz",**usage)


def awq_block(dest,study,refs,ctx,mode,a,b,original,encode):
    m = "exaone_"+mode
    parts = [document_parts(ctx.c,i,mode=="mixed") for i in range(a,b)]
    provider = ctx.phys.c_provider if mode=="physician" else ctx.c.c_provider
    for i,episode in enumerate(parts,a):
        check(tuple("\n\n".join(t for _,t in day) for day in episode) == provider._daily_texts[i],
              "AWQ_DOC_ASSEMBLY_CHANGED")
    vectors,seen = encode(parts,mode,original)
    match(vectors[0],original,"NATIVE_AWQ_EMBEDDINGS_CHANGED",2e-5)
    families = TEXT if mode=="mixed" else TEXT[1:]
    mask = ctx.c.mask[a:b]
    out = {}
    for k,clf in enumerate(refs.clfs[mode]):
        head = heads(study,refs,k)[m]
        g = ctx.g[k][a:b]
        def predicted(v):
            backend = EpisodeFeatures(v,ctx.c.groups[a:b])
            return fuse(g,fold_grid(backend,clf,np.arange(b-a)),mask,head)
        baseline = predicted(original)
        match(predicted(vectors[0]),baseline,"NATIVE_AWQ_PROBABILITY_CHANGED",REPLAY_ATOL)
        for j,s in enumerate(families):
            visible = seen[j]
            match(vectors[j+1][~visible],vectors[0][~visible],"ABSENT_OR_FUTURE_AWQ_CHANGED",0)
            p = predicted(vectors[j+1])
            match(p[~visible],baseline[~visible],"ABSENT_AWQ_PROBABILITY_CHANGED",REPLAY_ATOL)
            out[str(k)+":"+s] = np.where(visible,p,baseline)
    np.savez_compressed(dest/"prob.npz",**out)
    np.savez_compressed(dest/"used.npz",**dict(zip(families,seen,strict=True)))
