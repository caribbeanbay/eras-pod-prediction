"""이미 선택된 토큰 자리와 고정 구조 입력에 대한 가림. 원문/토큰을 저장하지 않는다."""
from copy import copy
import numpy as np
import torch

from frozen import extract, match, probabilities
from stats import TEXT, STRUCT, check


def token_owners(text, parts, tokenizer, chunks):
    check(text == "\n\n".join(t for _,t in parts),"TOKEN_SOURCE_TEXT_CHANGED")
    encoded = tokenizer(text,add_special_tokens=False,truncation=False,return_offsets_mapping=True,verbose=False)
    ids = [int(x) for chunk in chunks for x in chunk[1:-1]]
    check(ids == list(encoded["input_ids"]) and len(encoded["offset_mapping"]) == len(ids),"TOKEN_LAYOUT_CHANGED")
    spans,offset = [],0
    for source,part in parts:
        spans.append((offset,offset+len(part),source))
        offset += len(part)+2
    owners, i = [],0
    for start,end in encoded["offset_mapping"]:
        while i < len(spans) and start >= spans[i][1]:
            i += 1
        check(i < len(spans) and spans[i][0] <= start < end <= spans[i][1],"TOKEN_SOURCE_AMBIGUOUS")
        owners.append(spans[i][2])
    return np.asarray(owners,dtype="U24")


def batch_owners(cohort,indices,tokens):
    from c_only.inputs import physician_text
    provider = cohort.c_provider
    days = []
    for i in indices:
        blocks = [[("NURSING",text)] if text else [] for text in cohort.a_provider._daily_texts[i]]
        for doc in cohort.docs.documents[i]:
            blocks[max(0,doc.relative_day)].append((doc.family,physician_text(doc)))
        orig = provider._episode_chunks(int(i))
        parts = {}
        for pod,docs in enumerate(blocks):
            if not orig[pod]:
                continue
            owner = token_owners(provider._daily_texts[i][pod],docs,provider.tokenizer,orig[pod])
            start = 0
            for j,chunk in enumerate(orig[pod]):
                length = len(chunk)-2
                parts[pod,j] = owner[start:start+length]
                start += length
        days.append(parts)
    return [days[i][p,j] for i,p,j in zip(*(tokens[key].tolist() for key in
                 ("episode_index","pod_index","chunk_index")),strict=True)]


def mask_tokens(tokens, owners, source, pad):
    result = dict(tokens)
    ids = tokens["input_ids"].clone()
    attention = tokens["attention_mask"].clone()
    keep = torch.ones(len(ids),dtype=torch.bool)
    used = torch.zeros_like(tokens["availability"],dtype=torch.bool)
    check(len(owners) == len(keep),"TOKEN_CHUNK_COUNT")
    for row,labels in enumerate(owners):
        check(len(labels)+2 == int(attention[row].sum()),"TOKEN_OFFSETS_CHANGED")
        selected = np.flatnonzero(labels == source)
        if selected.size:
            used[tokens["episode_index"][row],tokens["pod_index"][row]] = True
            positions = torch.as_tensor(selected+1)
            ids[row,positions],attention[row,positions] = pad,0
            keep[row] = selected.size != len(labels)
    # 완전히 빈 청크는 pooling에서 제외한다. 남은 청크와 토큰의 위치는 원래 그대로다.
    result.update(input_ids=ids,attention_mask=attention)
    return result,keep,used


def text_masks(study,bundle,cohort,kind,expected):
    import xai_compute as xai
    model = bundle.models[kind]
    n = len(cohort.y)
    bs = study.cfg["text_training"]["batch_size"]
    precision = study.cfg["runtime"]["precision"]
    days = [f"NURSING_POD{i}" for i in range(5)]
    sources = ("NURSING",*days) if kind == "A" else TEXT
    altered = {s:np.zeros((n,7),np.float32) for s in sources}
    exposure = {s:np.zeros((n,7),bool) for s in sources}
    provider = cohort.a_provider if kind == "A" else cohort.c_provider
    for start in range(0,n,bs):
        ix = np.arange(start,min(start+bs,n))
        p = bundle.current
        common = tuple(torch.from_numpy(v[ix]).to(study.device) for v in
                       (p.x_static,p.event_values,p.event_lengths,p.event_pod_indices))
        tokens = provider(ix)
        cache = xai.cache_nursing_chunks(model,common,tokens,precision=precision)
        full = cache.native_logits.float().cpu().numpy()
        checked = xai.nursing_logits_cached(model,cache,precision=precision)
        match(torch.sigmoid(checked.float()).cpu().numpy(),torch.sigmoid(cache.native_logits.float()).cpu().numpy(),
              "XAI_NATIVE_CACHE_MISMATCH",2e-5)
        match(torch.sigmoid(torch.from_numpy(full)).numpy(),torch.sigmoid(torch.from_numpy(expected[ix])).numpy(),
              "XAI_FULL_REPLAY_CHANGED",2e-5)
        owners = batch_owners(cohort,ix,tokens) if kind == "C" else None
        for s in sources:
            if kind == "A":
                remove = (torch.ones(len(tokens["pod_index"]),dtype=torch.bool) if s=="NURSING"
                          else tokens["pod_index"] == int(s.removeprefix("NURSING_POD")))
                keep = ~remove
                used = torch.zeros_like(tokens["availability"])
                used[tokens["episode_index"][remove],tokens["pod_index"][remove]] = True
                modified = cache
            else:
                masked,keep,used = mask_tokens(tokens,owners,s,provider.tokenizer.pad_token_id)
                # 부분 청크만 BERT 재인코딩이 필요하다. 전체 제거는 원래 CLS를 그대로 가릴 수 있다.
                partial = (~torch.eq(masked["attention_mask"],tokens["attention_mask"]).all(1)) & keep
                modified = xai.cache_nursing_chunks(model,common,masked,precision=precision) if partial.any() else cache
            visible = used.cumsum(1).bool().numpy()
            exposure[s][ix] = visible
            if visible.any():
                z = xai.nursing_logits_cached(model,modified,keep=keep,precision=precision).float().cpu().numpy()
                match(torch.from_numpy(z[~visible]).sigmoid().numpy(),torch.from_numpy(full[~visible]).sigmoid().numpy(),
                      "FUTURE_OR_ABSENT_TEXT_CHANGED",2e-5)
                altered[s][ix] = np.where(visible,z,expected[ix])
            else:
                altered[s][ix] = expected[ix]
    return altered,exposure


def structured_masks(study,bundle,cohort):
    from p3_stage2_feature_contract_v3_1 import STATIC_STAGE1_FEATURES, DYNAMIC_FEATURES
    from xai_source import build_static_interventions,build_dynamic_interventions
    static = build_static_interventions(bundle.prep,bundle.fit)
    dynamic = build_dynamic_interventions(bundle.prep)
    check([spec["name"] for spec in dynamic] == list(DYNAMIC_FEATURES) and
          tuple(DYNAMIC_FEATURES[:8]) == ("WBC","Hb","CRP","Albumin","Creatinine","AST","ALT","Total_bilirubin"),
          "STRUCTURED_INPUT_GROUP_CHANGED")
    output = {}
    for name in STRUCT:
        p = copy(bundle.current)
        if name in STRUCT[:2]:
            p.x_static = p.x_static.copy()
            for spec in static:
                if (spec["name"] in STATIC_STAGE1_FEATURES) == (name == "PREOPERATIVE"):
                    p.x_static[:,spec["indices"]] = spec["replacement"]
        else:
            p.event_values = p.event_values.copy()
            active = np.arange(p.event_values.shape[1])[None,:] < p.event_lengths[:,None]
            for spec in dynamic:
                if (spec["index"] < 8) == (name == "LABS"):
                    p.event_values[:,:,spec["index"]][active] = spec["replacement"]
        output[name] = extract(study,bundle,"G",None,np.arange(len(cohort.y)),prepared=p)
    return output


def mask_fold(study,bundle,cohort,raw,head):
    g,a,c = (raw[k] for k in ("G","A","C"))
    mask = cohort.mask
    result,present = {},{}
    for s,changed in structured_masks(study,bundle,cohort).items():
        for model in ("G","G+A","G+C"):
            present[model,s] = mask.copy()  # 실제 모형에 들어간 표준화 상태 (대체값·LOCF 포함).
        p = torch.sigmoid(torch.from_numpy(changed)).numpy().astype(float)
        p[~mask] = np.nan
        result["G",s] = p
        for m,z,h in (("G+A",a,bundle.models["G+A"]),("G+C",c,head)):
            result[m,s] = probabilities(changed,z,mask,h,study.device)
    for m,z,fused,h in (("A",a,"G+A",bundle.models["G+A"]),("C",c,"G+C",head)):
        changes,usage = text_masks(study,bundle,cohort,m,z)
        for source,changed in changes.items():
            # C가 추가된 뒤 토큰 경계가 달라질 수 있어 출처 유무도 모델별로 검증한다.
            present[m,source] = usage[source]
            result[m,source] = probabilities(g,changed,mask,None,study.device)
            if source in TEXT:
                present[fused,source] = usage[source]
                result[fused,source] = probabilities(g,changed,mask,h,study.device)
    return result,present
