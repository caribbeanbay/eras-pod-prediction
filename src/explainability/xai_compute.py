"""고정 모델의 입력 그룹 가림 민감도. 파일/DB/모델/네트워크 IO 없음.

이 분석은 SHAP/Integrated Gradients가 아니다. delta = 원래 실패확률 -
가림 후 실패확률이며, additive 기여나 인과 효과로 해석하지 않는다.
청크 제거는 나머지 청크의 원래 위치를 유지하는 representation ablation이다.
정형 POD 값은 해당 update event에서 사용한 누적 상태(LOCF 포함)이다.
"""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Mapping


MODEL_NAMES = ("structured_gru", "nursing_transformer", "late_logistic")


class XAIComputeError(ValueError):
    """환자값을 포함하지 않는 고정 오류 코드만 사용한다."""


def _require(condition, code):
    if not condition:
        raise XAIComputeError(code)


def _precision_context(precision, device):
    import torch
    _require(precision in ("float32", "bfloat16"), "XAI_PRECISION_INVALID")
    if precision == "bfloat16":
        _require(device.type == "cuda", "XAI_BFLOAT16_REQUIRES_CUDA")
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


@dataclass(repr=False)
class NursingCache:
    text: Mapping[str, Any]
    features: Any
    scores: Any
    native_logits: Any
    model_identity: int
    text_identity: int
    common_identity: tuple

    def __repr__(self):
        return "NursingCache(contents=HIDDEN)"


def cache_nursing_chunks(model, common, text_batch, *, precision="float32"):
    """원래 nursing forward 1회에서 BERT CLS를 캡처한다. 출력 변경 없음."""
    import torch
    _require(not model.training, "XAI_MODEL_MUST_BE_EVAL")
    text = model._validate_text(text_batch, common[0].shape[0], model.empty_query.device)
    captured = []

    def capture(_module, _args, output):
        _require(hasattr(output, "last_hidden_state"), "XAI_BERT_OUTPUT_INVALID")
        captured.append(output.last_hidden_state[:, 0, :].detach().clone())

    hook = model.bert.register_forward_hook(capture)
    try:
        with torch.no_grad(), _precision_context(precision, model.empty_query.device):
            native = model.encode_features(*common, text_batch=text)["logits"].detach()
    finally:
        hook.remove()
    count = text["input_ids"].shape[0]
    if count:
        _require(bool(captured), "XAI_BERT_CACHE_EMPTY")
        cls = torch.cat(captured, dim=0).to(dtype=model.empty_query.dtype)
        _require(cls.shape == (count, model.bert_hidden_size), "XAI_BERT_CACHE_SHAPE_INVALID")
        with torch.no_grad(), _precision_context(precision, model.empty_query.device):
            features = model.text_projection(cls)
            features = features + model._chunk_positions(text["chunk_index"], features.dtype)
            scores = model.chunk_score(features).squeeze(-1)
    else:
        features = model.empty_query.new_empty((0, model.config.d_model))
        scores = model.empty_query.new_empty((0,))
    # 토큰 내용은 가림 계산에 필요 없으므로 캐시에 저장하지 않는다.
    layout = {name: text[name] for name in
              ("episode_index", "pod_index", "chunk_index", "availability")}
    return NursingCache(layout, features.detach(), scores.detach(), native,
                        id(model), id(text_batch), tuple(map(id, common)))


def nursing_logits_cached(model, cache, *, keep=None, precision="float32"):
    """기존 pooling/causal Transformer 재사용. 남은 chunk 위치는 유지한다."""
    import torch
    _require(not model.training, "XAI_MODEL_MUST_BE_EVAL")
    _require(cache.model_identity == id(model), "XAI_CACHE_MODEL_MISMATCH")
    device = model.empty_query.device
    count = cache.features.shape[0]
    if keep is None:
        keep = torch.ones(count, device=device, dtype=torch.bool)
    else:
        keep = keep.to(device=device)
        _require(keep.dtype == torch.bool and keep.shape == (count,), "XAI_KEEP_MASK_INVALID")
    batch = cache.text["availability"].shape[0]
    with torch.no_grad(), _precision_context(precision, device):
        pooled = model.empty_query[None, :].expand(batch * model.days, -1)
        daily = torch.zeros((batch, model.days), device=device, dtype=torch.bool)
        if bool(keep.any()):
            episodes = cache.text["episode_index"][keep]
            pods = cache.text["pod_index"][keep]
            features, scores = cache.features[keep], cache.scores[keep]
            groups = episodes * model.days + pods
            keys, representations = [], []
            for key in groups.unique(sorted=True):
                chosen = groups == key
                weights = scores[chosen].softmax(dim=0)
                representations.append((features[chosen] * weights[:, None]).sum(dim=0))
                keys.append(key)
            pooled = pooled.index_copy(0, torch.stack(keys).long(), torch.stack(representations))
            daily[episodes, pods] = True
        context = pooled.reshape(batch, model.days, model.config.d_model)
        pod = model.pod_embedding(torch.arange(model.days, device=device))[None, :, :]
        tokens = context + pod + model.presence_embedding(daily.long())
        output = model.transformer(tokens, mask=model.causal_mask)
        return model.head(output).squeeze(-1)


def truncate_structured(static, dynamic, lengths, pods, target_pod, *, episode_in_batch=0):
    """POD 이후 update event를 제거하되 원래 event 값/순서는 보존한다."""
    import torch
    _require(type(target_pod) is int and 0 <= target_pod <= 6, "XAI_TARGET_POD_INVALID")
    _require(static.ndim == 2 and dynamic.shape[0] == static.shape[0]
             and type(episode_in_batch) is int and 0 <= episode_in_batch < static.shape[0],
             "XAI_EPISODE_INDEX_INVALID")
    active = torch.arange(dynamic.shape[1], device=dynamic.device)[None, :] < lengths[:, None]
    retained = active.clone()
    retained[episode_in_batch] &= pods[episode_in_batch] <= target_pod
    new_lengths = lengths.clone()
    new_lengths[episode_in_batch] = retained[episode_in_batch].sum()
    new_dynamic = dynamic.clone()
    new_dynamic[episode_in_batch].masked_fill_(~retained[episode_in_batch, :, None], 0)
    new_pods = pods.clone()
    new_pods[episode_in_batch].masked_fill_(~retained[episode_in_batch], -1)
    return static, new_dynamic, new_lengths, new_pods


def _probabilities(structured_logit, nursing_logit, fusion):
    import torch
    z = torch.stack((structured_logit.float(), nursing_logit.float())).reshape(1, 2)
    _require(bool(torch.isfinite(z).all()), "XAI_TARGET_UNAVAILABLE")
    with torch.no_grad():
        p = torch.sigmoid(z[0])
        fused = torch.sigmoid(fusion(z).reshape(()))
    return {"structured_gru": float(p[0].cpu()),
            "nursing_transformer": float(p[1].cpu()),
            "late_logistic": float(fused.cpu())}


def _close(left, right, *, atol, code):
    import torch
    _require(bool(torch.allclose(left.float(), right.float(), atol=atol, rtol=0,
                                equal_nan=True)), code)


def explain_episode(*, structured, nursing, fusion, static, dynamic, lengths, pods,
                    text_batch, target_pod, static_interventions=(),
                    dynamic_interventions=(), precision="float32", atol=1e-5,
                    episode_in_batch=0, nursing_cache=None):
    """단일 fold/episode 결과를 메모리에 반환한다. 원문/토큰/환자키 반환 없음.

    static_interventions: {name, indices:[...], replacement:[...]}
    dynamic_interventions: {name, index, replacement}; 각 update POD 상태에 적용.
    원 Test의 text batch 순서/크기를 그대로 유지하고 episode_in_batch 행만
    변형한다. nursing_cache는 동일 원배치의 cache_nursing_chunks 반환값이다.
    앙상블 호출자는 동일 intervention의 signed delta를 5개 fold 평균한 뒤
    절댓값/집계를 계산한다. fold별 절댓값 평균은 다른 분석 대상이다.
    """
    import torch
    _require(all(not m.training for m in (structured, nursing, fusion)),
             "XAI_MODEL_MUST_BE_EVAL")
    _require(0 < atol <= 0.01, "XAI_TOLERANCE_INVALID")
    row_index = episode_in_batch
    common = (static, dynamic, lengths, pods)
    truncated = truncate_structured(*common, target_pod, episode_in_batch=row_index)
    with torch.no_grad():
        full_structured = structured.extract_features(*common)["logits"]
        truncated_structured = structured.extract_features(*truncated)["logits"]
    _close(full_structured[row_index, target_pod], truncated_structured[row_index, target_pod],
           atol=atol, code="XAI_STRUCTURED_FUTURE_CUTOFF_MISMATCH")
    _require(bool(torch.isfinite(full_structured[row_index, target_pod]).all()),
             "XAI_TARGET_UNAVAILABLE")
    cache = (cache_nursing_chunks(nursing, common, text_batch, precision=precision)
             if nursing_cache is None else nursing_cache)
    _require(isinstance(cache, NursingCache)
             and cache.text["availability"].shape[0] == static.shape[0]
             and cache.text_identity == id(text_batch)
             and cache.common_identity == tuple(map(id, common)),
             "XAI_CACHE_BATCH_MISMATCH")
    cached_full = nursing_logits_cached(nursing, cache, precision=precision)
    _close(cache.native_logits, cached_full, atol=atol, code="XAI_CACHE_REPRODUCTION_MISMATCH")
    target_rows = cache.text["episode_index"] == row_index
    history_target = target_rows & (cache.text["pod_index"] <= target_pod)
    keep_history = ~target_rows | history_target
    nursing_current = nursing_logits_cached(nursing, cache, keep=keep_history, precision=precision)
    _close(cache.native_logits[row_index, target_pod], nursing_current[row_index, target_pod],
           atol=atol, code="XAI_TEXT_FUTURE_CUTOFF_MISMATCH")
    z_structured = truncated_structured[row_index, target_pod]
    z_nursing = nursing_current[row_index, target_pod]
    original = _probabilities(z_structured, z_nursing, fusion)
    interventions, effects = [], []

    def add(kind, name, altered_structured=z_structured, altered_nursing=z_nursing,
            *, source_pod=-1, chunk_index=-1, has_input=True):
        altered = _probabilities(altered_structured, altered_nursing, fusion)
        delta = {key: original[key] - altered[key] for key in MODEL_NAMES}
        interventions.append({"kind": kind, "name": name, "source_pod": source_pod,
                              "chunk_index": chunk_index, "has_input": has_input,
                              "delta": delta})
        effects.append({"kind": kind, "feature": name, "source_pod": source_pod,
                        "chunk_index": chunk_index, "has_input": has_input,
                        "delta": [delta[key] for key in MODEL_NAMES]})

    all_static = truncated[0].clone()
    occupied = set()
    for spec in static_interventions:
        indices, replacement = spec["indices"], spec["replacement"]
        _require(len(indices) > 0 and len(indices) == len(replacement)
                 and len(set(indices)) == len(indices)
                 and all(type(i) is int and 0 <= i < static.shape[1] for i in indices)
                 and not occupied.intersection(indices), "XAI_STATIC_INTERVENTION_INVALID")
        occupied.update(indices)
        values = torch.as_tensor(replacement, device=static.device, dtype=static.dtype)
        _require(bool(torch.isfinite(values).all()), "XAI_STATIC_REFERENCE_NONFINITE")
        changed = truncated[0].clone()
        changed[row_index, indices] = values
        all_static[row_index, indices] = values
        with torch.no_grad():
            logit = structured.extract_features(changed, *truncated[1:])["logits"][row_index, target_pod]
        add("static", str(spec["name"]), altered_structured=logit)

    active = torch.zeros_like(pods, dtype=torch.bool)
    active[row_index] = torch.arange(dynamic.shape[1], device=dynamic.device) < truncated[2][row_index]
    all_dynamic = truncated[1].clone()
    occupied_dynamic = set()
    for spec in dynamic_interventions:
        col = spec["index"]
        _require(type(col) is int and 0 <= col < dynamic.shape[2]
                 and col not in occupied_dynamic, "XAI_DYNAMIC_INTERVENTION_INVALID")
        occupied_dynamic.add(col)
        replacement = float(spec["replacement"])
        _require(bool(torch.isfinite(torch.tensor(replacement))), "XAI_DYNAMIC_REFERENCE_NONFINITE")
        all_dynamic[:, :, col][active] = replacement
        for source_pod in range(target_pod + 1):
            chosen = active & (truncated[3] == source_pod)
            present = bool(chosen.any())
            if present:
                changed = truncated[1].clone()
                changed[:, :, col][chosen] = replacement
                with torch.no_grad():
                    logit = structured.extract_features(truncated[0], changed, *truncated[2:])["logits"][row_index, target_pod]
            else:
                logit = z_structured
            add("dynamic", str(spec["name"]), altered_structured=logit,
                source_pod=source_pod, has_input=present)
    with torch.no_grad():
        reference_logit = structured.extract_features(all_static, all_dynamic, *truncated[2:])["logits"][row_index, target_pod]
    add("structured_all", "all_analyzed_structured_inputs", altered_structured=reference_logit,
        has_input=bool(static_interventions or dynamic_interventions))

    for row in history_target.nonzero(as_tuple=False).flatten().tolist():
        keep = keep_history.clone()
        keep[row] = False
        changed = nursing_logits_cached(nursing, cache, keep=keep, precision=precision)[row_index, target_pod]
        add("text_chunk", "chunk", altered_nursing=changed,
            source_pod=int(cache.text["pod_index"][row]),
            chunk_index=int(cache.text["chunk_index"][row]))
    for source_pod in range(target_pod + 1):
        removed = history_target & (cache.text["pod_index"] == source_pod)
        keep = keep_history & ~removed
        if bool(removed.any()):
            changed = nursing_logits_cached(nursing, cache, keep=keep, precision=precision)[row_index, target_pod]
        else:
            changed = z_nursing
        add("text_day", "daily_text", altered_nursing=changed, source_pod=source_pod,
            has_input=bool(removed.any()))
    empty = ~target_rows
    changed = nursing_logits_cached(nursing, cache, keep=empty, precision=precision)[row_index, target_pod]
    add("text_all", "all_available_text", altered_nursing=changed,
        has_input=bool(history_target.any()))
    return {"probabilities": original, "interventions": interventions,
            "base": [original[key] for key in MODEL_NAMES], "effects": effects,
            "checks": {"cache_reproduction": True, "structured_future_cutoff": True,
                       "text_future_cutoff": True},
            "chunk_count": int(history_target.sum().item())}
