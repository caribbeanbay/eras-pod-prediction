"""GRU 정형 경로와 간호일지 Transformer 경로를 분리한 순수 모델.

파일·DB·저장 모델·네트워크를 읽지 않는다. BERT는 호출자가 제공한다.
정형 학습은 v1 event GRU를 그대로 사용하고, 텍스트 Transformer는 정형
값을 입력으로 사용하지 않는다. 두 융합층은 동결된 경로의 출력/표현을
받는 작은 모듈이며, 경로 학습이나 데이터 분할은 호출자의 책임이다.
"""
from __future__ import annotations

from typing import Mapping

import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from p3_stage3_gru_klue_model import Stage3GRUKLUEModel, Stage3ModelConfig
from p3_stage3_transformer_model import Stage3PODTransformer, Stage3TransformerConfig


class StructuredGRUWrapper(nn.Module):
    """v1 정형 전용 모델을 보존하고 POD 시점의 과거 상태만 전달한다.

    ``forward``는 기존 사건별 logit [B,T]이다. ``extract_features``는
    [B,7] logit, [B,7,GRU+static] 표현과 [B,7] 관측 availability를 반환한다.
    최초 관측 전 logit은 NaN이며, 표현은 GRU=0과 static 표현이다.
    forward 학습의 사건 요구조건/패딩/손실 조건은 v1에서 바뀌지 않는다.
    """

    days = 7

    def __init__(self, config: Stage3ModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or Stage3ModelConfig(ablation="structured_only")
        if self.config.ablation != "structured_only":
            raise ValueError("STRUCTURED_ONLY_CONFIG_REQUIRED")
        self.base = Stage3GRUKLUEModel(self.config)
        self.feature_dim = self.config.gru_hidden + self.config.static_hidden_2

    def forward(
        self, static: Tensor, dynamic: Tensor, lengths: Tensor,
        input_ids: Tensor | None = None, attention_mask: Tensor | None = None,
        availability: Tensor | None = None,
    ) -> Tensor:
        return self.base(static, dynamic, lengths, input_ids, attention_mask, availability)

    def extract_features(
        self, static: Tensor, dynamic: Tensor, lengths: Tensor,
        event_pod_indices: Tensor,
    ) -> dict[str, Tensor]:
        # v2의 사건 순서/패딩 검사만 재사용한다. 실제 GRU는 v1 모델이다.
        active = Stage3PODTransformer._validate_structured(
            self, static, dynamic, lengths, event_pod_indices,
        )
        sequence = dynamic.new_zeros((*dynamic.shape[:2], self.config.gru_hidden))
        nonempty = (lengths > 0).nonzero(as_tuple=False).flatten()
        if nonempty.numel():
            packed = pack_padded_sequence(
                dynamic.index_select(0, nonempty),
                lengths.index_select(0, nonempty).detach().cpu(),
                batch_first=True, enforce_sorted=False,
            )
            packed_sequence, _ = self.base.gru(packed)
            states, _ = pad_packed_sequence(
                packed_sequence, batch_first=True, total_length=dynamic.shape[1],
            )
            sequence = sequence.index_copy(0, nonempty, states)
        day = torch.arange(self.days, device=dynamic.device)
        history = active[:, None, :] & (event_pod_indices[:, None, :] <= day[None, :, None])
        last = history.sum(dim=-1) - 1
        available = last >= 0
        state = sequence.gather(
            1, last.clamp_min(0)[..., None].expand(-1, -1, self.config.gru_hidden),
        ).masked_fill(~available[..., None], 0.0)
        static_state = self.base.static_encoder(static)[:, None, :].expand(-1, self.days, -1)
        features = torch.cat((state, static_state), dim=-1)
        logits = self.base.head(features).squeeze(-1).masked_fill(~available, float("nan"))
        return {"logits": logits, "features": features, "availability": available}


class NursingOnlyTransformer(Stage3PODTransformer):
    """간호일지만 처리하는 BERT + POD causal Transformer.

    v2와 같은 전체 chunk 인코딩/attention pooling/부분 동결/checkpoint를
    재사용한다. 정형 경로 관련 모듈은 제거한다. 동일 배치 인터페이스를
    위한 정형 tensor 인수의 모양과 장치만 검사하며 값·사건 길이·POD 값은
    예측에 사용하지 않는다. ``availability``는 해당 POD까지 기록이 한 번
    이상 있었는지이고 ``daily_availability``는 해당 POD의 기록 유무다.
    기록이 전혀 없는 episode도 제외하지 않고 학습된 빈 토큰으로 예측한다.
    """

    def __init__(self, config: Stage3TransformerConfig, *, bert: nn.Module) -> None:
        if config.ablation != "structured_nursing_transformer":
            raise ValueError("NURSING_ENCODER_CONFIG_REQUIRED")
        super().__init__(config, bert=bert)
        for name in ("gru", "static_projection", "structured_projection", "structured_norm", "type_embedding"):
            delattr(self, name)
        self.causal_mask = torch.triu(torch.ones(self.days, self.days, dtype=torch.bool), diagonal=1)
        self.feature_dim = config.d_model

    def _validate_batch_shape(
        self, static: Tensor, dynamic: Tensor, lengths: Tensor, pods: Tensor,
    ) -> None:
        if static.ndim != 2 or static.shape[0] < 1 or static.shape[1] != self.config.static_features:
            raise ValueError("STATIC_SHAPE_INVALID")
        if (dynamic.ndim != 3 or dynamic.shape[0] != static.shape[0]
                or dynamic.shape[1] < 1 or dynamic.shape[2] != self.config.dynamic_features):
            raise ValueError("DYNAMIC_SHAPE_INVALID")
        if lengths.shape != (static.shape[0],) or pods.shape != dynamic.shape[:2]:
            raise ValueError("EVENT_BATCH_SHAPE_INVALID")
        if any(value.device != self.empty_query.device for value in (static, dynamic, lengths, pods)):
            raise ValueError("INPUT_DEVICE_MISMATCH")

    def encode_features(
        self, static: Tensor, dynamic: Tensor, lengths: Tensor,
        event_pod_indices: Tensor, text_batch: Mapping[str, Tensor] | None = None,
    ) -> dict[str, Tensor]:
        self._validate_batch_shape(static, dynamic, lengths, event_pod_indices)
        text = self._validate_text(text_batch, static.shape[0], self.empty_query.device)
        context = self._nursing_context(text, static.shape[0], self.empty_query.dtype)
        daily = text["availability"].bool()
        pod = self.pod_embedding(torch.arange(self.days, device=self.empty_query.device))[None, :, :]
        tokens = context + pod + self.presence_embedding(daily.long())
        features = self.transformer(tokens, mask=self.causal_mask)
        return {
            "logits": self.head(features).squeeze(-1),
            "features": features,
            "availability": daily.long().cumsum(dim=1) > 0,
            "daily_availability": daily,
        }

    def forward(
        self, static: Tensor, dynamic: Tensor, lengths: Tensor,
        event_pod_indices: Tensor, text_batch: Mapping[str, Tensor] | None = None,
    ) -> Tensor:
        return self.encode_features(static, dynamic, lengths, event_pod_indices, text_batch)["logits"]


class LogisticFusion(nn.Module):
    """동결된 두 경로의 raw logit에 대한 로지스틱 회귀.

    입력 마지막 축은 [GRU logit, nursing logit]이다. 결측 처리는 호출자가
    Train에서 정한 동일 규칙으로 수행해야 하며 NaN을 묵시적으로 대체하지
    않는다. 환자/일자 축 사이에는 어떤 연산도 수행하지 않는다.
    """

    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(2, 1)

    def forward(self, base_logits: Tensor) -> Tensor:
        if base_logits.ndim < 2 or base_logits.shape[-1] != 2:
            raise ValueError("BASE_LOGIT_SHAPE_INVALID")
        if not base_logits.is_floating_point() or not bool(torch.isfinite(base_logits).all()):
            raise ValueError("BASE_LOGITS_NOT_FINITE")
        return self.linear(base_logits).squeeze(-1)


class GatedFusion(nn.Module):
    """동결된 정형/텍스트 표현을 POD별 작은 게이트로 결합한다.

    특징은 각각 [...,structured_dim], [...,text_dim], base logits 및
    availability는 [...,2]이다. 가용한 base logit은 유한해야 한다.
    관측 전 NaN logit만 availability=False에서 0(중립 logit)으로 대체한다.
    관측 전 정형 표현의 static 정보와 텍스트 빈 토큰 표현은 유지한다.
    base 학습을 막기 위해 호출자가 no_grad 추출/동결한 특징을 제공한다.
    """

    def __init__(
        self, structured_dim: int, text_dim: int, hidden_dim: int = 32,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        if any(type(v) is not int or v < 1 for v in (structured_dim, text_dim, hidden_dim)):
            raise ValueError("FUSION_DIMENSION_INVALID")
        if not 0 <= dropout < 1:
            raise ValueError("DROPOUT_INVALID")
        self.structured_dim, self.text_dim = structured_dim, text_dim
        self.structured_projection = nn.Sequential(nn.Linear(structured_dim, hidden_dim), nn.GELU())
        self.text_projection = nn.Sequential(nn.Linear(text_dim, hidden_dim), nn.GELU())
        self.gate = nn.Linear(hidden_dim * 2 + 4, hidden_dim)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim + 4, hidden_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self, structured_features: Tensor, text_features: Tensor,
        base_logits: Tensor, availability: Tensor,
    ) -> Tensor:
        if structured_features.ndim < 2 or structured_features.shape[-1] != self.structured_dim:
            raise ValueError("STRUCTURED_FUSION_SHAPE_INVALID")
        shape = structured_features.shape[:-1]
        if text_features.shape != (*shape, self.text_dim):
            raise ValueError("TEXT_FUSION_SHAPE_INVALID")
        if base_logits.shape != (*shape, 2) or availability.shape != (*shape, 2):
            raise ValueError("FUSION_INPUT_SHAPE_INVALID")
        if any(value.device != structured_features.device for value in (text_features, base_logits, availability)):
            raise ValueError("INPUT_DEVICE_MISMATCH")
        if not bool(((availability == 0) | (availability == 1)).all()):
            raise ValueError("AVAILABILITY_INVALID")
        if any(not value.is_floating_point() or not bool(torch.isfinite(value).all())
               for value in (structured_features, text_features)):
            raise ValueError("FUSION_FEATURES_NOT_FINITE")
        if not base_logits.is_floating_point() or bool((availability.bool() & ~torch.isfinite(base_logits)).any()):
            raise ValueError("AVAILABLE_BASE_LOGITS_NOT_FINITE")
        logits = torch.where(availability.bool(), base_logits, torch.zeros_like(base_logits))
        observed = availability.to(dtype=structured_features.dtype)
        structured = self.structured_projection(structured_features)
        text = self.text_projection(text_features)
        extras = torch.cat((logits, observed), dim=-1)
        gate = torch.sigmoid(self.gate(torch.cat((structured, text, extras), dim=-1)))
        mixed = gate * structured + (1.0 - gate) * text
        return self.head(torch.cat((mixed, extras), dim=-1)).squeeze(-1)
