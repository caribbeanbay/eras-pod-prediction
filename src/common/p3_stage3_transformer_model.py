"""POD별 간호일지와 정형 사건을 결합하는 인과적 Transformer 모델.

이 모듈의 import/생성은 파일, DB, 공개 가중치 및 네트워크에 접근하지 않는다.
BERT는 호출자가 명시적으로 제공한다. 길이가 긴 하루 기록은 모든 chunk를
인코딩하고 학습 가능한 attention으로 모은다. chunk를 잘라 버리거나 제한하지
않는다. GRU는 정형 관측 사건의 요약 역할이며 최종 시계열 추론은 Transformer가
수행한다. 예측 시점은 POD 종료 시점이며 미래 POD의 입력을 볼 수 없다.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping

import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.checkpoint import checkpoint

from p3_stage3_gru_klue_model import load_klue_encoder  # 공개 로더 재사용, 자동 호출 없음


@dataclass(frozen=True)
class Stage3TransformerConfig:
    ablation: str = "structured_nursing_transformer"
    static_features: int = 33
    dynamic_features: int = 13
    gru_hidden: int = 64
    gru_layers: int = 2
    d_model: int = 128
    nhead: int = 4
    transformer_layers: int = 2
    dim_feedforward: int = 256
    dropout: float = 0.3
    freeze_embeddings: bool = True
    freeze_lower_layers: int = 8
    encoder_batch_size: int = 16
    bert_checkpointing: bool = True

    def __post_init__(self) -> None:
        if self.ablation not in {"structured_nursing_transformer", "structured_transformer"}:
            raise ValueError("UNKNOWN_ABLATION")
        dimensions = (
            self.static_features, self.dynamic_features, self.gru_hidden,
            self.gru_layers, self.d_model, self.nhead, self.transformer_layers,
            self.dim_feedforward, self.encoder_batch_size,
        )
        if any(type(x) is not int or x < 1 for x in dimensions):
            raise ValueError("MODEL_DIMENSION_INVALID")
        if self.d_model % self.nhead:
            raise ValueError("TRANSFORMER_HEAD_DIMENSION_INVALID")
        if not 0 <= self.dropout < 1:
            raise ValueError("DROPOUT_INVALID")
        if type(self.freeze_lower_layers) is not int or self.freeze_lower_layers < 0:
            raise ValueError("FREEZE_LAYER_COUNT_INVALID")


class Stage3PODTransformer(nn.Module):
    """각 POD의 nursing/query 토큰에서 ERAS 실패 logit [B,7]을 출력한다.

    ``dynamic``은 POD 그리드가 아니라 실제 관측 사건 순서 [B,T,D]다.
    ``event_pod_indices``는 같은 모양 [B,T]의 비감소 POD이며 패딩은 -1이다.
    ``text_batch``는 모든 하루 chunk를 담은 평탄 텐서 사전이다. 키는
    input_ids[C,L], attention_mask[C,L], episode_index[C], pod_index[C],
    chunk_index[C], availability[B,7]이다. episode_index는 현재 배치 내 순번이다.
    각 하루의 chunk_index는 0부터 누락/중복 없이 시작한다. C=0도 허용한다.
    text_batch는 CPU에 유지해도 된다. 긴 token 텐서는 BERT microbatch만
    모델 장치로 옮기고 작은 인덱스/availability만 전체 이동한다.
    """

    days = 7

    def __init__(self, config: Stage3TransformerConfig, *, bert: nn.Module | None = None):
        super().__init__()
        self.config = config
        self.uses_nursing = config.ablation == "structured_nursing_transformer"
        self.gru = nn.GRU(
            config.dynamic_features, config.gru_hidden, num_layers=config.gru_layers,
            dropout=config.dropout if config.gru_layers > 1 else 0.0, batch_first=True,
        )
        self.static_projection = nn.Sequential(
            nn.Linear(config.static_features, config.d_model), nn.GELU(),
        )
        self.structured_projection = nn.Linear(config.gru_hidden, config.d_model)
        self.structured_norm = nn.LayerNorm(config.d_model)
        self.pod_embedding = nn.Embedding(self.days, config.d_model)
        self.type_embedding = nn.Embedding(2, config.d_model)
        self.presence_embedding = nn.Embedding(2, config.d_model)
        self.empty_query = nn.Parameter(torch.zeros(config.d_model))
        self.bert = None
        self._frozen_modules: list[nn.Module] = []
        if self.uses_nursing:
            if bert is None:
                raise ValueError("TEXT_ENCODER_REQUIRED")
            hidden_size = getattr(getattr(bert, "config", None), "hidden_size", None)
            layers = getattr(getattr(bert, "encoder", None), "layer", None)
            embeddings = getattr(bert, "embeddings", None)
            if type(hidden_size) is not int or hidden_size < 1:
                raise ValueError("BERT_HIDDEN_SIZE_INVALID")
            if layers is None or config.freeze_lower_layers > len(layers):
                raise ValueError("BERT_LAYER_LAYOUT_INVALID")
            if config.freeze_embeddings and not isinstance(embeddings, nn.Module):
                raise ValueError("BERT_EMBEDDING_LAYOUT_INVALID")
            self.bert = bert
            self.bert_hidden_size = hidden_size
            if config.freeze_embeddings:
                self._freeze(embeddings)
            for layer in layers[:config.freeze_lower_layers]:
                self._freeze(layer)
            pooler = getattr(bert, "pooler", None)
            if isinstance(pooler, nn.Module):
                self._freeze(pooler)
            self.text_projection = nn.Linear(hidden_size, config.d_model)
            self.chunk_score = nn.Sequential(
                nn.Linear(config.d_model, config.d_model), nn.Tanh(),
                nn.Linear(config.d_model, 1, bias=False),
            )
        layer = nn.TransformerEncoderLayer(
            d_model=config.d_model, nhead=config.nhead,
            dim_feedforward=config.dim_feedforward, dropout=config.dropout,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            layer, num_layers=config.transformer_layers,
            norm=nn.LayerNorm(config.d_model), enable_nested_tensor=False,
        )
        # TransformerEncoder는 층을 복제하므로 층별 가중치를 따로 초기화한다.
        for block in self.transformer.layers:
            for parameter in block.parameters():
                if parameter.ndim > 1:
                    nn.init.xavier_uniform_(parameter)
        self.head = nn.Linear(config.d_model, 1)
        self.register_buffer(
            "causal_mask", torch.triu(torch.ones(self.days * 2, self.days * 2, dtype=torch.bool), diagonal=1),
            persistent=False,
        )

    def _freeze(self, module: nn.Module) -> None:
        module.requires_grad_(False)
        module.eval()
        self._frozen_modules.append(module)

    def train(self, mode: bool = True) -> "Stage3PODTransformer":
        super().train(mode)
        for module in self._frozen_modules:
            module.eval()
        return self

    def _validate_structured(self, static: Tensor, dynamic: Tensor, lengths: Tensor, pods: Tensor) -> Tensor:
        if static.ndim != 2 or static.shape[1] != self.config.static_features or static.shape[0] < 1:
            raise ValueError("STATIC_SHAPE_INVALID")
        if (dynamic.ndim != 3 or dynamic.shape[0] != static.shape[0]
                or dynamic.shape[1] < 1 or dynamic.shape[2] != self.config.dynamic_features):
            raise ValueError("DYNAMIC_SHAPE_INVALID")
        if lengths.shape != (static.shape[0],) or lengths.dtype not in (torch.int32, torch.int64):
            raise ValueError("EVENT_LENGTH_SHAPE_INVALID")
        if pods.shape != dynamic.shape[:2] or pods.dtype not in (torch.int32, torch.int64):
            raise ValueError("EVENT_POD_SHAPE_INVALID")
        if any(x.device != static.device for x in (dynamic, lengths, pods)):
            raise ValueError("INPUT_DEVICE_MISMATCH")
        if not static.is_floating_point() or not dynamic.is_floating_point():
            raise ValueError("STRUCTURED_DTYPE_INVALID")
        if not bool(torch.isfinite(static).all()) or not bool(torch.isfinite(dynamic).all()):
            raise ValueError("STRUCTURED_VALUES_NOT_FINITE")
        if not bool(((lengths >= 0) & (lengths <= dynamic.shape[1])).all()):
            raise ValueError("EVENT_LENGTH_INVALID")
        active = torch.arange(dynamic.shape[1], device=static.device)[None, :] < lengths[:, None]
        if bool((active & ((pods < 0) | (pods >= self.days))).any()) or bool((~active & (pods != -1)).any()):
            raise ValueError("EVENT_POD_VALUE_INVALID")
        if bool((active[:, 1:] & (pods[:, 1:] < pods[:, :-1])).any()):
            raise ValueError("EVENT_POD_ORDER_INVALID")
        return active

    def _structured_context(self, dynamic: Tensor, lengths: Tensor, pods: Tensor, active: Tensor) -> Tensor:
        """관측 없는 날에는 GRU를 호출하지 않고 마지막 과거 상태를 전달한다."""
        sequence = dynamic.new_zeros((dynamic.shape[0], dynamic.shape[1], self.config.gru_hidden))
        nonempty = (lengths > 0).nonzero(as_tuple=False).flatten()
        if nonempty.numel():
            packed = pack_padded_sequence(
                dynamic.index_select(0, nonempty), lengths.index_select(0, nonempty).detach().cpu(),
                batch_first=True, enforce_sorted=False,
            )
            packed_sequence, _ = self.gru(packed)
            states, _ = pad_packed_sequence(packed_sequence, batch_first=True, total_length=dynamic.shape[1])
            sequence = sequence.index_copy(0, nonempty, states)
        day = torch.arange(self.days, device=dynamic.device)
        history = active[:, None, :] & (pods[:, None, :] <= day[None, :, None])
        last_index = history.sum(dim=-1) - 1
        context = sequence.gather(1, last_index.clamp_min(0)[..., None].expand(-1, -1, self.config.gru_hidden))
        return context.masked_fill((last_index < 0)[..., None], 0.0)

    def _validate_text(self, text: Mapping[str, Tensor] | None, batch_size: int, device: torch.device) -> Mapping[str, Tensor]:
        names = ("input_ids", "attention_mask", "episode_index", "pod_index", "chunk_index", "availability")
        if text is None or any(name not in text or not isinstance(text[name], Tensor) for name in names):
            raise ValueError("TEXT_INPUT_REQUIRED")
        text = dict(text)
        for name in ("episode_index", "pod_index", "chunk_index", "availability"):
            text[name] = text[name].to(device=device)
        ids, mask, episode, pod, chunk, availability = (text[n] for n in names)
        if ids.ndim != 2 or ids.shape[1] < 1 or mask.shape != ids.shape:
            raise ValueError("TEXT_SHAPE_INVALID")
        if any(x.shape != (ids.shape[0],) for x in (episode, pod, chunk)) or availability.shape != (batch_size, self.days):
            raise ValueError("CHUNK_LAYOUT_INVALID")
        if any(x.dtype not in (torch.int32, torch.int64) for x in (ids, episode, pod, chunk)):
            raise ValueError("TEXT_INDEX_DTYPE_INVALID")
        if ids.device != mask.device or ids.device not in (torch.device("cpu"), device):
            raise ValueError("TEXT_DEVICE_MISMATCH")
        if bool((ids < 0).any()):
            raise ValueError("TOKEN_VALUE_INVALID")
        if not bool(((mask == 0) | (mask == 1)).all()) or not bool(mask[:, 0].bool().all()):
            raise ValueError("ATTENTION_MASK_INVALID")
        if not bool(((availability == 0) | (availability == 1)).all()):
            raise ValueError("AVAILABILITY_INVALID")
        if bool(((episode < 0) | (episode >= batch_size) | (pod < 0) | (pod >= self.days) | (chunk < 0)).any()):
            raise ValueError("CHUNK_INDEX_INVALID")
        represented = torch.zeros((batch_size, self.days), device=device, dtype=torch.bool)
        if ids.shape[0]:
            represented[episode, pod] = True
            group = episode * self.days + pod
            for key in group.unique():
                indices = chunk[group == key].sort().values
                if not torch.equal(indices, torch.arange(len(indices), device=device, dtype=indices.dtype)):
                    raise ValueError("CHUNK_SEQUENCE_INCOMPLETE_OR_DUPLICATED")
        if not torch.equal(represented, availability.bool()):
            raise ValueError("TEXT_AVAILABILITY_MISMATCH")
        max_positions = getattr(getattr(self.bert, "config", None), "max_position_embeddings", None)
        if type(max_positions) is int and ids.shape[1] > max_positions:
            raise ValueError("BERT_CHUNK_LENGTH_EXCEEDS_POSITION_LIMIT")
        return text

    def _chunk_positions(self, index: Tensor, dtype: torch.dtype) -> Tensor:
        """길이에 상한을 두지 않는 chunk 순서 표현."""
        dimensions = torch.arange(0, self.config.d_model, 2, device=index.device, dtype=torch.float32)
        angle = index.float()[:, None] * torch.exp(dimensions * (-math.log(10000.0) / self.config.d_model))[None, :]
        encoded = torch.zeros((index.numel(), self.config.d_model), device=index.device, dtype=torch.float32)
        encoded[:, 0::2] = angle.sin()
        encoded[:, 1::2] = angle[:, :encoded[:, 1::2].shape[1]].cos()
        return encoded.to(dtype=dtype)

    def _encode_bert(self, ids: Tensor, attention: Tensor, device_anchor: Tensor) -> Tensor:
        assert self.bert is not None
        # checkpoint에는 CPU token slice를 유지하고 계산할 microbatch만 전송한다.
        # device_anchor는 checkpoint가 실제 계산 장치의 dropout RNG도 보존하게 한다.
        output = self.bert(
            input_ids=ids.to(device=device_anchor.device, non_blocking=True),
            attention_mask=attention.to(device=device_anchor.device, non_blocking=True),
            return_dict=True,
        )
        result = output.last_hidden_state[:, 0, :]
        if result.shape != (len(ids), self.bert_hidden_size):
            raise ValueError("BERT_OUTPUT_SHAPE_INVALID")
        return result

    def _nursing_context(self, text: Mapping[str, Tensor], batch_size: int, dtype: torch.dtype) -> Tensor:
        ids, attention = text["input_ids"], text["attention_mask"]
        pooled = self.empty_query.to(dtype=dtype)[None, :].expand(batch_size * self.days, -1)
        if ids.shape[0]:
            pieces = []
            for start in range(0, len(ids), self.config.encoder_batch_size):
                end = start + self.config.encoder_batch_size
                arguments = (ids[start:end], attention[start:end], self.empty_query)
                if self.config.bert_checkpointing and self.training and torch.is_grad_enabled():
                    encoded = checkpoint(self._encode_bert, *arguments, use_reentrant=False)
                else:
                    encoded = self._encode_bert(*arguments)
                pieces.append(encoded.to(dtype=dtype))
            features = self.text_projection(torch.cat(pieces, dim=0))
            features = features + self._chunk_positions(text["chunk_index"], features.dtype)
            scores = self.chunk_score(features).squeeze(-1)
            groups = text["episode_index"] * self.days + text["pod_index"]
            keys, representations = [], []
            for key in groups.unique(sorted=True):
                chosen = groups == key
                weights = scores[chosen].softmax(dim=0)
                representations.append((features[chosen] * weights[:, None]).sum(dim=0))
                keys.append(key)
            pooled = pooled.index_copy(0, torch.stack(keys).long(), torch.stack(representations))
        return pooled.reshape(batch_size, self.days, self.config.d_model)

    def forward(
        self, static: Tensor, dynamic: Tensor, lengths: Tensor,
        event_pod_indices: Tensor, text_batch: Mapping[str, Tensor] | None = None,
    ) -> Tensor:
        active = self._validate_structured(static, dynamic, lengths, event_pod_indices)
        context = self._structured_context(dynamic, lengths, event_pod_indices, active)
        structured = self.structured_norm(
            self.structured_projection(context) + self.static_projection(static)[:, None, :],
        )
        if self.uses_nursing:
            text = self._validate_text(text_batch, static.shape[0], static.device)
            nursing = self._nursing_context(text, static.shape[0], structured.dtype)
            presence = text["availability"].long()
        else:
            nursing = self.empty_query[None, None, :].expand(static.shape[0], self.days, -1)
            presence = torch.zeros((static.shape[0], self.days), device=static.device, dtype=torch.long)
        pod = self.pod_embedding(torch.arange(self.days, device=static.device))[None, :, :]
        structured = structured + pod + self.type_embedding.weight[0]
        nursing = nursing + pod + self.type_embedding.weight[1] + self.presence_embedding(presence)
        tokens = torch.stack([structured, nursing], dim=2).flatten(1, 2)
        transformed = self.transformer(tokens, mask=self.causal_mask)
        return self.head(transformed[:, 1::2, :]).squeeze(-1)
