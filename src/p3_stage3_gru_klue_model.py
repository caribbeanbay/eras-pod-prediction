"""Stage2 사건 GRU에 KLUE-BERT 텍스트 분기를 결합하는 순수 모델 정의.

모듈 import는 자료/가중치를 읽거나 네트워크에 접속하지 않는다. 공개 사전학습
가중치 로드는 연구자가 ``load_klue_encoder``를 명시적으로 호출할 때만 수행한다.
입력의 T축은 기존 Stage2의 실제 구조화 관측 사건 순서다. 각 사건의 텍스트는
호출자가 해당 시점까지 이용 가능한 기록만으로 준비해야 한다. POD 이동이나
사건 사이의 새 Transformer는 추가하지 않는다.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


ABLATION_CHANNELS = {
    "structured_only": (),
    "structured_clinical": (0,),
    "structured_nursing": (1,),
    "structured_clinical_nursing": (0, 1),
}


@dataclass(frozen=True)
class Stage3ModelConfig:
    """정형 분기 기본값은 동결된 Stage2 모델과 같다."""

    ablation: str = "structured_clinical_nursing"
    static_features: int = 33
    dynamic_features: int = 13
    static_hidden_1: int = 64
    static_hidden_2: int = 32
    gru_hidden: int = 64
    gru_layers: int = 2
    fusion_hidden: int = 64
    dropout: float = 0.3
    text_projection: int = 64
    freeze_embeddings: bool = True
    freeze_lower_layers: int = 8
    encoder_batch_size: int = 16

    def __post_init__(self) -> None:
        if self.ablation not in ABLATION_CHANNELS:
            raise ValueError("UNKNOWN_ABLATION")
        positive = (
            self.static_features, self.dynamic_features, self.static_hidden_1,
            self.static_hidden_2, self.gru_hidden, self.gru_layers,
            self.fusion_hidden, self.text_projection, self.encoder_batch_size,
        )
        if any(type(value) is not int or value < 1 for value in positive):
            raise ValueError("MODEL_DIMENSION_INVALID")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("DROPOUT_INVALID")
        if type(self.freeze_lower_layers) is not int or self.freeze_lower_layers < 0:
            raise ValueError("FREEZE_LAYER_COUNT_INVALID")


def load_klue_encoder(
    model_name_or_path: str = "klue/bert-base",
    *,
    revision: str | None = None,
    local_files_only: bool = True,
    local_model: bool = False,
) -> nn.Module:
    """연구자 실행용 사전학습 인코더 로더. 환자 자료는 인수로 받지 않는다.

    Hugging Face 모델명은 klue/bert-base로 제한하고 이동하는 main/tag 대신
    40자리 commit revision을 요구한다. 로컬 모델은 명시적으로 지정해야 하며
    네트워크 대체 다운로드를 하지 않는다. 이 함수는 자동 호출되지 않는다.
    """
    if not isinstance(model_name_or_path, str) or not model_name_or_path.strip():
        raise ValueError("PRETRAINED_SOURCE_INVALID")
    if not local_model:
        if model_name_or_path != "klue/bert-base":
            raise ValueError("PRETRAINED_MODEL_NOT_KLUE_BERT")
        if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-fA-F]{40}", revision):
            raise ValueError("IMMUTABLE_PRETRAINED_REVISION_REQUIRED")
    from transformers import AutoModel  # 공개 가중치 로드는 이 명시적 호출 안에서만 한다.

    return AutoModel.from_pretrained(
        model_name_or_path,
        revision=revision,
        local_files_only=True if local_model else local_files_only,
        trust_remote_code=False,
        add_pooling_layer=False,
    )


class Stage3GRUKLUEModel(nn.Module):
    """정형 사건 GRU + 사건 시점별 공유 BERT CLS 결합 모델.

    ``bert``는 Hugging Face BertModel 또는 같은 최소 API를 가진 합성 대역이다.
    공유 인코더의 임상기록/간호일지 출력은 별도 projection으로 변환한다.
    텍스트가 없는 분기는 정확한 0 벡터와 0 availability를 사용한다.
    패딩 사건은 BERT/GRU 업데이트에서 제외하고 최종 logit을 0으로 반환한다.
    실제 학습 손실 및 지표에서도 호출자가 lengths로 패딩을 제외해야 한다.
    """

    def __init__(self, config: Stage3ModelConfig, *, bert: nn.Module | None = None) -> None:
        super().__init__()
        self.config = config
        self.channels = ABLATION_CHANNELS[config.ablation]
        self.static_encoder = nn.Sequential(
            nn.Linear(config.static_features, config.static_hidden_1),
            nn.ReLU(), nn.Dropout(config.dropout),
            nn.Linear(config.static_hidden_1, config.static_hidden_2), nn.ReLU(),
        )
        self.gru = nn.GRU(
            input_size=config.dynamic_features, hidden_size=config.gru_hidden,
            num_layers=config.gru_layers,
            dropout=config.dropout if config.gru_layers > 1 else 0.0,
            batch_first=True,
        )
        self.bert: nn.Module | None = None
        self.text_projections = nn.ModuleList()
        self._frozen_modules: list[nn.Module] = []
        if self.channels:
            if bert is None:
                raise ValueError("TEXT_ENCODER_REQUIRED")
            hidden_size = getattr(getattr(bert, "config", None), "hidden_size", None)
            layers = getattr(getattr(bert, "encoder", None), "layer", None)
            embeddings = getattr(bert, "embeddings", None)
            if not isinstance(hidden_size, int) or hidden_size < 1:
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
            # CLS는 last_hidden_state에서 얻으므로 pooler를 학습하지 않는다.
            pooler = getattr(bert, "pooler", None)
            if isinstance(pooler, nn.Module):
                self._freeze(pooler)
            self.text_projections.extend(
                nn.Sequential(nn.Linear(hidden_size, config.text_projection), nn.ReLU())
                for _ in self.channels
            )
        self.head = nn.Sequential(
            nn.Linear(
                config.gru_hidden + config.static_hidden_2
                + len(self.channels) * (config.text_projection + 1),
                config.fusion_hidden,
            ),
            nn.ReLU(), nn.Dropout(config.dropout), nn.Linear(config.fusion_hidden, 1),
        )

    def _freeze(self, module: nn.Module) -> None:
        module.requires_grad_(False)
        module.eval()
        self._frozen_modules.append(module)

    def train(self, mode: bool = True) -> "Stage3GRUKLUEModel":
        super().train(mode)
        # requires_grad=False만으로는 dropout이 꺼지지 않는다.
        for module in self._frozen_modules:
            module.eval()
        return self

    def _validate_structured(self, static: Tensor, dynamic: Tensor, lengths: Tensor) -> Tensor:
        if static.ndim != 2 or static.shape[1] != self.config.static_features:
            raise ValueError("STATIC_SHAPE_INVALID")
        if dynamic.ndim != 3 or dynamic.shape[2] != self.config.dynamic_features:
            raise ValueError("DYNAMIC_SHAPE_INVALID")
        if dynamic.shape[0] != static.shape[0] or static.shape[0] < 1 or dynamic.shape[1] < 1:
            raise ValueError("BATCH_SHAPE_INVALID")
        if lengths.shape != (static.shape[0],) or lengths.dtype not in (torch.int32, torch.int64):
            raise ValueError("EVENT_LENGTH_SHAPE_INVALID")
        if not bool(((lengths >= 1) & (lengths <= dynamic.shape[1])).all()):
            raise ValueError("ACTIVE_EVENT_LENGTH_REQUIRED")
        if static.device != dynamic.device or lengths.device != dynamic.device:
            raise ValueError("INPUT_DEVICE_MISMATCH")
        if not static.is_floating_point() or not dynamic.is_floating_point():
            raise ValueError("STRUCTURED_DTYPE_INVALID")
        if not bool(torch.isfinite(static).all()) or not bool(torch.isfinite(dynamic).all()):
            raise ValueError("STRUCTURED_VALUES_NOT_FINITE")
        return torch.arange(dynamic.shape[1], device=dynamic.device)[None, :] < lengths[:, None]

    def _text_features(
        self, event_mask: Tensor, input_ids: Tensor | None,
        attention_mask: Tensor | None, availability: Tensor | None,
        output_dtype: torch.dtype,
    ) -> list[Tensor]:
        if input_ids is None or attention_mask is None or availability is None:
            raise ValueError("TEXT_INPUT_REQUIRED")
        if (input_ids.ndim != 4 or input_ids.shape[:2] != event_mask.shape
                or input_ids.shape[2] != 2 or input_ids.shape[3] < 1
                or attention_mask.shape != input_ids.shape
                or availability.shape != (*event_mask.shape, 2)):
            raise ValueError("TEXT_SHAPE_INVALID")
        if input_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("TOKEN_DTYPE_INVALID")
        if any(value.device != event_mask.device for value in (input_ids, attention_mask, availability)):
            raise ValueError("TEXT_DEVICE_MISMATCH")
        if not bool(((attention_mask == 0) | (attention_mask == 1)).all()):
            raise ValueError("ATTENTION_MASK_INVALID")
        if not bool(((availability == 0) | (availability == 1)).all()):
            raise ValueError("AVAILABILITY_INVALID")
        channel_index = list(self.channels)
        ids = input_ids[:, :, channel_index, :]
        attention = attention_mask[:, :, channel_index, :]
        present = availability[:, :, channel_index].bool() & event_mask[:, :, None]
        if bool((present & ~attention.bool().any(dim=-1)).any()):
            raise ValueError("AVAILABLE_TEXT_HAS_NO_TOKENS")
        if bool((present & ~attention[:, :, :, 0].bool()).any()):
            raise ValueError("CLS_TOKEN_NOT_ATTENDED")
        positions = present.reshape(-1).nonzero(as_tuple=False).flatten()
        flat_ids = ids.reshape(-1, ids.shape[-1])
        flat_attention = attention.reshape(-1, attention.shape[-1])
        # 인코더 호출 전에 없는 문장/패딩 사건을 제거한다.
        encoded = torch.zeros(
            (flat_ids.shape[0], self.bert_hidden_size), device=ids.device, dtype=output_dtype,
        )
        pieces: list[Tensor] = []
        if len(positions):
            assert self.bert is not None
            for selected in positions.split(self.config.encoder_batch_size):
                output: Any = self.bert(
                    input_ids=flat_ids.index_select(0, selected),
                    attention_mask=flat_attention.index_select(0, selected),
                    return_dict=True,
                )
                cls = output.last_hidden_state[:, 0, :]
                if cls.shape != (len(selected), self.bert_hidden_size):
                    raise ValueError("BERT_OUTPUT_SHAPE_INVALID")
                pieces.append(cls.to(dtype=output_dtype))
            encoded = encoded.index_copy(0, positions, torch.cat(pieces, dim=0))
        encoded = encoded.reshape(*event_mask.shape, len(self.channels), self.bert_hidden_size)
        features: list[Tensor] = []
        for slot, projection in enumerate(self.text_projections):
            projected = projection(encoded[:, :, slot, :])
            mask = present[:, :, slot, None]
            features.append(torch.where(mask, projected, torch.zeros_like(projected)))
            features.append(mask.to(dtype=output_dtype))
        return features

    def forward(
        self, static: Tensor, dynamic: Tensor, lengths: Tensor,
        input_ids: Tensor | None = None, attention_mask: Tensor | None = None,
        availability: Tensor | None = None,
    ) -> Tensor:
        event_mask = self._validate_structured(static, dynamic, lengths)
        static_encoded = self.static_encoder(static)
        packed = pack_padded_sequence(
            dynamic, lengths.detach().cpu(), batch_first=True, enforce_sorted=False,
        )
        packed_sequence, _ = self.gru(packed)
        sequence, _ = pad_packed_sequence(
            packed_sequence, batch_first=True, total_length=dynamic.shape[1],
        )
        joined = [sequence, static_encoded[:, None, :].expand(-1, dynamic.shape[1], -1)]
        if self.channels:
            joined.extend(self._text_features(event_mask, input_ids, attention_mask, availability, sequence.dtype))
        logits = self.head(torch.cat(joined, dim=-1)).squeeze(-1)
        return logits.masked_fill(~event_mask, 0.0)
