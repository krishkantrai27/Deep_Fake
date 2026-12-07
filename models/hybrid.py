"""Temporal BiLSTM and learned attention pooling hybrid deepfake detector."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

T_GPU: int = 16
T_CPU: int = 4
BILSTM_HIDDEN: int = 256
BILSTM_LAYERS: int = 2
DROPOUT_RATE: float = 0.4
IN_CHANNELS: int = 4


class TemporalAttentionPool(nn.Module):
    """Additive self-attention pooling over the temporal dimension."""

    def __init__(self, embed_dim: int) -> None:
        super().__init__()
        self.projection = nn.Linear(embed_dim, embed_dim)
        self.query = nn.Linear(embed_dim, 1, bias=False)

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        energy = self.query(torch.tanh(self.projection(x)))
        weights = torch.softmax(energy, dim=1)
        pooled = (x * weights).sum(dim=1)
        return pooled, weights.squeeze(-1)


class HybridModel(nn.Module):
    """Temporal BiLSTM + attention deepfake detector over 4-channel frame sequences."""

    def __init__(
        self,
        backbone_dim: int = 2048,
        bilstm_hidden: int = BILSTM_HIDDEN,
        bilstm_layers: int = BILSTM_LAYERS,
        dropout: float = DROPOUT_RATE,
        pretrained: bool = False,
        *,
        use_bilstm: bool = True,
        pooling: str = "attention",
    ) -> None:
        super().__init__()
        if pooling not in {"attention", "mean"}:
            raise ValueError(f"Unsupported pooling={pooling!r}; expected 'attention' or 'mean'")

        from models.xception_model import create_4channel_model

        full_xception = create_4channel_model(pretrained=pretrained, num_classes=1)
        if hasattr(full_xception, "fc"):
            full_xception.fc = nn.Identity()
        elif hasattr(full_xception, "head"):
            full_xception.head = nn.Identity()
        self.backbone = full_xception
        self.backbone_dim = backbone_dim
        self.use_bilstm = use_bilstm
        self.pooling = pooling

        if use_bilstm:
            temporal_dim = bilstm_hidden * 2
            self.bilstm: Optional[nn.LSTM] = nn.LSTM(
                input_size=backbone_dim,
                hidden_size=bilstm_hidden,
                num_layers=bilstm_layers,
                batch_first=True,
                bidirectional=True,
                dropout=dropout if bilstm_layers > 1 else 0.0,
            )
            self._init_lstm_weights()
        else:
            temporal_dim = backbone_dim
            self.bilstm = None

        self.attention_pool: Optional[TemporalAttentionPool] = (
            TemporalAttentionPool(embed_dim=temporal_dim)
            if pooling == "attention"
            else None
        )
        self.dropout = nn.Dropout(p=dropout)
        self.classifier = nn.Linear(temporal_dim, 1)

    def _init_lstm_weights(self) -> None:
        if self.bilstm is None:
            return
        for name, param in self.bilstm.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(param.data)
            elif "weight_hh" in name:
                nn.init.orthogonal_(param.data)
            elif "bias" in name:
                nn.init.zeros_(param.data)
                n = param.size(0)
                param.data[n // 4 : n // 2].fill_(1.0)

    def _extract_frame_features(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(x)
        if feats.dim() == 4:
            feats = feats.flatten(start_dim=1)
        return feats

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b_size, seq_t, channels, height, width = x.shape
        x_flat = x.view(b_size * seq_t, channels, height, width)
        feats = self._extract_frame_features(x_flat).view(b_size, seq_t, -1)

        seq_feats = self.bilstm(feats)[0] if self.bilstm is not None else feats

        if self.attention_pool is not None:
            pooled, attn_weights = self.attention_pool(seq_feats)
        else:
            pooled = seq_feats.mean(dim=1)
            attn_weights = torch.full(
                (b_size, seq_t),
                1.0 / max(seq_t, 1),
                device=seq_feats.device,
                dtype=seq_feats.dtype,
            )

        logits = self.classifier(self.dropout(pooled))
        return logits, attn_weights


def create_hybrid_model(
    pretrained: bool = False,
    backbone_dim: int = 2048,
    bilstm_hidden: int = BILSTM_HIDDEN,
    bilstm_layers: int = BILSTM_LAYERS,
    dropout: float = DROPOUT_RATE,
    *,
    use_bilstm: bool = True,
    pooling: str = "attention",
) -> HybridModel:
    """Create a temporal hybrid or ablation model over 4-channel frame sequences."""
    return HybridModel(
        backbone_dim=backbone_dim,
        bilstm_hidden=bilstm_hidden,
        bilstm_layers=bilstm_layers,
        dropout=dropout,
        pretrained=pretrained,
        use_bilstm=use_bilstm,
        pooling=pooling,
    )


def create_hybrid_no_bilstm_model(pretrained: bool = False) -> HybridModel:
    """Create 4-channel Xception + attention pooling ablation without BiLSTM."""
    return create_hybrid_model(pretrained=pretrained, use_bilstm=False, pooling="attention")


def create_hybrid_mean_pool_model(pretrained: bool = False) -> HybridModel:
    """Create 4-channel Xception + BiLSTM ablation with uniform mean pooling."""
    return create_hybrid_model(pretrained=pretrained, use_bilstm=True, pooling="mean")


def default_sequence_length(device: Optional[torch.device] = None) -> int:
    """Return T=16 for CUDA devices and T=4 for CPU fallback."""
    if device is None:
        return T_CPU
    if device.type == "cuda":
        return T_GPU
    return T_CPU


__all__ = [
    "BILSTM_HIDDEN",
    "BILSTM_LAYERS",
    "DROPOUT_RATE",
    "HybridModel",
    "IN_CHANNELS",
    "T_CPU",
    "T_GPU",
    "TemporalAttentionPool",
    "create_hybrid_mean_pool_model",
    "create_hybrid_model",
    "create_hybrid_no_bilstm_model",
    "default_sequence_length",
]
