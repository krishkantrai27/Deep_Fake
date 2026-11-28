"""Phase 6: Temporal BiLSTM + Learned Attention Pooling hybrid deepfake detector.

Architecture pipeline:
    input (B, T, 4, H, W)
    -> per-frame 4-ch Xception backbone (shared weights)  -> (B, T, D)
    -> 2-layer BiLSTM (hidden=256 per direction, D_out=512) -> (B, T, 512)
    -> learned temporal attention pooling                  -> (B, 512)
    -> Dropout(0.4)
    -> Linear(512, 1)                                      -> (B, 1) logit

T defaults to 16 on GPU, 4 on CPU.
The 4-channel input is RGB (3 ch) + FFT high-pass frequency map (1 ch),
re-using the Phase 5 `create_4channel_model` backbone.
"""

from __future__ import annotations

import os
from typing import Optional

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
T_GPU: int = 16          # sequence length on GPU
T_CPU: int = 4           # sequence length on CPU
BILSTM_HIDDEN: int = 256  # hidden units per direction -> 512 total
BILSTM_LAYERS: int = 2
DROPOUT_RATE: float = 0.4
IN_CHANNELS: int = 4      # RGB (3) + FFT (1)


# ---------------------------------------------------------------------------
# Temporal attention pool (learned scalar energy over time steps)
# ---------------------------------------------------------------------------
class TemporalAttentionPool(nn.Module):
    """Additive self-attention pooling over the time dimension.

    Computes a scalar energy e_t = tanh(Wx_t) · u for each frame t,
    softmaxes across T, and returns the weighted sum.

    Input : (B, T, D)
    Output: (B, D) + attention weights (B, T)
    """

    def __init__(self, embed_dim: int) -> None:
        super().__init__()
        self.projection = nn.Linear(embed_dim, embed_dim)
        self.query = nn.Linear(embed_dim, 1, bias=False)

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (B, T, D)
        energy = self.query(torch.tanh(self.projection(x)))  # (B, T, 1)
        weights = torch.softmax(energy, dim=1)                # (B, T, 1)
        pooled = (x * weights).sum(dim=1)                     # (B, D)
        return pooled, weights.squeeze(-1)                    # (B, D), (B, T)


# ---------------------------------------------------------------------------
# HybridModel
# ---------------------------------------------------------------------------
class HybridModel(nn.Module):
    """Temporal BiLSTM + attention deepfake detector over frame sequences.

    Parameters
    ----------
    backbone_dim:
        Feature dimension output by the per-frame CNN backbone (default 2048
        for Xception global-avg-pool before the head).
    bilstm_hidden:
        Hidden units *per direction* in the BiLSTM (default 256).
    bilstm_layers:
        Number of stacked BiLSTM layers (default 2).
    dropout:
        Dropout applied before the final linear layer (default 0.4).
    pretrained:
        Whether to load ImageNet pretrained weights for the backbone.
    """

    def __init__(
        self,
        backbone_dim: int = 2048,
        bilstm_hidden: int = BILSTM_HIDDEN,
        bilstm_layers: int = BILSTM_LAYERS,
        dropout: float = DROPOUT_RATE,
        pretrained: bool = False,
    ) -> None:
        super().__init__()

        # -- Per-frame 4-channel backbone (Phase 5 architecture) --------
        # Import here to avoid circular top-level issues
        from models.xception_model import create_4channel_model

        _full_xception = create_4channel_model(
            pretrained=pretrained, num_classes=1
        )
        # Strip the final FC head; keep everything up to global avg-pool.
        # timm's legacy_xception exposes .global_pool and .fc / .head
        if hasattr(_full_xception, "fc"):
            _full_xception.fc = nn.Identity()
        elif hasattr(_full_xception, "head"):
            _full_xception.head = nn.Identity()
        # Also strip the classifier (timm legacy_xception uses .fc)
        self.backbone = _full_xception
        self.backbone_dim = backbone_dim

        # -- Temporal BiLSTM -----------------------------------------------
        bilstm_out_dim = bilstm_hidden * 2  # bidirectional
        self.bilstm = nn.LSTM(
            input_size=backbone_dim,
            hidden_size=bilstm_hidden,
            num_layers=bilstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if bilstm_layers > 1 else 0.0,
        )

        # -- Temporal attention pooling ------------------------------------
        self.attention_pool = TemporalAttentionPool(embed_dim=bilstm_out_dim)

        # -- Classification head -------------------------------------------
        self.dropout = nn.Dropout(p=dropout)
        self.classifier = nn.Linear(bilstm_out_dim, 1)

        self._init_lstm_weights()

    # ------------------------------------------------------------------
    def _init_lstm_weights(self) -> None:
        """Orthogonal init for recurrent weights, Xavier uniform for input weights."""
        for name, param in self.bilstm.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(param.data)
            elif "weight_hh" in name:
                nn.init.orthogonal_(param.data)
            elif "bias" in name:
                nn.init.zeros_(param.data)
                # Set forget-gate bias to 1 (helps gradient flow)
                n = param.size(0)
                param.data[n // 4 : n // 2].fill_(1.0)

    # ------------------------------------------------------------------
    def _extract_frame_features(self, x: torch.Tensor) -> torch.Tensor:
        """Run backbone on a single batch of frames.

        Args:
            x: (B, 4, H, W)

        Returns:
            (B, backbone_dim) feature vectors.
        """
        feats = self.backbone(x)
        # backbone output may be (B, D) or (B, D, 1, 1) depending on timm version
        if feats.dim() == 4:
            feats = feats.flatten(start_dim=1)
        elif feats.dim() == 2 and feats.size(1) != self.backbone_dim:
            # safety: take what we get
            pass
        return feats  # (B, D)

    # ------------------------------------------------------------------
    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            x: (B, T, 4, H, W) sequence of 4-channel frames.

        Returns:
            logits: (B, 1) raw logits.
            attn_weights: (B, T) attention weights that sum to 1 along dim=1.
        """
        B, T, C, H, W = x.shape

        # -- Per-frame backbone (shared weights, loop over T) --------------
        # Reshape to (B*T, C, H, W), run backbone, reshape back
        x_flat = x.view(B * T, C, H, W)                   # (B*T, 4, H, W)
        feats_flat = self._extract_frame_features(x_flat)  # (B*T, D)
        feats = feats_flat.view(B, T, -1)                  # (B, T, D)

        # Update backbone_dim in case it differed from constructor arg
        actual_dim = feats.size(-1)

        # -- Temporal BiLSTM -----------------------------------------------
        lstm_out, _ = self.bilstm(feats)  # (B, T, 2*hidden)

        # -- Learned temporal attention pooling ----------------------------
        pooled, attn_weights = self.attention_pool(lstm_out)  # (B, 2*H), (B, T)

        # -- Classification head -------------------------------------------
        dropped = self.dropout(pooled)      # (B, 2*H)
        logits = self.classifier(dropped)   # (B, 1)

        return logits, attn_weights


# ---------------------------------------------------------------------------
# Factory helpers
# ---------------------------------------------------------------------------
def create_hybrid_model(
    pretrained: bool = False,
    backbone_dim: int = 2048,
    bilstm_hidden: int = BILSTM_HIDDEN,
    bilstm_layers: int = BILSTM_LAYERS,
    dropout: float = DROPOUT_RATE,
) -> HybridModel:
    """Convenience factory for HybridModel."""
    return HybridModel(
        backbone_dim=backbone_dim,
        bilstm_hidden=bilstm_hidden,
        bilstm_layers=bilstm_layers,
        dropout=dropout,
        pretrained=pretrained,
    )


def default_sequence_length(device: Optional[torch.device] = None) -> int:
    """Return T=16 for GPU, T=4 for CPU (or when device is None / CPU)."""
    if device is None:
        return T_CPU
    if device.type == "cuda":
        return T_GPU
    return T_CPU


__all__ = [
    "HybridModel",
    "TemporalAttentionPool",
    "T_CPU",
    "T_GPU",
    "BILSTM_HIDDEN",
    "BILSTM_LAYERS",
    "DROPOUT_RATE",
    "IN_CHANNELS",
    "create_hybrid_model",
    "default_sequence_length",
]
