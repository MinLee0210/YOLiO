"""Temporal neck layers for cached audio features."""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import YOLIOConfig


def run_gru(
    gru: nn.GRU, frames: torch.Tensor, lengths: Optional[torch.Tensor]
) -> torch.Tensor:
    time = frames.shape[1]
    if lengths is not None and int(lengths.min()) < time:
        packed = nn.utils.rnn.pack_padded_sequence(
            frames, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        packed, _ = gru(packed)
        output, _ = nn.utils.rnn.pad_packed_sequence(
            packed, batch_first=True, total_length=time
        )
        return output
    output, _ = gru(frames)
    return output


class RotaryAttentionBlock(nn.Module):
    """Pre-norm attention and a GELU feed-forward layer with expansion 1."""

    HEADS = 4
    HEAD_DIM = 16
    ROTARY_BASE = 10_000

    def __init__(self, cfg: YOLIOConfig):
        super().__init__()
        width = self.HEADS * self.HEAD_DIM
        self.attn_norm = nn.LayerNorm(cfg.d_model)
        self.qkv = nn.Linear(cfg.d_model, 3 * width)
        self.attn_out = nn.Linear(width, cfg.d_model)
        self.ff_norm = nn.LayerNorm(cfg.d_model)
        self.feed_forward = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_model, cfg.d_model),
        )
        self.dropout = nn.Dropout(cfg.dropout)

    def _rotary(
        self, query: torch.Tensor, key: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        positions = torch.arange(
            query.shape[-2], device=query.device, dtype=torch.float32
        )
        frequency = self.ROTARY_BASE ** (
            -torch.arange(0, self.HEAD_DIM, 2, device=query.device, dtype=torch.float32)
            / self.HEAD_DIM
        )
        angles = positions[:, None] * frequency
        cos, sin = angles.cos().to(query.dtype), angles.sin().to(query.dtype)

        def rotate(projected: torch.Tensor) -> torch.Tensor:
            first, second = projected.chunk(2, dim=-1)
            return torch.cat(
                (first * cos - second * sin, second * cos + first * sin), dim=-1
            )

        return rotate(query), rotate(key)

    def forward(
        self, frames: torch.Tensor, key_mask: Optional[torch.Tensor]
    ) -> torch.Tensor:
        batch, time, _ = frames.shape
        qkv = self.qkv(self.attn_norm(frames))
        qkv = qkv.reshape(batch, time, 3, self.HEADS, self.HEAD_DIM)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        query, key = self._rotary(query, key)
        attended = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=key_mask,
            dropout_p=self.dropout.p if self.training else 0.0,
        )
        attended = attended.transpose(1, 2).reshape(batch, time, -1)
        frames = frames + self.dropout(self.attn_out(attended))
        return frames + self.dropout(self.feed_forward(self.ff_norm(frames)))


class AttentionNeck(nn.Module):
    def __init__(self, cfg: YOLIOConfig):
        super().__init__()
        self.gru = None
        if cfg.neck == "hybrid":
            self.gru = nn.GRU(
                cfg.d_model, cfg.d_model // 2, batch_first=True, bidirectional=True
            )
        self.blocks = nn.ModuleList(
            RotaryAttentionBlock(cfg)
            for _ in range(cfg.neck_layers - int(self.gru is not None))
        )

    def forward(
        self, frames: torch.Tensor, valid: Optional[torch.Tensor]
    ) -> torch.Tensor:
        if self.gru is not None:
            lengths = valid.sum(1).clamp_min(1) if valid is not None else None
            frames = run_gru(self.gru, frames, lengths)
        key_mask = None
        if valid is not None:
            frames = frames.masked_fill(~valid.unsqueeze(-1), 0)
            # Give fully padded clips one zero input for SDPA backends that
            # cannot handle a row with no keys.
            first = torch.arange(valid.shape[1], device=valid.device) == 0
            usable_keys = valid | (first & ~valid.any(dim=1, keepdim=True))
            key_mask = usable_keys[:, None, None, :]
        for block in self.blocks:
            frames = block(frames, key_mask)
        return frames
