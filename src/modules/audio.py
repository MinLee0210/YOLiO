"""Audio path: cached features -> frame embeddings at >= 25 fps, once per clip."""

from typing import Optional

import torch
import torch.nn as nn

from src.config import YOLIOConfig
from src.modules.neck import AttentionNeck, run_gru
from src.utils.tensor_utils import output_frames, resample_time


class AudioPath(nn.Module):
    def __init__(self, cfg: YOLIOConfig):
        super().__init__()
        if cfg.feat_dim <= 0:
            raise ValueError("YOLIOConfig.feat_dim must be set before building")
        self.cfg = cfg
        self.in_proj = nn.Sequential(
            nn.LayerNorm(cfg.feat_dim),
            nn.Linear(cfg.feat_dim, cfg.d_model),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )
        match cfg.neck:
            case "bigru":
                self.neck: Optional[nn.Module] = nn.GRU(
                    cfg.d_model,
                    cfg.d_model // 2,
                    num_layers=cfg.neck_layers,
                    batch_first=True,
                    bidirectional=True,
                    dropout=cfg.dropout if cfg.neck_layers > 1 else 0.0,
                )
            case "gru":
                # Causal neck: no future frames, so it can run streaming.
                self.neck = nn.GRU(
                    cfg.d_model,
                    cfg.d_model,
                    num_layers=cfg.neck_layers,
                    batch_first=True,
                    bidirectional=False,
                    dropout=cfg.dropout if cfg.neck_layers > 1 else 0.0,
                )
            case "transformer" | "hybrid":
                self.neck = AttentionNeck(cfg)
            case "none":
                self.neck = None
            case _:
                raise ValueError(f"unknown neck {cfg.neck!r}")
        self.lookahead_frames = int(round(cfg.lookahead_ms * cfg.out_fps / 1000.0))
        self.out_proj = nn.Linear(cfg.d_model, cfg.embed_dim)

    def forward(
        self, features: torch.Tensor, feat_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Frame embeddings (B, T_out, embed_dim), unnormalised.

        features (B, T_feat, feat_dim) at cfg.feat_fps; feat_mask (B, T_feat)
        1 = valid frame, followed by right padding.
        T_out = round(T_feat * out_fps / feat_fps).
        """
        if isinstance(self.neck, AttentionNeck):
            valid = feat_mask.bool() if feat_mask is not None else None
            if valid is not None:
                features = features.masked_fill(~valid.unsqueeze(-1), 0)
            frames, valid = self._attention_grid(self.in_proj(features), valid)
            return self.out_proj(self.neck(frames, valid))
        x = self.in_proj(features)
        lengths = None
        if feat_mask is not None:
            x = x * feat_mask.unsqueeze(-1).to(x.dtype)
            lengths = feat_mask.sum(1).long()  # (B,)
        t_in = x.shape[1]
        t_out = output_frames(t_in, self.cfg.feat_fps, self.cfg.out_fps)
        x = resample_time(x, t_out, causal=self.cfg.causal)
        if lengths is not None:
            # Scale valid lengths to the output grid; never exceed t_out.
            lengths = (lengths * t_out / max(t_in, 1)).round().clamp(1, t_out)
        if self.neck is not None:
            x = run_gru(self.neck, x, lengths)
        if self.lookahead_frames:
            # Output t = state after reading t + L, so a sweep over L measures the
            # PSDS/Eb-F1 recovered by a bounded delay.
            L = min(self.lookahead_frames, max(x.shape[1] - 1, 0))
            if L:
                x = torch.cat([x[:, L:], x[:, -1:].expand(-1, L, -1)], dim=1)
        return self.out_proj(x)

    def _attention_grid(
        self, frames: torch.Tensor, valid: Optional[torch.Tensor]
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        if self.cfg.feat_fps == self.cfg.out_fps:
            return frames, valid
        time = output_frames(frames.shape[1], self.cfg.feat_fps, self.cfg.out_fps)
        if valid is None:
            return resample_time(frames, time), None

        # Interpolate on each clip's own grid so the last valid frame is the
        # boundary, even when another clip sets the batch length.
        lengths = valid.sum(dim=1, keepdim=True)
        output_lengths = (lengths * self.cfg.out_fps / self.cfg.feat_fps).round().long()
        positions = torch.arange(time, device=frames.device)
        scale = lengths / output_lengths.clamp_min(1)
        source = ((positions + 0.5) * scale - 0.5).clamp_min(0)
        source = source.minimum((lengths - 1).clamp_min(0))
        left = source.long()
        right = (left + 1).minimum((lengths - 1).clamp_min(0))
        batch = torch.arange(frames.shape[0], device=frames.device)[:, None]
        weight = (source - left).unsqueeze(-1).to(frames.dtype)
        aligned = torch.lerp(frames[batch, left], frames[batch, right], weight)
        return aligned, positions < output_lengths
