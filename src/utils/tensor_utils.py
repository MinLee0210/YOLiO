"""Generic tensor helpers shared by the model, losses and pipelines."""

from typing import Optional

import torch
import torch.nn.functional as F


def masked_mean(
    x: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    dim: Optional[int] = None,
) -> torch.Tensor:
    """Mean of `x` with a 0/1 `mask`, reduced over `dim` (all axes if None).

    When `dim` is given, `mask` may be one axis shorter than `x` (a frame mask)
    or the same shape (an element mask).
    """
    if mask is None:
        return x.mean(dim=dim)
    m = mask.to(x.dtype)
    if dim is None:
        return (x * m).sum() / m.sum().clamp_min(1.0)
    if m.ndim == x.ndim - 1:
        m = m.unsqueeze(-1)  # (..., T) -> (..., T, 1): one value per frame
    return (x * m).sum(dim=dim) / m.sum(dim=dim).clamp_min(1.0)


def align_time(x: torch.Tensor, t: int) -> torch.Tensor:
    """Nearest-neighbour resample (B, T', ...) -> (B, t, ...)."""
    if x.shape[1] == t:
        return x
    idx = torch.linspace(0, x.shape[1] - 1, t, device=x.device).round().long()
    return x[:, idx]


def align_frame_valid(
    frame_valid: Optional[torch.Tensor],
    feat_mask: Optional[torch.Tensor],
    t_out: int,
) -> Optional[torch.Tensor]:
    """Build the (B, t_out) frame-supervision mask for a model forward.

    `frame_valid` comes from the collator as (B, T_targets): 1 for clips with
    timed labels, 0 for caption-only clips. `feat_mask` is (B, T_feat) and
    removes padded frames. Both are resampled to the model's output grid.
    A legacy (B,) vector is expanded over time for backward compatibility.
    """
    if frame_valid is None and feat_mask is None:
        return None
    if frame_valid is None:
        assert feat_mask is not None
        base = torch.ones(
            feat_mask.shape[0], t_out, device=feat_mask.device, dtype=torch.float32
        )
    elif frame_valid.ndim == 1:
        base = frame_valid.float().unsqueeze(-1).expand(-1, t_out)
    elif frame_valid.ndim == 2:
        base = align_time(frame_valid.float().unsqueeze(-1), t_out).squeeze(-1)
    else:
        raise ValueError(
            f"frame_valid must be (B,) or (B,T), got {tuple(frame_valid.shape)}"
        )
    if feat_mask is not None:
        mask = align_time(feat_mask.float().unsqueeze(-1), t_out).squeeze(-1)
        base = base * mask
    return base


def resample_time(x: torch.Tensor, t_out: int, causal: bool = False) -> torch.Tensor:
    """Resample along time: (B, T_in, D) -> (B, t_out, D).

    causal=True forward-fills (floor index) so output t never reads a future
    feature frame; otherwise linear interpolation.
    """
    t_in = x.shape[1]
    if t_in == t_out:
        return x
    if causal:
        if t_out <= 1:
            return x[:, :1]
        # Map output time to its source time by rate, then floor: never a
        # future feature frame.
        idx = torch.arange(t_out, device=x.device, dtype=torch.float64)
        idx = torch.floor(idx * t_in / t_out).long()
        return x[:, idx.clamp(max=t_in - 1)]
    return F.interpolate(
        x.transpose(1, 2), size=t_out, mode="linear", align_corners=False
    ).transpose(1, 2)


def output_frames(t_feat: int, feat_fps: float, out_fps: float) -> int:
    """Number of output frames for `t_feat` feature frames."""
    if feat_fps == out_fps:
        return t_feat  # keeps a traced (ONNX) time axis dynamic
    return int(round(t_feat * out_fps / feat_fps))


def cosine(frames: torch.Tensor, queries: torch.Tensor) -> torch.Tensor:
    """frames (B, T, E), queries (V, E), both unnormalised -> (B, T, V)."""
    return torch.einsum(
        "bte,ve->btv", F.normalize(frames, dim=-1), F.normalize(queries, dim=-1)
    )


def prob_to_logit(p: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Probability -> logit with both sides clamped.

    Computed in float32: in float16, `1 - eps` rounds to 1 and the logit is inf.
    """
    p = p.float().clamp(eps, 1.0 - eps)
    return torch.log(p) - torch.log1p(-p)
