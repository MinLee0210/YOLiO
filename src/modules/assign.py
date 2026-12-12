"""Task-aligned assignment (TAL) for the 1-D event head.

Port of TOOD/YOLOv8: score each frame by s^alpha * u^beta, keep the top-k and
weight the box terms by the renormalised metric. Differences from 2-D TAL are in
docs/NOTES.md.
"""

from typing import Dict, Optional

import torch

EPS = 1e-6
# Presence is floored before the power so that a run of exact zeros still ranks
# its frames by IoU instead of returning an arbitrary top-k. Ultralytics uses the
# raw sigmoid; the floor only changes the degenerate case.
_SCORE_FLOOR = 1e-3


@torch.no_grad()
def task_aligned_assign(
    presence: torch.Tensor,
    dist: torch.Tensor,
    boundaries: Dict[str, torch.Tensor],
    valid: torch.Tensor,
    fps: float,
    topk: int = 10,
    alpha: float = 0.5,
    beta: float = 6.0,
    anchor_mask: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """Soft target (B, T, V) in [0, 1]; unselected frames are exactly 0.

    `anchor_mask` (B, T, V) removes frames that carry no box supervision
    (padding, caption-only clips, window edges) before the top-k.
    Returns `assign` (the target) and `fg` (assign > 0).
    """
    if topk < 1:
        raise ValueError(f"topk must be >= 1, got {topk}")
    B, T, V = boundaries["onset"].shape
    device = boundaries["onset"].device
    assign = torch.zeros(B, T, V, device=device, dtype=torch.float32)

    pres = presence.detach().float().clamp_min(_SCORE_FLOOR)
    secs = dist.detach().float()
    centres = (torch.arange(T, device=device, dtype=torch.float32) + 0.5) / fps
    clip_seconds = T / fps

    # One event starts at every onset frame; `seg_len` gives its length in frames.
    # Unmasked onsets: an event starting inside the ignored edge still has
    # interior anchors to supervise.
    onsets = boundaries.get("onset_raw", boundaries["onset"])
    for b, s, v in onsets.nonzero(as_tuple=False).tolist():
        if valid[b, v] <= 0:
            continue
        length = int(boundaries["seg_len"][b, s, v].item())
        if length <= 0:
            continue
        e = min(s + length, T)

        # Candidate anchors: frames inside the event, i.e. TAL's `mask_in_gts`.
        c = centres[s:e]
        pred_on = (c - secs[b, s:e, v, 0]).clamp_min(0.0)
        pred_off = (c + secs[b, s:e, v, 1]).clamp_max(clip_seconds)
        gt_on, gt_off = s / fps, e / fps
        inter = (
            torch.minimum(pred_off, torch.tensor(gt_off, device=device))
            - torch.maximum(pred_on, torch.tensor(gt_on, device=device))
        ).clamp_min(0.0)
        union = (pred_off - pred_on) + (gt_off - gt_on) - inter
        u = inter / union.clamp_min(EPS)

        metric = pres[b, s:e, v].pow(alpha) * u.pow(beta)
        allowed = metric.numel()
        if anchor_mask is not None:
            usable = anchor_mask[b, s:e, v] > 0
            allowed = int(usable.sum())
            if not allowed:
                continue
            metric = metric.masked_fill(~usable, -1.0)
        n = min(topk, allowed)
        top_metric, top_idx = metric.topk(n)

        # Per-event renormalisation: the best anchor's target equals u_max.
        norm = top_metric * u[top_idx].max() / top_metric.max().clamp_min(EPS)
        assign[b, s + top_idx, v] = norm

    return {"assign": assign, "fg": assign > 0}
