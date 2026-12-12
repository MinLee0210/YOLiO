"""Losses: focal presence, OOL, IoU, DFL, quality, objectness, clip and wildcard.

`valid` (B, V) masks corpus-scoped negatives and ontology conflicts. Box
assignment is dense (default) or `tal` (see `assign.py`).
"""

from dataclasses import dataclass, field
from typing import Dict, Optional

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.modules.assign import task_aligned_assign

EPS = 1e-6

ASSIGNMENT_TYPES = ("dense", "tal")


@dataclass
class LossWeights:
    # "main" = the YOLO core (presence + IoU + DFL). "legacy" keeps the OOL and
    # quality auxiliaries and the clip/wildcard paths for the old event runs.
    mode: str = "main"
    presence: float = 1.0
    ool: float = 100.0  # lambda_ool in arXiv:2601.04178
    iou: float = 1.0
    dfl: float = 0.25
    # Quality is a ranking score, not a second presence loss. 0.25 keeps it
    # comparable to presence after the QFL modulation.
    quality: float = 0.25
    quality_qfl_beta: float = 2.0  # 0 = plain BCE on the IoU target
    # Class-agnostic proposal head.
    objectness: float = 1.0
    # Clip-level auxiliary path and learned wildcard rejection.
    clip: float = 0.1
    wildcard: float = 0.1
    # Normalise the positive and negative blocks separately.
    separate_pos_neg: bool = False
    pos_weight: float = 1.0
    neg_weight: float = 1.0
    focal_gamma: float = 2.0
    # Time-balanced positive weighting (Park & Elhilali, ICASSP 2022):
    # positive frames of short events get 1 + duration_balance * (1 - L/ref).
    duration_balance: float = 0.0
    duration_ref_frames: float = 25.0
    # OWBCE (arXiv:2403.13254): extra weight on frames within +-k of an
    # onset/offset, on both sides of the boundary. 0 disables.
    boundary_weight: float = 0.0
    boundary_weight_frames: int = 2
    # Per-class multiplier on the presence term, e.g. {"Speech": 4.0} to give a
    # collapsed class more gradient. Empty keeps every class at 1.
    class_weights: Dict[str, float] = field(default_factory=dict)
    # Presence objective: "focal" (default) or "asl" (asymmetric loss for
    # multi-label long-tail / noisy labels; Ben-Baruch et al., 2020).
    presence_loss: str = "focal"
    asl_gamma_pos: float = 0.0
    asl_gamma_neg: float = 4.0
    asl_clip: float = 0.05
    # Target construction: merge annotation holes up to this many frames and
    # ignore boundary supervision this close to a window edge.
    boundary_merge_gap: int = 1
    boundary_edge_ignore: int = 2
    # Assignment: dense (default) or task-aligned (see assign.py).
    assignment: str = "dense"
    tal_topk: int = 10
    tal_alpha: float = 0.5
    # IoU dominates the alignment metric; lower if early training is unstable.
    tal_beta: float = 6.0
    # Ablation only: also supervise presence with the soft target.
    tal_cls: bool = False
    # Ontology consistency (frame heads): penalise a hypernym whose presence
    # probability is below that of one of its descendants,
    # mean(relu(p_child.detach() - p_parent)) over valid (clip, frame, pair).
    hierarchy: float = 0.0

    def __post_init__(self) -> None:
        if self.mode not in ("main", "legacy"):
            raise ValueError(f"mode must be 'main' or 'legacy', got {self.mode!r}")
        if self.presence_loss not in ("focal", "asl"):
            raise ValueError(
                f"presence_loss must be 'focal' or 'asl', got {self.presence_loss!r}"
            )
        if self.asl_gamma_pos < 0 or self.asl_gamma_neg < 0:
            raise ValueError("asl_gamma_pos and asl_gamma_neg must be >= 0")
        if not 0.0 <= self.asl_clip < 1.0:
            raise ValueError(f"asl_clip must be in [0, 1), got {self.asl_clip}")
        if self.duration_balance < 0:
            raise ValueError(
                f"duration_balance must be >= 0, got {self.duration_balance}"
            )
        if self.duration_ref_frames <= 0:
            raise ValueError(
                f"duration_ref_frames must be > 0, got {self.duration_ref_frames}"
            )
        if self.boundary_merge_gap < 0:
            raise ValueError(
                f"boundary_merge_gap must be >= 0, got {self.boundary_merge_gap}"
            )
        if self.boundary_edge_ignore < 0:
            raise ValueError(
                f"boundary_edge_ignore must be >= 0, got {self.boundary_edge_ignore}"
            )
        if self.quality_qfl_beta < 0:
            raise ValueError(
                f"quality_qfl_beta must be >= 0, got {self.quality_qfl_beta}"
            )
        if self.hierarchy < 0:
            raise ValueError(f"hierarchy must be >= 0, got {self.hierarchy}")


def focal_from_logits(logits, targets, gamma: float) -> torch.Tensor:
    p = torch.sigmoid(logits)
    ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p_t = p * targets + (1 - p) * (1 - targets)
    return ce * (1 - p_t).pow(gamma)


def focal_from_probs(probs, targets, gamma: float) -> torch.Tensor:
    # float32: under AMP `1 - EPS` rounds to 1 in float16, giving log(0) = -inf
    # and, for a positive target, 0 * -inf = NaN.
    probs = probs.float().clamp(EPS, 1 - EPS)
    ce = -(targets * probs.log() + (1 - targets) * (1 - probs).log())
    p_t = probs * targets + (1 - probs) * (1 - targets)
    return ce * (1 - p_t).pow(gamma)


def asl_from_logits(
    logits,
    targets,
    gamma_pos: float = 0.0,
    gamma_neg: float = 4.0,
    clip: float = 0.05,
) -> torch.Tensor:
    """Asymmetric loss (Ben-Baruch et al., 2020) for long-tail/noisy labels.

    The negative term is down-weighted by ``(p - clip)^gamma_neg`` and the
    probability margin removes the gradient of easy negatives. The positive
    term is left unfocused by default (``gamma_pos=0``), which is the ASL
    long-tail setting.
    """
    p = torch.sigmoid(logits)
    p_m = (p - clip).clamp_min(0.0)
    log_p = F.logsigmoid(logits)
    log_1mp = torch.log1p(-p_m).clamp_min(-100.0)
    loss_pos = targets * (1.0 - p).pow(gamma_pos) * (-log_p)
    loss_neg = (1.0 - targets) * p_m.pow(gamma_neg) * (-log_1mp)
    return loss_pos + loss_neg


def _fill_short_gaps(pres: torch.Tensor, max_gap: int) -> torch.Tensor:
    """Fill zero runs of length <= max_gap that sit between two active frames.

    (B, T, V) binary -> (B, T, V). Edges are never extended: a run touching
    t = 0 or t = T - 1 stays truncated, and is handled by the edge mask.
    """
    if max_gap <= 0:
        return pres
    x = pres.transpose(1, 2)  # (B, V, T)
    B, V, T = x.shape
    idx = torch.arange(T, device=x.device, dtype=x.dtype).view(1, 1, T)
    last_on = torch.where(x > 0, idx, torch.full_like(idx, -1.0))
    last_on = torch.cummax(last_on, dim=-1).values
    next_on = torch.where(x > 0, idx, torch.full_like(idx, float(T)))
    next_on = torch.flip(torch.cummin(torch.flip(next_on, [-1]), dim=-1).values, [-1])
    gap_len = next_on - last_on - 1.0
    fill = (x <= 0) & (last_on >= 0) & (next_on < T) & (gap_len <= max_gap)
    return torch.maximum(x, fill.to(x.dtype)).transpose(1, 2)


@torch.no_grad()
def boundary_targets(
    presence: torch.Tensor,
    fps: float,
    merge_gap: int = 0,
    edge_ignore: int = 0,
    lengths: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """Onset/offset/duration targets from binary presence (B, T, V).

    Returns:
      onset    1 at the first active frame of a run (including t = 0)
      offset   1 at the first inactive frame after a run
      d_on     seconds from the run start to the frame centre; 0 off-event
      d_off    seconds from the frame centre to the run end; 0 off-event
      seg_len  run length in frames, used for the 1/len IoU weighting
      edge     (B, T) 0 in the first/last `edge_ignore` frames, 1 elsewhere
      onset_raw  onsets before the edge mask

    `merge_gap` fills annotation holes of up to that many frames between two
    active frames. `edge_ignore` removes boundary supervision near a window
    edge, where a run may be a truncated event rather than a real boundary.
    Presence supervision is unaffected. `lengths` (B,) gives each clip's valid
    frame count, so the trailing edge is not measured from the padded width.
    """
    if merge_gap < 0 or edge_ignore < 0:
        raise ValueError("merge_gap and edge_ignore must be >= 0")
    pres = (presence > 0.5).float()
    pres = _fill_short_gaps(pres, merge_gap)
    B, T, V = pres.shape
    prev = torch.cat([pres.new_zeros(B, 1, V), pres[:, :-1]], dim=1)
    onset_raw = pres * (1 - prev)
    offset_raw = (1 - pres) * prev

    idx = torch.arange(T, device=pres.device, dtype=pres.dtype).view(1, T, 1)
    start = torch.where(onset_raw > 0, idx.expand_as(pres), torch.full_like(pres, -1.0))
    start = torch.cummax(start, dim=1).values
    nxt = torch.cat([pres[:, 1:], pres.new_zeros(B, 1, V)], dim=1)
    last = pres * (1 - nxt)
    end = torch.where(
        last > 0, idx.expand_as(pres) + 1, torch.full_like(pres, float(T + 1))
    )
    end = torch.flip(torch.cummin(torch.flip(end, [1]), dim=1).values, [1])

    edge = pres.new_ones(B, T)
    if edge_ignore:
        edge[:, : min(edge_ignore, T)] = 0
        if lengths is None:
            edge[:, max(0, T - edge_ignore) :] = 0
        else:
            frame = torch.arange(T, device=pres.device).view(1, T)
            edge[frame >= (lengths.view(B, 1) - edge_ignore)] = 0

    centre = idx + 0.5
    d_on = (centre - start).clamp_min(0) / fps * pres
    d_off = (end - centre).clamp_min(0) / fps * pres
    seg_len = (end - start) * pres
    return {
        "onset": onset_raw * edge.unsqueeze(-1),
        "offset": offset_raw * edge.unsqueeze(-1),
        "d_on": d_on,
        "d_off": d_off,
        "seg_len": seg_len,
        "edge": edge,
        "onset_raw": onset_raw,
    }


def iou_1d(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """1-D IoU of intervals given as (seconds since onset, seconds to offset).

    Both intervals are anchored at the same frame centre, so
    ``inter = min(a_on,b_on)+min(a_off,b_off)`` and
    ``union = max(a_on,b_on)+max(a_off,b_off)``. This is exact interval IoU;
    do not replace it with the general ``len_p + len_t - inter`` form, which
    is only equivalent when the two anchors differ.
    """
    inter = torch.minimum(pred, target).sum(-1)
    union = torch.maximum(pred, target).sum(-1)
    return inter / union.clamp_min(EPS)


def _masked_stats(
    x: torch.Tensor, mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Weighted mean plus its numerator and denominator.

    Every loss term in this file goes through this helper so that the returned
    value is always ``sum(x * w) / max(sum(w), 1)``. The numerator and
    denominator are what the train log records; the weights are not portable
    across different normalisers.
    """
    m = mask.to(x.dtype)
    num = (x * m).sum()
    den = m.sum()
    return num / den.clamp_min(1.0), num, den


def _record(
    stats: Dict[str, tuple[float, float, float]],
    name: str,
    value: torch.Tensor,
    num: torch.Tensor,
    den: torch.Tensor,
) -> None:
    stats[name] = (
        float(value.detach()),
        float(num.detach()),
        float(den.detach()),
    )


def _as_frame_mask(
    frame_valid: Optional[torch.Tensor], n_frames: int
) -> Optional[torch.Tensor]:
    """Normalise frame validity to (B, T); accept legacy (B,)."""
    if frame_valid is None:
        return None
    fv = frame_valid.float()
    if fv.ndim == 1:
        return fv.unsqueeze(-1).expand(-1, n_frames)
    if fv.ndim != 2:
        raise ValueError(
            f"frame_valid must be (B,) or (B,T), got {tuple(frame_valid.shape)}"
        )
    if fv.shape[1] != n_frames:
        raise ValueError(
            f"frame_valid has {fv.shape[1]} frames, targets have {n_frames}; "
            "align it before calling the loss"
        )
    return fv


def dfl_bin_centers(
    max_value: float, n_bins: int, spacing: str = "linear", log_scale: float = 1.0
) -> torch.Tensor:
    """Bin centres in seconds. "log" spends its resolution near 0 s."""
    if spacing == "log":
        z = torch.linspace(0.0, math.log1p(max_value / log_scale), n_bins)
        return log_scale * (z.exp() - 1.0)
    return torch.linspace(0.0, max_value, n_bins)


def dfl_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    max_value: float,
    spacing: str = "linear",
    log_scale: float = 1.0,
) -> torch.Tensor:
    """DFL over `logits` (..., n_bins) with a target in seconds."""
    n_bins = logits.shape[-1]
    if spacing == "log":
        z = torch.log1p(target.clamp_min(0.0) / log_scale)
        z_max = math.log1p(max_value / log_scale)
        t = (z / z_max) * (n_bins - 1)
    else:
        bin_w = max_value / (n_bins - 1)
        t = target / bin_w
    t = t.clamp(0, n_bins - 1 - 1e-4)
    left = t.floor().long()
    w_right = t - left.float()
    logp = logits.log_softmax(-1)
    lp_left = logp.gather(-1, left.unsqueeze(-1)).squeeze(-1)
    lp_right = logp.gather(-1, (left + 1).unsqueeze(-1)).squeeze(-1)
    return -(lp_left * (1 - w_right) + lp_right * w_right)


class YOLIOLoss(nn.Module):
    _WEIGHT_NAMES = {
        "presence": "presence",
        "ool": "ool",
        "iou": "iou",
        "dfl": "dfl",
        "quality": "quality",
        "objectness": "objectness",
        "clip": "clip",
        "wildcard": "wildcard",
        "hierarchy": "hierarchy",
    }

    def __init__(
        self,
        head: str,
        fps: float,
        max_event_s: float,
        weights: LossWeights,
        dfl_spacing: str = "log",
        dfl_log_scale: float = 1.0,
    ):
        super().__init__()
        self.head = head
        self.fps = fps
        self.max_event_s = max_event_s
        self.w = weights
        self.class_weight: Optional[torch.Tensor] = None
        # Bank indices of the current query subset (episode training / val).
        self.class_ids: Optional[torch.Tensor] = None
        # Bank index of a class -> bank indices of all its hypernyms; set by the
        # trainer when `hierarchy` > 0.
        self.ancestors: Optional[Dict[int, set]] = None
        self._pair_cache: Dict[tuple, torch.Tensor] = {}
        self.dfl_spacing = dfl_spacing
        self.dfl_log_scale = dfl_log_scale
        if weights.hierarchy > 0 and head not in ("frame", "decoder", "frame_mlp"):
            raise ValueError("hierarchy needs a frame-level head")
        if weights.assignment not in ASSIGNMENT_TYPES:
            raise ValueError(
                f"assignment must be one of {ASSIGNMENT_TYPES}, "
                f"got {weights.assignment!r}"
            )
        if weights.assignment == "tal":
            if head not in ("red", "event"):
                raise ValueError(
                    "assignment='tal' needs a head with per-query dist (red/event)"
                )
            if weights.tal_topk < 1:
                raise ValueError(f"tal_topk must be >= 1, got {weights.tal_topk}")
            if weights.tal_alpha < 0 or weights.tal_beta < 0:
                raise ValueError("tal_alpha and tal_beta must be >= 0")
        if weights.tal_cls and weights.assignment != "tal":
            raise ValueError("tal_cls needs assignment='tal'")

    def _presence(
        self,
        values: torch.Tensor,
        targets: torch.Tensor,
        mask: torch.Tensor,
        gamma: float,
        from_logits: bool,
        stats: Dict[str, tuple[float, float, float]],
        frame_weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Positive and negative blocks, optionally normalised independently."""
        if self.w.presence_loss == "asl":
            if not from_logits:
                raise ValueError("presence_loss='asl' needs logits")
            focal = asl_from_logits(
                values,
                targets,
                gamma_pos=self.w.asl_gamma_pos,
                gamma_neg=self.w.asl_gamma_neg,
                clip=self.w.asl_clip,
            )
        else:
            focal = (
                focal_from_logits(values, targets, gamma)
                if from_logits
                else focal_from_probs(values, targets, gamma)
            )
        if frame_weight is not None:
            focal = focal * frame_weight
        if self.class_weight is not None:
            weight = self.class_weight.to(focal.device)
            # A bank-wide vector is always indexed by id: a vocabulary of the
            # same size may still be a permutation of the bank.
            if self.class_ids is not None and weight.numel() > 1:
                weight = weight[self.class_ids.to(focal.device)]
            weight = weight.view(1, 1, -1)
            if weight.shape[-1] not in (1, focal.shape[-1]):
                raise ValueError(
                    f"{weight.shape[-1]} class weights for {focal.shape[-1]} queries"
                )
            focal = focal * weight
        if not self.w.separate_pos_neg:
            value, num, den = _masked_stats(focal, mask)
        else:
            pos_v, pos_n, pos_d = _masked_stats(focal, mask * (targets > 0.5).float())
            neg_v, neg_n, neg_d = _masked_stats(focal, mask * (targets < 0.5).float())
            value = self.w.pos_weight * pos_v + self.w.neg_weight * neg_v
            _record(stats, "presence_pos", pos_v, pos_n, pos_d)
            _record(stats, "presence_neg", neg_v, neg_n, neg_d)
            # The sum of two means is no single ratio; log the batch value.
            num, den = value.detach(), value.new_tensor(1.0)
        _record(stats, "presence", value, num, den)
        return value

    def _hierarchy_pairs(self, n_queries: int, device: torch.device) -> torch.Tensor:
        """(P, 2) vocabulary columns of (descendant, hypernym) pairs."""
        if self.ancestors is None:
            raise ValueError("hierarchy > 0 needs criterion.ancestors")
        ids = (
            list(range(n_queries))
            if self.class_ids is None
            else self.class_ids.tolist()
        )
        key = tuple(ids)
        if key not in self._pair_cache:
            column = {q: v for v, q in enumerate(ids)}
            pairs = [
                (column[child], column[parent])
                for child, parents in self.ancestors.items()
                if child in column
                for parent in parents
                if parent in column
            ]
            self._pair_cache[key] = torch.as_tensor(
                sorted(pairs), dtype=torch.long
            ).reshape(-1, 2)
        return self._pair_cache[key].to(device)

    def _hierarchy(
        self,
        logits: torch.Tensor,
        vmask: torch.Tensor,
        stats: Dict[str, tuple[float, float, float]],
    ) -> torch.Tensor:
        pairs = self._hierarchy_pairs(logits.shape[-1], logits.device)
        if pairs.numel() == 0:
            return logits.sum() * 0.0
        prob = torch.sigmoid(logits)
        child = prob[..., pairs[:, 0]].detach()
        parent = prob[..., pairs[:, 1]]
        mask = vmask[..., pairs[:, 0]] * vmask[..., pairs[:, 1]]
        value, num, den = _masked_stats(F.relu(child - parent), mask)
        _record(stats, "hierarchy", value, num, den)
        return value

    def _aux(
        self,
        out: Dict[str, torch.Tensor],
        active_any: torch.Tensor,
        valid: torch.Tensor,
        clip_targets: Optional[torch.Tensor],
        frame_valid: Optional[torch.Tensor],
        gamma: float,
        stats: Dict[str, tuple[float, float, float]],
    ) -> Dict[str, torch.Tensor]:
        """Clip-level and wildcard terms (open-world supervision)."""
        aux: Dict[str, torch.Tensor] = {}
        if "clip_logits" in out and clip_targets is not None:
            value, num, den = _masked_stats(
                focal_from_logits(out["clip_logits"], clip_targets.float(), gamma),
                valid.float(),
            )
            aux["clip"] = value
            _record(stats, "clip", value, num, den)
        if "wildcard_logits" in out:
            wl = out["wildcard_logits"]
            background = (~active_any).float().unsqueeze(-1).expand_as(wl)
            mask = torch.ones_like(wl)
            if frame_valid is not None:
                mask = mask * frame_valid.unsqueeze(-1).float()
            value, num, den = _masked_stats(
                focal_from_logits(wl, background, gamma), mask
            )
            aux["wildcard"] = value
            _record(stats, "wildcard", value, num, den)
        return aux

    def _duration_weight(
        self, targets: torch.Tensor, lengths: Optional[torch.Tensor] = None
    ) -> Optional[torch.Tensor]:
        if self.w.duration_balance <= 0:
            return None
        bt = boundary_targets(
            targets,
            self.fps,
            merge_gap=self.w.boundary_merge_gap,
            edge_ignore=0,
            lengths=lengths,
        )
        ref = self.w.duration_ref_frames
        short = (1.0 - bt["seg_len"].clamp(max=ref) / ref).clamp(0.0, 1.0)
        weight = 1.0 + self.w.duration_balance * short
        return torch.where(targets > 0.5, weight, torch.ones_like(weight))

    def _edge_weight(
        self, targets: torch.Tensor, lengths: Optional[torch.Tensor] = None
    ) -> Optional[torch.Tensor]:
        """OWBCE frame weight: 1 + boundary_weight near an onset/offset."""
        if self.w.boundary_weight <= 0:
            return None
        binary = (targets > 0.5).float()
        change = torch.zeros_like(binary)
        change[:, 1:, :] = (binary[:, 1:, :] != binary[:, :-1, :]).float()
        if lengths is not None:
            # The step into padding is not an offset.
            frames = torch.arange(targets.shape[1], device=targets.device)
            inside = frames[None, :] < lengths[:, None]
            change = change * inside.unsqueeze(-1)
        k = max(0, int(self.w.boundary_weight_frames))
        if k > 0:
            pooled = F.max_pool1d(
                change.permute(0, 2, 1), kernel_size=2 * k + 1, stride=1, padding=k
            )
            change = pooled.permute(0, 2, 1)
        return 1.0 + self.w.boundary_weight * change

    def _frame_weight(
        self, targets: torch.Tensor, lengths: Optional[torch.Tensor] = None
    ) -> Optional[torch.Tensor]:
        duration = self._duration_weight(targets, lengths)
        edge = self._edge_weight(targets, lengths)
        if duration is None:
            return edge
        if edge is None:
            return duration
        return duration * edge

    def forward(
        self,
        out: Dict[str, torch.Tensor],
        targets: torch.Tensor,
        valid: torch.Tensor,
        clip_targets: Optional[torch.Tensor] = None,
        frame_valid: Optional[torch.Tensor] = None,
        any_active: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Loss terms for one batch.

        targets (B, T, V) binary; valid (B, V) 0 ignores that (clip, query)
        pair; clip_targets (B, V) supervises the clip path; frame_valid is
        (B, T) and masks frame supervision for caption-only clips and padded
        frames. A legacy (B,) vector is accepted and expanded over time.
        any_active (B, T) marks frames with any event, including classes outside
        this vocabulary; without it the vocabulary's targets are used.
        Returns scalar terms, "total" and "stats" (numerator/denominator per
        weighted mean).
        """
        T = out["frame_logits"].shape[1]
        if targets.shape[1] != T:
            raise ValueError(f"targets have {targets.shape[1]} frames, model gives {T}")
        frame_valid = _as_frame_mask(frame_valid, T)
        vmask = valid.unsqueeze(1).expand_as(targets).float()
        if frame_valid is not None:
            vmask = vmask * frame_valid.unsqueeze(-1)
        g = self.w.focal_gamma
        active_any = (targets * vmask).sum(-1) > 0  # (B, T)
        if any_active is not None:
            active_any = any_active > 0.5
            if frame_valid is not None:
                active_any = active_any & (frame_valid > 0)
        lengths = None
        if frame_valid is not None:
            lengths = (frame_valid > 0).sum(1)
        stats: Dict[str, tuple[float, float, float]] = {}

        if self.head == "proposal":
            return self._forward_proposal(
                out,
                targets,
                valid,
                vmask,
                active_any,
                clip_targets,
                frame_valid,
                g,
                stats,
                lengths,
            )

        if self.head in ("frame", "decoder", "frame_mlp"):
            gated = bool(out.get("gated_presence", False)) and "presence" in out
            values, from_logits = out["frame_logits"], True
            if gated and "gated_logits" in out:
                values = out["gated_logits"]
            elif gated:
                values, from_logits = out["presence"], False
            terms = {
                "presence": self._presence(
                    values,
                    targets,
                    vmask,
                    g,
                    from_logits,
                    stats,
                    frame_weight=self._frame_weight(targets, lengths),
                )
            }
            if self.w.hierarchy > 0:
                if gated:
                    raise ValueError("hierarchy is not defined for gated presence")
                terms["hierarchy"] = self._hierarchy(out["frame_logits"], vmask, stats)
            if "clip_logits" in out and clip_targets is not None and self.w.clip > 0:
                value, num, den = _masked_stats(
                    focal_from_logits(out["clip_logits"], clip_targets.float(), g),
                    valid.float(),
                )
                terms["clip"] = value
                _record(stats, "clip", value, num, den)
            if self.w.mode == "legacy":
                terms.update(
                    self._aux(
                        out, active_any, valid, clip_targets, frame_valid, g, stats
                    )
                )
            return self._total(terms, stats)

        terms = {
            "presence": self._presence(
                out["frame_logits"],
                targets,
                vmask,
                g,
                True,
                stats,
                frame_weight=self._frame_weight(targets, lengths),
            )
        }
        bt = boundary_targets(
            targets,
            self.fps,
            merge_gap=self.w.boundary_merge_gap,
            edge_ignore=self.w.boundary_edge_ignore,
            lengths=lengths,
        )
        edge = bt["edge"].unsqueeze(-1)  # (B, T, 1)
        assign: Optional[torch.Tensor] = None
        if self.w.assignment == "tal":
            assign = task_aligned_assign(
                out["presence"],
                out["dist"],
                bt,
                valid,
                self.fps,
                topk=self.w.tal_topk,
                alpha=self.w.tal_alpha,
                beta=self.w.tal_beta,
                anchor_mask=vmask * edge,
            )["assign"]

        if self.w.tal_cls and assign is not None:
            pres = F.binary_cross_entropy_with_logits(
                out["frame_logits"], assign, reduction="none"
            )
            terms["presence"], num, den = _masked_stats(pres, vmask * edge)
            _record(stats, "presence", terms["presence"], num, den)

        if self.w.mode == "legacy":
            ool = focal_from_probs(out["onset"], bt["onset"], g) + focal_from_probs(
                out["offset"], bt["offset"], g
            )
            terms["ool"], num, den = _masked_stats(ool, vmask * edge)
            _record(stats, "ool", terms["ool"], num, den)

        active = targets * vmask
        tgt = torch.stack([bt["d_on"], bt["d_off"]], dim=-1)
        iou = iou_1d(out["dist"], tgt)
        # dense: weight 1/len so every event contributes equally (eq. 4 of
        # 2601.04178). tal: weight by the alignment target, as in YOLOv8.
        w_box = active / bt["seg_len"].clamp_min(1.0) if assign is None else assign
        w_box = w_box * edge
        terms["iou"], num, den = _masked_stats(1 - iou, w_box)
        _record(stats, "iou", terms["iou"], num, den)
        if self.head == "event":
            dfl = dfl_loss(
                out["dfl_logits"],
                tgt,
                self.max_event_s,
                spacing=self.dfl_spacing,
                log_scale=self.dfl_log_scale,
            ).sum(-1)
            terms["dfl"], num, den = _masked_stats(dfl, w_box)
            _record(stats, "dfl", terms["dfl"], num, den)
            if self.w.mode == "legacy":
                q = F.binary_cross_entropy_with_logits(
                    out["quality_logits"], iou.detach(), reduction="none"
                )
                if self.w.quality_qfl_beta > 0:
                    p = torch.sigmoid(out["quality_logits"])
                    q = q * (iou.detach() - p).abs().pow(self.w.quality_qfl_beta)
                q_mask = (active if assign is None else assign) * edge
                terms["quality"], num, den = _masked_stats(q, q_mask)
                _record(stats, "quality", terms["quality"], num, den)

        if self.w.mode == "legacy":
            terms.update(
                self._aux(out, active_any, valid, clip_targets, frame_valid, g, stats)
            )
        return self._total(terms, stats)

    def _forward_proposal(
        self,
        out: Dict[str, torch.Tensor],
        targets: torch.Tensor,
        valid: torch.Tensor,
        vmask: torch.Tensor,
        active_any: torch.Tensor,
        clip_targets: Optional[torch.Tensor],
        frame_valid: Optional[torch.Tensor],
        gamma: float,
        stats: Dict[str, tuple[float, float, float]],
        lengths: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Dense presence + class-agnostic objectness/interval + clip/wildcard."""
        terms = {
            "presence": self._presence(
                out["frame_logits"],
                targets,
                vmask,
                gamma,
                True,
                stats,
                frame_weight=self._frame_weight(targets, lengths),
            )
        }

        any_t = active_any.float().unsqueeze(-1)  # (B, T, 1)
        bt = boundary_targets(
            any_t,
            self.fps,
            merge_gap=self.w.boundary_merge_gap,
            edge_ignore=self.w.boundary_edge_ignore,
            lengths=lengths,
        )
        edge = bt["edge"].unsqueeze(-1)
        obj_target = active_any.float()
        obj_mask = torch.ones_like(obj_target)
        if frame_valid is not None:
            obj_mask = obj_mask * frame_valid
        terms["objectness"], num, den = _masked_stats(
            focal_from_logits(out["objectness_logits"], obj_target, gamma), obj_mask
        )
        _record(stats, "objectness", terms["objectness"], num, den)

        tgt = torch.stack([bt["d_on"].squeeze(-1), bt["d_off"].squeeze(-1)], dim=-1)
        iou = iou_1d(out["proposal_dist"], tgt)
        w_box = active_any.float() / bt["seg_len"].squeeze(-1).clamp_min(1.0)
        w_box = w_box * edge.squeeze(-1)
        terms["iou"], num, den = _masked_stats(1 - iou, w_box)
        _record(stats, "iou", terms["iou"], num, den)

        terms.update(
            self._aux(out, active_any, valid, clip_targets, frame_valid, gamma, stats)
        )
        return self._total(terms, stats)

    def _total(
        self,
        terms: Dict[str, torch.Tensor],
        stats: Dict[str, tuple[float, float, float]],
    ) -> Dict[str, torch.Tensor]:
        unknown = set(terms) - set(self._WEIGHT_NAMES)
        if unknown:
            raise KeyError(f"loss terms without a weight: {sorted(unknown)}")
        total = sum(
            getattr(self.w, self._WEIGHT_NAMES[k]) * v for k, v in terms.items()
        )
        terms["total"] = total
        terms["stats"] = {
            name: {"value": value, "num": num, "den": den}
            for name, (value, num, den) in stats.items()
        }
        return terms
