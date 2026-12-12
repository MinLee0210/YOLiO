"""Scoring heads over cached query embeddings. Weights are shared across queries."""

import math
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import YOLIOConfig
from src.modules.loss import dfl_bin_centers
from src.utils.tensor_utils import cosine, prob_to_logit


class Calibration(nn.Module):
    """Maps cosine similarities to logits: tau_v * cos + b_v."""

    def __init__(self, cfg: YOLIOConfig):
        super().__init__()
        self.per_query = cfg.calibration == "per_query"
        log_tau = math.log(cfg.init_logit_scale)
        if self.per_query:
            self.mlp = nn.Linear(cfg.embed_dim, 2)
            nn.init.zeros_(self.mlp.weight)
            with torch.no_grad():
                self.mlp.bias.copy_(torch.tensor([log_tau, cfg.init_logit_bias]))
        else:
            self.log_tau = nn.Parameter(torch.tensor(log_tau))
            self.bias = nn.Parameter(torch.tensor(cfg.init_logit_bias))

    def params(self, queries: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-query (tau, b). Clamped so tau cannot collapse or saturate."""
        if self.per_query:
            log_tau, b = self.mlp(queries).unbind(-1)  # (V,), (V,)
        else:
            log_tau, b = self.log_tau, self.bias
        tau = log_tau.clamp(min=math.log(0.01), max=math.log(100.0)).exp()
        return tau, b

    def forward(self, cos: torch.Tensor, queries: torch.Tensor) -> torch.Tensor:
        """cos: (B, T, V); queries: (V, E)."""
        tau, b = self.params(queries)
        return tau * cos + b


def red_recurrence(
    start_prob: torch.Tensor, end_prob: torch.Tensor
) -> Dict[str, torch.Tensor]:
    """RED (arXiv:2601.04178).

    start_prob and end_prob are conditional probabilities, both (B, T, V).
    Returns presence/onset/offset (B, T, V); p_prev = 0 before t = 0.
    TODO(perf): Heinsen scan if this shows up in profiles.
    """
    B, T, V = start_prob.shape
    prev = start_prob.new_zeros(B, V)
    pres, on, off = [], [], []
    for t in range(T):
        s, e = start_prob[:, t], end_prob[:, t]
        onset = s * (1.0 - prev)
        offset = e * prev
        cur = onset + (1.0 - e) * prev
        pres.append(cur)
        on.append(onset)
        off.append(offset)
        prev = cur
    return {
        "presence": torch.stack(pres, dim=1),
        "onset": torch.stack(on, dim=1),
        "offset": torch.stack(off, dim=1),
    }


class FrameHead(nn.Module):
    def __init__(self, cfg: YOLIOConfig):
        super().__init__()
        self.calib = Calibration(cfg)

    def forward(self, frames, queries, frame_mask=None) -> Dict[str, torch.Tensor]:
        cos = cosine(frames, queries)
        logits = self.calib(cos, queries)
        return {"frame_logits": logits, "presence": torch.sigmoid(logits), "cos": cos}


def _valid_lengths(frame_mask, T: int):
    """Per-clip valid frame counts, or None when nothing is padded."""
    if frame_mask is None:
        return None
    lengths = (frame_mask > 0).sum(1).clamp(1, T)
    return None if bool((lengths == T).all()) else lengths


class _QuerySharedGRU(nn.Module):
    """BiGRU per (clip, query) track. Cost is O(B*V*T*hidden^2).

    The query axis is chunked so cuDNN's workspace stays bounded; a single
    B*V call allocates a multi-GB workspace at B=32, V=64.
    """

    def __init__(self, in_ch: int, hidden: int, out: int, chunk: int = 8):
        super().__init__()
        self.gru = nn.GRU(
            in_ch, hidden, num_layers=2, batch_first=True, bidirectional=True
        )
        self.out = nn.Linear(2 * hidden, out)
        self.chunk = max(1, chunk)

    def forward(self, x: torch.Tensor, frame_mask=None) -> torch.Tensor:
        """x (B, T, V, C); frame_mask (B, T) marks a valid prefix per clip."""
        B, T, V, C = x.shape
        lengths = _valid_lengths(frame_mask, T)
        outs = []
        for start in range(0, V, self.chunk):
            xc = x[:, :, start : start + self.chunk]
            vc = xc.shape[2]
            tracks = xc.permute(0, 2, 1, 3).reshape(B * vc, T, C)
            if lengths is None:
                y, _ = self.gru(tracks)
            else:
                packed = nn.utils.rnn.pack_padded_sequence(
                    tracks,
                    lengths.repeat_interleave(vc).cpu(),
                    batch_first=True,
                    enforce_sorted=False,
                )
                y, _ = nn.utils.rnn.pad_packed_sequence(
                    self.gru(packed)[0], batch_first=True, total_length=T
                )
            y = self.out(y)
            outs.append(y.reshape(B, vc, T, -1).permute(0, 2, 1, 3))
        return torch.cat(outs, dim=2)


class REDHead(nn.Module):
    """Open-vocabulary RED + OOL + EPN comparator (arXiv:2601.04178)."""

    n_extra_in = 0

    def __init__(self, cfg: YOLIOConfig):
        super().__init__()
        self.cfg = cfg
        self.start_proj = nn.Linear(cfg.embed_dim, cfg.embed_dim)
        self.end_proj = nn.Linear(cfg.embed_dim, cfg.embed_dim)
        self.start_calib = Calibration(cfg)
        self.end_calib = Calibration(cfg)
        # Start biased high and end biased low, so an untrained RED does not
        # collapse presence to zero (docs/NOTES.md, 2026-11-26). A low end
        # probability keeps started events alive.
        with torch.no_grad():
            if hasattr(self.start_calib, "bias"):
                self.start_calib.bias.fill_(-1.0)
            else:
                self.start_calib.mlp.bias[1] = -1.0
            if hasattr(self.end_calib, "bias"):
                self.end_calib.bias.fill_(-3.0)
            else:
                self.end_calib.mlp.bias[1] = -3.0
        self.epn = _QuerySharedGRU(
            3 + self.n_extra_in, cfg.event_hidden, self._epn_out()
        )

    def _epn_out(self) -> int:
        return 2

    def _red(self, frames, queries) -> Dict[str, torch.Tensor]:
        start_logits = self.start_calib(
            cosine(self.start_proj(frames), queries), queries
        )
        end_logits = self.end_calib(cosine(self.end_proj(frames), queries), queries)
        red = red_recurrence(
            torch.sigmoid(start_logits.float()), torch.sigmoid(end_logits.float())
        )
        red["frame_logits"] = prob_to_logit(red["presence"])
        return red

    def _epn_input(self, red, frames, queries) -> torch.Tensor:
        return torch.stack([red["presence"], red["onset"], red["offset"]], dim=-1)

    def forward(self, frames, queries, frame_mask=None) -> Dict[str, torch.Tensor]:
        red = self._red(frames, queries)
        out = self.epn(self._epn_input(red, frames, queries), frame_mask)
        red["dist"] = F.softplus(out)  # (B, T, V, 2): seconds since onset / to offset
        return red


class EventHead(REDHead):
    """Ours: RED + DFL onset/offset distance distributions + quality score."""

    n_extra_in = 1  # adds the raw cosine as a 4th channel

    def __init__(self, cfg: YOLIOConfig):
        super().__init__(cfg)
        self.register_buffer(
            "bin_centers",
            dfl_bin_centers(
                cfg.max_event_s, cfg.dfl_bins, cfg.dfl_spacing, cfg.dfl_log_scale
            ),
            persistent=False,
        )

    def _epn_out(self) -> int:
        return 2 * self.cfg.dfl_bins + 1

    def _epn_input(self, red, frames, queries) -> torch.Tensor:
        base = super()._epn_input(red, frames, queries)
        return torch.cat([base, cosine(frames, queries).unsqueeze(-1)], dim=-1)

    def forward(self, frames, queries, frame_mask=None) -> Dict[str, torch.Tensor]:
        red = self._red(frames, queries)
        out = self.epn(self._epn_input(red, frames, queries), frame_mask)
        nb = self.cfg.dfl_bins
        dfl_logits = out[..., : 2 * nb].reshape(*out.shape[:-1], 2, nb)
        red["dfl_logits"] = dfl_logits
        red["dist"] = (dfl_logits.softmax(-1) * self.bin_centers).sum(-1)
        red["quality_logits"] = out[..., 2 * nb]
        return red


class TemporalConvStack(nn.Module):
    """Dilated depthwise-separable conv stack over time: (B,T,C) -> (B,T,H)."""

    def __init__(self, in_ch: int, hidden: int, layers: int):
        super().__init__()
        self.inp = nn.Conv1d(in_ch, hidden, 1)
        self.blocks = nn.ModuleList(
            [_DSConv1d(hidden, kernel=3, dilation=2**i) for i in range(layers)]
        )

    def forward(self, x: torch.Tensor, frame_mask=None) -> torch.Tensor:
        y = self.inp(x.transpose(1, 2))
        mask = None
        if _valid_lengths(frame_mask, x.shape[1]) is not None:
            mask = (frame_mask > 0).unsqueeze(1).to(y.dtype)  # (B, 1, T)
            y = y * mask
        for block in self.blocks:
            y = y + block(y, mask)
        return y.transpose(1, 2)


class _DSConv1d(nn.Module):
    def __init__(self, ch: int, kernel: int, dilation: int):
        super().__init__()
        self.dw = nn.Conv1d(
            ch,
            ch,
            kernel,
            padding=dilation * (kernel // 2),
            dilation=dilation,
            groups=ch,
        )
        self.norm = nn.GroupNorm(1, ch)
        self.pw = nn.Conv1d(ch, ch, 1)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor, mask=None) -> torch.Tensor:
        if mask is None:
            return self.act(self.pw(self.norm(self.dw(x))))
        # GroupNorm(1, ch) with its statistics taken over valid frames only.
        y = self.dw(x)
        n = (mask.sum(dim=(1, 2), keepdim=True) * y.shape[1]).clamp_min(1.0)
        mean = (y * mask).sum(dim=(1, 2), keepdim=True) / n
        var = ((y - mean).square() * mask).sum(dim=(1, 2), keepdim=True) / n
        y = (y - mean) / (var + self.norm.eps).sqrt()
        y = y * self.norm.weight.view(1, -1, 1) + self.norm.bias.view(1, -1, 1)
        return self.act(self.pw(y)) * mask


class BoundaryRefiner(nn.Module):
    """50 fps local refiner on the selected proposals. Zero-init delta = identity."""

    def __init__(self, cfg: YOLIOConfig):
        super().__init__()
        self.ratio = max(1, int(round(cfg.refine_fps / cfg.out_fps)))
        self.stack = TemporalConvStack(cfg.embed_dim, cfg.refine_hidden, layers=2)
        self.delta = nn.Linear(cfg.refine_hidden, 2)
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)

    def forward(
        self,
        frames: torch.Tensor,
        dist: torch.Tensor,
        idx: torch.Tensor,
        frame_mask=None,
    ) -> torch.Tensor:
        B, T, E = frames.shape
        up_mask = None
        lengths = _valid_lengths(frame_mask, T)
        if lengths is not None:
            # Repeat the last valid frame, as the interpolation does at a clip end.
            last = (lengths - 1).view(B, 1, 1).expand(B, 1, E)
            frames = torch.where(
                (frame_mask > 0).unsqueeze(-1), frames, frames.gather(1, last)
            )
            up_mask = frame_mask.repeat_interleave(self.ratio, dim=1)
        if self.ratio > 1:
            up = F.interpolate(
                frames.transpose(1, 2),
                size=T * self.ratio,
                mode="linear",
                align_corners=False,
            ).transpose(1, 2)
        else:
            up = frames
        h = self.stack(up, up_mask)
        pos = (idx * self.ratio).clamp(max=h.shape[1] - 1)
        hp = torch.gather(h, 1, pos[..., None].expand(-1, -1, h.shape[-1]))
        delta = 0.1 * torch.tanh(self.delta(hp))  # (B, K, 2) seconds
        base = torch.gather(dist, 1, idx[..., None].expand(-1, -1, 2))
        refined = (base + delta).clamp_min(0.0)
        out = dist.clone()
        return out.scatter(1, idx[..., None].expand(-1, -1, 2), refined)


class ProposalHead(nn.Module):
    """Class-agnostic proposals matched to the queries.

    Returns frame_logits/presence (B, T, V), objectness_logits (B, T),
    proposal_dist (B, T, 2; seconds, class-agnostic) and dist (B, T, V, 2;
    per-query at the proposals in eval, broadcast otherwise). The residual gate
    starts at 0, so an untrained head equals the frame head.
    """

    def __init__(self, cfg: YOLIOConfig):
        super().__init__()
        self.cfg = cfg
        self.calib = Calibration(cfg)
        self.stack = TemporalConvStack(
            cfg.embed_dim, cfg.proposal_hidden, cfg.proposal_layers
        )
        self.obj = nn.Linear(cfg.proposal_hidden, 1)
        self.dist = nn.Linear(cfg.proposal_hidden, 2)
        # Per-query offset on the proposal interval, zero-initialised. At init
        # every query shares the class-agnostic interval; it learns the
        # query-specific adjustment from the dense presence loss.
        self.dist_query = nn.Linear(cfg.embed_dim, 2)
        nn.init.zeros_(self.dist_query.weight)
        nn.init.zeros_(self.dist_query.bias)
        self.emb = nn.Linear(cfg.proposal_hidden, cfg.embed_dim)
        nn.init.constant_(self.obj.bias, -1.5)  # events are a minority of frames
        self.gate = nn.Parameter(torch.zeros(1))
        self.refiner = BoundaryRefiner(cfg) if cfg.refine else None

    def forward(self, frames, queries, frame_mask=None) -> Dict[str, torch.Tensor]:
        B, T, E = frames.shape
        cos = cosine(frames, queries)
        dense = self.calib(cos, queries)
        h = self.stack(frames, frame_mask)
        obj_logits = self.obj(h).squeeze(-1)
        dist = F.softplus(self.dist(h))
        p_emb = self.emb(h)

        k = min(self.cfg.proposal_topk, T)
        # Padding is masked for the selection only: -inf in the returned logits
        # would turn the objectness loss into NaN.
        ranking = obj_logits
        if frame_mask is not None:
            ranking = obj_logits.masked_fill(frame_mask <= 0, float("-inf"))
        idx = ranking.topk(k, dim=1).indices
        # A clip shorter than k also picks padded frames; those are not proposals.
        keep = torch.ones_like(idx, dtype=torch.bool)
        if frame_mask is not None:
            keep = frame_mask.gather(1, idx) > 0
        p = torch.gather(p_emb, 1, idx[..., None].expand(-1, -1, E))
        match = cosine(p, queries) * keep.unsqueeze(-1)

        residual = dense.new_zeros(B, T, queries.shape[0])
        residual.scatter_(1, idx[..., None].expand(-1, -1, queries.shape[0]), match)
        # Keep the dense map clean for PSDS/frame metrics. The learned residual
        # is for proposal ranking; it must not overwrite the dense scores.
        dense_logits = dense
        proposal_logits = dense + self.gate * residual

        if self.refiner is not None:
            dist = self.refiner(frames, dist, idx, frame_mask)

        V = queries.shape[0]
        # Query-specific offset on the class-agnostic proposal interval.
        d_p = torch.gather(dist, 1, idx[..., None].expand(-1, -1, 2))
        dist_pv = (
            d_p.unsqueeze(2) + self.dist_query(queries).view(1, 1, V, 2)
        ).clamp_min(0.0)
        out_dist = dist.unsqueeze(2).expand(B, T, V, 2)
        if not self.training:
            # The loss reads the class-agnostic interval; only the decoder needs
            # per-query values, so materialise them outside training.
            out_dist = out_dist.clone()
            out_dist.scatter_(1, idx[..., None, None].expand(-1, -1, V, 2), dist_pv)

        return {
            "frame_logits": dense_logits,
            "presence": torch.sigmoid(dense_logits),
            "proposal_logits": proposal_logits,
            "proposal_presence": torch.sigmoid(proposal_logits),
            "cos": cos,
            "objectness_logits": obj_logits,
            "objectness": torch.sigmoid(obj_logits),
            "proposal_dist": dist,  # class-agnostic, for the proposal losses
            "proposal_dist_pv": dist_pv,  # per-query intervals at proposals
            "dist": out_dist,
            "proposal_index": idx,
            "proposal_match": match,
        }


class ClipHead(nn.Module):
    """Clip-level auxiliary path for untimed captions."""

    def __init__(self, cfg: YOLIOConfig):
        super().__init__()
        self.calib = Calibration(cfg)
        self.mlp = nn.Sequential(
            nn.LayerNorm(cfg.embed_dim),
            nn.Linear(cfg.embed_dim, cfg.embed_dim),
            nn.GELU(),
            nn.Linear(cfg.embed_dim, cfg.embed_dim),
        )

    def forward(self, frames, queries, frame_mask=None) -> Dict[str, torch.Tensor]:
        if frame_mask is not None:
            m = frame_mask.unsqueeze(-1).to(frames.dtype)
            pooled = (frames * m).sum(1) / m.sum(1).clamp_min(1.0)
        else:
            pooled = frames.mean(1)
        pooled = self.mlp(pooled)
        cos = cosine(pooled.unsqueeze(1), queries).squeeze(1)
        logits = self.calib(cos, queries)
        return {"clip_logits": logits, "clip_presence": torch.sigmoid(logits)}


class DecoderBlock(nn.Module):
    """Pre-norm self-attention over queries, then cross-attention to frames."""

    def __init__(self, cfg: YOLIOConfig):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            cfg.embed_dim,
            cfg.decoder_heads,
            dropout=cfg.decoder_dropout,
            batch_first=True,
        )
        self.cross_attn = nn.MultiheadAttention(
            cfg.embed_dim,
            cfg.decoder_heads,
            dropout=cfg.decoder_dropout,
            batch_first=True,
        )
        hidden = cfg.embed_dim * cfg.decoder_ff_mult
        self.ff = nn.Sequential(
            nn.Linear(cfg.embed_dim, hidden),
            nn.GELU(),
            nn.Dropout(cfg.decoder_dropout),
            nn.Linear(hidden, cfg.embed_dim),
        )
        self.norm_q1 = nn.LayerNorm(cfg.embed_dim)
        self.norm_kv = nn.LayerNorm(cfg.embed_dim)
        self.norm_q2 = nn.LayerNorm(cfg.embed_dim)
        self.norm_ff = nn.LayerNorm(cfg.embed_dim)

    def forward(self, q, frames, frame_mask=None, use_self=True, use_cross=True):
        if use_self:
            q = q + self.self_attn(self.norm_q1(q), self.norm_q1(q), self.norm_q1(q),
                                   need_weights=False)[0]
        if use_cross:
            mask = None
            if frame_mask is not None:
                mask = frame_mask < 0.5
            kv = self.norm_kv(frames)
            q = q + self.cross_attn(
                self.norm_q2(q), kv, kv, key_padding_mask=mask, need_weights=False
            )[0]
        q = q + self.ff(self.norm_ff(q))
        return q


class DecoderHead(nn.Module):
    """Cross-attention query decoder: refine queries against the clip, then match.

    Frame score is the cosine between the frame embedding and the refined
    classifier vector, scaled by a learned temperature. This replaces the
    static learned-query cosine with cross-modal refinement.
    """

    def __init__(self, cfg: YOLIOConfig):
        super().__init__()
        self.cfg = cfg
        self.blocks = nn.ModuleList(
            DecoderBlock(cfg) for _ in range(cfg.decoder_layers)
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(cfg.embed_dim),
            nn.Linear(cfg.embed_dim, cfg.embed_dim),
            nn.GELU(),
            nn.Linear(cfg.embed_dim, cfg.embed_dim),
        )
        self.log_scale = nn.Parameter(torch.tensor(math.log(cfg.decoder_scale)))

    def forward(self, frames, queries, frame_mask=None):
        b = frames.shape[0]
        q = queries.unsqueeze(0).expand(b, -1, -1)
        for block in self.blocks:
            q = block(
                q,
                frames,
                frame_mask,
                use_self=self.cfg.decoder_self,
                use_cross=self.cfg.decoder_cross,
            )
        c = self.classifier(q)
        cos = torch.einsum(
            "bte,bve->btv",
            torch.nn.functional.normalize(frames, dim=-1),
            torch.nn.functional.normalize(c, dim=-1),
        )
        logits = self.log_scale.exp() * cos
        return {
            "frame_logits": logits,
            "presence": torch.sigmoid(logits),
            "cos": cos,
            "query_emb": c,
        }


class FrameMLPHead(nn.Module):
    """Cosine head with a parameter-matched MLP adapter (capacity control)."""

    def __init__(self, cfg: YOLIOConfig):
        super().__init__()
        hidden = cfg.embed_dim * 4
        self.adapter = nn.Sequential(
            nn.LayerNorm(cfg.embed_dim),
            nn.Linear(cfg.embed_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, cfg.embed_dim),
        )
        self.log_scale = nn.Parameter(torch.tensor(math.log(cfg.decoder_scale)))

    def forward(self, frames, queries, frame_mask=None):
        f = frames + self.adapter(frames)
        q = queries + self.adapter(queries).unsqueeze(0)
        cos = torch.einsum(
            "bte,bve->btv",
            torch.nn.functional.normalize(f, dim=-1),
            torch.nn.functional.normalize(q, dim=-1),
        )
        logits = self.log_scale.exp() * cos
        return {
            "frame_logits": logits,
            "presence": torch.sigmoid(logits),
            "cos": cos,
        }


def build_head(cfg: YOLIOConfig) -> nn.Module:
    return {
        "frame": FrameHead,
        "red": REDHead,
        "event": EventHead,
        "proposal": ProposalHead,
        "decoder": DecoderHead,
        "frame_mlp": FrameMLPHead,
    }[cfg.head](cfg)
