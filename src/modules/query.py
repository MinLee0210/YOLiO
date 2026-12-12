"""Query path: text, audio-exemplar and fused queries, plus vocabulary refinement."""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import YOLIOConfig


class GatedFusion(nn.Module):
    """q = normalize(a * q_text + (1 - a) * q_audio); a starts at 0.5."""

    def __init__(self, dim: int):
        super().__init__()
        self.gate = nn.Linear(2 * dim, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def forward(self, q_text: torch.Tensor, q_audio: torch.Tensor) -> torch.Tensor:
        q_text = F.normalize(q_text, dim=-1)
        q_audio = F.normalize(q_audio, dim=-1)
        a = torch.sigmoid(self.gate(torch.cat([q_text, q_audio], dim=-1)))
        return F.normalize(a * q_text + (1.0 - a) * q_audio, dim=-1)


class QueryAdapter(nn.Module):
    """ReZero SwiGLU adapter over the query matrix (YOLOE RepRTA), identity at init."""

    def __init__(self, cfg: YOLIOConfig):
        super().__init__()
        hidden = cfg.embed_dim * cfg.query_adapter_factor
        self.norm = nn.LayerNorm(cfg.embed_dim)
        self.up = nn.Linear(cfg.embed_dim, 2 * hidden)  # gate + value
        self.down = nn.Linear(hidden, cfg.embed_dim)
        self.alpha = nn.Parameter(torch.zeros(1))
        # `down` must NOT be zero-initialised: with alpha=0 and a zero block
        # output, neither alpha nor `up` receives a gradient (a deadlock).
        nn.init.zeros_(self.down.bias)

    def forward(self, queries: torch.Tensor) -> torch.Tensor:
        x = self.norm(queries)
        gate, value = self.up(x).chunk(2, dim=-1)
        return queries + self.alpha * self.down(F.silu(gate) * value)


class OntologySmoother(nn.Module):
    """Parameter-free: q + alpha * mean of the ontology-related queries.

    queries (V, E), related (V, V) bool -> (V, E).
    """

    def __init__(self, alpha: float = 1.0):
        super().__init__()
        self.alpha = alpha

    def forward(self, queries: torch.Tensor, related: torch.Tensor) -> torch.Tensor:
        w = related.to(queries.dtype)
        degree = w.sum(dim=1, keepdim=True).clamp_min(1.0)
        return F.normalize(queries + self.alpha * (w @ queries) / degree, dim=-1)


class VocabRefiner(nn.Module):
    """Audio-independent self-attention over the queries. ReZero: identity at init."""

    def __init__(self, cfg: YOLIOConfig):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=cfg.embed_dim,
            nhead=cfg.vocab_heads,
            dim_feedforward=2 * cfg.embed_dim,
            dropout=cfg.dropout,
            batch_first=True,
            norm_first=True,
        )
        self.block = nn.TransformerEncoder(
            layer, num_layers=cfg.vocab_layers, enable_nested_tensor=False
        )
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, queries: torch.Tensor) -> torch.Tensor:
        """queries: (V, E) -> (V, E). No positional encoding: a vocabulary is a set."""
        delta = self.block(queries.unsqueeze(0)).squeeze(0) - queries
        return queries + self.alpha * delta


class AnchorBank(nn.Module):
    """Learnable semantic anchors + query self-attention (cacheable).

    Anchors are appended to the query matrix, one transformer block lets the
    queries read them, and a ReZero gate keeps the module at identity at init.
    It never sees the clip, so it can run once per vocabulary.
    """

    def __init__(self, cfg: YOLIOConfig):
        super().__init__()
        self.n_anchors = cfg.anchor_bank
        self.anchors = nn.Parameter(
            torch.randn(self.n_anchors, cfg.embed_dim) * 0.02
        )
        layer = nn.TransformerEncoderLayer(
            d_model=cfg.embed_dim,
            nhead=cfg.vocab_heads,
            dim_feedforward=2 * cfg.embed_dim,
            dropout=cfg.dropout,
            batch_first=True,
            norm_first=True,
        )
        self.block = nn.TransformerEncoder(
            layer, num_layers=cfg.vocab_layers, enable_nested_tensor=False
        )
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, queries: torch.Tensor) -> torch.Tensor:
        seq = torch.cat([self.anchors, queries], dim=0)
        out = self.block(seq.unsqueeze(0)).squeeze(0)
        return queries + self.alpha * (out[self.n_anchors :] - queries)


class QueryPath(nn.Module):
    def __init__(self, cfg: YOLIOConfig):
        super().__init__()
        self.cfg = cfg
        self.text_proj = (
            nn.Sequential(
                nn.LayerNorm(cfg.query_dim), nn.Linear(cfg.query_dim, cfg.embed_dim)
            )
            if cfg.query_dim > 0
            else None
        )
        self.learned = (
            nn.Embedding(cfg.learned_queries, cfg.embed_dim)
            if cfg.learned_queries > 0
            else None
        )
        self.fusion = GatedFusion(cfg.embed_dim) if cfg.use_fusion_gate else None
        self.refiner = VocabRefiner(cfg) if cfg.vocab_refine else None
        self.adapter = QueryAdapter(cfg) if cfg.query_adapter else None
        self.anchors = AnchorBank(cfg) if cfg.anchor_bank > 0 else None
        self.smoother = (
            OntologySmoother(cfg.vocab_smooth_alpha) if cfg.vocab_smooth else None
        )
        self.wildcard = (
            nn.Parameter(torch.randn(cfg.wildcard_queries, cfg.embed_dim) * 0.02)
            if cfg.wildcard_queries > 0
            else None
        )

    def wildcard_embeddings(self) -> torch.Tensor:
        """Learned "none-of-the-above" queries; empty if disabled."""
        if self.wildcard is None:
            return torch.empty(0)
        return F.normalize(self.wildcard, dim=-1)

    def encode_text(self, text: torch.Tensor) -> torch.Tensor:
        if self.text_proj is None:
            raise ValueError("model was built without a text projection (query_dim=0)")
        return self.text_proj(text)

    def forward(
        self,
        text: Optional[torch.Tensor] = None,
        audio: Optional[torch.Tensor] = None,
        query_ids: Optional[torch.Tensor] = None,
        related: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Build the normalized (V, E) vocabulary.

        text (V, query_dim) cached tower output; audio (V, E) pooled exemplars;
        query_ids (V,) learned-table indices; related (V, V) ontology adjacency.
        """
        if self.learned is not None:
            if query_ids is None:
                raise ValueError("learned queries need query_ids")
            q = F.normalize(self.learned(query_ids), dim=-1)
        elif text is not None and audio is not None:
            q_text = self.encode_text(text)
            if self.fusion is None:
                q = F.normalize(
                    F.normalize(q_text, dim=-1) + F.normalize(audio, dim=-1), dim=-1
                )
            else:
                q = self.fusion(q_text, audio)
        elif text is not None:
            q = F.normalize(self.encode_text(text), dim=-1)
        elif audio is not None:
            q = F.normalize(audio, dim=-1)
        else:
            raise ValueError("need text, audio exemplars, or learned query ids")

        if self.anchors is not None:
            q = F.normalize(self.anchors(q), dim=-1)
        if self.smoother is not None and related is not None:
            q = self.smoother(q, related)
        if self.refiner is not None:
            q = F.normalize(self.refiner(q), dim=-1)
        if self.adapter is not None:
            q = F.normalize(self.adapter(q), dim=-1)
        return q
