"""YOLiO: prompt-then-detect open-vocabulary SED.

`encode_audio` runs once per clip, `compile_vocabulary` once per vocabulary, and
`score` per (clip, vocabulary). `forward` also returns `frame_emb` and
`query_emb` for analysis.
"""

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from src.config import YOLIOConfig
from src.modules.audio import AudioPath
from src.modules.heads import Calibration, ClipHead, build_head
from src.modules.query import QueryPath
from src.utils.tensor_utils import cosine, masked_mean


class YOLIO(nn.Module):
    def __init__(self, cfg: YOLIOConfig):
        super().__init__()
        if cfg.query_dim <= 0 and cfg.learned_queries <= 0:
            raise ValueError(
                "set query_dim (text tower) or learned_queries (closed set)"
            )
        self.cfg = cfg
        self.audio = AudioPath(cfg)
        self.query = QueryPath(cfg)
        self.head = build_head(cfg)
        # Clip-level auxiliary path (open-world supervision / absent-query gate).
        self.clip = ClipHead(cfg) if cfg.clip_head else None
        self.wildcard_calib = Calibration(cfg) if cfg.wildcard_queries > 0 else None

    # --- once per clip ----------------------------------------------------
    def encode_audio(
        self, features: torch.Tensor, feat_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        return self.audio(features, feat_mask)

    # --- once per query / vocabulary ---------------------------------------
    def encode_exemplars(
        self, exemplars: torch.Tensor, exemplar_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Mean embedding of K exemplar segments.

        exemplars (V, K, T, feat_dim) from other clips; exemplar_mask (V, K, T)
        1 = frame inside its segment. Returns (V, E).
        """
        V, K, T, D = exemplars.shape
        emb = self.audio(exemplars.reshape(V * K, T, D))  # (V*K, T_out, E)
        if exemplar_mask is not None:
            m = exemplar_mask.reshape(V * K, T).float()
            if emb.shape[1] != T:  # resample mask to the output frame rate
                m = torch.nn.functional.interpolate(
                    m.unsqueeze(1), size=emb.shape[1], mode="nearest"
                ).squeeze(1)
        else:
            m = None
        seg = masked_mean(emb, m, dim=1).reshape(V, K, -1)
        return seg.mean(dim=1)

    def compile_vocabulary(
        self,
        text: Optional[torch.Tensor] = None,
        exemplars: Optional[torch.Tensor] = None,
        exemplar_mask: Optional[torch.Tensor] = None,
        query_ids: Optional[torch.Tensor] = None,
        related: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Build (V, E) queries; `related` enables the ontology smoother."""
        audio = (
            self.encode_exemplars(exemplars, exemplar_mask)
            if exemplars is not None
            else None
        )
        return self.query(text=text, audio=audio, query_ids=query_ids, related=related)

    @property
    def scores_depend_on_vocabulary(self) -> bool:
        """The closed-set decoder self-attends over the queries it is given."""
        cfg = self.cfg
        return cfg.learned_queries > 0 and cfg.head == "decoder" and cfg.decoder_self

    def vocabulary(
        self,
        query_ids: torch.Tensor,
        related: Optional[torch.Tensor] = None,
        bank_related: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """(queries, columns) for learned-query inference; pass both to `forward`.

        Normally the compiled subset and no columns. When scores depend on which
        queries are present, a subset at inference would not match training (all
        learned queries), so compile the whole table and select afterwards.
        `related` is the subset's adjacency, `bank_related` the whole table's
        (needed for ontology smoothing in that second case).
        """
        if self.training or not self.scores_depend_on_vocabulary:
            return self.compile_vocabulary(query_ids=query_ids, related=related), None
        every = torch.arange(self.cfg.learned_queries, device=query_ids.device)
        full = self.compile_vocabulary(query_ids=every, related=bank_related)
        return full, query_ids

    # --- per (clip, vocabulary) --------------------------------------------
    def score(
        self,
        frame_emb: torch.Tensor,
        queries: torch.Tensor,
        frame_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        return self.head(frame_emb, queries, frame_mask=frame_mask)

    def wildcard_scores(self, frame_emb: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Frame cosine (B, T, W) and clip max (B, W) against the wildcard queries."""
        w = self.query.wildcard_embeddings()
        if w.numel() == 0:
            raise ValueError("model was built with wildcard_queries=0")
        cos = cosine(frame_emb, w)
        return {"wildcard_cos": cos, "wildcard_score": cos.max(dim=1).values}

    def forward(
        self,
        features: torch.Tensor,
        feat_mask: Optional[torch.Tensor] = None,
        text: Optional[torch.Tensor] = None,
        exemplars: Optional[torch.Tensor] = None,
        exemplar_mask: Optional[torch.Tensor] = None,
        query_ids: Optional[torch.Tensor] = None,
        queries: Optional[torch.Tensor] = None,
        related: Optional[torch.Tensor] = None,
        columns: Optional[torch.Tensor] = None,
        bank_related: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Encode the clip and score it. Pass `queries` to skip the query path.

        `columns` selects the scored queries from `queries` (see `vocabulary`).

        Always returns frame_logits, presence, frame_emb and query_emb. Heads add
        dist/onset/offset; proposal adds objectness_logits and proposal_dist;
        clip_head adds clip_logits/clip_presence; wildcards add wildcard_*.
        """
        frame_emb = self.encode_audio(features, feat_mask)
        frame_mask = None
        if feat_mask is not None:
            frame_mask = torch.nn.functional.interpolate(
                feat_mask.unsqueeze(1).float(),
                size=frame_emb.shape[1],
                mode="nearest",
            ).squeeze(1)
        if queries is None:
            if self.cfg.learned_queries > 0 and query_ids is not None:
                queries, columns = self.vocabulary(query_ids, related, bank_related)
            else:
                queries = self.compile_vocabulary(
                    text, exemplars, exemplar_mask, query_ids, related
                )
        out = self.score(frame_emb, queries, frame_mask)
        out["frame_emb"] = frame_emb
        out["query_emb"] = queries

        if self.clip is not None:
            out.update(self.clip(frame_emb, queries, frame_mask))
            if self.cfg.clip_gate:
                # Clip gate: p(frame) = sigmoid(frame logit) * p(clip).
                # float32: a float16 product saturates at exactly 1.
                frame = (
                    torch.sigmoid(out["frame_logits"].float())
                    if self.cfg.head in ("frame", "decoder", "frame_mlp")
                    else out["presence"].float()
                )
                clip = torch.sigmoid(out["clip_logits"].float())
                out["presence"] = frame * clip.unsqueeze(1)
                if self.cfg.head in ("frame", "decoder", "frame_mlp"):
                    # logit(sigmoid(a) * sigmoid(b)), which keeps the gradient of
                    # a confidently wrong positive (a clamped product loses it).
                    a = out["frame_logits"].float()
                    b = out["clip_logits"].float().unsqueeze(1).expand_as(a)
                    out["gated_logits"] = -torch.logsumexp(
                        torch.stack([-a, -b, -a - b]), dim=0
                    )
                out["gated_presence"] = True

        if self.query.wildcard is not None:
            w = self.query.wildcard_embeddings()
            wcos = cosine(frame_emb, w)  # (B, T, W)
            out["wildcard_cos"] = wcos
            out["wildcard_score"] = wcos.max(dim=1).values
            if self.wildcard_calib is not None:
                out["wildcard_logits"] = self.wildcard_calib(wcos, w)
        if columns is not None:
            for key in (
                "frame_logits",
                "presence",
                "cos",
                "clip_logits",
                "clip_presence",
                "gated_logits",
            ):
                if key in out:
                    out[key] = out[key].index_select(-1, columns)
            out["query_emb"] = out["query_emb"].index_select(0, columns)
        return out
