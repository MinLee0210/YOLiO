"""YOLiO architecture config, saved into every checkpoint.

features -> AudioPath -> frame emb (B, T, E)
text / exemplars -> QueryPath -> queries (V, E)
head: frame | red | event | proposal
"""

from dataclasses import dataclass

HEAD_TYPES = ("frame", "red", "event", "proposal", "decoder", "frame_mlp")
ATTENTION_NECK_TYPES = ("transformer", "hybrid")
NECK_TYPES = ("bigru", "gru", "none", *ATTENTION_NECK_TYPES)
CALIBRATION_TYPES = ("global", "per_query")
QUERY_MODES = ("text", "audio", "fused")
DFL_SPACINGS = ("linear", "log")
TEXT_TOWERS = ("cached",)

# Fixed technical decision: output temporal resolution >= 25 fps.
MIN_OUT_FPS = 25.0


def _check_choice(name: str, value: str, choices: tuple[str, ...]) -> None:
    if value not in choices:
        raise ValueError(f"{name} must be one of {choices}, got {value!r}")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


@dataclass
class YOLIOConfig:
    # --- audio path -------------------------------------------------------
    backbone: str = "atst_frame"  # cached encoder name
    feat_dim: int = 0  # set at runtime from the feature cache
    feat_fps: float = 25.0
    out_fps: float = 25.0  # output frame rate; features are upsampled if lower
    d_model: int = 256
    neck: str = "bigru"
    neck_layers: int = 2
    dropout: float = 0.1
    # Causal neck for streaming; lookahead_ms gives output t up to t + L.
    causal: bool = False
    lookahead_ms: float = 0.0

    # --- query path -------------------------------------------------------
    query_dim: int = 0  # text-tower output dim; set at runtime from the cache
    embed_dim: int = 256
    # >0 replaces text queries by learned class embeddings.
    learned_queries: int = 0
    use_fusion_gate: bool = False  # W4: gated text+audio fusion
    # Learned "none-of-the-above" queries; 0 disables.
    wildcard_queries: int = 0
    # ReZero SwiGLU adapter on the query matrix (YOLOE RepRTA analogue).
    query_adapter: bool = False
    query_adapter_factor: int = 4
    # Learnable semantic anchors + query self-attention; cacheable.
    anchor_bank: int = 0

    # --- vocabulary refinement -----------------------------------
    vocab_refine: bool = False
    vocab_layers: int = 1
    vocab_heads: int = 4
    # Parameter-free ontology smoothing, the H1 lower bound.
    vocab_smooth: bool = False
    vocab_smooth_alpha: float = 1.0

    # --- scoring / calibration -----------------------------------
    calibration: str = "global"
    init_logit_scale: float = 10.0  # tau at init
    init_logit_bias: float = -5.0  # b at init (sparse positives)

    # --- head ----------------------------------------------------
    head: str = "frame"
    event_hidden: int = 64
    dfl_bins: int = 64  # bins per side for the onset/offset distribution
    dfl_spacing: str = "log"  # log spends its resolution near 0 s
    # Log-spacing scale in seconds. 0.1 gives 7 ms bins at zero and 740 ms at
    # 10 s (18 frames at 25 fps); 1.0 gives ~38 ms to ~420 ms, which matches
    # the frame grid much better.
    dfl_log_scale: float = 1.0
    max_event_s: float = 10.0

    # --- class-agnostic proposal head ("proposal") ------------------------
    proposal_hidden: int = 64
    proposal_layers: int = 2
    proposal_topk: int = 16  # proposals per clip scored against the vocabulary

    # --- two-rate boundary refiner ----------------------------------------
    refine: bool = False
    refine_fps: float = 50.0
    refine_hidden: int = 32

    # --- clip-level auxiliary path ----------------------------------------
    clip_head: bool = False
    # Multiply frame presence by the clip-level prior.
    clip_gate: bool = False
    # Rank event-head proposals by presence * quality at inference. Training
    # turns it off when the loss leaves the quality channel unsupervised.
    quality_rank: bool = True
    # Cross-attention query decoder used by head="decoder".
    decoder_layers: int = 2
    decoder_heads: int = 8
    decoder_ff_mult: int = 2
    decoder_dropout: float = 0.1
    decoder_scale: float = 10.0
    decoder_self: bool = True
    decoder_cross: bool = True

    # --- text tower: only "cached" (learned class queries ignore text) ----
    text_tower: str = "cached"

    def __post_init__(self) -> None:
        _check_choice("head", self.head, HEAD_TYPES)
        _check_choice("neck", self.neck, NECK_TYPES)
        _check_choice("calibration", self.calibration, CALIBRATION_TYPES)
        _check_choice("dfl_spacing", self.dfl_spacing, DFL_SPACINGS)
        _check_choice("text_tower", self.text_tower, TEXT_TOWERS)

        _require(
            self.out_fps >= MIN_OUT_FPS,
            f"out_fps={self.out_fps} violates the >= {MIN_OUT_FPS} fps rule",
        )
        _require(
            0 < self.feat_fps <= self.out_fps,
            f"feat_fps must be in (0, out_fps]; got {self.feat_fps} vs {self.out_fps}",
        )
        _require(
            0.0 <= self.dropout < 1.0,
            f"dropout must be in [0, 1), got {self.dropout}",
        )
        _require(
            self.embed_dim > 0 and self.d_model > 0,
            "embed_dim and d_model must be > 0",
        )
        _require(
            not self.clip_gate or self.clip_head,
            "clip_gate needs clip_head=True",
        )
        _require(self.decoder_layers >= 1, "decoder_layers must be >= 1")
        _require(self.decoder_heads >= 1, "decoder_heads must be >= 1")
        _require(
            self.embed_dim % self.decoder_heads == 0,
            "embed_dim must be divisible by decoder_heads",
        )
        _require(self.decoder_ff_mult >= 1, "decoder_ff_mult must be >= 1")
        _require(
            not (self.vocab_refine or self.anchor_bank)
            or self.embed_dim % self.vocab_heads == 0,
            "embed_dim must be divisible by vocab_heads",
        )
        _require(self.anchor_bank >= 0, "anchor_bank must be >= 0")
        _require(self.dfl_bins >= 2, "dfl_bins must be >= 2")
        _require(self.dfl_log_scale > 0, "dfl_log_scale must be > 0")
        _require(
            self.proposal_topk >= 1,
            f"proposal_topk must be >= 1, got {self.proposal_topk}",
        )
        _require(
            self.proposal_layers >= 1,
            f"proposal_layers must be >= 1, got {self.proposal_layers}",
        )
        _require(
            self.proposal_hidden >= 1 and self.refine_hidden >= 1,
            "proposal_hidden and refine_hidden must be >= 1",
        )
        _require(
            not self.query_adapter or self.query_adapter_factor >= 1,
            "query_adapter_factor must be >= 1 when query_adapter is on",
        )
        _require(
            not self.refine or self.refine_fps >= self.out_fps,
            f"refine_fps={self.refine_fps} must be >= out_fps={self.out_fps}",
        )
        _require(self.lookahead_ms >= 0, "lookahead_ms must be >= 0")
        _require(
            not self.causal or self.neck in ("gru", "none"),
            "causal=True needs neck='gru' or 'none'",
        )
        if self.neck in ATTENTION_NECK_TYPES:
            _require(
                self.neck_layers == 2, f"neck={self.neck!r} requires neck_layers=2"
            )
        _require(
            self.neck != "hybrid" or self.d_model % 2 == 0,
            "neck='hybrid' requires an even d_model",
        )
        _require(
            self.lookahead_ms <= 0 or self.causal,
            "lookahead_ms only applies with causal=True",
        )
        _require(
            self.feat_dim >= 0 and self.query_dim >= 0 and self.learned_queries >= 0,
            "feat_dim / query_dim / learned_queries must be >= 0",
        )
        _require(self.wildcard_queries >= 0, "wildcard_queries must be >= 0")
