"""Training-loop settings, separate from `src.config.YOLIOConfig` (architecture
only). Loaded from a YAML file in `configs/` (one file per configuration); CLI flags win.
"""

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional, Union

from src.utils.io_utils import read_yaml


# Keys each free-form config block understands.
_BLOCK_KEYS = {
    "augment": {
        "time_shift",
        "time_mask",
        "time_mask_prob",
        "feature_dropout",
        "noise_std",
        "mixup_prob",
        "mixup_alpha",
    },
    "ema": {"enabled", "decay", "warmup"},
    "wd_schedule": {"enabled", "type", "eta_min"},
    "lr_scheduler": {
        "type",
        "start_epoch",
        "step_unit",
        "step_size",
        "gamma",
        "t_max",
        "eta_min",
        "warmup_steps",
        "t_0",
        "t_mult",
        "total_steps",
        "max_lr",
        "pct_start",
        "div_factor",
        "final_div_factor",
        "mode",
        "factor",
        "patience",
        "monitor",
    },
}


@dataclass
class TrainingConfig:
    # --- data (see src/data.py for the cache layout) ---
    cache_dir: str = "data/cache/synthetic/v0"
    train_split: str = "train"
    val_split: Optional[str] = (
        "val"  # held-out AS-Strong split; selection happens here only
    )
    test_split: Optional[str] = None  # never used for selection (rule 1)
    # Labels allowed in training episodes (e.g. configs/splits/as_partial_base.txt).
    # None = every label in the query bank.
    train_labels_file: Optional[str] = None
    # Labels scored at validation. None = every label present in the val split.
    val_labels_file: Optional[str] = None
    clip_seconds: float = 10.0
    episode_k: int = 10  # episode size K; 0 = full vocabulary
    seed: int = 0
    # Ancestor augmentation (class queries only). An
    # annotated child is a positive for its hypernyms, in training and validation;
    # false ignores those pairs instead.
    ancestor_aug: bool = True
    # `source` names (clips.tsv) that annotate only their own taxonomy: their
    # other classes are ignored in training instead of counted as negatives.
    # [] treats every source as exhaustive.
    partial_sources: Optional[list] = field(
        default_factory=lambda: ["desed", "desed_synth", "urbansed", "realdesed"]
    )
    # Caption corpora have incomplete labels: "mask" ignores unmentioned
    # queries as negatives; "all" keeps the old behaviour.
    caption_negative: str = "mask"
    # Per-corpus sampling weights, e.g. {audioset: 1, tacos: 5, clotho: 4}.
    corpus_weights: Optional[dict] = None
    # Clip sampling: "uniform" or "rare" (inverse class-frequency weights).
    clip_sampling: str = "uniform"
    clip_sampling_power: float = 0.5
    # A cache whose events.tsv/clips.tsv name clips with no feature file raises.
    # true accepts it for the train split only (a deliberate local subset).
    allow_missing_features: bool = False

    # --- output ---
    ckpt_dir: str = "checkpoints"
    result_dir: str = "results"
    run_name: Optional[str] = None

    # --- optimisation ---
    epochs: int = 40
    batch_size: int = 64
    accum_steps: int = 1
    num_workers: int = 0
    pin_memory: bool = False
    # DataLoader throughput knobs.
    persistent_workers: bool = False
    prefetch_factor: int = 2
    drop_last: bool = False
    # Hold the training set on the training device and build batches there.
    # Needs episode_k: 0, no augment and room for the float16 features.
    data_on_device: bool = False
    # Ampere+ speed: TF32 matmul and cuDNN autotuning.
    tf32: bool = True
    cudnn_benchmark: bool = True
    amp: bool = False
    lr: float = 1e-3
    weight_decay: float = 1e-3
    # Feature-space augmentation: time_shift, time_mask, feature_dropout,
    # noise_std, mixup_prob, mixup_alpha.
    augment: Optional[dict] = None
    optimizer: str = "adamw"
    optimizer_kwargs: Optional[dict] = None
    # Optional weight-decay schedule: {"type": "cosine", "eta_min": 0.0}.
    wd_schedule: Optional[dict] = None
    grad_clip: float = 5.0
    log_every: int = 50
    eval_every: int = 1
    ckpt_every: int = 10

    # YOLIOConfig overrides, e.g. {"head": "event", "vocab_refine": true}.
    # feat_dim / query_dim are set from the cache at runtime.
    arch: Optional[dict] = None
    # src.modules.loss.LossWeights overrides.
    loss: Optional[dict] = None

    # --- callbacks ---
    lr_scheduler: Optional[dict] = None
    early_stopping: Optional[dict] = None
    ema: Optional[dict] = None  # {"enabled": true, "decay": 0.999}
    save_best: bool = True
    best_metric: str = "frame_map"  # validation proxy; PSDS1 is computed every psds_every epochs
    best_mode: str = "max"
    # On an equal primary metric, compare this secondary (e.g. frame_map).
    tie_breaker: Optional[str] = None
    tie_mode: str = "max"
    # PSDS1 on the held-out split every N epochs (0 = off). Selection on PSDS is
    # the protocol used here; frame mAP cannot see boundaries.
    psds_every: int = 0
    psds_max_clips: int = 256
    # PSDS1 with alpha_st=0 is the default contract; RealDESED also reports
    # alpha_st=1 for comparability. psds_macro adds the per-class average.
    psds_alpha_st: float = 0.0
    psds_macro: bool = True
    # Event-level panel: fixed operating point, 9-frame median filter.
    event_threshold: float = 0.5
    event_median_width: int = 9
    # Cap validation scoring on large splits; 0 = all.
    eval_max_clips: int = 1024
    event_panel: bool = True
    # Cap the pure-Python event panel within that view; 0 = all.
    event_max_clips: int = 256

    resume_from: Optional[str] = None
    # Resuming a checkpoint that lacks optimizer, RNG or callback state raises;
    # true accepts the restart of whatever is missing.
    resume_allow_partial_state: bool = False

    def __post_init__(self) -> None:
        for block, known in _BLOCK_KEYS.items():
            # A misspelled key would otherwise be a silent no-op.
            unknown = set(getattr(self, block) or {}) - known
            if unknown:
                raise ValueError(f"unknown {block} keys: {sorted(unknown)}")
        if self.caption_negative not in ("mask", "all"):
            raise ValueError(
                "caption_negative must be 'mask' or 'all', "
                f"got {self.caption_negative!r}"
            )
        if self.clip_sampling not in ("uniform", "rare"):
            raise ValueError(
                f"clip_sampling must be 'uniform' or 'rare', got {self.clip_sampling!r}"
            )
        if self.clip_sampling_power < 0:
            raise ValueError(
                f"clip_sampling_power must be >= 0, got {self.clip_sampling_power}"
            )
        if self.optimizer != "adamw":
            raise ValueError(f"unknown optimizer {self.optimizer!r}; this release has adamw only")
        if self.best_mode not in ("min", "max") or self.tie_mode not in ("min", "max"):
            raise ValueError("best_mode and tie_mode must be 'min' or 'max'")
        if not 0.0 < self.event_threshold < 1.0:
            raise ValueError(
                f"event_threshold must be in (0, 1), got {self.event_threshold}"
            )
        if self.eval_max_clips < 0 or self.event_max_clips < 0:
            raise ValueError(
                "eval_max_clips and event_max_clips must be >= 0, got "
                f"{self.eval_max_clips} and {self.event_max_clips}"
            )
        if self.event_median_width < 1:
            raise ValueError(
                f"event_median_width must be >= 1, got {self.event_median_width}"
            )
        if self.psds_every < 0:
            raise ValueError(f"psds_every must be >= 0, got {self.psds_every}")
        if self.best_metric in ("psds1", "psds1_macro") and self.psds_every <= 0:
            raise ValueError(
                "best_metric='psds1' requires psds_every > 0; otherwise the "
                "monitor is never computed and no checkpoint is selected"
            )


def load_training_config(
    config_path: Optional[Union[str, Path]] = None, **cli_overrides
) -> TrainingConfig:
    """Defaults <- YAML <- CLI overrides (only keys the caller actually passed)."""
    cfg = TrainingConfig()

    if config_path is not None:
        yaml_data = read_yaml(config_path)
        known_fields = set(asdict(cfg).keys())
        for key, value in yaml_data.items():
            if key not in known_fields:
                raise ValueError(
                    f"unknown training config key {key!r} in {config_path}"
                )
            setattr(cfg, key, value)

    for key, value in cli_overrides.items():
        if value is not None:
            setattr(cfg, key, value)

    cfg.__post_init__()  # YAML/CLI values bypass the dataclass constructor
    return cfg
