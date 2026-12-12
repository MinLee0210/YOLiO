from typing import Optional

import math

import torch

from src.callbacks.base import Callback, TrainContext, TrainerState
from src.utils.io_utils import save_checkpoint


class BestCheckpoint(Callback):
    """Save `<ckpt_dir>/best.pt` whenever `monitor` improves.

    On an exact tie, `tie_breaker` (if set) decides: e.g. PSDS1 is flat at 0
    early in training, but frame mAP still moves.
    """

    def __init__(
        self,
        monitor: str = "val_loss",
        mode: str = "min",
        tie_breaker: Optional[str] = None,
        tie_mode: str = "max",
    ):
        assert mode in ("min", "max"), f"mode must be 'min' or 'max', got {mode!r}"
        assert tie_mode in ("min", "max"), (
            f"tie_mode must be 'min' or 'max', got {tie_mode!r}"
        )
        self.monitor = monitor
        self.mode = mode
        self.tie_breaker = tie_breaker
        self.tie_mode = tie_mode
        self.best: Optional[float] = None
        self.best_tie: Optional[float] = None

    def _is_improvement(self, value: float, tie: Optional[float]) -> bool:
        if self.best is None:
            return True
        better = value < self.best if self.mode == "min" else value > self.best
        if better:
            return True
        if value != self.best or self.tie_breaker is None or tie is None:
            return False
        if self.best_tie is None:
            return True
        return tie > self.best_tie if self.tie_mode == "max" else tie < self.best_tie

    def on_resume(self, ctx: TrainContext, state: dict) -> None:
        # Continuing a run: keep its best.pt unless it is actually beaten.
        path = ctx.ckpt_dir / "best.pt"
        if not path.exists():
            return
        extra = torch.load(path, map_location="cpu", weights_only=False)["extra"]
        if extra.get("monitor") != self.monitor and ctx.same_run:
            raise ValueError(
                f"resume: best.pt was selected on {extra.get('monitor')!r}, "
                f"this config monitors {self.monitor!r}"
            )
        if extra.get("monitor") == self.monitor:
            self.best = extra.get("monitor_value")
            self.best_tie = extra.get("tie_value")

    def on_validation_end(self, ctx: TrainContext, state: TrainerState) -> None:
        value = state.get(self.monitor)
        if value is None:
            available = sorted(
                set(state.extra) | {"train_loss", "val_loss", "epoch", "step"}
            )
            raise KeyError(
                f"BestCheckpoint monitor {self.monitor!r} is not in TrainerState "
                f"(available: {available}). A typo here would otherwise train for "
                "the full schedule and never save best.pt."
            )
        if isinstance(value, float) and math.isnan(value):
            return  # metric not computed this epoch (e.g. PSDS every N epochs)
        tie = state.get(self.tie_breaker) if self.tie_breaker else None
        if isinstance(tie, float) and math.isnan(tie):
            tie = None
        if not self._is_improvement(value, tie):
            return

        self.best = value
        self.best_tie = tie
        path = ctx.ckpt_dir / "best.pt"
        save_checkpoint(
            ctx.model,
            ctx.optimizer,
            state.step,
            path,
            extra={
                "cfg": ctx.cfg_dict,
                "monitor": self.monitor,
                "monitor_value": value,
                "tie_value": tie,
                "text_tower": (
                    ctx.text_tower.state_dict()
                    if getattr(ctx, "text_tower", None) is not None
                    else None
                ),
            },
        )
        print(f"  [BestCheckpoint] new best {self.monitor}={value:.4f} -> {path}")
