from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import torch


@dataclass
class TrainerState:
    """Snapshot passed to callbacks at a validation/logging point."""

    step: int
    train_loss: float
    epoch: int = 0
    val_loss: Optional[float] = None
    extra: dict = field(default_factory=dict)

    def get(self, key: str) -> Optional[float]:
        """Look up a monitored quantity by name — checks the named fields
        first (train_loss/val_loss/epoch/step), then falls back to `extra`.
        """
        if key in ("train_loss", "val_loss", "epoch", "step"):
            return getattr(self, key)
        return self.extra.get(key)


@dataclass
class TrainContext:
    """References a callback needs to act (save a checkpoint, read config)
    without the training loop having to know which callbacks care about what.
    """

    model: torch.nn.Module
    optimizer: torch.optim.Optimizer
    ckpt_dir: Path
    cfg_dict: dict = field(default_factory=dict)
    direction: str = ""
    text_tower: Optional[torch.nn.Module] = None
    log_file: Optional[str] = None
    result_dir: Optional[Path] = None
    # Resuming into the directory the checkpoint came from.
    same_run: bool = False


class Callback:
    """Base callback: override any subset of hooks."""

    def on_train_start(self, ctx: TrainContext) -> None:
        pass

    def state_dict(self) -> dict:
        """What an epoch checkpoint must keep for `on_resume`."""
        return {}

    def on_resume(self, ctx: TrainContext, state: dict) -> None:
        """Called after `on_train_start`, once model and optimizer are restored.
        `state` is this callback's `state_dict()`, or {} for an older checkpoint.
        """

    def on_step_end(self, ctx: TrainContext, state: TrainerState) -> None:
        pass

    def on_validation_start(self, ctx: TrainContext) -> None:
        pass

    def on_validation_end(self, ctx: TrainContext, state: TrainerState) -> None:
        pass

    def on_epoch_end(self, ctx: TrainContext, state: TrainerState) -> None:
        pass

    def on_train_end(self, ctx: TrainContext) -> None:
        pass
