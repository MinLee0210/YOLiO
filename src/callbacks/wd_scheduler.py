"""Optional weight-decay schedule (cosine or linear) over epochs."""

import math
from typing import List

from src.callbacks.base import Callback, TrainContext, TrainerState


class WeightDecayScheduler(Callback):
    def __init__(self, total_epochs: int, eta_min: float = 0.0, mode: str = "cosine"):
        if total_epochs < 1:
            raise ValueError("total_epochs must be >= 1")
        if mode not in ("cosine", "linear"):
            raise ValueError(f"wd schedule must be cosine/linear, got {mode!r}")
        self.total_epochs = total_epochs
        self.eta_min = eta_min
        self.mode = mode
        self.base: List[float] = []
        self._current: List[float] = []

    def on_train_start(self, ctx: TrainContext) -> None:
        self.base = [float(g.get("weight_decay", 0.0)) for g in ctx.optimizer.param_groups]

    def state_dict(self) -> dict:
        return {"base": self.base, "current": self._current}

    def on_resume(self, ctx: TrainContext, state: dict) -> None:
        if state and state.get("base") != self.base and ctx.same_run:
            raise ValueError("resume: weight_decay changed within the same run")
        if state.get("base") != self.base or not state.get("current"):
            return
        self._current = list(state["current"])
        for group, value in zip(ctx.optimizer.param_groups, self._current):
            group["weight_decay"] = value

    def on_validation_end(self, ctx: TrainContext, state: TrainerState) -> None:
        if not self.base:
            return
        progress = min(max(state.epoch / self.total_epochs, 0.0), 1.0)
        if self.mode == "cosine":
            factor = 0.5 * (1.0 + math.cos(math.pi * progress))
        else:
            factor = 1.0 - progress
        for group, base in zip(ctx.optimizer.param_groups, self.base):
            group["weight_decay"] = self.eta_min + (base - self.eta_min) * factor
        self._current = [g["weight_decay"] for g in ctx.optimizer.param_groups]


__all__ = ["WeightDecayScheduler"]
