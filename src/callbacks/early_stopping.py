import math
from typing import Optional

from src.callbacks.base import Callback, TrainContext, TrainerState


class EarlyStopping(Callback):
    """Stop training when `monitor` hasn't improved for `patience` validation
    checks in a row. Set `enabled: false` (or omit the block) to disable.
    """

    def __init__(
        self,
        monitor: str = "val_loss",
        patience: int = 10,
        min_delta: float = 0.0,
        mode: str = "min",
    ):
        assert mode in ("min", "max"), f"mode must be 'min' or 'max', got {mode!r}"
        self.monitor = monitor
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.best: Optional[float] = None
        self.num_bad_checks = 0
        self.should_stop = False

    def _is_improvement(self, value: float) -> bool:
        if self.best is None:
            return True
        if self.mode == "min":
            return value < self.best - self.min_delta
        return value > self.best + self.min_delta

    def state_dict(self) -> dict:
        return {
            "monitor": self.monitor,
            "best": self.best,
            "num_bad_checks": self.num_bad_checks,
        }

    def on_resume(self, ctx: TrainContext, state: dict) -> None:
        # Only when continuing the same run; a new run name starts its own record.
        if state and state.get("monitor") != self.monitor and ctx.same_run:
            raise ValueError("resume: early_stopping monitor changed within the run")
        if state.get("monitor") != self.monitor or not (ctx.ckpt_dir / "best.pt").exists():
            return
        self.best = state["best"]
        self.num_bad_checks = int(state["num_bad_checks"])

    def on_validation_end(self, ctx: TrainContext, state: TrainerState) -> None:
        value = state.get(self.monitor)
        if value is None or math.isnan(value):
            return  # metric not computed this epoch (e.g. PSDS every N epochs)

        if self._is_improvement(value):
            self.best = value
            self.num_bad_checks = 0
        else:
            self.num_bad_checks += 1
            if self.num_bad_checks >= self.patience:
                self.should_stop = True
                print(
                    f"  [EarlyStopping] {self.monitor} did not improve for "
                    f"{self.patience} checks (best={self.best:.4f}) — stopping"
                )
