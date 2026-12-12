import torch

from src.callbacks.base import Callback, TrainContext, TrainerState


class EMA(Callback):
    """EMA of the floating-point model state; validation runs on the shadow.

    Append last so BestCheckpoint saves the EMA weights before `on_validation_end`
    restores the raw ones.
    """

    def __init__(self, decay: float = 0.999, warmup: int = 10):
        if not 0.0 < decay <= 1.0:
            raise ValueError(f"decay must be in (0, 1], got {decay}")
        self.decay = decay
        self.warmup = max(warmup, 0)
        self.shadow: dict[str, torch.Tensor] | None = None
        self.backup: dict[str, torch.Tensor] | None = None
        self.num_updates = 0

    def _decay(self) -> float:
        # Ramp up early so the shadow is not dominated by the first few steps.
        if self.warmup == 0:
            return self.decay
        return min(
            self.decay, (1.0 + self.num_updates) / (self.warmup + self.num_updates)
        )

    def on_train_start(self, ctx: TrainContext) -> None:
        self.shadow = {
            k: v.detach().clone()
            for k, v in ctx.model.state_dict().items()
            if v.is_floating_point()
        }
        self.num_updates = 0

    def state_dict(self) -> dict:
        return {"shadow": self.shadow, "num_updates": self.num_updates}

    def on_resume(self, ctx: TrainContext, state: dict) -> None:
        # Restart the shadow from the restored weights, not the random init.
        self.on_train_start(ctx)
        if state.get("shadow"):
            if set(state["shadow"]) != set(self.shadow):
                raise ValueError("resume: EMA state does not match this model")
            for k, v in state["shadow"].items():
                self.shadow[k].copy_(v)
            self.num_updates = int(state["num_updates"])

    def on_step_end(self, ctx: TrainContext, state: TrainerState) -> None:
        if self.shadow is None:
            return
        self.num_updates += 1
        d = self._decay()
        with torch.no_grad():
            for k, v in ctx.model.state_dict().items():
                if k in self.shadow and v.is_floating_point():
                    self.shadow[k].mul_(d).add_(v.detach(), alpha=1.0 - d)

    def on_validation_start(self, ctx: TrainContext) -> None:
        if self.shadow is None:
            return
        self.backup = {k: v.detach().clone() for k, v in ctx.model.state_dict().items()}
        ctx.model.load_state_dict({**ctx.model.state_dict(), **self.shadow})

    def on_validation_end(self, ctx: TrainContext, state: TrainerState) -> None:
        if self.backup is None:
            return
        ctx.model.load_state_dict(self.backup)
        self.backup = None
