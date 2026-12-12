import math
from typing import Optional

import torch

from src.callbacks.base import Callback, TrainContext, TrainerState


class LRSchedulerCallback(Callback):
    """Wraps a torch scheduler; step per optimizer step or per validation."""

    def __init__(
        self,
        scheduler,
        step_kind: str = "step",
        monitor: str = "val_loss",
        start_epoch: int = 0,
    ):
        assert step_kind in ("step", "epoch", "validation")
        self.scheduler = scheduler
        self.step_kind = step_kind
        self.monitor = monitor
        # The reference holds the LR constant for the first `start_epoch`
        # epochs, then anneals (config.yaml: start_scheduler_epoch=20).
        self.start_epoch = start_epoch
        self.signature: dict = {}  # config + base LRs, set by build_lr_scheduler

    def state_dict(self) -> dict:
        return {
            "signature": self.signature,
            "scheduler": self.scheduler.state_dict(),
            "lr": [g["lr"] for g in self.scheduler.optimizer.param_groups],
        }

    def on_resume(self, ctx: TrainContext, state: dict) -> None:
        # Same schedule: continue it. A changed lr or lr_scheduler block (an
        # extension run) starts the new schedule from the configured LR.
        if state and state["signature"] != self.signature and ctx.same_run:
            raise ValueError(
                "resume: lr or lr_scheduler changed within the same run; restore "
                "the config or use a new run_name"
            )
        if not state or state["signature"] != self.signature:
            print("  [lr_scheduler] starting the configured schedule from step 0")
            return
        self.scheduler.load_state_dict(state["scheduler"])
        for group, lr in zip(ctx.optimizer.param_groups, state["lr"]):
            group["lr"] = lr

    def on_step_end(self, ctx: TrainContext, state: TrainerState) -> None:
        if self.step_kind == "step" and state.epoch >= self.start_epoch:
            self.scheduler.step()

    def on_epoch_end(self, ctx: TrainContext, state: TrainerState) -> None:
        # `t_max` in the configs is expressed in epochs; stepping once per
        # epoch is what makes the cosine actually anneal.
        if self.step_kind == "epoch" and state.epoch >= self.start_epoch:
            self.scheduler.step()

    def on_validation_end(self, ctx: TrainContext, state: TrainerState) -> None:
        if self.step_kind == "validation" and state.epoch >= self.start_epoch:
            value = state.get(self.monitor)
            if value is not None:
                self.scheduler.step(value)


def build_lr_scheduler(
    optimizer: torch.optim.Optimizer, cfg: Optional[dict]
) -> Optional[LRSchedulerCallback]:
    """Build a scheduler from {"type": "step"|"cosine"|"warmup_cosine"|"plateau"|"none"}."""
    base_lrs = [g["lr"] for g in optimizer.param_groups]
    callback = _build_lr_scheduler(optimizer, cfg)
    if callback is not None:
        callback.signature = {"cfg": dict(cfg), "base_lrs": base_lrs}
    return callback


def _build_lr_scheduler(
    optimizer: torch.optim.Optimizer, cfg: Optional[dict]
) -> Optional[LRSchedulerCallback]:
    if not cfg:
        return None
    sched_type = cfg.get("type", "none")
    if sched_type == "none":
        return None

    if sched_type == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=cfg.get("step_size", 50), gamma=cfg.get("gamma", 0.5)
        )
        return LRSchedulerCallback(
            scheduler, step_kind="step", start_epoch=cfg.get("start_epoch", 0)
        )

    if sched_type == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cfg.get("t_max", 200), eta_min=cfg.get("eta_min", 0.0)
        )
        # t_max is epochs in every config; step per epoch unless overridden.
        return LRSchedulerCallback(
            scheduler,
            step_kind=cfg.get("step_unit", "epoch"),
            start_epoch=cfg.get("start_epoch", 0),
        )

    if sched_type == "warmup_cosine":
        warmup_steps = max(cfg.get("warmup_steps", 20), 1)
        total_steps = max(cfg.get("t_max", 200), warmup_steps + 1)

        def lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return (step + 1) / warmup_steps
            progress = (step - warmup_steps) / (total_steps - warmup_steps)
            return 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        return LRSchedulerCallback(
            scheduler,
            step_kind=cfg.get("step_unit", "epoch"),
            start_epoch=cfg.get("start_epoch", 0),
        )


    if sched_type == "cosine_restarts":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer,
            T_0=cfg.get("t_0", 10),
            T_mult=cfg.get("t_mult", 2),
            eta_min=cfg.get("eta_min", 0.0),
        )
        return LRSchedulerCallback(
            scheduler, step_kind="step", start_epoch=cfg.get("start_epoch", 0)
        )

    if sched_type == "onecycle":
        total_steps = cfg.get("total_steps")
        if not total_steps:
            raise ValueError("onecycle needs total_steps")
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=cfg.get("max_lr", optimizer.param_groups[0]["lr"]),
            total_steps=int(total_steps),
            pct_start=cfg.get("pct_start", 0.3),
            div_factor=cfg.get("div_factor", 25.0),
            final_div_factor=cfg.get("final_div_factor", 1e4),
        )
        return LRSchedulerCallback(
            scheduler, step_kind="step", start_epoch=cfg.get("start_epoch", 0)
        )

    if sched_type == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode=cfg.get("mode", "min"),
            factor=cfg.get("factor", 0.5),
            patience=cfg.get("patience", 3),
        )
        return LRSchedulerCallback(
            scheduler,
            step_kind="validation",
            monitor=cfg.get("monitor", "val_loss"),
            start_epoch=cfg.get("start_epoch", 0),
        )

    raise ValueError(f"unknown lr_scheduler type: {sched_type!r}")
