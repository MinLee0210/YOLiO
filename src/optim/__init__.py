"""Optimizer registry for YOLiO training."""

from typing import Iterable, Optional

import torch


OPTIMIZERS = ("adamw",)


def _groups(
    model: torch.nn.Module,
    extra_params: Optional[Iterable[torch.nn.Parameter]],
    lr: float,
    weight_decay: float,
    extra_lr: Optional[float],
):
    groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": lr,
               "weight_decay": weight_decay}]
    extra = [p for p in (extra_params or []) if p.requires_grad]
    if extra:
        groups.append(
            {"params": extra, "lr": extra_lr or lr, "weight_decay": weight_decay}
        )
    return groups


def build_optimizer(
    model: torch.nn.Module,
    lr: float,
    weight_decay: float,
    name: str = "adamw",
    kwargs: Optional[dict] = None,
    extra_params: Optional[Iterable[torch.nn.Parameter]] = None,
    extra_lr: Optional[float] = None,
):
    """Build the AdamW optimizer used by every release configuration."""
    name = (name or "adamw").lower()
    kwargs = dict(kwargs or {})
    if name not in OPTIMIZERS:
        raise ValueError(f"optimizer must be one of {OPTIMIZERS}, got {name!r}")

    if name == "adamw":
        return torch.optim.AdamW(
            _groups(model, extra_params, lr, weight_decay, extra_lr), **kwargs
        )


def set_optimizer_mode(optimizer, training: bool) -> None:
    """Toggle optimizers that carry train/eval state (Schedule-Free).

    Schedule-Free AdamW must be in train mode for ``step`` and in eval mode for
    validation. Plain PyTorch optimizers have no such state, so this is a no-op
    for them.
    """
    method = getattr(optimizer, "train" if training else "eval", None)
    if callable(method):
        method()


__all__ = ["OPTIMIZERS", "build_optimizer", "set_optimizer_mode"]
