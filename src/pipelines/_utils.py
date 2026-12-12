"""Presentation helpers for the training entrypoint (printing only)."""

import json
from dataclasses import asdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from src.config import YOLIOConfig
from src.pipelines.config import TrainingConfig

WIDTH = 72


def banner(title: str) -> None:
    print(f"\n{title}\n{'-' * WIDTH}")


def indent(text: str, spaces: int = 2) -> str:
    pad = " " * spaces
    return "\n".join(pad + line for line in text.splitlines())


def _forward_check(model, batch, device, text_bank) -> str:
    """A no-grad forward on a real batch, before any training step."""
    from src.pipelines.eval import run_batch

    was_training = model.training
    model.eval()
    with torch.no_grad():
        out = run_batch(model, batch, text_bank, device)
    model.train(was_training)
    shapes = "  ".join(
        f"{k} {tuple(v.shape)}" for k, v in out.items() if isinstance(v, torch.Tensor)
    )
    return f"features {tuple(batch['features'].shape)} -> {shapes}"


def announce_training(
    *,
    model: torch.nn.Module,
    model_cfg: YOLIOConfig,
    train_cfg: TrainingConfig,
    train_loader: DataLoader,
    train_dataset: Dataset,
    device: torch.device,
    run_name: str,
    ckpt_dir: Path,
    result_dir: Path,
    text_bank: torch.Tensor,
) -> None:
    """Print configs, one episode batch, and the model layout before training."""
    print("\n" + "=" * WIDTH)
    print(f"RUN  {run_name}")
    print("=" * WIDTH)
    print(f"device:      {device}   seed: {train_cfg.seed}")
    print(f"checkpoints: {ckpt_dir}")
    print(f"results:     {result_dir}")

    banner("model config (YOLIOConfig)")
    print(indent(json.dumps(asdict(model_cfg), indent=2, default=str)))
    banner("training config (TrainingConfig)")
    print(indent(json.dumps(asdict(train_cfg), indent=2, default=str)))

    batch = next(iter(train_loader))
    banner(f"data: train episode  ({len(train_dataset)} clips)")
    print(
        f"features {tuple(batch['features'].shape)}  targets {tuple(batch['targets'].shape)}"
    )
    print(
        f"vocabulary V={len(batch['query_ids'])}  "
        f"valid pairs {int(batch['valid'].sum())}/{batch['valid'].numel()}  "
        f"positive frames {batch['targets'].mean().item() * 100:.2f}%"
    )

    banner(f"model: {type(model).__name__}")
    total = 0
    for name, module in model.named_children():
        n = sum(p.numel() for p in module.parameters())
        total += n
        print(f"  {name:<20s} {n:>12,d}")
    print(f"  {'TOTAL':<20s} {total:>12,d}")

    banner("forward check (untrained)")
    if model_cfg.text_tower == "cached":
        print(_forward_check(model, batch, device, text_bank))
    else:
        print("queries come from the text tower; the first training step checks")
    print("\n" + "=" * WIDTH + "\n")
