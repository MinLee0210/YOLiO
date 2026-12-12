"""YOLiO training entrypoint on cached features.

uv run python scripts/training/train.py --config configs/audioset_strong/bigru_d128.yaml --seed 0
"""

import argparse
import math
import os
import time
from dataclasses import asdict, fields
from pathlib import Path
from typing import Optional

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from src.callbacks import (
    EMA,
    BestCheckpoint,
    EarlyStopping,
    TrainContext,
    TrainerState,
    build_lr_scheduler,
    WeightDecayScheduler,
)
from src.config import YOLIOConfig
from src.data import (
    CachedFeatureDataset,
    EpisodeCollator,
    FullVocabCollator,
    ResidentLoader,
    QueryBank,
    corpus_weights,
    load_query_bank,
    source_coverage,
)
from src.modules.loss import LossWeights, YOLIOLoss
from src.modules.model import YOLIO
from src.optim import build_optimizer, set_optimizer_mode
from src.pipelines._utils import announce_training
from src.pipelines.config import TrainingConfig, load_training_config
from src.pipelines.eval import eval_per_epoch, format_report, run_batch
from src.utils.io_utils import read_label_list, save_checkpoint, save_json
from src.utils.model_utils import detect_device, get_run_name
from src.utils.tensor_utils import align_frame_valid, align_time

REPO_ROOT = Path(__file__).resolve().parents[2]
# Heads whose loss supervises the clip path in `mode: main`.
FRAME_HEADS = ("frame", "decoder", "frame_mlp")
# AMP skips a step with inf gradients and lowers its scale; this many in a row
# means the gradients are broken, not the scale.
MAX_SKIPPED_STEPS = 20


def _flat_loss_stats(stats: dict[str, list[float]]) -> dict[str, float]:
    """Flatten per-term numerator/denominator accumulators for logging."""
    out: dict[str, float] = {}
    for name, (num, den) in stats.items():
        out[f"loss_{name}_num"] = float(num)
        out[f"loss_{name}_den"] = float(den)
    return out


def build_model(model_cfg: YOLIOConfig, device: torch.device) -> YOLIO:
    return YOLIO(model_cfg).to(device)


def load_best_weights(model, text_tower, ckpt_dir, device) -> Path:
    """Load ``<ckpt_dir>/best.pt`` into the live model for the final test pass.

    Training ends with the raw weights restored by the EMA callback, so scoring
    the model in place would report the last epoch, not the checkpoint that
    selection kept. Raises when no best.pt exists.
    """
    path = Path(ckpt_dir) / "best.pt"
    if not path.exists():
        raise FileNotFoundError(f"no selection checkpoint: {path}")
    raw = torch.load(path, map_location=str(device), weights_only=False)
    model.load_state_dict(raw["model"])
    text_state = raw.get("extra", {}).get("text_tower")
    if text_tower is not None and text_state is not None:
        text_tower.load_state_dict(text_state)
    return path


def _check_resume(raw, callbacks, ctx, allow_partial: bool) -> None:
    """Refuse a checkpoint that does not fit this run."""
    extra = raw.get("extra", {})
    saved_cfg = extra.get("cfg") or {}
    changed = sorted(
        k
        for k, v in saved_cfg.items()
        if k in ctx.cfg_dict and ctx.cfg_dict[k] != v
    )
    if changed:
        raise ValueError(
            f"resume: checkpoint and config disagree on {changed} "
            "(`_labels` means the query bank's label order differs)"
        )
    missing = []
    if "optimizer" not in raw:
        missing.append("optimizer")
    if not extra.get("rng"):
        missing.append("rng")
    saved = extra.get("callbacks", {})
    missing += [
        type(cb).__name__
        for cb in callbacks
        if cb.state_dict() and type(cb).__name__ not in saved
    ]
    if missing and not allow_partial:
        raise ValueError(
            f"resume: checkpoint has no state for {missing}; retrain, or set "
            "resume_allow_partial_state: true to restart those"
        )


def load_resume_state(
    path,
    model,
    optimizer,
    text_tower,
    callbacks,
    ctx,
    device,
    allow_partial: bool = False,
):
    """Restore an epoch checkpoint and return (step, first epoch to run).

    The configured LR and weight decay win over the values stored in the
    optimizer state; each callback then restores its own state where it applies.
    Call after every callback's `on_train_start`.
    """
    raw = torch.load(path, map_location=str(device), weights_only=False)
    _check_resume(raw, callbacks, ctx, allow_partial)
    model.load_state_dict(raw["model"])
    if "optimizer" in raw:
        configured = [(g["lr"], g["weight_decay"]) for g in optimizer.param_groups]
        optimizer.load_state_dict(raw["optimizer"])
        for group, (lr, wd) in zip(optimizer.param_groups, configured):
            group["lr"], group["weight_decay"] = lr, wd
            if "initial_lr" in group:
                group["initial_lr"] = lr
    set_optimizer_mode(optimizer, training=True)
    extra = raw.get("extra", {})
    if text_tower is not None and extra.get("text_tower") is not None:
        text_tower.load_state_dict(extra["text_tower"])
        print("resumed text tower")
    saved = extra.get("callbacks", {})
    for cb in callbacks:
        cb.on_resume(ctx, saved.get(type(cb).__name__, {}))
    return int(raw.get("step", 0)), int(extra.get("epoch", 0)) + 1


def rng_state(loader, scaler) -> dict:
    """Random and AMP state an epoch checkpoint needs for an exact resume."""
    state = {"torch": torch.get_rng_state(), "scaler": scaler.state_dict()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    if torch.backends.mps.is_available():
        state["mps"] = torch.mps.get_rng_state()
    gen = getattr(loader.collate_fn, "gen", None)
    if gen is not None:
        state["collator"] = gen.get_state()
    return state


def restore_rng_state(state: dict, loader, scaler) -> None:
    """Inverse of `rng_state`; call after anything that draws random numbers.

    Persistent DataLoader workers keep their own generators, so runs with
    `persistent_workers` still differ after a resume.
    """
    if not state:
        return  # only reachable with resume_allow_partial_state
    torch.set_rng_state(state["torch"].cpu())
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])
    if "mps" in state and torch.backends.mps.is_available():
        torch.mps.set_rng_state(state["mps"].cpu())
    if state.get("scaler"):
        scaler.load_state_dict(state["scaler"])
    gen = getattr(loader.collate_fn, "gen", None)
    if gen is not None and "collator" in state:
        gen.set_state(state["collator"].cpu())


def build_model_config(
    train_cfg: TrainingConfig, feat_dim: int, bank: QueryBank
) -> YOLIOConfig:
    arch = dict(train_cfg.arch or {})
    known = {f.name for f in fields(YOLIOConfig)}
    unknown = set(arch) - known
    if unknown:
        raise ValueError(f"unknown arch keys: {sorted(unknown)}")
    arch.setdefault("feat_dim", feat_dim)
    arch.setdefault("query_dim", int(bank.text.shape[1]))
    # NMS may rank by quality only if the loss supervises that channel.
    loss = LossWeights(**(train_cfg.loss or {}))
    arch.setdefault("quality_rank", loss.mode == "legacy" and loss.quality > 0)
    if arch.get("learned_queries", 0) not in (0, len(bank.labels)):
        raise ValueError("learned_queries must be 0 or the size of the query bank")
    return YOLIOConfig(**arch)


def check_training_setup(
    train_cfg: TrainingConfig,
    model_cfg: YOLIOConfig,
    loss: LossWeights,
    train_ds: CachedFeatureDataset,
    eval_datasets: dict,
) -> None:
    """Refuse combinations that would train or score something other than asked."""
    head = model_cfg.head
    if model_cfg.clip_gate and head not in FRAME_HEADS:
        raise ValueError(
            f"clip_gate with head {head!r}: the gate scales the scores but is not "
            "in the loss"
        )
    clip_loss = (
        model_cfg.clip_head
        and loss.clip > 0
        and (head in FRAME_HEADS or head == "proposal" or loss.mode == "legacy")
    )
    if model_cfg.clip_head and not clip_loss and not model_cfg.clip_gate:
        raise ValueError(
            "clip_head has no loss term here (loss.clip is 0, or this head needs "
            "mode: legacy), so clip metrics would score an untrained head"
        )
    untimed = sum(not t for t in train_ds.has_timing.values())
    if untimed and not clip_loss:
        raise ValueError(
            f"{untimed} train clips have clip-level labels only and would get no "
            "gradient; set arch.clip_head: true with loss.clip > 0, or drop them"
        )
    for name, ds in eval_datasets.items():
        untimed = sum(not t for t in ds.has_timing.values())
        if untimed:
            raise ValueError(
                f"{name} has {untimed} clips without timing; they would be scored "
                "as all-negative"
            )
    if (
        head == "decoder"
        and model_cfg.decoder_self
        and model_cfg.learned_queries > 0
        and (train_cfg.episode_k > 0 or train_cfg.train_labels_file)
    ):
        raise ValueError(
            "a self-attending closed-set decoder is scored over all learned "
            "queries; train it with episode_k: 0 and no train_labels_file"
        )


def build_callbacks(
    train_cfg: TrainingConfig, optimizer
):
    callbacks = []
    lr_cb = build_lr_scheduler(optimizer, train_cfg.lr_scheduler)
    if lr_cb is not None:
        callbacks.append(lr_cb)
    if train_cfg.wd_schedule and train_cfg.wd_schedule.get("enabled", True):
        wd = train_cfg.wd_schedule
        callbacks.append(
            WeightDecayScheduler(
                total_epochs=train_cfg.epochs,
                eta_min=float(wd.get("eta_min", 0.0)),
                mode=wd.get("type", "cosine"),
            )
        )
    if train_cfg.early_stopping and train_cfg.early_stopping.get("enabled", True):
        es_kwargs = {
            k: v for k, v in train_cfg.early_stopping.items() if k != "enabled"
        }
        callbacks.append(EarlyStopping(**es_kwargs))
    if train_cfg.save_best:
        callbacks.append(
            BestCheckpoint(
                monitor=train_cfg.best_metric,
                mode=train_cfg.best_mode,
                tie_breaker=train_cfg.tie_breaker,
                tie_mode=train_cfg.tie_mode,
            )
        )
    # Last, so on_validation_end restores the raw weights after BestCheckpoint
    # has saved the EMA ones.
    if train_cfg.ema and train_cfg.ema.get("enabled", True):
        callbacks.append(
            EMA(
                decay=float(train_cfg.ema.get("decay", 0.999)),
                warmup=int(train_cfg.ema.get("warmup", 10)),
            )
        )
    return callbacks


def _label_ids(path: Optional[str], bank: QueryBank) -> Optional[list]:
    if not path:
        return None
    index = bank.index
    names = read_label_list(path)
    missing = [n for n in names if n not in index]
    if missing:
        raise ValueError(
            f"{len(missing)} labels in {path} not in query bank, e.g. {missing[:5]}"
        )
    if not names:
        raise ValueError(f"label file {path} is empty")
    return [index[n] for n in names]


def build_loaders(train_cfg: TrainingConfig, out_fps: float, device: torch.device):
    """Returns (train_loader, val_loader, test_loader, train_dataset, bank)."""
    cache = Path(train_cfg.cache_dir)
    bank = load_query_bank(cache)

    def mk(split, augment=None, allow_missing=False):
        return CachedFeatureDataset(
            cache / split,
            bank,
            out_fps,
            train_cfg.clip_seconds,
            augment=augment,
            allow_missing_features=allow_missing,
        )

    train_ds = mk(
        train_cfg.train_split, train_cfg.augment, train_cfg.allow_missing_features
    )
    if (train_cfg.partial_sources or train_cfg.corpus_weights) and not (
        train_ds.has_source
    ):
        # Without it every clip counts as exhaustively annotated AudioSet.
        raise ValueError(
            f"{train_ds.split_dir}/clips.tsv has no `source` for every clip, so "
            "partial_sources/corpus_weights cannot apply. Rebuild the cache or run "
            "scripts/data/add_source.py; set partial_sources: [] only if every "
            "clip is exhaustively annotated"
        )
    allowed = _label_ids(train_cfg.train_labels_file, bank) or list(
        range(len(bank.labels))
    )
    pin = train_cfg.pin_memory and device.type == "cuda"
    common = dict(
        num_workers=train_cfg.num_workers,
        pin_memory=pin,
        persistent_workers=train_cfg.persistent_workers and train_cfg.num_workers > 0,
        prefetch_factor=(
            train_cfg.prefetch_factor if train_cfg.num_workers > 0 else None
        ),
    )
    coverage = source_coverage(train_ds, train_cfg.partial_sources)
    for name, covered in sorted(coverage.items()):
        print(f"  partial labels: {name} covers {int(covered.sum())} classes")
    if train_cfg.episode_k <= 0:
        train_collate = FullVocabCollator(
            bank,
            allowed,
            ancestor_aug=train_cfg.ancestor_aug,
            caption_negative=train_cfg.caption_negative,
            augment=train_cfg.augment,
            coverage=coverage,
        )
    else:
        train_collate = EpisodeCollator(
            bank,
            allowed,
            train_cfg.episode_k,
            seed=train_cfg.seed,
            ancestor_aug=train_cfg.ancestor_aug,
            caption_negative=train_cfg.caption_negative,
            augment=train_cfg.augment,
            coverage=coverage,
        )
    sampler = None
    if train_cfg.corpus_weights:
        weights = corpus_weights(train_ds, train_cfg.corpus_weights)
        sampler = WeightedRandomSampler(
            weights, num_samples=len(train_ds), replacement=True
        )
    elif train_cfg.clip_sampling == "rare":
        freq: dict[int, int] = {}
        for evs in train_ds.events.values():
            for _, _, c in evs:
                freq[c] = freq.get(c, 0) + 1
        power = train_cfg.clip_sampling_power
        weights = []
        for clip in train_ds.clips:
            labels = {e[2] for e in train_ds.events[clip]}
            if not labels:
                weights.append(1.0)
                continue
            weights.append(
                sum(1.0 / max(freq.get(c, 1), 1) ** power for c in labels) / len(labels)
            )
        sampler = WeightedRandomSampler(
            torch.as_tensor(weights, dtype=torch.double),
            num_samples=len(train_ds),
            replacement=True,
        )
    if train_cfg.data_on_device:
        started = time.perf_counter()
        train_loader = ResidentLoader(
            train_ds,
            train_collate,
            train_cfg.batch_size,
            device,
            sampler=sampler,
            drop_last=train_cfg.drop_last,
            num_workers=train_cfg.num_workers,
        )
        print(
            f"  train set on {device}: {len(train_ds)} clips in "
            f"{time.perf_counter() - started:.0f} s"
        )
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=train_cfg.batch_size,
            shuffle=sampler is None,
            sampler=sampler,
            collate_fn=train_collate,
            drop_last=train_cfg.drop_last,
            **common,
        )

    def eval_loader(split: Optional[str]):
        if not split:
            return None
        if not (cache / split).exists():
            raise FileNotFoundError(f"configured split not found: {cache / split}")
        ds = mk(split)
        vocab = _label_ids(train_cfg.val_labels_file, bank) or ds.labels_present()
        return DataLoader(
            ds,
            batch_size=train_cfg.batch_size,
            shuffle=False,
            collate_fn=FullVocabCollator(
                bank,
                vocab,
                ancestor_aug=train_cfg.ancestor_aug,
                caption_negative=train_cfg.caption_negative,
            ),
            **common,
        )

    return (
        train_loader,
        eval_loader(train_cfg.val_split),
        eval_loader(train_cfg.test_split),
        train_ds,
        bank,
    )


def _grad_params(optimizer) -> list:
    return [
        p for g in optimizer.param_groups for p in g["params"] if p.grad is not None
    ]


def train_per_epoch(
    model,
    criterion,
    loader,
    optimizer,
    scaler,
    train_cfg,
    device,
    callbacks,
    ctx,
    step,
    epoch,
    text_bank,
    text_tower=None,
    labels=None,
):
    model.train()
    if text_tower is not None:
        text_tower.train()
    epoch_losses, pending = [], []
    stats_acc: dict[str, list[float]] = {}
    optimizer.zero_grad()
    last_t = time.perf_counter()

    def optimizer_step(step):
        nonlocal last_t
        params = _grad_params(optimizer)
        if params:
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(
                params, train_cfg.grad_clip or float("inf")
            )
            if torch.isfinite(grad_norm):
                scaler.skipped_steps = 0
            elif not scaler.is_enabled():
                raise FloatingPointError(
                    f"non-finite gradient at epoch {epoch} step {step + 1}"
                )
            else:
                scaler.skipped_steps = getattr(scaler, "skipped_steps", 0) + 1
                if scaler.skipped_steps >= MAX_SKIPPED_STEPS:
                    raise FloatingPointError(
                        f"AMP skipped {MAX_SKIPPED_STEPS} steps in a row at epoch "
                        f"{epoch}: gradients are non-finite"
                    )
        else:
            grad_norm = torch.tensor(0.0)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad()
        step += 1
        avg = sum(pending) / len(pending)
        now = time.perf_counter()
        elapsed = max(now - last_t, 1e-9)
        last_t = now
        extra = {
            "grad_norm": float(grad_norm),
            "clips_per_s": (train_cfg.batch_size * train_cfg.accum_steps) / elapsed,
            "weight_decay": float(optimizer.param_groups[0].get("weight_decay", 0.0)),
        }
        if torch.cuda.is_available():
            extra["gpu_mem_mb"] = torch.cuda.memory_allocated() / 1e6
        state = TrainerState(step=step, train_loss=avg, epoch=epoch, extra=extra)
        for cb in callbacks:
            cb.on_step_end(ctx, state)
        if step % train_cfg.log_every == 0 or step == 1:
            print(f"  epoch {epoch:3d}  step {step:6d}  loss={avg:.4f}")
        return step, avg

    for batch in loader:
        with torch.autocast(device_type=device.type, enabled=scaler.is_enabled()):
            out = run_batch(model, batch, text_bank, device, text_tower, labels)
            t_out = out["frame_logits"].shape[1]
            targets = align_time(batch["targets"].to(device), t_out)
            clip_t = batch.get("clip_targets")
            frame_valid = align_frame_valid(
                batch.get("frame_valid"), batch.get("feat_mask"), t_out
            )
            criterion.class_ids = batch["query_ids"].to(device)
            any_active = batch.get("any_active")
            if any_active is not None:
                any_active = align_time(any_active.to(device), t_out)
            terms = criterion(
                out,
                targets,
                batch["valid"].to(device),
                clip_targets=clip_t.to(device) if clip_t is not None else None,
                frame_valid=(
                    frame_valid.to(device) if frame_valid is not None else None
                ),
                any_active=any_active,
            )
        for name, values in terms.get("stats", {}).items():
            acc = stats_acc.setdefault(name, [0.0, 0.0])
            acc[0] += float(values["num"])
            acc[1] += float(values["den"])
        value = float(terms["total"].detach())
        if not math.isfinite(value):
            parts = {
                k: float(v.detach())
                for k, v in terms.items()
                if k not in ("total", "stats")
            }
            raise FloatingPointError(
                f"non-finite loss at epoch {epoch} step {step + 1}: {parts}, "
                f"clips {batch['clips'][:3]}"
            )
        scaler.scale(terms["total"] / train_cfg.accum_steps).backward()
        pending.append(value)
        if len(pending) == train_cfg.accum_steps:
            step, avg = optimizer_step(step)
            epoch_losses.append(avg)
            pending = []
    if pending:
        # Each batch was divided by accum_steps; this group is shorter.
        for param in _grad_params(optimizer):
            param.grad.mul_(train_cfg.accum_steps / len(pending))
        step, avg = optimizer_step(step)
        epoch_losses.append(avg)
    return (
        (sum(epoch_losses) / len(epoch_losses) if epoch_losses else float("nan")),
        step,
        stats_acc,
    )


def check_monitored(state: TrainerState, callbacks, psds_computed: bool) -> None:
    """Every metric a callback selects on must be a number when it is due."""
    if not math.isfinite(state.val_loss):
        raise FloatingPointError(f"non-finite val_loss at epoch {state.epoch}")
    for cb in callbacks:
        name = getattr(cb, "monitor", None)
        if not name or (name.startswith("psds") and not psds_computed):
            continue
        value = state.get(name)
        if value is None or not math.isfinite(value):
            raise ValueError(
                f"{type(cb).__name__} monitors {name!r}, which is {value} at epoch "
                f"{state.epoch}"
            )


def train(train_cfg: TrainingConfig):
    device = detect_device()
    print(f"device: {device}")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = train_cfg.cudnn_benchmark
        if train_cfg.tf32:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.set_float32_matmul_precision("high")
    torch.manual_seed(train_cfg.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(train_cfg.seed)

    # out_fps is architecture; read it from arch overrides (default 25).
    out_fps = float((train_cfg.arch or {}).get("out_fps", YOLIOConfig.out_fps))
    train_loader, val_loader, test_loader, train_ds, bank = build_loaders(
        train_cfg, out_fps, device
    )
    model_cfg = build_model_config(train_cfg, train_ds.feat_dim, bank)
    if val_loader is None:
        raise ValueError("a val split is required for checkpoint selection (rule 1)")
    check_training_setup(
        train_cfg,
        model_cfg,
        LossWeights(**(train_cfg.loss or {})),
        train_ds,
        {
            name: loader.dataset
            for name, loader in (("val", val_loader), ("test", test_loader))
            if loader is not None
        },
    )
    if model_cfg.text_tower != "cached":
        raise ValueError(
            f"text_tower {model_cfg.text_tower!r} is not part of this release; "
            "use 'cached' (learned queries ignore the text tower)"
        )
    text_tower = None
    model = build_model(model_cfg, device)
    text_bank = bank.text.to(device)
    loss_weights = LossWeights(**(train_cfg.loss or {}))
    criterion = YOLIOLoss(
        model_cfg.head,
        model_cfg.out_fps,
        model_cfg.max_event_s,
        loss_weights,
        dfl_spacing=model_cfg.dfl_spacing,
        dfl_log_scale=model_cfg.dfl_log_scale,
    )
    if loss_weights.hierarchy > 0:
        criterion.ancestors = {
            child: {p for p in parents if bank.is_class(p)}
            for child, parents in bank.ancestors.items()
            if bank.is_class(child)
        }
        pairs = sum(len(p) for p in criterion.ancestors.values())
        if not pairs:
            raise ValueError("hierarchy > 0 but the query bank has no ontology")
        print(f"  hierarchy loss: {pairs} descendant-hypernym pairs in the bank")
    if loss_weights.class_weights:
        vec = torch.ones(len(bank.labels))
        for name, weight in loss_weights.class_weights.items():
            if name not in bank.index:
                raise ValueError(f"class_weights: {name!r} not in the query bank")
            vec[bank.index[name]] = float(weight)
        criterion.class_weight = vec.to(device)
        print(f"  class weights: {loss_weights.class_weights}")

    optimizer = build_optimizer(
        model,
        train_cfg.lr,
        train_cfg.weight_decay,
        name=train_cfg.optimizer,
        kwargs=train_cfg.optimizer_kwargs,
    )
    set_optimizer_mode(optimizer, training=True)
    scaler = torch.amp.GradScaler(
        "cuda" if device.type == "cuda" else "cpu",
        enabled=(train_cfg.amp and device.type == "cuda"),
    )

    run_name = train_cfg.run_name or get_run_name(
        f"yolio_{model_cfg.head}",
        Path(train_cfg.cache_dir).name,
        train_cfg.lr,
        train_cfg.batch_size,
        experiment_type=f"s{train_cfg.seed}",
    )
    ckpt_dir = Path(train_cfg.ckpt_dir) / run_name
    result_dir = Path(train_cfg.result_dir) / run_name
    same_run = bool(train_cfg.resume_from) and (
        Path(train_cfg.resume_from).resolve().parent == ckpt_dir.resolve()
    )
    leftovers = [
        p.name
        for pattern in ("best.pt", "train_log.json", "done.json", "epoch_*.pt")
        for p in ckpt_dir.glob(pattern)
    ]
    if leftovers and not same_run:
        # A crash before the first validation would leave these to be scored.
        raise FileExistsError(
            f"{ckpt_dir} already holds an earlier run ({sorted(leftovers)[:4]}); "
            "delete it, use a new run_name, or resume from it"
        )
    # `_labels` lets a checkpoint map learned queries / score ids back to names.
    cfg_dict = {
        **asdict(model_cfg),
        "_labels": bank.labels,
        # Offline evaluation scores against the same targets as validation.
        "_ancestor_aug": train_cfg.ancestor_aug,
    }

    callbacks = build_callbacks(train_cfg, optimizer)
    early_stoppers = [cb for cb in callbacks if isinstance(cb, EarlyStopping)]
    ctx = TrainContext(
        model=model,
        optimizer=optimizer,
        ckpt_dir=ckpt_dir,
        cfg_dict=cfg_dict,
        text_tower=text_tower,
        log_file=os.environ.get("YOLIO_LOG_FILE"),
        result_dir=result_dir,
        same_run=same_run,
    )
    for cb in callbacks:
        cb.on_train_start(ctx)

    resumed: dict = {}
    if train_cfg.resume_from:
        resumed = torch.load(
            train_cfg.resume_from, map_location="cpu", weights_only=False
        )["extra"]
        step, start_epoch = load_resume_state(
            train_cfg.resume_from,
            model,
            optimizer,
            text_tower,
            callbacks,
            ctx,
            device,
            allow_partial=train_cfg.resume_allow_partial_state,
        )
        if start_epoch > train_cfg.epochs:
            raise ValueError(
                f"resume: nothing to train, checkpoint is at epoch {start_epoch - 1} "
                f"and epochs is {train_cfg.epochs}"
            )
        print(f"resumed at step {step}, continuing from epoch {start_epoch}")
    else:
        step, start_epoch = 0, 1

    announce_training(
        model=model,
        model_cfg=model_cfg,
        train_cfg=train_cfg,
        train_loader=train_loader,
        train_dataset=train_ds,
        device=device,
        run_name=run_name,
        ckpt_dir=ckpt_dir,
        result_dir=result_dir,
        text_bank=text_bank,
    )

    # After announce_training, which draws a batch.
    restore_rng_state(resumed.get("rng"), train_loader, scaler)

    history = list(resumed.get("history", []))
    stopped_early, epoch = False, start_epoch
    for epoch in range(start_epoch, train_cfg.epochs + 1):
        train_loss, step, loss_stats = train_per_epoch(
            model,
            criterion,
            train_loader,
            optimizer,
            scaler,
            train_cfg,
            device,
            callbacks,
            ctx,
            step,
            epoch,
            text_bank,
            text_tower=text_tower,
            labels=bank.labels,
        )
        record = {
            "epoch": epoch,
            "step": step,
            "loss": train_loss,
            **_flat_loss_stats(loss_stats),
        }
        print(f"epoch {epoch:3d}/{train_cfg.epochs}  train_loss={train_loss:.4f}")

        if epoch % train_cfg.eval_every == 0 or epoch == train_cfg.epochs:
            val_ids = val_loader.collate_fn.query_ids
            val_classes = [bank.labels[i] for i in val_ids.tolist()]
            want_psds = train_cfg.psds_every > 0 and (
                epoch % train_cfg.psds_every == 0 or epoch == train_cfg.epochs
            )
            # EMA (if enabled) swaps its shadow in here and restores it after
            # BestCheckpoint has saved the EMA weights.
            # Schedule-Free switches to its evaluation weights first and back
            # last, so validation and best.pt see the same parameters.
            set_optimizer_mode(optimizer, training=False)
            for cb in callbacks:
                cb.on_validation_start(ctx)
            val = eval_per_epoch(
                model,
                val_loader,
                device,
                text_bank,
                criterion=criterion,
                text_tower=text_tower,
                labels=bank.labels,
                classes=val_classes if want_psds else None,
                fps=model_cfg.out_fps,
                psds_max_clips=train_cfg.psds_max_clips if want_psds else None,
                psds_alpha_st=train_cfg.psds_alpha_st,
                psds_macro=train_cfg.psds_macro,
                eval_max_clips=train_cfg.eval_max_clips,
                event_max_clips=train_cfg.event_max_clips,
                event_panel=train_cfg.event_panel,
                event_threshold=train_cfg.event_threshold,
                event_median_width=train_cfg.event_median_width,
            )
            print(format_report(val, bank.labels))
            extra = {
                "frame_map": val["frame_map"],
                "frame_f1": val["frame_f1"],
                "clip_map": val["clip_map"],
                "psds1": val["psds1"],  # nan when not computed this epoch
                "psds1_macro": val["psds1_macro"],
                "event_f1": val["event_f1"],
                "event_f1_micro": val["event_f1_micro"],
                "onset_mae": val["onset_mae"],
                "offset_mae": val["offset_mae"],
                "count_mae": val["count_mae"],
                **_flat_loss_stats(loss_stats),
            }
            record.update(extra)
            state = TrainerState(
                step=step,
                train_loss=train_loss,
                epoch=epoch,
                val_loss=val["loss"],
                extra=extra,
            )
            record["val_loss"] = state.val_loss
            check_monitored(state, callbacks, want_psds)
            for cb in callbacks:
                cb.on_validation_end(ctx, state)
            set_optimizer_mode(optimizer, training=True)
            if any(es.should_stop for es in early_stoppers):
                stopped_early = True

        history.append(record)
        epoch_state = TrainerState(
            step=step,
            train_loss=train_loss,
            epoch=epoch,
            val_loss=record.get("val_loss"),
            extra={},
        )
        for cb in callbacks:
            cb.on_epoch_end(ctx, epoch_state)
        if epoch % train_cfg.ckpt_every == 0 or epoch == train_cfg.epochs:
            path = ckpt_dir / f"epoch_{epoch}.pt"
            save_checkpoint(
                model,
                optimizer,
                step,
                path,
                extra={
                    "cfg": cfg_dict,
                    "epoch": epoch,
                    "rng": rng_state(train_loader, scaler),
                    "history": history,
                    "text_tower": (
                        text_tower.state_dict() if text_tower is not None else None
                    ),
                    "callbacks": {
                        type(cb).__name__: cb.state_dict()
                        for cb in callbacks
                        if cb.state_dict()
                    },
                },
            )
            print(f"  saved checkpoint: {path}")
        if stopped_early:
            break

    if train_cfg.save_best and not (ckpt_dir / "best.pt").exists():
        raise RuntimeError(f"training ended without {ckpt_dir / 'best.pt'}")

    # The test split is scored once, at the end, for the record only (never for selection).
    if test_loader is not None:
        test_ids = test_loader.collate_fn.query_ids
        set_optimizer_mode(optimizer, training=False)
        if train_cfg.save_best:
            best_path = load_best_weights(model, text_tower, ckpt_dir, device)
            print(f"  test: loaded selection checkpoint {best_path}")
        test = eval_per_epoch(
            model,
            test_loader,
            device,
            text_bank,
            criterion=criterion,
            text_tower=text_tower,
            labels=bank.labels,
            classes=[bank.labels[i] for i in test_ids.tolist()],
            fps=model_cfg.out_fps,
            psds_max_clips=0,  # score the full test split
            psds_alpha_st=train_cfg.psds_alpha_st,
            psds_macro=train_cfg.psds_macro,
            eval_max_clips=0,
            event_max_clips=0,
            event_threshold=train_cfg.event_threshold,
            event_median_width=train_cfg.event_median_width,
        )
        save_json(test, result_dir / "test_proxy_metrics.json")

    save_json(history, ckpt_dir / "train_log.json")
    save_json(history, result_dir / "train_log.json")
    for cb in callbacks:
        cb.on_train_end(ctx)
    # Written last: its presence means the run finished, and run_queue compares
    # it with the config before skipping the run.
    save_json(asdict(train_cfg), ckpt_dir / "done.json")
    print(
        f"\n{'stopped early' if stopped_early else 'finished'} at epoch {epoch} (step {step})"
    )
    return history


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=None, help="YAML in configs/")
    for name, typ in [
        ("cache_dir", str),
        ("train_split", str),
        ("val_split", str),
        ("test_split", str),
        ("ckpt_dir", str),
        ("result_dir", str),
        ("run_name", str),
        ("epochs", int),
        ("batch_size", int),
        ("accum_steps", int),
        ("num_workers", int),
        ("lr", float),
        ("weight_decay", float),
        ("log_every", int),
        ("eval_every", int),
        ("ckpt_every", int),
        ("episode_k", int),
        ("seed", int),
        ("resume_from", str),
    ]:
        parser.add_argument(f"--{name}", type=typ, default=None)
    parser.add_argument("--amp", action="store_true", default=None)
    parser.add_argument("--pin_memory", action="store_true", default=None)
    args = parser.parse_args()
    overrides = {k: v for k, v in vars(args).items() if k != "config"}
    train(load_training_config(args.config, **overrides))
