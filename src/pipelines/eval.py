"""Validation proxies on cached features, plus PSDS1 for checkpoint selection."""

from pathlib import Path
from typing import Dict, Optional, Union

import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score
from torch.utils.data import DataLoader

from src.metrics import psds_available
from src.modules.loss import YOLIOLoss
from src.modules.model import YOLIO
from src.utils.io_utils import save_json
from src.utils.tensor_utils import align_frame_valid, align_time


def check_scores(values: torch.Tensor, name: str) -> None:
    if not torch.isfinite(values).all():
        raise ValueError(f"non-finite {name} during evaluation")


def require_clip_grid(batch: dict, output_frames: int) -> None:
    if batch["targets"].shape[1] != output_frames or not batch["feat_mask"].all():
        raise ValueError(
            "clip evaluation requires unpadded features and scores on the target time grid"
        )


def run_batch(
    model: YOLIO,
    batch: dict,
    text_bank: torch.Tensor,
    device,
    text_tower=None,
    labels: Optional[list] = None,
) -> dict:
    """Forward one batch with learned, trainable-text or cached queries."""
    feats = batch["features"].to(device)
    mask = batch["feat_mask"].to(device)
    qids = batch["query_ids"].to(device)
    related = batch.get("query_related")
    related = related.to(device) if related is not None else None
    if model.cfg.learned_queries > 0:
        full = batch.get("bank_related")
        full = full.to(device) if full is not None else None
        out = model(feats, mask, query_ids=qids, related=related, bank_related=full)
    else:
        if text_tower is not None:
            if labels is None:
                raise ValueError("a text tower needs the query bank labels")
            text = text_tower.encode([labels[int(i)] for i in qids.tolist()])
        else:
            text = text_bank[qids].to(device)
        out = model(feats, mask, text=text, related=related)
    for name in (
        "presence",
        "frame_logits",
        "clip_presence",
        "clip_logits",
        "gated_logits",
    ):
        if name in out:
            check_scores(out[name], f"model {name}")
    return out


class EvaluationBuffers:
    """Store full-split probabilities and binary targets without concatenation."""

    def __init__(self, size: int, score_batch: torch.Tensor):
        self.scores = torch.empty(
            (size, *score_batch.shape[1:]), dtype=torch.float32, device="cpu"
        )
        self.targets = torch.empty_like(self.scores, dtype=torch.uint8)
        self.valid = torch.empty(
            (size, score_batch.shape[-1]), dtype=torch.uint8, device="cpu"
        )
        self.count = 0

    def append(self, scores: torch.Tensor, targets: torch.Tensor, valid: torch.Tensor):
        if targets.shape != scores.shape or valid.shape != (
            len(scores),
            scores.shape[-1],
        ):
            raise ValueError(
                "compact evaluation scores, targets and validity do not align"
            )
        end = self.count + len(scores)
        if end > len(self.scores):
            raise ValueError("evaluation loader returned more clips than its dataset")
        for values in (targets, valid):
            if not ((values == 0) | (values == 1)).all():
                raise ValueError(
                    "compact evaluation requires binary targets and validity"
                )
        self.scores[self.count : end].copy_(scores)
        self.targets[self.count : end].copy_(targets)
        self.valid[self.count : end].copy_(valid)
        self.count = end

    def finish(self):
        if self.count != len(self.scores):
            raise ValueError(
                f"evaluation loader returned {self.count} of {len(self.scores)} clips"
            )
        return self.scores, self.targets, self.valid


def propagate_descendant_max(probs: torch.Tensor, columns: Dict[int, list]) -> None:
    """In place: score(parent) = max(score(parent), max score(descendants)).

    The ontology lists every transitive descendant, so one pass is exact for
    any processing order.
    """
    for parent, children in columns.items():
        if children:
            probs[:, :, parent] = torch.maximum(
                probs[:, :, parent], probs[:, :, children].amax(dim=-1)
            )


@torch.no_grad()
def eval_per_epoch(
    model: YOLIO,
    loader: DataLoader,
    device: torch.device,
    text_bank: torch.Tensor,
    criterion: Optional[YOLIOLoss] = None,
    frame_stride: int = 1,
    save_scores: Optional[Union[str, Path]] = None,
    text_tower=None,
    labels: Optional[list] = None,
    classes: Optional[list] = None,
    fps: float = 25.0,
    psds_max_clips: Optional[int] = None,
    psds_class_batch_size: int = 0,
    psds_alpha_st: float = 0.0,
    psds_macro: bool = True,
    eval_max_clips: Optional[int] = None,
    event_max_clips: Optional[int] = None,
    event_panel: bool = True,
    event_threshold: float = 0.5,
    event_median_width: int = 9,
    compact_storage: bool = False,
    propagate_max: Optional[Dict[int, list]] = None,
) -> Dict[str, object]:
    """Frame/clip proxies, optional PSDS1, and an event-level panel.

    `propagate_max` maps a vocabulary column to the columns of its descendants;
    each such score becomes the max over itself and its descendants before any
    metric is computed.

    Returns frame_map, frame_f1, clip_map, loss, psds1 (nan if not requested),
    event_f1/event_f1_micro, onset/offset MAE, count MAE, per_query_ap and
    n_queries.
    """
    if frame_stride < 1:
        raise ValueError("frame_stride must be positive")
    if compact_storage and eval_max_clips:
        raise ValueError("compact evaluation requires the full loader")
    fps /= frame_stride
    if psds_max_clips is not None:
        psds_available()
        if classes is None:
            raise ValueError("requested PSDS requires class names")
    model.eval()
    if text_tower is not None:
        text_tower.eval()  # train_per_epoch leaves it in train mode
    probs_all, tgt_all, valid_all, losses = [], [], [], []
    clip_probs_all, clip_tgt_all = [], []
    clips, query_ids = [], None
    buffers = None
    for batch in loader:
        out = run_batch(model, batch, text_bank, device, text_tower, labels)
        T = out["presence"].shape[1]
        require_clip_grid(batch, T)
        targets = batch["targets"].to(device)
        valid = batch["valid"].to(device)
        clip_t = batch.get("clip_targets")
        frame_valid = align_frame_valid(
            batch.get("frame_valid"), batch.get("feat_mask"), T
        )
        if criterion is not None:
            # Class weights are indexed by bank id; use this batch's vocabulary,
            # not the one the last training step left behind.
            criterion.class_ids = batch["query_ids"].to(device)
            any_active = batch.get("any_active")
            if any_active is not None:
                any_active = align_time(any_active.to(device), T)
            loss = criterion(
                out,
                targets,
                valid,
                clip_targets=clip_t.to(device) if clip_t is not None else None,
                frame_valid=frame_valid.to(device) if frame_valid is not None else None,
                any_active=any_active,
            )["total"]
            check_scores(loss, "loss")
            losses.append(float(loss))
        batch_scores = out["presence"][:, ::frame_stride].float().cpu()
        expected_shape = (
            buffers.scores.shape[1:]
            if buffers is not None
            else (probs_all[0].shape[1:] if probs_all else batch_scores.shape[1:])
        )
        if batch_scores.shape[1:] != expected_shape:
            raise ValueError(
                "clip evaluation requires a shared time and class grid across batches"
            )
        if query_ids is not None and not torch.equal(query_ids, batch["query_ids"]):
            raise ValueError(
                "clip evaluation requires the same query IDs in every batch"
            )
        batch_targets = targets[:, ::frame_stride].cpu()
        batch_valid = valid.cpu()
        if compact_storage:
            if buffers is None:
                buffers = EvaluationBuffers(len(loader.dataset), batch_scores)
            buffers.append(batch_scores, batch_targets, batch_valid)
        else:
            probs_all.append(batch_scores)
            tgt_all.append(batch_targets)
            valid_all.append(batch_valid)
        if "clip_presence" in out:
            clip_probs_all.append(out["clip_presence"].float().cpu())
            if clip_t is not None:
                clip_tgt_all.append(clip_t.float().cpu())
        clips += batch["clips"]
        query_ids = batch["query_ids"]
        if eval_max_clips and len(clips) >= eval_max_clips:
            break

    if query_ids is None:
        if psds_max_clips is not None:
            raise ValueError("requested PSDS requires at least one recording")
        return {
            "frame_map": float("nan"),
            "frame_f1": float("nan"),
            "clip_map": float("nan"),
            "loss": float("nan"),
            "psds1": float("nan"),
            "psds1_macro": float("nan"),
            "event_f1": float("nan"),
            "event_f1_micro": float("nan"),
            "onset_mae": float("nan"),
            "offset_mae": float("nan"),
            "count_mae": float("nan"),
            "per_query_ap": {},
            "n_queries": 0,
        }

    if buffers is not None:
        probs, tgts, valid = buffers.finish()
    else:
        probs = torch.cat(probs_all)  # (N, T, V)
        del probs_all
        tgts = torch.cat(tgt_all)
        del tgt_all
        valid = torch.cat(valid_all)  # (N, V)
        del valid_all
    if propagate_max:
        propagate_descendant_max(probs, propagate_max)
    if eval_max_clips:
        n_eval = min(probs.shape[0], eval_max_clips)
        probs, tgts, valid = probs[:n_eval], tgts[:n_eval], valid[:n_eval]
        clips = clips[:n_eval]

    per_query_ap, f1s = {}, []
    for v in range(probs.shape[2]):
        keep = valid[:, v] > 0
        y = tgts[keep, :, v].flatten().numpy()
        p = probs[keep, :, v].flatten().numpy()
        if y.sum() == 0:
            continue
        per_query_ap[int(query_ids[v])] = float(average_precision_score(y, p))
        f1s.append(float(f1_score(y, p >= 0.5, zero_division=0)))

    clip_map = float("nan")
    if clip_probs_all and clip_tgt_all:
        n_clip = probs.shape[0]
        clip_valid = valid > 0
        cp = torch.cat(clip_probs_all)[:n_clip][clip_valid].numpy()
        cy = torch.cat(clip_tgt_all)[:n_clip][clip_valid].numpy()
        if cy.sum():
            clip_map = float(average_precision_score(cy, cp))

    psds1 = float("nan")
    psds1_macro = float("nan")
    if classes is not None and psds_max_clips is not None:
        from src.metrics import psds_from_targets_full

        # `valid` is a training negative-sampling mask, not an annotation-
        # completeness mask. PSDS scores every clip/class pair in the view.
        full = psds_from_targets_full(
            probs.numpy(),
            tgts.numpy(),
            None,
            fps,
            classes,
            max_clips=psds_max_clips,
            alpha_st=psds_alpha_st,
            class_batch_size=psds_class_batch_size,
        )
        psds1 = float(full["psds"])
        if psds_macro:
            psds1_macro = float(full["psds_macro"])

    if event_panel:
        from src.metrics import event_metrics_from_arrays

        # The event panel is pure Python; cap it on large validation splits.
        n_event = (
            min(probs.shape[0], event_max_clips) if event_max_clips else probs.shape[0]
        )
        event = event_metrics_from_arrays(
            probs[:n_event].numpy(),
            tgts[:n_event].numpy(),
            valid[:n_event].numpy(),
            fps,
            classes=classes
            if classes is not None
            else [str(int(q)) for q in query_ids.tolist()],
            threshold=event_threshold,
            median_width=event_median_width,
        )
    else:
        nan = float("nan")
        event = {
            "event_f1": nan,
            "event_f1_macro": nan,
            "event_precision_macro": nan,
            "event_recall_macro": nan,
            "event_f1_micro": nan,
            "event_precision_micro": nan,
            "event_recall_micro": nan,
            "onset_mae": nan,
            "offset_mae": nan,
            "mean_iou": nan,
            "count_mae": nan,
            "count_bias": nan,
            "n_pairs": 0,
            "n_classes": 0,
            "per_class": {},
        }

    if save_scores is not None:
        Path(save_scores).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            save_scores,
            clips=np.array(clips),
            query_ids=query_ids.numpy(),
            classes=np.array(classes if classes is not None else []),
            labels=np.array(labels if labels is not None else []),
            scores=probs.numpy(),
            targets=tgts.numpy().astype(np.uint8, copy=False),
            valid=valid.numpy().astype(np.uint8, copy=False),
            fps=np.float32(fps),
            timestamps=np.arange(probs.shape[1] + 1, dtype=np.float32) / fps,
        )

    return {
        "frame_map": float(np.mean(list(per_query_ap.values())))
        if per_query_ap
        else float("nan"),
        "frame_f1": float(np.mean(f1s)) if f1s else float("nan"),
        "clip_map": clip_map,
        "loss": float(np.mean(losses)) if losses else float("nan"),
        "psds1": psds1,
        "psds1_macro": psds1_macro,
        **event,
        "per_query_ap": per_query_ap,
        "n_queries": len(per_query_ap),
    }


def evaluate(
    model: YOLIO,
    loader: DataLoader,
    device: torch.device,
    text_bank: torch.Tensor,
    criterion: Optional[YOLIOLoss] = None,
    save_json_path: Optional[Union[str, Path]] = None,
    save_scores: Optional[Union[str, Path]] = None,
    **kwargs,
) -> Dict[str, object]:
    result = eval_per_epoch(
        model,
        loader,
        device,
        text_bank,
        criterion=criterion,
        save_scores=save_scores,
        **kwargs,
    )
    if save_json_path is not None:
        save_json(result, save_json_path)
    return result


def format_report(
    result: Dict[str, object], labels: Optional[list] = None, top: int = 5
) -> str:
    lines = [
        f"frame-mAP={result['frame_map'] * 100:6.2f}  "
        f"frame-F1@0.5={result['frame_f1'] * 100:6.2f}  "
        f"loss={result['loss']:.4f}  queries={result['n_queries']}"
    ]
    extras = []
    if np.isfinite(result.get("clip_map", float("nan"))):
        extras.append(f"clip-mAP={result['clip_map'] * 100:6.2f}")
    if np.isfinite(result.get("psds1", float("nan"))):
        extras.append(f"PSDS1={result['psds1'] * 100:6.2f}")
    if np.isfinite(result.get("psds1_macro", float("nan"))):
        extras.append(f"PSDS1-M={result['psds1_macro'] * 100:6.2f}")
    if extras:
        lines.append("  ".join(extras))
    if np.isfinite(result.get("event_f1", float("nan"))):
        lines.append(
            f"event-F1 macro={result['event_f1'] * 100:5.2f} "
            f"micro={result['event_f1_micro'] * 100:5.2f}  "
            f"P/R={result['event_precision_macro'] * 100:5.2f}/"
            f"{result['event_recall_macro'] * 100:5.2f}  "
            f"onset-MAE={result['onset_mae'] * 1000:5.1f}ms  "
            f"offset-MAE={result['offset_mae'] * 1000:5.1f}ms  "
            f"count-MAE={result['count_mae']:.2f}"
        )
    ap = sorted(result["per_query_ap"].items(), key=lambda kv: kv[1])
    for q, v in ap[:top]:
        name = labels[q] if labels else str(q)
        lines.append(f"  worst  {name:<30s} AP={v * 100:6.2f}")
    return "\n".join(lines)
