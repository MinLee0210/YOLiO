"""Long-form inference: overlapping windows stitched with triangular weights.

RealDESED and MAESTRO Real recordings are longer than the 10 s training crop.
The model still scores 10 s windows; this module turns per-window frame scores
into one continuous score track.

The reference recipe uses a 5 s hop and a triangular weighting with a floor of
0.3, so window edges still contribute but centres dominate.
"""

from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from src.modules.model import YOLIO


def window_starts(
    total_frames: int, chunk_frames: int, hop_frames: int, *, cover_tail: bool = True
) -> List[int]:
    """Start frames for overlapping windows over ``total_frames``.

    The last window is shifted back so it ends at ``total_frames`` when
    ``cover_tail`` is set; this avoids a very short tail window.
    """
    if chunk_frames < 1:
        raise ValueError("chunk_frames must be >= 1")
    if hop_frames < 1:
        raise ValueError("hop_frames must be >= 1")
    if total_frames <= chunk_frames:
        return [0]
    starts = list(range(0, total_frames - chunk_frames + 1, hop_frames))
    if starts[-1] + chunk_frames < total_frames:
        starts.append(total_frames - chunk_frames)
    return starts


def triangular_weights(n_frames: int, floor: float = 0.3) -> np.ndarray:
    """Ramp from ``floor`` at the edges to 1 at the centre."""
    if not 0.0 < floor <= 1.0:
        raise ValueError(f"floor must be in (0, 1], got {floor}")
    if n_frames < 1:
        raise ValueError("n_frames must be >= 1")
    if n_frames == 1:
        return np.ones(1, dtype=np.float32)
    ramp = 1.0 - np.abs(np.linspace(-1.0, 1.0, n_frames, dtype=np.float32))
    return floor + (1.0 - floor) * ramp


def stitch_probabilities(
    window_probs: Iterable[np.ndarray],
    starts: Sequence[int],
    total_frames: int,
    floor: float = 0.3,
) -> np.ndarray:
    """Weighted average of overlapping per-frame probabilities.

    window_probs: one (n_i, V) array per window; starts: first frame of each.
    Returns (total_frames, V). Every frame must be covered by at least one
    window; uncovered frames come back as 0.
    """
    probs = list(window_probs)
    if len(probs) != len(starts):
        raise ValueError("window_probs and starts must have the same length")
    if not probs:
        raise ValueError("no windows to stitch")
    total_frames = int(total_frames)
    if total_frames < 1:
        raise ValueError("total_frames must be >= 1")
    n_classes = np.asarray(probs[0]).shape[1]
    acc = np.zeros((total_frames, n_classes), dtype=np.float64)
    weight = np.zeros((total_frames, 1), dtype=np.float64)
    for p, start in zip(probs, starts):
        p = np.asarray(p, dtype=np.float64)
        start = int(start)
        if p.ndim != 2 or p.shape[1] != n_classes:
            raise ValueError("all windows must have the same number of classes")
        end = min(start + p.shape[0], total_frames)
        if start < 0 or end <= start:
            continue
        n = end - start
        w = triangular_weights(n, floor).reshape(-1, 1).astype(np.float64)
        acc[start:end] += w * p[:n]
        weight[start:end] += w
    return (acc / np.maximum(weight, 1e-12)).astype(np.float32)


def chunk_feature_sequence(
    features: np.ndarray, chunk_frames: int, hop_frames: int
) -> Tuple[List[np.ndarray], List[int]]:
    """Split a full (T, D) feature sequence into overlapping windows."""
    features = np.asarray(features)
    if features.ndim != 2:
        raise ValueError("features must be (T, D)")
    starts = window_starts(features.shape[0], chunk_frames, hop_frames)
    windows = [features[s : s + chunk_frames] for s in starts]
    return windows, starts


@torch.no_grad()
def predict_windows(
    model: YOLIO,
    windows: Sequence[np.ndarray],
    queries: torch.Tensor,
    starts: Sequence[int],
    total_frames: Optional[int] = None,
    *,
    device: Optional[torch.device] = None,
    floor: float = 0.3,
    columns: Optional[torch.Tensor] = None,
) -> Dict[str, object]:
    """Score each feature window and stitch the presence maps.

    windows: (T_i, feat_dim) arrays, typically 10 s at the feature rate.
    queries: compiled (V, E) vocabulary; columns: see `YOLIO.vocabulary`.
    Returns ``presence`` (T_total, V), ``starts`` and the stitched ``total_frames``.
    """
    if not windows:
        raise ValueError("no windows to score")
    if len(starts) != len(windows):
        raise ValueError("windows and starts must have the same length")
    cfg = getattr(model, "cfg", None)
    if cfg is not None and cfg.feat_fps != cfg.out_fps:
        raise ValueError(
            "long-form stitching requires matching feature and output frame rates"
        )
    device = device or next(model.parameters()).device
    model.eval()
    probs: List[np.ndarray] = []
    lengths: List[int] = []
    for window in windows:
        x = torch.as_tensor(np.asarray(window, dtype=np.float32), device=device)
        mask = torch.ones(1, x.shape[0], device=device)
        extra = {} if columns is None else {"columns": columns}
        out = model(x.unsqueeze(0), feat_mask=mask, queries=queries, **extra)
        presence = out["presence"][0].detach().cpu().numpy()
        if presence.shape[0] != x.shape[0]:
            raise ValueError(
                "long-form window output does not match the feature time grid"
            )
        if not np.isfinite(presence).all():
            raise ValueError("non-finite model presence during long-form evaluation")
        probs.append(presence)
        lengths.append(presence.shape[0])
    if total_frames is None:
        total_frames = max(s + n for s, n in zip(starts, lengths))
    stitched = stitch_probabilities(probs, starts, total_frames, floor=floor)
    return {
        "presence": stitched,
        "starts": list(starts),
        "total_frames": int(total_frames),
    }


@torch.no_grad()
def predict_feature_sequence(
    model: YOLIO,
    features: np.ndarray,
    queries: torch.Tensor,
    chunk_frames: int = 250,
    hop_frames: int = 125,
    *,
    device: Optional[torch.device] = None,
    floor: float = 0.3,
    columns: Optional[torch.Tensor] = None,
) -> Dict[str, object]:
    """Long-form inference over a full (T, D) feature track."""
    windows, starts = chunk_feature_sequence(features, chunk_frames, hop_frames)
    return predict_windows(
        model,
        windows,
        queries,
        starts,
        total_frames=features.shape[0],
        device=device,
        floor=floor,
        columns=columns,
    )


def eval_longform(
    model: YOLIO,
    recordings: Sequence[Dict[str, object]],
    queries: torch.Tensor,
    classes: Sequence[str],
    *,
    fps: float = 25.0,
    threshold: float = 0.5,
    median_width: int = 9,
    psds_kwargs: Optional[Dict[str, float]] = None,
    device: Optional[torch.device] = None,
    floor: float = 0.3,
    save_scores: Optional[Union[str, Path]] = None,
    columns: Optional[torch.Tensor] = None,
) -> Dict[str, object]:
    """PSDS + event panel over variable-length recordings.

    Each recording supplies ``clip``, ``windows`` (list of (T_i, D) arrays),
    ``starts`` (frame offsets), ``targets`` (T, V) and optional ``valid`` (V,).
    Per-window scores are stitched before both metric families, so PSDS sees the
    same continuous track as the event decoder. ``save_scores`` writes the same
    padded ``.npz`` contract as ``evaluate.py`` (with ``lengths``).
    """
    from src.metrics import (
        event_metrics_from_recordings,
        psds_full,
        score_dataframe,
    )
    from src.utils.array_utils import runs_from_mask

    if not recordings:
        raise ValueError("no recordings to evaluate")
    cfg = getattr(model, "cfg", None)
    if cfg is not None and (cfg.feat_fps != fps or cfg.out_fps != fps):
        raise ValueError(
            "long-form scoring requires matching cache, feature and output frame rates"
        )
    scores: Dict[str, object] = {}
    ground_truth: Dict[str, List[Tuple[float, float, str]]] = {}
    durations: Dict[str, float] = {}
    probs_by_clip: Dict[str, np.ndarray] = {}
    timestamps_by_clip: Dict[str, np.ndarray] = {}
    targets_by_clip: Dict[str, np.ndarray] = {}
    records: List[Dict[str, np.ndarray]] = []
    for rec in recordings:
        clip = str(rec["clip"])
        if clip in probs_by_clip:
            raise ValueError(f"duplicate long-form recording ID: {clip}")
        targets = np.asarray(rec["targets"]) > 0.5
        T = targets.shape[0]
        out = predict_windows(
            model,
            rec["windows"],  # type: ignore[arg-type]
            queries,
            rec["starts"],  # type: ignore[arg-type]
            total_frames=T,
            device=device,
            floor=floor,
            columns=columns,
        )
        probs = np.asarray(out["presence"])[:T]
        records.append(
            {"probs": probs, "targets": targets, "valid": rec.get("valid")}  # type: ignore[dict-item]
        )
        probs_by_clip[clip] = probs
        timestamps_by_clip[clip] = np.arange(T + 1, dtype=np.float64) / fps
        targets_by_clip[clip] = targets
        valid = rec.get("valid")
        valid_arr = (
            np.ones(targets.shape[1], dtype=bool)
            if valid is None
            else np.asarray(valid) > 0
        )
        if valid_arr.shape != (targets.shape[1],) or not valid_arr.all():
            raise ValueError(
                "long-form PSDS requires every clip/class pair to be valid"
            )
        events: List[Tuple[float, float, str]] = []
        for v, name in enumerate(classes):
            if not valid_arr[v]:
                continue
            for s, e in runs_from_mask(targets[:, v]):
                events.append((s / fps, e / fps, name))
        ground_truth[clip] = events
        durations[clip] = T / fps

    used = sorted({c for events in ground_truth.values() for (_, _, c) in events})
    if not used:
        raise ValueError("long-form PSDS requires at least one reference event")
    col = [list(classes).index(c) for c in used]
    scores = {
        clip: score_dataframe(
            probs_by_clip[clip][:, col], timestamps_by_clip[clip], used
        )
        for clip in probs_by_clip
    }
    psds_result = psds_full(scores, ground_truth, durations, **(psds_kwargs or {}))
    event = event_metrics_from_recordings(
        records,
        fps=fps,
        classes=classes,
        threshold=threshold,
        median_width=median_width,
    )

    if save_scores is not None:
        clip_order = list(probs_by_clip)
        lengths = np.asarray(
            [targets_by_clip[c].shape[0] for c in clip_order], dtype=np.int32
        )
        t_max = int(lengths.max())
        n_classes = len(classes)
        scores_pad = np.zeros((len(clip_order), t_max, n_classes), dtype=np.float32)
        targets_pad = np.zeros((len(clip_order), t_max, n_classes), dtype=np.uint8)
        for i, clip in enumerate(clip_order):
            n = int(lengths[i])
            scores_pad[i, :n] = probs_by_clip[clip]
            targets_pad[i, :n] = targets_by_clip[clip].astype(np.uint8)
        path = Path(save_scores)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            clips=np.asarray(clip_order),
            classes=np.asarray(classes),
            scores=scores_pad,
            targets=targets_pad,
            valid=np.ones((len(clip_order), n_classes), dtype=np.uint8),
            lengths=lengths,
            fps=np.float32(fps),
        )

    return {
        "psds1": float(psds_result["psds"]),
        "psds1_macro": float(psds_result["psds_macro"]),
        "per_class_psds": psds_result["per_class"],
        **event,
    }
