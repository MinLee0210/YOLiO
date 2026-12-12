"""Decoders from per-(frame, query) outputs to events (onset, offset, score)."""

from typing import List, Optional, Tuple

import numpy as np

from src.utils.array_utils import median_filter_1d

Event = Tuple[float, float, float]


def frames_to_events(
    probs: np.ndarray, fps: float, threshold: float = 0.5, median_width: int = 1
) -> List[Event]:
    """Threshold and median-filter the probabilities, then group runs into events.

    probs (T,) in [0, 1]. Returns [(onset_s, offset_s, mean probability)].
    """
    smoothed = median_filter_1d(np.asarray(probs, dtype=np.float32), median_width)
    active = smoothed >= threshold
    events: List[Event] = []
    t, T = 0, len(active)
    while t < T:
        if active[t]:
            s = t
            while t < T and active[t]:
                t += 1
            events.append((s / fps, t / fps, float(smoothed[s:t].mean())))
        else:
            t += 1
    return events


def _iou(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0.0


def proposals_to_events(
    presence: np.ndarray,
    dist: np.ndarray,
    fps: float,
    max_events: int = 15,
    min_score: float = 0.05,
    nms_iou: float = 0.0,
    quality: Optional[np.ndarray] = None,
    clip_seconds: Optional[float] = None,
) -> List[Event]:
    """Greedy NMS over per-frame interval proposals (RED/EPN Algorithm 1).

    presence (T,) in [0, 1]; dist (T, 2) in seconds (since onset, to offset);
    quality (T,) optionally re-ranks; clip_seconds clamps offsets.
    Returns [(onset_s, offset_s, mean presence)].
    """
    T = len(presence)
    rank = presence * (quality if quality is not None else 1.0)
    order = np.argsort(-rank)
    centres = (np.arange(T) + 0.5) / fps
    accepted: List[Event] = []
    for t in order:
        if len(accepted) >= max_events:
            break
        if presence[t] < min_score:  # threshold on presence; quality only re-ranks
            continue
        on = max(0.0, centres[t] - float(dist[t, 0]))
        off = centres[t] + float(dist[t, 1])
        if clip_seconds is not None:
            off = min(off, clip_seconds)
        if off <= on:
            continue
        if any(_iou((on, off), (a[0], a[1])) > nms_iou for a in accepted):
            continue
        # Tolerance for float32 distances: 0.12 s * 25 can read 3.0000000373.
        lo = min(int(on * fps + 1e-4), T - 1)
        hi = min(max(int(np.ceil(off * fps - 1e-4)), lo + 1), T)
        score = float(presence[lo:hi].mean()) if hi > lo else float(presence[t])
        accepted.append((on, off, score))
    return sorted(accepted)
