"""Generic numpy helpers for 1-D signals and masks."""

from typing import List, Tuple

import numpy as np


def median_filter_1d(x: np.ndarray, width: int) -> np.ndarray:
    """Edge-padded median filter over the last axis of a 1-D array."""
    if width <= 1:
        return x
    pad = width // 2
    xp = np.pad(x, (pad, width - 1 - pad), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(xp, width)
    return np.median(windows, axis=-1)


def runs_from_mask(mask: np.ndarray) -> List[Tuple[int, int]]:
    """[(start, end_exclusive)] of the True runs in a 1-D boolean array."""
    m = np.asarray(mask, dtype=bool)
    if m.ndim != 1:
        raise ValueError("runs_from_mask expects a 1-D array")
    edges = np.diff(np.concatenate([[0], m.astype(np.int8), [0]]))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    return list(zip(starts.tolist(), ends.tolist()))
