"""Metrics: PSDS via `sed_scores_eval`, event-F1, calibration, absent queries.

All functions take numpy arrays and return JSON-serialisable dicts.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.modules.decode import frames_to_events
from src.utils.array_utils import runs_from_mask

Event = Tuple[float, float]


# --- event-based F1 ------------------------------------------------------------


def _eligible(
    ref: Sequence[Event],
    est: Sequence[Event],
    onset_collar: float,
    offset_collar: float,
    offset_ratio: float,
) -> List[List[int]]:
    """Compare times in seconds with a tolerance for floating-point roundoff."""
    epsilon = 1e-9
    return [
        [
            j
            for j, (e_on, e_off) in enumerate(est)
            if abs(e_on - r_on) <= onset_collar + epsilon
            and abs(e_off - r_off)
            <= max(offset_collar, offset_ratio * (r_off - r_on)) + epsilon
        ]
        for r_on, r_off in ref
    ]


def _validate_matching(matching: str, fps: float) -> None:
    if matching not in ("max", "greedy"):
        raise ValueError(f"matching must be 'max' or 'greedy', got {matching!r}")
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("event matching requires a finite, positive frame rate")


def _match_pairs(
    ref: Sequence[Event],
    est: Sequence[Event],
    onset_collar: float,
    offset_collar: float,
    offset_ratio: float,
    matching: str = "max",
    fps: float = 25.0,
) -> List[Tuple[float, float, float, float]]:
    """One-to-one collar matching; returns (ref_on, ref_off, est_on, est_off).

    ``matching="max"`` uses maximum-cardinality bipartite matching (the
    sedmetrics/sed_eval policy); ``"greedy"`` keeps the older error-minimising
    greedy assignment for reproducing pre-2026-12 event tables.
    """
    _validate_matching(matching, fps)
    refs = sorted(ref)
    ests = sorted(est)
    eligible = _eligible(refs, ests, onset_collar, offset_collar, offset_ratio)
    if matching == "greedy":
        used = [False] * len(ests)
        matched: List[Tuple[float, float, float, float]] = []
        for (r_on, r_off), choices in zip(refs, eligible):
            best, best_err = -1, float("inf")
            for j in choices:
                if used[j]:
                    continue
                e_on, e_off = ests[j]
                err = abs(e_on - r_on) + abs(e_off - r_off)
                if err < best_err:
                    best, best_err = j, err
            if best >= 0:
                used[best] = True
                e_on, e_off = ests[best]
                matched.append((r_on, r_off, e_on, e_off))
        return matched

    match_est = [-1] * len(ests)

    def augment(r: int, seen: List[bool]) -> bool:
        for j in eligible[r]:
            if seen[j]:
                continue
            seen[j] = True
            if match_est[j] == -1 or augment(match_est[j], seen):
                match_est[j] = r
                return True
        return False

    for r in range(len(refs)):
        augment(r, [False] * len(ests))
    return [
        (refs[r][0], refs[r][1], ests[j][0], ests[j][1])
        for j, r in enumerate(match_est)
        if r >= 0
    ]


def _match_events(
    ref: Sequence[Event],
    est: Sequence[Event],
    onset_collar: float,
    offset_collar: float,
    offset_ratio: float,
    matching: str = "max",
    fps: float = 25.0,
) -> int:
    """Number of matched events under the collar rule."""
    return len(
        _match_pairs(
            ref, est, onset_collar, offset_collar, offset_ratio, matching, fps=fps
        )
    )


def _interval_iou(a_on: float, a_off: float, b_on: float, b_off: float) -> float:
    inter = max(0.0, min(a_off, b_off) - max(a_on, b_on))
    union = max(a_off, b_off) - min(a_on, b_on)
    return inter / union if union > 0 else 0.0


def event_metrics(
    ref: Sequence[Event],
    est: Sequence[Event],
    onset_collar: float = 0.2,
    offset_collar: float = 0.2,
    offset_ratio: float = 0.2,
    matching: str = "max",
    fps: float = 25.0,
) -> Dict[str, float]:
    """Event-based P/R/F1 plus boundary, IoU and count errors for one pair.

    The collars follow the DCASE event-based rule: 200 ms on onset and
    max(200 ms, 20% of the reference duration) on offset. Both empty is a
    perfect detection; one empty is a miss or a false alarm.
    """
    pairs = _match_pairs(
        ref, est, onset_collar, offset_collar, offset_ratio, matching, fps=fps
    )
    n_ref, n_est = len(ref), len(est)
    tp = len(pairs)
    if n_ref == 0 and n_est == 0:
        precision = recall = f1 = 1.0
    else:
        precision = tp / n_est if n_est else 0.0
        recall = tp / n_ref if n_ref else 0.0
        f1 = (
            2 * precision * recall / (precision + recall) if precision + recall else 0.0
        )
    if pairs:
        onset_mae = float(np.mean([abs(e_on - r_on) for r_on, _, e_on, _ in pairs]))
        offset_mae = float(
            np.mean([abs(e_off - r_off) for _, r_off, _, e_off in pairs])
        )
        mean_iou = float(
            np.mean(
                [
                    _interval_iou(r_on, r_off, e_on, e_off)
                    for r_on, r_off, e_on, e_off in pairs
                ]
            )
        )
    else:
        onset_mae = offset_mae = mean_iou = float("nan")
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": float(tp),
        "n_ref": float(n_ref),
        "n_est": float(n_est),
        "fp": float(n_est - tp),
        "fn": float(n_ref - tp),
        "onset_mae": onset_mae,
        "offset_mae": offset_mae,
        "mean_iou": mean_iou,
        "count_abs_error": float(abs(n_est - n_ref)),
        "count_error": float(n_est - n_ref),
    }


def event_f1(
    ref: Sequence[Event],
    est: Sequence[Event],
    onset_collar: float = 0.2,
    offset_collar: float = 0.2,
    offset_ratio: float = 0.2,
    matching: str = "max",
    fps: float = 25.0,
) -> Dict[str, float]:
    """Event-based precision/recall/F1 for one (clip, query) pair."""
    out = event_metrics(
        ref, est, onset_collar, offset_collar, offset_ratio, matching, fps=fps
    )
    return {k: out[k] for k in ("precision", "recall", "f1", "tp")}


def event_f1_macro(
    ref: Dict[str, Sequence[Event]],
    est: Dict[str, Sequence[Event]],
    **kwargs,
) -> Dict[str, float]:
    """Mean event-F1 over the union of keys present in either mapping."""
    scores = [
        event_f1(ref.get(k, ()), est.get(k, ()), **kwargs)["f1"]
        for k in sorted(set(ref) | set(est))
    ]
    return {"f1": float(np.mean(scores)) if scores else float("nan"), "n": len(scores)}


def _empty_event_panel() -> Dict[str, object]:
    nan = float("nan")
    return {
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


def event_metrics_from_recordings(
    records: Sequence[Dict[str, np.ndarray]],
    fps: float = 25.0,
    classes: Optional[Sequence[str]] = None,
    threshold: float = 0.5,
    median_width: int = 9,
    onset_collar: float = 0.2,
    offset_collar: float = 0.2,
    offset_ratio: float = 0.2,
    matching: str = "max",
    macro_scope: str = "ref",
) -> Dict[str, object]:
    """Event-level panel over variable-length recordings.

    Each record has "probs" (T, V), "targets" (T, V) and optional "valid" (V,).
    Macro averages class-wise metrics over classes that have a reference event
    or a detection; micro pools TP/FP/FN. Boundary MAE uses matched events only.
    """
    if not records:
        return _empty_event_panel()
    _validate_matching(matching, fps)
    V = np.asarray(records[0]["probs"]).shape[1]
    names = list(classes) if classes is not None else [str(i) for i in range(V)]
    if len(names) != V:
        raise ValueError("classes must have one name per query")
    per_class: Dict[str, Dict[str, float]] = {}
    totals = {
        "tp": 0.0,
        "n_ref": 0.0,
        "n_est": 0.0,
        "pairs": 0.0,
        "count_abs": 0.0,
        "count_signed": 0.0,
        "onset_err": 0.0,
        "offset_err": 0.0,
        "iou": 0.0,
        "matched": 0.0,
    }
    for rec in records:
        probs = np.asarray(rec["probs"], dtype=np.float32)
        targets = np.asarray(rec["targets"]) > 0.5
        if probs.ndim != 2 or probs.shape != targets.shape:
            raise ValueError("probs and targets must have the same (T, V) shape")
        if probs.shape[1] != V:
            raise ValueError("all records must have the same number of classes")
        valid = rec.get("valid")
        valid_arr = np.ones(V, dtype=bool) if valid is None else np.asarray(valid) > 0
        if valid_arr.shape != (V,):
            raise ValueError("valid must have one entry per class")
        has_reference = targets.any(axis=0)
        # A median cannot reach the threshold when every input is below it.
        may_detect = (probs >= threshold).any(axis=0)
        for v in np.flatnonzero(valid_arr):
            c = per_class.get(names[v])
            if c is None:
                c = per_class[names[v]] = {
                    "tp": 0.0,
                    "n_ref": 0.0,
                    "n_est": 0.0,
                    "pairs": 0.0,
                    "count_abs": 0.0,
                    "count_signed": 0.0,
                    "onset_err": 0.0,
                    "offset_err": 0.0,
                    "iou": 0.0,
                    "matched": 0.0,
                }
            c["pairs"] += 1
            totals["pairs"] += 1
            if not (has_reference[v] or may_detect[v]):
                continue
            ref = (
                [(s / fps, e / fps) for s, e in runs_from_mask(targets[:, v])]
                if has_reference[v]
                else []
            )
            est = (
                [
                    (on, off)
                    for on, off, _ in frames_to_events(
                        probs[:, v], fps, threshold, median_width
                    )
                ]
                if may_detect[v]
                else []
            )
            m = event_metrics(
                ref, est, onset_collar, offset_collar, offset_ratio, matching, fps=fps
            )
            for key in ("tp", "n_ref", "n_est"):
                c[key] += m[key]
                totals[key] += m[key]
            c["count_abs"] += m["count_abs_error"]
            totals["count_abs"] += m["count_abs_error"]
            c["count_signed"] += m["count_error"]
            totals["count_signed"] += m["count_error"]
            if m["tp"] > 0:
                c["onset_err"] += m["onset_mae"] * m["tp"]
                c["offset_err"] += m["offset_mae"] * m["tp"]
                c["iou"] += m["mean_iou"] * m["tp"]
                c["matched"] += m["tp"]
                totals["onset_err"] += m["onset_mae"] * m["tp"]
                totals["offset_err"] += m["offset_mae"] * m["tp"]
                totals["iou"] += m["mean_iou"] * m["tp"]
                totals["matched"] += m["tp"]

    for c in per_class.values():
        c["precision"] = c["tp"] / c["n_est"] if c["n_est"] else 0.0
        c["recall"] = c["tp"] / c["n_ref"] if c["n_ref"] else 0.0
        c["f1"] = (
            2 * c["precision"] * c["recall"] / (c["precision"] + c["recall"])
            if c["precision"] + c["recall"]
            else 0.0
        )
        c["onset_mae"] = c["onset_err"] / c["matched"] if c["matched"] else float("nan")
        c["offset_mae"] = (
            c["offset_err"] / c["matched"] if c["matched"] else float("nan")
        )
        c["mean_iou"] = c["iou"] / c["matched"] if c["matched"] else float("nan")
        c["count_mae"] = c["count_abs"] / c["pairs"] if c["pairs"] else float("nan")
        c["count_bias"] = c["count_signed"] / c["pairs"] if c["pairs"] else float("nan")

    if macro_scope not in ("ref", "ref_or_est"):
        raise ValueError(
            f"macro_scope must be 'ref' or 'ref_or_est', got {macro_scope!r}"
        )
    if macro_scope == "ref":
        active = [c for c in per_class.values() if c["n_ref"]]
    else:
        active = [c for c in per_class.values() if c["n_ref"] or c["n_est"]]

    def _mean(key: str) -> float:
        return float(np.mean([c[key] for c in active])) if active else float("nan")

    if totals["n_ref"] == 0 and totals["n_est"] == 0:
        p_micro = r_micro = f_micro = float("nan")
    else:
        p_micro = totals["tp"] / totals["n_est"] if totals["n_est"] else 0.0
        r_micro = totals["tp"] / totals["n_ref"] if totals["n_ref"] else 0.0
        f_micro = (
            2 * p_micro * r_micro / (p_micro + r_micro) if p_micro + r_micro else 0.0
        )
    return {
        "event_f1": _mean("f1"),
        "event_f1_macro": _mean("f1"),
        "event_precision_macro": _mean("precision"),
        "event_recall_macro": _mean("recall"),
        "event_f1_micro": f_micro,
        "event_precision_micro": p_micro,
        "event_recall_micro": r_micro,
        "onset_mae": (
            totals["onset_err"] / totals["matched"]
            if totals["matched"]
            else float("nan")
        ),
        "offset_mae": (
            totals["offset_err"] / totals["matched"]
            if totals["matched"]
            else float("nan")
        ),
        "mean_iou": (
            totals["iou"] / totals["matched"] if totals["matched"] else float("nan")
        ),
        "count_mae": (
            totals["count_abs"] / totals["pairs"] if totals["pairs"] else float("nan")
        ),
        "count_bias": (
            totals["count_signed"] / totals["pairs"]
            if totals["pairs"]
            else float("nan")
        ),
        "n_pairs": int(totals["pairs"]),
        "n_classes": len(active),
        "per_class": per_class,
    }


def event_metrics_from_arrays(
    probs: np.ndarray,
    targets: np.ndarray,
    valid: Optional[np.ndarray] = None,
    fps: float = 25.0,
    classes: Optional[Sequence[str]] = None,
    threshold: float = 0.5,
    median_width: int = 9,
    onset_collar: float = 0.2,
    offset_collar: float = 0.2,
    offset_ratio: float = 0.2,
    matching: str = "max",
    macro_scope: str = "ref",
    lengths: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    """Event-level panel from fixed-length (N, T, V) arrays."""
    probs = np.asarray(probs, dtype=np.float32)
    targets = np.asarray(targets)
    if probs.shape != targets.shape:
        raise ValueError("probs and targets must have the same shape")
    N, T, V = probs.shape
    names = list(classes) if classes is not None else [str(i) for i in range(V)]
    if len(names) != V:
        raise ValueError("classes must have one name per query")
    valid_arr = np.ones((N, V), dtype=bool) if valid is None else np.asarray(valid) > 0
    if valid_arr.shape != (N, V):
        raise ValueError("valid must have shape (N, V)")
    lengths = recording_lengths(lengths, N, T)
    records = [
        {"probs": probs[i, :n], "targets": targets[i, :n], "valid": valid_arr[i]}
        for i, n in enumerate(lengths)
    ]
    return event_metrics_from_recordings(
        records,
        fps=fps,
        classes=names,
        threshold=threshold,
        median_width=median_width,
        onset_collar=onset_collar,
        offset_collar=offset_collar,
        offset_ratio=offset_ratio,
        matching=matching,
        macro_scope=macro_scope,
    )


def recording_lengths(lengths, n_recordings: int, n_frames: int) -> np.ndarray:
    """Validate the true frame counts of a padded batch."""
    if lengths is None:
        return np.full(n_recordings, n_frames, dtype=np.int64)
    lengths = np.asarray(lengths)
    if (
        lengths.shape != (n_recordings,)
        or not np.issubdtype(lengths.dtype, np.integer)
        or np.any(lengths < 1)
        or np.any(lengths > n_frames)
    ):
        raise ValueError(
            "lengths must be one value in [1, T] per recording, stored as integers"
        )
    return lengths


# --- frame-level proxies (selection only) -------------------------------------


def average_precision_or_nan(scores: np.ndarray, targets: np.ndarray) -> float:
    from sklearn.metrics import average_precision_score

    y, p = np.asarray(targets).ravel(), np.asarray(scores).ravel()
    return float(average_precision_score(y, p)) if y.sum() else float("nan")


def frame_map(scores: np.ndarray, targets: np.ndarray) -> float:
    return average_precision_or_nan(scores, targets)


def frame_f1(scores: np.ndarray, targets: np.ndarray, threshold: float = 0.5) -> float:
    from sklearn.metrics import f1_score

    y, p = np.asarray(targets).ravel(), np.asarray(scores).ravel()
    return (
        float(f1_score(y, p >= threshold, zero_division=0)) if y.sum() else float("nan")
    )


# --- calibration -------------------------------------------------------


def reliability(
    probs: np.ndarray, targets: np.ndarray, n_bins: int = 15
) -> Dict[str, np.ndarray]:
    """Equal-width reliability bins; returns bin confidence, accuracy and count."""
    p = np.clip(np.asarray(probs, dtype=np.float64).ravel(), 0.0, 1.0)
    y = np.asarray(targets, dtype=np.float64).ravel()
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    conf = np.full(n_bins, np.nan)
    acc = np.full(n_bins, np.nan)
    count = np.zeros(n_bins, dtype=int)
    for b in range(n_bins):
        m = idx == b
        count[b] = int(m.sum())
        if count[b]:
            conf[b] = p[m].mean()
            acc[b] = y[m].mean()
    return {"confidence": conf, "accuracy": acc, "count": count}


def ece_brier(
    probs: np.ndarray, targets: np.ndarray, n_bins: int = 15
) -> Dict[str, float]:
    """ECE and Brier. Prefer event/intersection level to frame level in SED."""
    p = np.clip(np.asarray(probs, dtype=np.float64).ravel(), 0.0, 1.0)
    y = np.asarray(targets, dtype=np.float64).ravel()
    if p.size == 0:
        return {"ece": float("nan"), "brier": float("nan"), "n": 0}
    rel = reliability(p, y, n_bins)
    keep = rel["count"] > 0
    weights = rel["count"][keep] / rel["count"][keep].sum()
    ece = float(
        np.sum(weights * np.abs(rel["accuracy"][keep] - rel["confidence"][keep]))
    )
    return {
        "ece": ece,
        "brier": float(np.mean((p - y) ** 2)),
        "n": int(p.size),
    }


# --- absent query / wildcard ------------------------------------------


def present_absent_auc(
    present_scores: Sequence[float], absent_scores: Sequence[float]
) -> float:
    """AUROC of present vs absent query scores; 0.5 is chance."""
    from sklearn.metrics import roc_auc_score

    pos, neg = np.asarray(present_scores), np.asarray(absent_scores)
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    y = np.concatenate([np.ones_like(pos), np.zeros_like(neg)])
    return float(roc_auc_score(y, np.concatenate([pos, neg])))


def abs_fpr_at_tpr(
    present_scores: Sequence[float], absent_scores: Sequence[float], tpr: float = 0.95
) -> Dict[str, float]:
    """Absent-query FPR at a fixed present-query recall."""
    if not 0 < tpr <= 1:
        raise ValueError("TPR must be in (0, 1]")
    pos, neg = np.asarray(present_scores), np.asarray(absent_scores)
    if pos.size == 0 or neg.size == 0:
        return {"threshold": float("nan"), "abs_fpr": float("nan"), "tpr": tpr}
    rank = pos.size - int(np.ceil(tpr * pos.size))
    threshold = float(np.partition(pos.ravel(), rank)[rank])
    return {
        "threshold": threshold,
        "abs_fpr": float(np.mean(neg >= threshold)),
        "tpr": tpr,
    }


def absent_query_report(
    present_scores: Sequence[float],
    absent_scores: Sequence[float],
    tpr: float = 0.95,
) -> Dict[str, float]:
    out = abs_fpr_at_tpr(present_scores, absent_scores, tpr)
    out["auroc"] = present_absent_auc(present_scores, absent_scores)
    return out


# --- threshold transfer ------------------------------------------------


def _f1_at(probs: np.ndarray, targets: np.ndarray, threshold: float) -> float:
    from sklearn.metrics import f1_score

    if targets.sum() == 0:
        return float("nan")
    return float(f1_score(targets, probs >= threshold, zero_division=0))


def threshold_transfer(
    per_query: Dict[str, Tuple[np.ndarray, np.ndarray]],
    grid: Optional[Sequence[float]] = None,
) -> Dict[str, object]:
    """Global and per-query oracle thresholds for frame F1."""
    if not per_query:
        return {
            "global_threshold": float("nan"),
            "global_f1": float("nan"),
            "oracle_f1": float("nan"),
            "gap": float("nan"),
            "per_query": {},
        }
    grid_arr = np.asarray(grid if grid is not None else np.linspace(0.0, 1.0, 101))
    if grid_arr.size == 0:
        raise ValueError("threshold grid is empty")
    per_query_best: Dict[str, Dict[str, float]] = {}
    global_curve = []
    for name, (probs, targets) in per_query.items():
        f1s = np.array(
            [_f1_at(np.asarray(probs), np.asarray(targets), t) for t in grid_arr]
        )
        valid = ~np.isnan(f1s)
        best = float(np.nanmax(f1s)) if valid.any() else float("nan")
        best_t = float(grid_arr[np.nanargmax(f1s)]) if valid.any() else float("nan")
        per_query_best[name] = {"f1": best, "threshold": best_t}
        global_curve.append(f1s)
    curve = np.vstack(global_curve)
    if np.isnan(curve).all():
        return {
            "global_threshold": float("nan"),
            "global_f1": float("nan"),
            "oracle_f1": float("nan"),
            "gap": float("nan"),
            "per_query": per_query_best,
        }
    mean_curve = np.nanmean(curve, axis=0)
    g_idx = int(np.nanargmax(mean_curve))
    global_f1 = float(mean_curve[g_idx])
    oracle = float(np.nanmean([v["f1"] for v in per_query_best.values()]))
    return {
        "global_threshold": float(grid_arr[g_idx]),
        "global_f1": global_f1,
        "oracle_f1": oracle,
        "gap": oracle - global_f1,
        "per_query": per_query_best,
    }


# --- PSDS via sed_scores_eval --------------------------------------------------


def psds_available() -> bool:
    try:
        import sed_scores_eval  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "PSDS requires a working sed_scores_eval installation"
        ) from exc
    return True


def score_dataframe(
    frame_scores: np.ndarray, timestamps: np.ndarray, event_classes: Sequence[str]
):
    """(T, K) scores + (T+1,) timestamps -> sed_scores_eval score DataFrame."""
    psds_available()
    from sed_scores_eval import io

    return io.create_score_dataframe(frame_scores, timestamps, list(event_classes))


def psds_full(
    scores: Dict[str, object],
    ground_truth: Dict[str, List[Tuple[float, float, str]]],
    audio_durations: Dict[str, float],
    *,
    dtc_threshold: float = 0.7,
    gtc_threshold: float = 0.7,
    cttc_threshold: Optional[float] = None,
    alpha_ct: float = 0.0,
    alpha_st: float = 0.0,
    max_efpr: float = 100.0,
) -> Dict[str, object]:
    """PSDS aggregate plus per-class values (useful for the leakage buckets)."""
    psds_available()
    from sed_scores_eval.intersection_based import psds as _psds

    if not any(ground_truth.values()):
        raise ValueError("PSDS requires at least one reference event")
    if (
        alpha_ct
        and len({event[2] for events in ground_truth.values() for event in events}) == 1
    ):
        alpha_ct, cttc_threshold = 0.0, None

    value, per_class, _, _ = _psds(
        scores,
        ground_truth,
        audio_durations,
        dtc_threshold=dtc_threshold,
        gtc_threshold=gtc_threshold,
        cttc_threshold=cttc_threshold,
        alpha_ct=alpha_ct,
        alpha_st=alpha_st,
        max_efpr=max_efpr,
    )
    per_class = {k: float(v) for k, v in per_class.items()}
    if not per_class or not np.isfinite([value, *per_class.values()]).all():
        raise ValueError("PSDS evaluation returned missing or non-finite scores")
    macro = float(np.mean(list(per_class.values())))
    return {
        "psds": float(value),
        "psds_macro": macro,
        "per_class": per_class,
    }


def psds(
    scores: Dict[str, object],
    ground_truth: Dict[str, List[Tuple[float, float, str]]],
    audio_durations: Dict[str, float],
    **kwargs,
) -> float:
    """PSDS1 by default; PSDS2 with the given thresholds. Memory-heavy at 300+ classes."""
    return float(psds_full(scores, ground_truth, audio_durations, **kwargs)["psds"])


def psds_from_arrays(
    frame_scores: Dict[str, np.ndarray],
    timestamps: Dict[str, np.ndarray],
    ground_truth: Dict[str, List[Tuple[float, float, str]]],
    audio_durations: Dict[str, float],
    event_classes: Sequence[str],
    **kwargs,
) -> float:
    """Convenience path from per-clip (T, K) arrays to PSDS."""
    scores = {
        clip: score_dataframe(frame_scores[clip], timestamps[clip], event_classes)
        for clip in frame_scores
    }
    return psds(scores, ground_truth, audio_durations, **kwargs)


def psds_from_targets_full(
    probs: np.ndarray,
    targets: np.ndarray,
    valid: np.ndarray,
    fps: float,
    classes: Sequence[str],
    max_clips: Optional[int] = None,
    lengths: Optional[np.ndarray] = None,
    class_batch_size: int = 0,
    **kwargs,
) -> Dict[str, object]:
    """PSDS aggregate, macro average and per-class values from arrays.

    `kwargs` are passed to :func:`psds_full`, so `alpha_st`, `alpha_ct` and the
    thresholds can be set per experiment. The macro average is taken over the
    classes that occur in the ground truth. `lengths` trims padded long-form
    clips to their true frame count so duration normalisation stays correct.
    """
    psds_available()
    probs = np.asarray(probs, dtype=np.float32)
    targets = np.asarray(targets)
    if probs.ndim != 3 or probs.shape != targets.shape:
        raise ValueError("scores and targets must have the same (N, T, V) shape")
    if not np.isfinite(probs).all():
        raise ValueError("PSDS received non-finite model scores")
    N, T, V = probs.shape
    if len(classes) != V or len(set(classes)) != V:
        raise ValueError("PSDS requires one unique class name per score column")
    n = min(N, max_clips) if max_clips else N
    lengths = recording_lengths(lengths, N, T)[:n]
    if valid is not None and not np.asarray(valid)[:n].all():
        raise ValueError("PSDS requires all scored clip/class pairs to be valid")
    if class_batch_size:
        if (
            class_batch_size < 0
            or kwargs.get("alpha_ct", 0)
            or kwargs.get("alpha_st", 0)
        ):
            raise ValueError(
                "class-batched PSDS requires a positive batch size and alpha_CT = alpha_ST = 0"
            )
        per_class = {}
        for start in range(0, V, class_batch_size):
            group = slice(start, start + class_batch_size)
            if not (targets[:n, :, group] > 0.5).any():
                continue
            result = psds_from_targets_full(
                probs[:n, :, group],
                targets[:n, :, group],
                None,
                fps,
                classes[group],
                lengths=lengths,
                **kwargs,
            )
            per_class.update(result["per_class"])
        if not per_class:
            raise ValueError("PSDS requires at least one reference event")
        # At alpha_CT = alpha_ST = 0 the area under the macro ROC is
        # the mean of class areas. Each block still spans all scored clips.
        macro = float(np.mean(list(per_class.values())))
        return {"psds": macro, "psds_macro": macro, "per_class": per_class}
    targets = targets > 0.5
    gt: Dict[str, List[Tuple[float, float, str]]] = {}
    durations = {}
    clip_idx = {}
    for i in range(n):
        clip = f"clip{i:06d}"
        n_frames = int(lengths[i])
        events = []
        for v in np.flatnonzero(targets[i, :n_frames].any(axis=0)):
            if valid is not None and valid[i, v] <= 0:
                continue
            for s, e in runs_from_mask(targets[i, :n_frames, v]):
                events.append((s / fps, e / fps, classes[v]))
        gt[clip] = events
        durations[clip] = n_frames / fps
        clip_idx[clip] = i
    if not any(gt.values()):
        raise ValueError(
            "PSDS requires at least one reference event in the scored recordings"
        )

    # sed_scores_eval rejects classes with no ground-truth event. Score only the
    # classes that actually occur; the others have no effect on PSDS anyway.
    used = sorted({c for events in gt.values() for (_, _, c) in events})
    col = [list(classes).index(c) for c in used]
    scores = {}
    for clip in gt:
        i = clip_idx[clip]
        n_frames = int(lengths[i])
        timestamps = np.arange(n_frames + 1, dtype=np.float64) / fps
        scores[clip] = score_dataframe(probs[i, :n_frames][:, col], timestamps, used)
    return psds_full(scores, gt, durations, **kwargs)


def psds1_from_targets(
    probs: np.ndarray,
    targets: np.ndarray,
    valid: np.ndarray,
    fps: float,
    classes: Sequence[str],
    max_clips: Optional[int] = None,
    lengths: Optional[np.ndarray] = None,
    **kwargs,
) -> float:
    """PSDS1 from in-memory probabilities.

    probs (N, T, V) in [0, 1]; targets (N, T, V) binary. `valid=None` scores
    every clip/class pair (the evaluation view). Partially annotated pairs
    cannot be represented faithfully by this PSDS interface, so a `valid` array
    with zeros is rejected rather than scored as negatives. `lengths` trims
    padded long-form clips.
    """
    return float(
        psds_from_targets_full(
            probs,
            targets,
            valid,
            fps,
            classes,
            max_clips=max_clips,
            lengths=lengths,
            **kwargs,
        )["psds"]
    )
