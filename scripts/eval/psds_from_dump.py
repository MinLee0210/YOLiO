"""PSDS1 at alpha_ST 0 and 1 from score dumps written by evaluate.py --scores.

At 379 classes PSDS does not fit in memory in one call. With alpha_CT = 0 the ROC
curve of a class does not depend on the other classes, so the curves are computed
in blocks of classes and combined once over all classes with the functions of
sed_scores_eval; alpha_ST enters only in that last step. The run fails if
alpha_ST = 0 does not reproduce the PSDS1 in the .json file beside the dump, or
if combining blocks differs from a single call on a subset.
"""

import argparse
import gc
import importlib
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.metrics import recording_lengths, score_dataframe
from src.utils.array_utils import runs_from_mask

# The module, not the function of the same name that the package exports.
sse = importlib.import_module("sed_scores_eval.intersection_based.psds")

BLOCK = 32
MAX_EFPR = 100.0
THRESHOLDS = {"dtc_threshold": 0.7, "gtc_threshold": 0.7}


def block_call(scores, targets, lengths, fps, classes, columns, alpha_st):
    """One sed_scores_eval call on the given class columns, over all clips."""
    names = [classes[c] for c in columns]
    frame_scores = scores[:, :, columns].astype(np.float32)
    if not np.isfinite(frame_scores).all():
        raise ValueError("non-finite scores")
    active = targets[:, :, columns]
    ground_truth, durations, frames = {}, {}, {}
    for i, n in enumerate(lengths):
        clip, n = f"clip{i:06d}", int(n)
        events = []
        for v in np.flatnonzero(active[i, :n].any(axis=0)):
            events += [(s / fps, e / fps, names[v]) for s, e in runs_from_mask(active[i, :n, v])]
        ground_truth[clip] = events
        durations[clip] = n / fps
        frames[clip] = score_dataframe(
            frame_scores[i, :n], np.arange(n + 1, dtype=np.float64) / fps, names
        )
    return sse.psds(frames, ground_truth, durations, alpha_st=alpha_st,
                    max_efpr=MAX_EFPR, **THRESHOLDS)


def combine(rocs: dict, alpha_st: float) -> float:
    tpr, efpr = sse.multi_class_psd_roc_from_single_class_psd_rocs(
        rocs, alpha_st=alpha_st, max_efpr=MAX_EFPR
    )
    return float(sse.psds_from_psd_roc(tpr, efpr, MAX_EFPR))


def class_rocs(scores, targets, lengths, fps, classes, columns, block):
    rocs = {}
    for start in range(0, len(columns), block):
        group = columns[start : start + block]
        rocs.update(block_call(scores, targets, lengths, fps, classes, group, 0.0)[3])
        print(f"  {min(start + block, len(columns))}/{len(columns)} classes", flush=True)
    return rocs


def rescore(path: Path, check_blocks: bool) -> dict:
    stored = json.loads(path.with_suffix(".json").read_text())["psds1"]
    with np.load(path, allow_pickle=False) as dump:
        classes = [str(c) for c in dump["classes"]]
        clips = len(dump["clips"])
        fps = float(dump["fps"])
        targets = dump["targets"] > 0.5
        lengths = dump.get("lengths", None)
        # `valid` in the dump is the training negative-sampling mask. The original
        # evaluation scores every clip/class pair, and so does this script.
        scores = dump["scores"]
    frames = scores.shape[1]
    lengths = recording_lengths(lengths, clips, frames)
    if scores.shape != targets.shape or scores.shape != (clips, frames, len(classes)):
        raise ValueError(f"{path}: unexpected score shape {scores.shape}")
    # Classes without a reference event are not scored, as in the original run.
    used = sorted((c for c in range(len(classes)) if targets[:, :, c].any()),
                  key=lambda c: classes[c])
    print(f"{path}: {clips} clips, {len(used)} classes, stored PSDS1 {stored:.6f}", flush=True)

    if check_blocks:
        head = slice(0, 1500)
        subset = used[:48]
        parts = (scores[head], targets[head], lengths[head], fps, classes)
        present = [c for c in subset if parts[1][:, :, c].any()]
        for alpha in (0.0, 1.0):
            whole = float(block_call(*parts, present, alpha)[0])
            blocks = combine(class_rocs(*parts, present, 16), alpha)
            print(f"  block check alpha_ST={alpha:g}: single call {whole:.6f}, "
                  f"blocks {blocks:.6f}", flush=True)
            if abs(whole - blocks) > 1e-9:
                raise ValueError("combining class blocks differs from a single call")

    rocs = class_rocs(scores, targets, lengths, fps, classes, used, BLOCK)
    row = {"path": str(path), "clips": clips, "classes": len(used), "stored_psds1": stored,
           "psds1": {str(a): combine(rocs, a) for a in (0.0, 1.0)}}
    print(f"{path.parent.name}: PSDS1 alpha_ST=0 {row['psds1']['0.0']:.6f} "
          f"alpha_ST=1 {row['psds1']['1.0']:.6f}", flush=True)
    if abs(row["psds1"]["0.0"] - stored) > 1e-4:
        raise ValueError(f"{path}: alpha_ST=0 does not reproduce the stored PSDS1")
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dumps", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, path in enumerate(args.dumps):
        rows.append(rescore(path, check_blocks=i == 0))
        args.out.write_text(json.dumps(rows, indent=2) + "\n")
        gc.collect()


if __name__ == "__main__":
    main()
