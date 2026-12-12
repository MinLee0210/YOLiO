"""Cache RealDESED recordings as 10 s windows with per-window strong labels.

The evaluation cache (`cache_longform_dataset.py`) keeps one feature file per
window plus per-recording targets for stitching. Training needs the inverse: a
flat set of 10 s clips with events.tsv, so `CachedFeatureDataset` can use it.

    uv run python scripts/data/cache_realdesed_train.py \
        --root data/raw/realdesed_train --split train \
        --out data/cache/realdesed_train/v1 --bank data/cache/closedset_bank/v1 \
        --repo data/cache/upstream/EfficientSED \
        --checkpoint checkpoints/pretrained/fmn10-tf-256_strong.pt
"""

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path
from typing import List, Tuple

import librosa
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.data.cache_longform_dataset import (  # noqa: E402
    FEATURE_DIM,
    FEATURE_FPS,
    REALDESED_MAP,
    _realdesed,
)
from scripts.data.cache_clip_dataset import _bank_corpus, _merge_manifest
from scripts.data.efficientsed_features import build_feature_model, sha256_file

WINDOW = 10.0
HOP = 5.0


def _starts(duration: float) -> List[float]:
    if duration <= WINDOW:
        return [0.0]
    starts = []
    s = 0.0
    while s + WINDOW <= duration + 1e-6:
        starts.append(s)
        s += HOP
    if starts[-1] + WINDOW < duration - 1e-6:
        starts.append(max(0.0, duration - WINDOW))
    return starts


def _window_events(events, start: float) -> List[Tuple[float, float, str]]:
    out = []
    for onset, offset, label in events:
        lo, hi = max(onset, start), min(offset, start + WINDOW)
        if hi > lo:
            out.append((lo - start, hi - start, label))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--split", choices=["train", "validation"], default="train")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--bank", type=Path, required=True)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--device", default="cuda")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument(
        "--exclude-unannotated",
        action="append",
        default=[],
        metavar="CLIP",
        help="exclude this known recording ID after verifying it has no reference",
    )
    args = p.parse_args()

    with np.load(args.bank / "queries.npz", allow_pickle=False) as z:
        labels = [str(x) for x in z["labels"]]
    index = set(labels)
    missing = set(REALDESED_MAP.values()) - index
    if missing:
        raise ValueError(
            f"bank {args.bank} is missing RealDESED labels {sorted(missing)}"
        )
    corpus = _bank_corpus(args.bank)
    items = list(_realdesed(args.root, args.split))
    if args.exclude_unannotated:
        excluded = set(args.exclude_unannotated)
        actual = {clip for clip, _, events in items if not events}
        if actual != excluded:
            raise ValueError(
                f"unannotated recordings in {args.split}: {sorted(actual)}, expected {sorted(excluded)}"
            )
        print(
            f"Excluding {args.split} recordings without strong reference: {sorted(excluded)}"
        )
        items = [item for item in items if item[0] not in excluded]
    if args.limit:
        items = items[: args.limit]
    split_name = "val" if args.split == "validation" else args.split
    out = args.out / split_name
    feat_dir = out / "features"
    feat_dir.mkdir(parents=True, exist_ok=True)
    model = build_feature_model(args.repo, args.checkpoint, device=args.device)

    events_rows: List[Tuple[str, float, float, str]] = []
    clip_rows: List[Tuple[str, str, str, str]] = []
    pending: List[Tuple[str, np.ndarray, float]] = []
    for clip, path, events in items:
        mapped = [
            (onset, offset, REALDESED_MAP[label]) for onset, offset, label in events
        ]
        audio, _ = librosa.load(str(path), sr=16000, mono=True)
        duration = len(audio) / 16000.0
        if duration <= 0 or any(onset >= duration for onset, _, _ in mapped):
            raise ValueError(
                f"{path}: invalid duration or event onset outside the recording"
            )
        for k, start in enumerate(_starts(duration)):
            name = f"{clip}__w{k}"
            if not (feat_dir / f"{name}.npy").exists():
                pending.append((name, audio, start))
            clip_rows.append((name, corpus, "realdesed", ""))
            for onset, offset, label in _window_events(mapped, start):
                events_rows.append((name, onset, offset, label))
        if len(pending) >= args.batch_size:
            _flush(model, pending[: args.batch_size], feat_dir, args.device)
            pending = pending[args.batch_size :]
    if pending:
        _flush(model, pending, feat_dir, args.device)

    with open(out / "events.tsv", "w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["clip", "onset", "offset", "label"])
        w.writerows(events_rows)
    with open(out / "clips.tsv", "w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["clip", "corpus", "source", "labels"])
        w.writerows(clip_rows)
    for name in ("queries.npz", "ontology.json"):
        src = args.bank / name
        if src.exists():
            shutil.copy2(src, args.out / name)
    entry = {
        "dataset": "realdesed",
        "split": split_name,
        "source_split": args.split,
        "recordings": len(items),
        "windows": len(clip_rows),
        "events": len(events_rows),
        "feature_fps": FEATURE_FPS,
        "feature_dim": FEATURE_DIM,
        "window": WINDOW,
        "hop": HOP,
        "excluded_unannotated": args.exclude_unannotated,
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "limited": bool(args.limit),
    }
    _merge_manifest(args.out / "manifest.json", split_name, entry)
    print(json.dumps(entry, indent=2))


def _flush(model, pending, feat_dir: Path, device: str) -> None:
    from scripts.data.efficientsed_features import audio_batch_to_features

    audios = []
    for _, audio, start in pending:
        segment = audio[int(start * 16000) : int((start + WINDOW) * 16000)]
        audios.append(librosa.util.fix_length(segment, size=int(WINDOW * 16000)))
    embs = audio_batch_to_features(model, audios, device=device)
    for (name, _, _), emb in zip(pending, embs):
        np.save(feat_dir / f"{name}.npy", emb.astype(np.float16))
    print(f"cached {len(pending)} windows ({pending[-1][0]})", flush=True)


if __name__ == "__main__":
    main()
