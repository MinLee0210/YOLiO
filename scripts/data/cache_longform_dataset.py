"""Cache EfficientSED features for a long-form strong-label dataset.

RealDESED recordings are 15-35 s, so the cache stores overlapping 10 s windows
and a full-timeline target array at 25 fps. Evaluation stitches the window
scores with `src.pipelines.longform`.

    <out>/<split>/features/<clip>__w<k>.npy   (250, 256)
    <out>/<split>/targets/<clip>.npy          (T, V) uint8 at 25 fps
    <out>/<split>/windows.tsv                 clip, window, start_s, end_s
    <out>/<split>/events.tsv                  clip, onset, offset, label
    <out>/<split>/durations.tsv               clip, duration

    uv run python scripts/data/cache_longform_dataset.py --format realdesed \
        --root data/raw/realdesed --split test \
        --bank data/cache/closedset_bank/v1 \
        --repo data/cache/upstream/EfficientSED \
        --checkpoint checkpoints/pretrained/fmn10-tf-256_strong.pt \
        --out data/cache/realdesed/v1
"""

import argparse
import csv
import json
import math
import shutil
import sys
from pathlib import Path
from typing import Dict, Iterator, List, Tuple

import librosa
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.data.efficientsed_features import (  # noqa: E402
    FEATURE_DIM,
    FEATURE_FPS,
    audio_to_features,
    build_feature_model,
    sha256_file,
)
from src.data import event_frames  # noqa: E402
from src.pipelines.longform import window_starts  # noqa: E402

REALDESED_ORDER = [
    "bell_ringing",
    "coffee_machine",
    "cutlery_dishes",
    "door_open_close",
    "footsteps",
    "keyboard_typing",
    "keychain",
    "light_switch",
    "microwave",
    "phone_ringing",
    "running_water",
    "toilet_flushing",
    "vacuum_cleaner",
    "wardrobe_drawer_open_close",
    "window_open_close",
]

REALDESED_MAP = {
    "bell_ringing": "Bell",
    "coffee_machine": "Coffee machine",
    "cutlery_dishes": "Cutlery, silverware",
    "door_open_close": "Door",
    "footsteps": "Walk, footsteps",
    "keyboard_typing": "Typing",
    "keychain": "Keys jangling",
    "light_switch": "Light switch",
    "microwave": "Microwave oven",
    "phone_ringing": "Telephone bell ringing",
    "running_water": "Water tap, faucet",
    "toilet_flushing": "Toilet flush",
    "vacuum_cleaner": "Vacuum cleaner",
    "wardrobe_drawer_open_close": "Cupboard open or close",
    "window_open_close": "Window opening or closing",
}

Event = Tuple[float, float, str]


def _read_csv(path: Path) -> List[Dict[str, str]]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _realdesed(root: Path, split: str) -> Iterator[Tuple[str, Path, List[Event]]]:
    split_dir = root / split
    audio_dir = split_dir / "audio"
    metadata = split_dir / "metadata.csv"
    annotations = split_dir / "annotations.csv"
    if not audio_dir.is_dir() or not metadata.is_file() or not annotations.is_file():
        raise FileNotFoundError(f"RealDESED split {split!r} not found under {root}")
    filenames = [row["filename"] for row in _read_csv(metadata)]
    wavs = {path.name for path in audio_dir.glob("*.wav")}
    if len(filenames) != len(set(filenames)) or set(filenames) != wavs:
        raise ValueError(
            f"{split_dir}: metadata.csv and WAV inventory disagree or contain duplicate IDs"
        )
    events_by_clip: Dict[str, List[Event]] = {}
    for row in _read_csv(annotations):
        filename = row["filename"]
        label = row["class"]
        onset, offset = float(row["onset"]), float(row["offset"])
        if filename not in wavs or label not in REALDESED_MAP:
            raise ValueError(
                f"{annotations}: unknown recording or label: {filename}, {label!r}"
            )
        if not (0 <= onset < offset and math.isfinite(offset)):
            raise ValueError(
                f"{annotations}: invalid event for {filename}: {onset}, {offset}"
            )
        events_by_clip.setdefault(filename, []).append((onset, offset, label))
    for filename in filenames:
        path = audio_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"missing audio: {path}")
        yield path.stem, path, events_by_clip.get(filename, [])


def _split_name(split: str) -> str:
    return "val" if split == "validation" else split


def _merge_manifest(path: Path, key: str, entry: dict) -> None:
    data = json.loads(path.read_text()) if path.exists() else {}
    data[key] = entry
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def cache_split(
    root: Path,
    split: str,
    out: Path,
    bank: Path,
    repo: Path,
    checkpoint: Path,
    limit: int,
    device: str,
    overwrite: bool,
    chunk_seconds: float = 10.0,
    hop_seconds: float = 5.0,
) -> dict:
    with np.load(bank / "queries.npz", allow_pickle=False) as z:
        labels = [str(x) for x in z["labels"]]
    index = {name: i for i, name in enumerate(labels)}
    task_classes = [REALDESED_MAP[k] for k in REALDESED_ORDER]
    task_index = {name: i for i, name in enumerate(task_classes)}
    missing = sorted({v for v in task_classes if v not in index})
    if missing:
        raise ValueError(f"bank is missing mapped labels {missing}")
    split_name = _split_name(split)
    subset = out / split_name
    feat_dir = subset / "features"
    tgt_dir = subset / "targets"
    feat_dir.mkdir(parents=True, exist_ok=True)
    tgt_dir.mkdir(parents=True, exist_ok=True)
    items = list(_realdesed(root, split))
    if limit:
        items = items[:limit]
    model = build_feature_model(repo, checkpoint, device=device)
    chunk_samples = int(round(chunk_seconds * 16000))
    hop_samples = int(round(hop_seconds * 16000))

    events_rows: List[Tuple[str, float, float, str]] = []
    windows_rows: List[Tuple[str, int, float, float]] = []
    durations_rows: List[Tuple[str, float]] = []
    written = 0
    for n, (clip, path, events) in enumerate(items, 1):
        audio, _ = librosa.load(str(path), sr=16000, mono=True)
        duration = len(audio) / 16000.0
        total_frames = int(round(duration * FEATURE_FPS))
        starts = window_starts(len(audio), chunk_samples, hop_samples)
        targets = np.zeros((total_frames, len(task_classes)), dtype=np.uint8)
        for onset, offset, label in events:
            name = REALDESED_MAP[label]
            events_rows.append((clip, onset, offset, name))
            s, e = event_frames(onset, offset, FEATURE_FPS, total_frames)
            if e <= s:
                raise ValueError(
                    f"{path}: {label!r} at {onset}–{offset}s has no target frame"
                )
            targets[s:e, task_index[name]] = 1
        np.save(tgt_dir / f"{clip}.npy", targets)
        durations_rows.append((clip, duration))
        for k, start in enumerate(starts):
            dest = feat_dir / f"{clip}__w{k}.npy"
            windows_rows.append(
                (
                    clip,
                    k,
                    start / 16000.0,
                    min((start + chunk_samples) / 16000.0, duration),
                )
            )
            if dest.exists() and not overwrite:
                continue
            seg = audio[start : start + chunk_samples]
            if len(seg) < chunk_samples:
                seg = librosa.util.fix_length(seg, size=chunk_samples)
            emb = audio_to_features(model, seg, device=device)
            np.save(dest, emb.astype(np.float16))
            written += 1
        if n % 50 == 0 or n == len(items):
            print(f"{n}/{len(items)} {clip}", flush=True)

    with open(subset / "events.tsv", "w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["clip", "onset", "offset", "label"])
        w.writerows(events_rows)
    with open(subset / "windows.tsv", "w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["clip", "window", "start_s", "end_s"])
        w.writerows(windows_rows)
    with open(subset / "durations.tsv", "w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["clip", "duration"])
        w.writerows(durations_rows)
    with np.load(bank / "queries.npz", allow_pickle=False) as z:
        corpora = sorted({str(x) for x in z["corpus"]}) if "corpus" in z else []
    corpus = corpora[0] if len(corpora) == 1 else "default"
    with open(subset / "clips.tsv", "w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["clip", "corpus", "source", "labels"])
        for clip, _, _ in items:
            w.writerow([clip, corpus, "realdesed", ""])
    (subset / "classes.txt").write_text("\n".join(task_classes) + "\n")
    for name in ("queries.npz", "ontology.json"):
        src = bank / name
        if src.exists():
            shutil.copy2(src, out / name)

    entry = {
        "dataset": "realdesed",
        "split": split_name,
        "source_split": split,
        "clips": len(items),
        "features_written": written,
        "windows": len(windows_rows),
        "events": len(events_rows),
        "feature_fps": FEATURE_FPS,
        "feature_dim": FEATURE_DIM,
        "chunk_seconds": chunk_seconds,
        "hop_seconds": hop_seconds,
        "bank": str(bank),
        "bank_labels": len(labels),
        "classes": task_classes,
        "label_map": REALDESED_MAP,
        "encoder": "EfficientSED fmn10+tf256 strong",
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256_file(checkpoint),
        "limited": bool(limit),
    }
    _merge_manifest(out / "manifest.json", split_name, entry)
    return entry


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--format", choices=["realdesed"], required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--split", required=True, choices=["train", "validation", "test"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--bank", type=Path, required=True)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--chunk_seconds", type=float, default=10.0)
    p.add_argument("--hop_seconds", type=float, default=5.0)
    args = p.parse_args()
    entry = cache_split(
        args.root,
        args.split,
        args.out,
        args.bank,
        args.repo,
        args.checkpoint,
        args.limit,
        args.device,
        args.overwrite,
        chunk_seconds=args.chunk_seconds,
        hop_seconds=args.hop_seconds,
    )
    print(json.dumps(entry, indent=2))


if __name__ == "__main__":
    main()
