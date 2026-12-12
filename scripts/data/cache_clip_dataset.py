"""Cache EfficientSED features for a 10 s strong-label wav dataset.

Builds the layout `src/data.py` reads:

    <out>/queries.npz          copied from the closed-set bank
    <out>/ontology.json        copied from the closed-set bank (optional)
    <out>/<split>/features/<clip>.npy
    <out>/<split>/events.tsv
    <out>/manifest.json

Supported sources:

    desed     DESED public evaluation (audio/eval/public + metadata/eval/public.tsv)
    urbansed  URBAN-SED v2.0.0 (audio/<split> + annotations/<split>/*.txt)

Both are 10 s clips, so the feature cache is 250 x 256 at 25 fps.

    uv run python scripts/data/cache_clip_dataset.py --format desed \
        --root data/raw/desed --bank data/cache/closedset_bank/v1 \
        --repo data/cache/upstream/EfficientSED \
        --checkpoint checkpoints/pretrained/fmn10-tf-256_strong.pt \
        --out data/cache/desed_eval/v1
"""

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path
from typing import Dict, Iterator, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.data.efficientsed_features import (  # noqa: E402
    CLIP_SECONDS,
    audio_batch_to_features,
    load_audio,
    FEATURE_DIM,
    FEATURE_FPS,
    build_feature_model,
    sha256_file,
)

# Task label -> AudioSet-Strong / bank label.
LABEL_MAPS: Dict[str, Dict[str, str]] = {
    "desed": {
        "Alarm_bell_ringing": "Alarm",
        "Blender": "Blender",
        "Cat": "Cat",
        "Dishes": "Dishes, pots, and pans",
        "Dog": "Dog",
        "Electric_shaver_toothbrush": "Electric shaver, electric razor",
        "Frying": "Frying (food)",
        "Running_water": "Water",
        "Speech": "Speech",
        "Vacuum_cleaner": "Vacuum cleaner",
    },
    "custom": {},
    "desed_synth": {
        "Alarm_bell_ringing": "Alarm",
        "Blender": "Blender",
        "Cat": "Cat",
        "Dishes": "Dishes, pots, and pans",
        "Dog": "Dog",
        "Electric_shaver_toothbrush": "Electric shaver, electric razor",
        "Frying": "Frying (food)",
        "Running_water": "Water",
        "Speech": "Speech",
        "Vacuum_cleaner": "Vacuum cleaner",
    },
    "urbansed": {
        "air_conditioner": "Air conditioning",
        "car_horn": "Honk",
        "children_playing": "Children playing",
        "dog_bark": "Bark",
        "drilling": "Drill",
        "engine_idling": "Idling",
        "gun_shot": "Gunshot, gunfire",
        "jackhammer": "Jackhammer",
        "siren": "Siren",
        "street_music": "Music",
    },
}

Event = Tuple[float, float, str]


def _desed(root: Path) -> Iterator[Tuple[str, Path, List[Event]]]:
    audio_dir = root / "audio" / "eval" / "public"
    metadata = root / "metadata" / "eval" / "public.tsv"
    yield from _strong_tsv(audio_dir, metadata)


def _strong_tsv(
    audio_dir: Path, metadata: Path
) -> Iterator[Tuple[str, Path, List[Event]]]:
    if not audio_dir.is_dir() or not metadata.exists():
        raise FileNotFoundError(
            f"expected WAVs in {audio_dir} and annotations at {metadata}"
        )
    grouped: Dict[str, List[Event]] = {}
    with open(metadata, newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            grouped.setdefault(row["filename"], []).append(
                (
                    float(row["onset"]),
                    float(row["offset"]),
                    row["event_label"],
                )
            )
    wavs = {path.name: path for path in audio_dir.glob("*.wav")}
    missing_audio = grouped.keys() - wavs.keys()
    if missing_audio:
        raise FileNotFoundError(
            f"{metadata}: missing audio for {sorted(missing_audio)[:5]}"
        )
    missing_reference = wavs.keys() - grouped.keys()
    if missing_reference:
        raise ValueError(
            f"{metadata}: no reference rows for {sorted(missing_reference)[:5]}"
        )
    for filename, path in sorted(wavs.items()):
        yield path.stem, path, grouped[filename]


def _desed_synth(root: Path, split: str) -> Iterator[Tuple[str, Path, List[Event]]]:
    """DESED synthetic soundscapes: sibling .txt with onset, offset, label."""
    sub = "validation" if split in ("validation", "val") else "train"
    pattern = f"audio/{sub}/**/soundscapes/*.wav"
    wavs = sorted(root.glob(pattern))
    if not wavs:
        raise FileNotFoundError(f"no soundscapes matching {pattern} under {root}")
    for path in wavs:
        ann = path.with_suffix(".txt")
        if not ann.exists():
            # An empty event list would label the clip all-negative.
            raise FileNotFoundError(f"missing annotation: {ann}")
        events: List[Event] = []
        for line in ann.read_text().splitlines():
            if not line.strip():
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                raise ValueError(f"malformed annotation line in {ann}: {line!r}")
            events.append((float(parts[0]), float(parts[1]), parts[2]))
        yield path.stem, path, events


def _custom(root: Path, split: str) -> Iterator[Tuple[str, Path, List[Event]]]:
    """Generic layout for custom 10 s clip sets."""
    audio_dir = root / "audio"
    events_tsv = root / "events.tsv"
    if not audio_dir.is_dir() or not events_tsv.exists():
        raise FileNotFoundError(f"custom layout not found under {root}")
    grouped: Dict[str, List[Event]] = {}
    with open(events_tsv, newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            grouped.setdefault(row["clip"], []).append(
                (float(row["onset"]), float(row["offset"]), row["label"])
            )
    for clip, events in sorted(grouped.items()):
        path = audio_dir / f"{clip}.wav"
        if not path.exists():
            raise FileNotFoundError(f"missing audio: {path}")
        yield clip, path, events


def _urbansed(root: Path, split: str) -> Iterator[Tuple[str, Path, List[Event]]]:
    audio_dir = root / "audio" / split
    ann_dir = root / "annotations" / split
    if not audio_dir.is_dir() or not ann_dir.is_dir():
        raise FileNotFoundError(f"URBAN-SED split {split!r} not found under {root}")
    for path in sorted(audio_dir.glob("*.wav")):
        ann = ann_dir / f"{path.stem}.txt"
        if not ann.exists():
            raise FileNotFoundError(f"missing annotation: {ann}")
        events: List[Event] = []
        with open(ann, newline="") as f:
            for parts in csv.reader(f, delimiter="\t"):
                if not parts or parts[0].startswith("#"):
                    continue
                events.append((float(parts[0]), float(parts[1]), parts[2].strip()))
        yield path.stem, path, events


def _split_name(fmt: str, split: str | None) -> str:
    if fmt == "desed_synth":
        return "val" if split in ("validation", "val") else "train"
    if fmt == "desed":
        return "test"
    if fmt == "urbansed":
        if not split:
            raise ValueError("--split is required for urbansed")
        return "val" if split == "validate" else split
    if fmt == "custom":
        return split or "train"
    raise ValueError(f"unknown format {fmt!r}")


def _load_bank(bank: Path) -> List[str]:
    with np.load(bank / "queries.npz", allow_pickle=False) as z:
        return [str(x) for x in z["labels"]]


def _bank_corpus(bank: Path) -> str:
    with np.load(bank / "queries.npz", allow_pickle=False) as z:
        corpora = sorted({str(x) for x in z["corpus"]}) if "corpus" in z else []
    if not corpora:
        return "default"
    if len(corpora) > 1:
        raise ValueError(f"bank has several corpora: {corpora}")
    return corpora[0]


def _merge_manifest(path: Path, key: str, entry: dict) -> None:
    data = json.loads(path.read_text()) if path.exists() else {}
    data[key] = entry
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def cache_split(
    fmt: str,
    root: Path,
    split: str | None,
    out: Path,
    bank: Path,
    repo: Path,
    checkpoint: Path,
    limit: int,
    device: str,
    overwrite: bool,
    batch_size: int = 16,
    strong_tsv: Path | None = None,
) -> dict:
    labels = _load_bank(bank)
    index = {name: i for i, name in enumerate(labels)}
    corpus = _bank_corpus(bank)
    label_map = LABEL_MAPS[fmt]
    missing = sorted({v for v in label_map.values() if v not in index})
    if missing:
        raise ValueError(
            f"bank {bank} is missing mapped labels {missing}; rebuild the bank "
            "with --extras or fix the mapping"
        )
    split_name = _split_name(fmt, split)
    subset = out / split_name
    feat_dir = subset / "features"
    feat_dir.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)

    if strong_tsv is not None:
        if fmt != "desed_synth":
            raise ValueError("--strong-tsv is for the official DESED synthetic release")
        source = _strong_tsv(root, strong_tsv)
    elif fmt == "desed":
        source = _desed(root)
    elif fmt == "desed_synth":
        source = _desed_synth(root, split or "train")
    elif fmt == "urbansed":
        source = _urbansed(root, split or "")
    else:
        source = _custom(root, split or "train")
    items = list(source)
    if limit:
        items = items[:limit]
    model = build_feature_model(repo, checkpoint, device=device)

    rows: List[Tuple[str, float, float, str]] = []
    pending: List[Tuple[str, Path]] = []
    distractors = set()
    for clip, path, events in items:
        for onset, offset, label in events:
            if label_map:
                if label not in label_map:
                    if fmt == "desed_synth" and strong_tsv is None:
                        distractors.add(label)
                        continue
                    raise ValueError(f"unmapped {fmt} label {label!r} in {clip}")
                label = label_map[label]
            elif label not in index:
                raise ValueError(f"label {label!r} in {clip} is not in the bank")
            rows.append((clip, onset, offset, label))
        dest = feat_dir / f"{clip}.npy"
        if dest.exists() and not overwrite:
            continue
        pending.append((clip, path))
    if distractors:
        print(
            f"DESED legacy soundscape annotations include non-target classes: {sorted(distractors)}"
        )

    written = 0
    for start in range(0, len(pending), batch_size):
        batch = pending[start : start + batch_size]
        audios = [load_audio(path, seconds=CLIP_SECONDS) for _, path in batch]
        embs = audio_batch_to_features(model, audios, device=device)
        for (clip, _), emb in zip(batch, embs):
            np.save(feat_dir / f"{clip}.npy", emb.astype(np.float16))
            written += 1
        print(
            f"{min(start + batch_size, len(pending))}/{len(pending)} {batch[-1][0]}",
            flush=True,
        )

    with open(subset / "events.tsv", "w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["clip", "onset", "offset", "label"])
        for row in rows:
            w.writerow(row)
    with open(subset / "clips.tsv", "w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["clip", "corpus", "source", "labels"])
        for clip, _, _ in items:
            w.writerow([clip, corpus, fmt, ""])
    for name in ("queries.npz", "ontology.json"):
        src = bank / name
        if src.exists():
            shutil.copy2(src, out / name)

    entry = {
        "dataset": fmt,
        "split": split_name,
        "source_split": split,
        "clips": len(items),
        "features_written": written,
        "clips_available": len(list(feat_dir.glob("*.npy"))),
        "events": len(rows),
        "feature_fps": FEATURE_FPS,
        "feature_dim": FEATURE_DIM,
        "clip_seconds": CLIP_SECONDS,
        "bank": str(bank),
        "bank_labels": len(labels),
        "label_map": label_map,
        "encoder": "EfficientSED fmn10+tf256 strong",
        "repo": str(repo),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256_file(checkpoint),
        "limited": bool(limit),
    }
    _merge_manifest(out / "manifest.json", split_name, entry)
    return entry


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--format", choices=sorted(LABEL_MAPS), required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--split", default=None)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--bank", type=Path, required=True)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument(
        "--strong-tsv",
        type=Path,
        help="official DESED synthetic target TSV; --root is its WAV directory",
    )
    p.add_argument("--device", default="cpu")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    entry = cache_split(
        args.format,
        args.root,
        args.split,
        args.out,
        args.bank,
        args.repo,
        args.checkpoint,
        args.limit,
        args.device,
        args.overwrite,
        args.batch_size,
        strong_tsv=args.strong_tsv,
    )
    print(json.dumps(entry, indent=2))


if __name__ == "__main__":
    main()
