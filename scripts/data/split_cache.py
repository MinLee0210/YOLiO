"""Split a cached feature split into train/val with symlinks.

Used for corpora that ship a single training split (DESED synthetic): keep one
directory of features and hard-select a deterministic validation subset.

Rename the shipped split first: the outputs are `train` and `val`.

    mv data/cache/desed_synth/v1/train data/cache/desed_synth/v1/train_all
    uv run python scripts/data/split_cache.py \
        --cache data/cache/desed_synth/v1 --source train_all --val-fraction 0.1
"""

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Dict, List


def _read_tsv(path: Path) -> List[Dict[str, str]]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def _write_tsv(path: Path, rows: List[Dict[str, str]], fields: List[str]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, delimiter="\t")
        w.writeheader()
        w.writerows(rows)


def split(
    cache: Path,
    source: str,
    val_fraction: float,
    seed: int,
) -> dict:
    if source in ("train", "val"):
        raise ValueError(
            f"--source {source!r} is also an output split; rename it first, "
            "e.g. to train_all"
        )
    src = cache / source
    clips = sorted(p.stem for p in (src / "features").glob("*.npy"))
    if not clips:
        raise FileNotFoundError(f"no features under {src / 'features'}")
    rng = random.Random(seed)
    shuffled = clips[:]
    rng.shuffle(shuffled)
    n_val = int(round(len(shuffled) * val_fraction))
    val = set(shuffled[:n_val])
    train = set(shuffled[n_val:])

    events = _read_tsv(src / "events.tsv")
    clip_rows = _read_tsv(src / "clips.tsv")
    # Keep every source column (e.g. `source`).
    clip_fields = list(clip_rows[0]) if clip_rows else ["clip", "corpus", "labels"]
    for name, keep in (("train", train), ("val", val)):
        dest = cache / name
        (dest / "features").mkdir(parents=True, exist_ok=True)
        # Links left by an earlier split with another seed or fraction.
        for old in (dest / "features").glob("*.npy"):
            if old.is_symlink() and old.stem not in keep:
                old.unlink()
        for clip in keep:
            link = dest / "features" / f"{clip}.npy"
            if not link.exists():
                link.symlink_to((src / "features" / f"{clip}.npy").resolve())
        _write_tsv(
            dest / "events.tsv",
            [r for r in events if r["clip"] in keep],
            ["clip", "onset", "offset", "label"],
        )
        _write_tsv(
            dest / "clips.tsv",
            [r for r in clip_rows if r["clip"] in keep],
            clip_fields,
        )
        print(f"{name}: {len(keep)} clips", flush=True)

    return {"source": source, "clips": len(clips), "train": len(train), "val": len(val)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--source", default="train_all")
    p.add_argument("--val-fraction", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    info = split(args.cache, args.source, args.val_fraction, args.seed)
    (args.cache / "split.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
