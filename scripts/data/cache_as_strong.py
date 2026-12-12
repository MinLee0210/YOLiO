"""Cache EfficientSED features for the full AudioSet-Strong parquet mirror.

The parquet rows carry audio bytes and a `raw_text` list whose "Strong events:"
entry is `(onset - offset) Label (/m/id) | ...`. Clips are filtered to the
closed-set bank; clips with no mapped event are skipped (the 407-class filter). The train/validation split is deterministic per clip id and seed;
validation is carved from training shards, never the official eval split.

    uv run python scripts/data/cache_as_strong.py \
        --shards 'data/raw/audioset_strong/data/train/train-batch*.parquet' \
        --out data/cache/efficientsed/v1 \
        --bank data/cache/closedset_bank/v1 \
        --repo data/cache/upstream/EfficientSED \
        --checkpoint checkpoints/pretrained/fmn10-tf-256_strong.pt \
        --workers 12 --val-fraction 0.1

Run it after `fetch_as_strong.py`; resumable, writes one .npy per clip.
"""

import argparse
import csv
import glob
import hashlib
import io
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import List, Tuple

import librosa
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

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

STRONG_EVENT = re.compile(
    r"\(([\d.]+)s\s*-\s*([\d.]+)s\)\s*(.*?)\s*\((/(?:m|t|g)/[^)]+)\)"
)

_MODEL = None
_LABELS: List[str] = []
_INDEX: dict = {}
_OUT: Path | None = None
_VAL_FRACTION = 0.1
_SEED = 0
_OVERWRITE = False
_DEVICE = "cpu"


def strong_events(raw_text: List[str]) -> List[Tuple[float, float, str]]:
    for item in raw_text or []:
        if item.startswith("Strong events:"):
            return [
                (float(on), float(off), label.strip())
                for on, off, label, _ in STRONG_EVENT.findall(item)
            ]
    return []


def _is_val(clip: str) -> bool:
    digest = hashlib.sha1(f"{_SEED}:{clip}".encode()).digest()
    return int.from_bytes(digest[:4], "big") / 2**32 < _VAL_FRACTION


def _decode(audio_bytes: bytes) -> np.ndarray:
    audio, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sr != 16000:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
    return librosa.util.fix_length(audio, size=160000)


def _init_worker(
    repo: str,
    checkpoint: str,
    labels: List[str],
    out: str,
    val_fraction: float,
    seed: int,
    overwrite: bool,
    device: str,
) -> None:
    global _MODEL, _LABELS, _INDEX, _OUT, _VAL_FRACTION, _SEED, _OVERWRITE, _DEVICE
    import torch

    # One thread per worker: 48 processes x 256 threads would thrash the host.
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    _LABELS = labels
    _INDEX = {name: i for i, name in enumerate(labels)}
    _OUT = Path(out)
    _VAL_FRACTION = val_fraction
    _SEED = seed
    _OVERWRITE = overwrite
    _DEVICE = device
    _MODEL = build_feature_model(Path(repo), Path(checkpoint), device=device)


def _process_shard(shard: str) -> dict:
    assert _MODEL is not None and _OUT is not None
    rows = pq.read_table(shard).to_pylist()
    part = _OUT / "_parts" / f"{Path(shard).stem}.tsv"
    part.parent.mkdir(parents=True, exist_ok=True)
    written = skipped = 0
    with open(part, "w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        for row in rows:
            clip = str(row["index"]).replace("/", "_")
            events = [
                (on, off, label)
                for on, off, label in strong_events(row["raw_text"])
                if label in _INDEX
            ]
            if not events:
                continue
            split = "val" if _is_val(clip) else "train"
            dest = _OUT / split / "features" / f"{clip}.npy"
            if not dest.exists() or _OVERWRITE:
                audio = _decode(row["audio"]["bytes"])
                emb = audio_to_features(_MODEL, audio, device=_DEVICE)
                dest.parent.mkdir(parents=True, exist_ok=True)
                np.save(dest, emb.astype(np.float16))
                written += 1
            else:
                skipped += 1
            for on, off, label in events:
                w.writerow([clip, on, off, label, split])
    return {
        "shard": Path(shard).name,
        "rows": len(rows),
        "written": written,
        "skipped_existing": skipped,
        "part": str(part),
    }


def _check_split_settings(out: Path, val_fraction: float, seed: int) -> None:
    """Refuse to resume into a cache that was split differently.

    Features already on disk stay in their old split folder, so a clip would end
    up in both train and val.
    """
    path = out / "split_settings.json"
    wanted = {"val_fraction": val_fraction, "split_seed": seed}
    saved = None
    for known in (path, out / "manifest.json"):
        if known.exists():
            data = json.loads(known.read_text())
            saved = {k: data.get(k) for k in wanted}
            break
    if saved is not None and saved != wanted:
        raise SystemExit(f"{out} was split with {saved}, not {wanted}; use a new --out")
    path.write_text(json.dumps(wanted) + "\n")


def _merge_parts(out: Path, corpus: str) -> dict:
    counts = {}
    for split in ("train", "val"):
        subset = out / split
        (subset / "features").mkdir(parents=True, exist_ok=True)
        rows = []
        for part in sorted((out / "_parts").glob("*.tsv")):
            with open(part, newline="") as f:
                for row in csv.reader(f, delimiter="\t"):
                    if row and row[4] == split:
                        rows.append(row[:4])
        with open(subset / "events.tsv", "w", newline="") as f:
            w = csv.writer(f, delimiter="\t")
            w.writerow(["clip", "onset", "offset", "label"])
            w.writerows(rows)
        clips = sorted(p.stem for p in (subset / "features").glob("*.npy"))
        with open(subset / "clips.tsv", "w", newline="") as f:
            w = csv.writer(f, delimiter="\t")
            w.writerow(["clip", "corpus", "source", "labels"])
            for clip in clips:
                w.writerow([clip, corpus, "audioset", ""])
        counts[split] = {"clips": len(clips), "events": len(rows)}
    return counts


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shards", nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--bank", type=Path, required=True)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--val-fraction", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    shards = sorted({s for pattern in args.shards for s in glob.glob(pattern)})
    if not shards:
        raise SystemExit("no parquet shards matched")
    with np.load(args.bank / "queries.npz", allow_pickle=False) as z:
        labels = [str(x) for x in z["labels"]]
        corpora = sorted({str(x) for x in z["corpus"]}) if "corpus" in z else []
    if len(corpora) > 1:
        raise SystemExit(f"bank has several corpora: {corpora}")
    args.out.mkdir(parents=True, exist_ok=True)
    _check_split_settings(args.out, args.val_fraction, args.seed)
    (args.out / "_parts").mkdir(exist_ok=True)

    init_args = (
        str(args.repo),
        str(args.checkpoint),
        labels,
        str(args.out),
        args.val_fraction,
        args.seed,
        args.overwrite,
        args.device,
    )
    results = []
    if args.workers <= 1:
        _init_worker(*init_args)
        for n, shard in enumerate(shards, 1):
            result = _process_shard(shard)
            results.append(result)
            print(
                f"{n}/{len(shards)} {result['shard']} "
                f"rows={result['rows']} new={result['written']} "
                f"existing={result['skipped_existing']}",
                flush=True,
            )
    else:
        with ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=_init_worker,
            initargs=init_args,
        ) as ex:
            for n, result in enumerate(ex.map(_process_shard, shards), 1):
                results.append(result)
                print(
                    f"{n}/{len(shards)} {result['shard']} "
                    f"rows={result['rows']} new={result['written']} "
                    f"existing={result['skipped_existing']}",
                    flush=True,
                )

    corpus = corpora[0] if len(corpora) == 1 else "audioset"
    counts = _merge_parts(args.out, corpus)
    for name in ("queries.npz", "ontology.json"):
        src = args.bank / name
        if src.exists():
            (args.out / name).write_bytes(src.read_bytes())
    manifest = {
        "encoder": "EfficientSED fmn10+tf256 strong",
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "feature_fps": FEATURE_FPS,
        "feature_dim": FEATURE_DIM,
        "bank": str(args.bank),
        "bank_labels": len(labels),
        "val_fraction": args.val_fraction,
        "split_seed": args.seed,
        "shards": len(shards),
        "splits": counts,
        "per_shard": results,
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
