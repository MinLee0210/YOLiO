"""Record which corpus a cache's clips came from (the clips.tsv `source` column).

Caches built before the column existed cannot apply `partial_sources` or
`corpus_weights`, and training now refuses them. Name the source the cache was
really built from; nothing here can check that for you.

    uv run python scripts/data/add_source.py --source urbansed \
        data/cache/urbansed/v1/train
"""

import argparse
import csv
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import load_query_bank

SOURCES = (
    "audioset",
    "desed",
    "desed_synth",
    "urbansed",
    "realdesed",
    "custom",
    "synthetic",
)


def add_source(split_dir: Path, source: str) -> int:
    """Write `source` into split_dir/clips.tsv; returns the number of rows."""
    if source not in SOURCES:
        raise ValueError(f"source must be one of {SOURCES}, got {source!r}")
    tsv = split_dir / "clips.tsv"
    if tsv.exists():
        with open(tsv, newline="") as f:
            reader = csv.DictReader(f, delimiter="\t")
            fields, rows = list(reader.fieldnames or []), list(reader)
        conflicting = {r.get("source") for r in rows} - {None, "", source}
        if conflicting:
            raise ValueError(f"{tsv} already names another source: {conflicting}")
    else:
        clips = sorted(p.stem for p in (split_dir / "features").glob("*.npy"))
        if not clips:
            raise FileNotFoundError(f"no features under {split_dir}")
        corpus = load_query_bank(split_dir.parent).corpus[0]
        fields = ["clip", "corpus", "labels"]
        rows = [{"clip": c, "corpus": corpus, "labels": ""} for c in clips]
    if "source" not in fields:
        fields.insert(2, "source")
    for row in rows:
        row["source"] = source
    # Replace rather than write through: clips.tsv may be a link into a base cache.
    tmp = tsv.with_name("clips.tsv.tmp")
    with open(tmp, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, tsv)
    return len(rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split_dirs", type=Path, nargs="+")
    p.add_argument("--source", required=True, choices=SOURCES)
    args = p.parse_args()
    for split_dir in args.split_dirs:
        n = add_source(split_dir, args.source)
        print(f"{split_dir}: source={args.source} on {n} rows")


if __name__ == "__main__":
    main()
