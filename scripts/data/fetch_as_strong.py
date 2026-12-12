"""Download AudioSet-Strong parquet shards from the CLAPv2 Hugging Face mirror.

The mirror is `CLAPv2/audioset_strong` at the revision used by every cache and
result in this repo. Each shard is ~27 MB and 30 clips; the full train split is
about 102k clips / 92 GB, so use `--limit-shards` for a smoke run.

    uv sync --extra audioset
    uv run python scripts/data/fetch_as_strong.py --split train --limit-shards 10
    uv run python scripts/data/fetch_as_strong.py --split all --dry-run
    uv run python scripts/data/fetch_as_strong.py --split all   # full protocol

The files land under `data/raw/audioset_strong/data/<split>/`. Pass the train
shards to `cache_as_strong.py --shards`.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Iterable, List

import pyarrow.parquet as pq

REPO_ID = "CLAPv2/audioset_strong"
REVISION = "a27114f2c3b6cfe51ee1b4435c295c40d919b8ee"


def _hf():
    try:
        from huggingface_hub import HfApi, hf_hub_download
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise SystemExit(
            "install the audioset extra first: uv sync --extra audioset"
        ) from exc
    return HfApi, hf_hub_download


def _shards(
    api, split: str, revision: str, limit: int, token: str | None
) -> List:
    files = [
        f
        for f in api.list_repo_tree(
            REPO_ID,
            revision=revision,
            path_in_repo=f"data/{split}",
            recursive=True,
            repo_type="dataset",
            token=token,
        )
        if f.path.endswith(".parquet")
    ]
    files.sort(key=lambda f: f.path)
    return files[:limit] if limit else files


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _rows(path: Path) -> int:
    return int(pq.ParquetFile(path).metadata.num_rows)


def _download_one(
    item, download, out: Path, revision: str, token: str | None
) -> dict:
    local = download(
        REPO_ID,
        item.path,
        revision=revision,
        repo_type="dataset",
        local_dir=out,
        token=token,
    )
    path = Path(local).resolve()
    return {
        "split": item.path.split("/")[1] if "/" in item.path else "",
        "path": str(path.relative_to(out)),
        "sha256": _sha256(path),
        "size": path.stat().st_size,
        "rows": _rows(path),
    }


def fetch(
    splits: Iterable[str],
    out: Path,
    revision: str,
    limit_shards: int,
    dry_run: bool,
    workers: int = 4,
) -> None:
    api_cls, download = _hf()
    token = os.environ.get("HF_TOKEN")
    api = api_cls()
    out = out.resolve()
    manifest = {
        "repository": REPO_ID,
        "revision": revision,
        "files": [],
    }
    total = 0
    for split in splits:
        files = _shards(api, split, revision, limit_shards, token)
        if not files:
            raise SystemExit(f"no parquet shards found for split={split!r}")
        print(f"{split}: {len(files)} shards, {sum(f.size for f in files) / 1e9:.2f} GB")
        if dry_run:
            continue
        from concurrent.futures import ThreadPoolExecutor, as_completed

        with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            futures = {
                ex.submit(_download_one, item, download, out, revision, token): item
                for item in files
            }
            for i, future in enumerate(as_completed(futures), 1):
                entry = future.result()
                manifest["files"].append(entry)
                total += 1
                print(
                    f"  {i}/{len(files)} {entry['path']} "
                    f"({entry['size'] / 1e6:.1f} MB)",
                    flush=True,
                )
    if dry_run:
        return
    manifest["files"].sort(key=lambda row: row["path"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"downloaded {total} shards to {out}; wrote manifest.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["train", "test", "all"], default="train")
    parser.add_argument("--out", type=Path, default=Path("data/raw/audioset_strong"))
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument(
        "--limit-shards",
        type=int,
        default=0,
        help="Maximum shards per split; 0 means all",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Parallel shard downloads; raise on a fast machine",
    )
    args = parser.parse_args()
    splits = ["train", "test"] if args.split == "all" else [args.split]
    fetch(
        splits,
        args.out,
        args.revision,
        args.limit_shards,
        args.dry_run,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
