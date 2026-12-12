"""Verify the pinned AudioSet-Strong mirror and cache its full evaluation split."""

import argparse
import csv
import json
import re
import shutil
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from scripts.data.cache_as_strong import STRONG_EVENT, _decode
from scripts.data.cache_clip_dataset import _bank_corpus, _load_bank
from scripts.data.efficientsed_features import (
    FEATURE_DIM,
    FEATURE_MODEL,
    audio_batch_to_features,
    build_feature_model,
)
from scripts.data.fetch_as_strong import (
    REPO_ID,
    REVISION,
    _download_one,
    _hf,
    _sha256,
    _shards,
)
from scripts.data.prepare_wave2 import (
    ENCODER_SHA256,
    check_equal,
    check_ids,
    clip_ids,
    files,
    tsv_rows,
)

METADATA_URL = "https://storage.googleapis.com/us_audioset/youtube_corpus/strong"
METADATA_SHA256 = {
    "audioset_train_strong.tsv": "29e4646c847c0285cde744cf884843de1fbb647fc24762eb2b244628d276c92b",
    "audioset_eval_strong.tsv": "ffda064647a3e7c7eb473d5fcde944f4800c5ce3a7c1f3dfcf131b95dcd30f60",
    "mid_to_display_name.tsv": "6aeaa2144223933eab75566ca478366ad80e59f381611e308cbe536913d7ddf7",
}
SHARDS = {"train": (3405, 3), "test": (564, 6)}
MIRROR_ROWS = {"train": 102123, "test": 16896}
CACHE_NAME = "audioset_strong_eval"
VIDEO = re.compile(r"[-_a-zA-Z0-9]{11}")


def json_write(path: Path, value) -> None:
    with TemporaryDirectory(prefix=".tmp-", dir=path.parent) as temp:
        staged = Path(temp) / path.name
        staged.write_text(
            json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
        staged.replace(path)


def get_metadata(raw: Path) -> None:
    for name, digest in METADATA_SHA256.items():
        path = raw / name
        if path.exists():
            check_equal(_sha256(path), digest, str(path))
            continue
        with TemporaryDirectory(prefix=".metadata-", dir=raw) as temp:
            staged = Path(temp) / name
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--retry",
                    "3",
                    "--max-time",
                    "120",
                    "-o",
                    str(staged),
                    f"{METADATA_URL}/{name}",
                ],
                check=True,
            )
            check_equal(_sha256(staged), digest, str(path))
            staged.rename(path)


def official_annotations(path: Path, names: dict[str, str]) -> dict:
    """Index canonical segment IDs and timestamp/MID triples by YouTube ID."""
    catalog = {}
    for row in tsv_rows(path):
        clip = row["segment_id"]
        video, start = clip.rsplit("_", 1)
        mid = row["label"]
        onset, offset = float(row["start_time_seconds"]), float(row["end_time_seconds"])
        if (
            not VIDEO.fullmatch(video)
            or not start.isdecimal()
            or mid not in names
            or not 0 <= onset <= offset <= 10
        ):
            raise ValueError(f"{path}: invalid official annotation {row}")
        previous, events = catalog.setdefault(video, (clip, []))
        check_equal(previous, clip, f"{path}: multiple segments for {video}")
        events.append((onset, offset, mid))
    return catalog


def metadata(raw: Path):
    for name, digest in METADATA_SHA256.items():
        check_equal(_sha256(raw / name), digest, str(raw / name))
    with (raw / "mid_to_display_name.tsv").open(newline="") as handle:
        names = dict(csv.reader(handle, delimiter="\t"))
    check_equal(len(names), 456, "AudioSet Strong official MID count")
    train = official_annotations(raw / "audioset_train_strong.tsv", names)
    test = official_annotations(raw / "audioset_eval_strong.tsv", names)
    check_equal(len(train), 103463, "official train segments")
    check_equal(len(test), 16996, "official eval segments")
    for catalog, count, point_events, split in (
        (train, 934821, 1, "train"),
        (test, 139538, 0, "eval"),
    ):
        check_equal(
            sum(len(events) for _, events in catalog.values()),
            count,
            f"official {split} events",
        )
        check_equal(
            sum(on == off for _, events in catalog.values() for on, off, _ in events),
            point_events,
            f"official {split} zero-duration events",
        )
    return names, train, test


def video_id(index: str, split: str) -> str:
    kind = "train" if split == "train" else "eval"
    prefix = f"fsx_yuchenhui_audioset_strong_processed_{kind}_"
    if (
        not isinstance(index, str)
        or not index.startswith(prefix)
        or not VIDEO.fullmatch(index[len(prefix) :])
    ):
        raise ValueError(f"unexpected {split} mirror clip ID: {index!r}")
    return index[len(prefix) :]


def source_specs(api, split: str) -> tuple[list, list[dict]]:
    shards = _shards(api, split, REVISION, 0, False)
    count, last_rows = SHARDS[split]
    check_equal(len(shards), count, f"{split} mirror shard count at {REVISION}")
    specs = []
    for i, item in enumerate(shards):
        check_equal(
            item.path, f"data/{split}/{split}-batch{i:04d}.parquet", "mirror shard path"
        )
        if item.lfs is None or not item.lfs.sha256 or item.size != item.lfs.size:
            raise ValueError(
                f"{item.path}: missing published mirror LFS digest or size"
            )
        specs.append(
            {
                "path": item.path,
                "size": item.size,
                "sha256": item.lfs.sha256,
                "rows": last_rows if i == count - 1 else 30,
            }
        )
    return shards, specs


def check_bytes(path: Path, spec: dict) -> None:
    check_equal(path.stat().st_size, spec["size"], f"{path} bytes")
    check_equal(_sha256(path), spec["sha256"], f"{path} mirror SHA-256")


def read_index(path: Path, spec: dict, split: str) -> list[str]:
    check_bytes(path, spec)
    parquet = pq.ParquetFile(path)
    check_equal(parquet.metadata.num_rows, spec["rows"], f"{path} parquet rows")
    return [
        video_id(index, split)
        for index in parquet.read(columns=["index"])[0].to_pylist()
    ]


def test_download(pair, download, raw: Path) -> list[str]:
    item, spec = pair
    path = raw / spec["path"]
    if not path.exists():
        entry = _download_one(item, download, raw, REVISION, False)
        for key, value in spec.items():
            check_equal(entry[key], value, f"{path} {key} from pinned mirror")
        return [
            video_id(index, "test")
            for index in pq.read_table(path, columns=["index"])[0].to_pylist()
        ]
    return read_index(path, spec, "test")


def mirror_videos(batches, split: str) -> set[str]:
    ids = []
    for count, batch in enumerate(batches, 1):
        ids.extend(batch)
        if count % 100 == 0 or count == SHARDS[split][0]:
            print(f"Verified {count}/{SHARDS[split][0]} {split} shards", flush=True)
    check_equal(len(ids), MIRROR_ROWS[split], f"{split} mirror rows")
    check_equal(len(set(ids)), len(ids), f"{split} mirror unique video IDs")
    return set(ids)


def verify_training_cache(cache: Path, specs: list[dict], videos: set[str]) -> None:
    manifest = json.loads((cache / "manifest.json").read_text())
    check_equal(manifest["checkpoint_sha256"], ENCODER_SHA256, f"{cache} encoder")
    check_equal(manifest["shards"], len(specs), f"{cache} train shard count")
    check_equal(
        (manifest["val_fraction"], manifest["split_seed"]),
        (0.1, 0),
        f"{cache} train/val split settings",
    )
    check_equal(
        {row["shard"]: row["rows"] for row in manifest["per_shard"]},
        {Path(s["path"]).name: s["rows"] for s in specs},
        f"{cache} shard lineage",
    )
    seen = set()
    for split, expected_count in (("train", 91753), ("val", 10184)):
        clips = clip_ids(cache / split / "clips.tsv", "audioset")
        check_equal(len(clips), expected_count, f"{cache}/{split} cached clip count")
        overlap = clips & seen
        if overlap:
            raise ValueError(
                f"{cache}: train and val clip IDs overlap: {sorted(overlap)[:5]}"
            )
        seen |= clips
    check_ids(
        {video_id(clip, "train") for clip in seen} - videos,
        set(),
        f"{cache} rows absent from the verified mirror train shards",
    )


def audit_mirror(root: Path, raw: Path, workers: int) -> None:
    get_metadata(raw)
    names, official_train, official_test = metadata(raw)
    del names
    api_cls, download = _hf()
    api = api_cls()
    _, train_specs = source_specs(api, "train")
    upstream, test_specs = source_specs(api, "test")
    train_raw = root / "data/raw/audioset_strong"
    for split, directory, specs in (
        ("train", train_raw, train_specs),
        ("test", raw, test_specs),
    ):
        available = {
            str(path.relative_to(directory))
            for path in (directory / "data" / split).glob("*.parquet")
        }
        expected = {spec["path"] for spec in specs}
        check_ids(available - expected, set(), f"{directory}/{split} unexpected shards")
        if split == "train":
            check_ids(available, expected, f"{directory}/{split} input shard inventory")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        test_videos = mirror_videos(
            pool.map(
                partial(test_download, download=download, raw=raw),
                zip(upstream, test_specs, strict=True),
            ),
            "test",
        )
        train_videos = mirror_videos(
            pool.map(
                lambda spec: read_index(train_raw / spec["path"], spec, "train"),
                train_specs,
            ),
            "train",
        )

    video_overlap = train_videos & test_videos
    shared_clips = {
        official_train[v][0] for v in train_videos if v in official_train
    } & {official_test[v][0] for v in test_videos if v in official_test}
    if video_overlap or shared_clips:
        raise ValueError(
            f"AudioSet-Strong leakage: {len(video_overlap)} shared videos "
            f"{sorted(video_overlap)[:5]}, {len(shared_clips)} shared segments "
            f"{sorted(shared_clips)[:5]}"
        )
    check_ids(
        train_videos - official_train.keys(),
        set(),
        "mirror train videos absent from Google train",
    )
    check_ids(
        test_videos - official_test.keys(),
        set(),
        "mirror test videos absent from Google eval",
    )
    verify_training_cache(
        root / "data/cache/efficientsed/v1", train_specs, train_videos
    )
    audit = {
        "repository": REPO_ID,
        "revision": REVISION,
        "mirror_rows": MIRROR_ROWS,
        "clip_overlap": 0,
        "video_overlap": 0,
        "test_shards": test_specs,
        "test_clips": sorted(official_test[v][0] for v in test_videos),
    }
    json_write(raw / "split_audit.json", audit)
    print(
        f"Verified {len(test_videos)} official eval clips; zero clip or video overlap with {len(train_videos)} train rows",
        flush=True,
    )


def mirror_events(raw_text: list[str], names: dict[str, str], clip: str) -> Counter:
    lines = [
        text.removeprefix("Strong events:").strip()
        for text in raw_text
        if text.startswith("Strong events:")
    ]
    if len(lines) != 1 or not lines[0]:
        raise ValueError(f"{clip}: expected a nonempty Strong events field")
    events = []
    for event in lines[0].split(" | "):
        match = STRONG_EVENT.fullmatch(event)
        if match is None:
            raise ValueError(f"{clip}: cannot parse mirror event {event!r}")
        onset, offset, label, mid = match.groups()
        if names.get(mid) != label:
            raise ValueError(f"{clip}: unexpected mirror label {label!r} ({mid})")
        events.append((float(onset), float(offset), mid))
    return Counter(events)


def cache_test(root: Path, raw: Path, device: str) -> None:
    if FEATURE_MODEL or FEATURE_DIM != 256:
        raise ValueError("official evaluation requires the pinned fmn10 encoder")
    cache = root / "data/cache" / CACHE_NAME / "v1"
    bank = root / "assets/combined_bank/v1"
    ckpt = root / "assets/fmn10-tf-256_strong.pt"
    check_equal(_sha256(ckpt), ENCODER_SHA256, str(ckpt))
    audit_path = raw / "split_audit.json"
    audit = json.loads(audit_path.read_text())
    audit_sha256 = _sha256(audit_path)
    check_equal(audit["revision"], REVISION, "mirror revision")
    check_equal(audit["mirror_rows"], MIRROR_ROWS, "verified mirror row counts")
    check_equal(
        (audit["clip_overlap"], audit["video_overlap"]), (0, 0), "split audit overlap"
    )
    check_equal(
        len(audit["test_shards"]), SHARDS["test"][0], "verified mirror shard count"
    )
    check_equal(
        len(set(audit["test_clips"])), MIRROR_ROWS["test"], "verified test clip IDs"
    )
    if cache.exists():
        verify_eval_cache(cache, bank, audit, audit_sha256)
        return

    names, train, test = metadata(raw)
    train_mids = {mid for _, events in train.values() for _, _, mid in events}
    test_mids = {mid for _, events in test.values() for _, _, mid in events}
    benchmark = {names[mid] for mid in train_mids & test_mids}
    check_equal(len(benchmark), 407, "EfficientSED train/eval class intersection")
    bank_labels = set(_load_bank(bank))
    classes = bank_labels & {names[mid] for mid in test_mids}
    check_equal(len(classes), 379, "official eval class coverage in the closed-set bank")
    check_ids(
        classes - benchmark,
        set(),
        "scored bank classes outside EfficientSED's vocabulary",
    )
    dropped = Counter()
    cache.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".as-strong-eval-", dir=cache.parent) as temp:
        staged = Path(temp) / "cache"
        counts = write_features(
            raw, staged, root, audit, device, names, test, classes, dropped
        )
        manifest = {
            "encoder_sha256": ENCODER_SHA256,
            "repository": REPO_ID,
            "revision": REVISION,
            "source_audit_sha256": audit_sha256,
            "counts": counts,
            "paper_classes": len(benchmark),
            "scored_classes": len(classes),
            "paper_classes_missing": sorted(benchmark - classes),
            "reference_events_outside_bank": dict(dropped),
            "official_clips_missing_from_mirror": len(test) - MIRROR_ROWS["test"],
        }
        json_write(staged / "manifest.json", manifest)
        (staged / "classes.txt").write_text("\n".join(sorted(classes)) + "\n")
        for filename in ("queries.npz", "ontology.json"):
            shutil.copyfile(bank / filename, staged / filename)
        verify_eval_cache(staged, bank, audit, audit_sha256)
        print(json.dumps(manifest, indent=2, sort_keys=True), flush=True)
        staged.rename(cache)


def write_features(
    raw: Path,
    staged: Path,
    root: Path,
    audit: dict,
    device: str,
    names: dict[str, str],
    test_catalog: dict,
    classes: set[str],
    dropped: Counter,
) -> dict:
    split = staged / "test"
    features = split / "features"
    features.mkdir(parents=True)
    assets = root / "assets"
    model = build_feature_model(
        assets / "EfficientSED", assets / "fmn10-tf-256_strong.pt", device=device
    )
    corpus = _bank_corpus(assets / "combined_bank/v1")
    total = positives = 0
    with (
        (split / "clips.tsv").open("w", newline="") as clips_file,
        (split / "events.tsv").open("w", newline="") as events_file,
        (split / "durations.tsv").open("w", newline="") as durations_file,
    ):
        clips = csv.writer(clips_file, delimiter="\t")
        events = csv.writer(events_file, delimiter="\t")
        durations = csv.writer(durations_file, delimiter="\t")
        clips.writerow(["clip", "corpus", "source", "labels"])
        events.writerow(["clip", "onset", "offset", "label"])
        durations.writerow(["clip", "duration"])
        for i, spec in enumerate(audit["test_shards"], 1):
            path = raw / spec["path"]
            check_bytes(path, spec)
            seen = 0
            for batch in pq.ParquetFile(path).iter_batches(
                batch_size=16, columns=["index", "audio", "raw_text", "audio_len"]
            ):
                rows = batch.to_pylist()
                audios = []
                batch_clips = []
                for row in rows:
                    clip, reference = test_catalog[video_id(row["index"], "test")]
                    if mirror_events(row["raw_text"], names, clip) != Counter(
                        reference
                    ):
                        raise ValueError(
                            f"{path}: embedded strong annotations disagree with Google for {clip}"
                        )
                    audio = row["audio"]["bytes"]
                    if not audio:
                        raise ValueError(f"{path}: empty audio for {clip}")
                    audios.append(_decode(audio))
                    batch_clips.append(clip)
                    clips.writerow([clip, corpus, "audioset", ""])
                    duration = float(row["audio_len"])
                    if not 0 < duration < float("inf"):
                        raise ValueError(
                            f"{path}: invalid audio duration for {clip}: {duration}"
                        )
                    durations.writerow([clip, duration])
                    for onset, offset, mid in reference:
                        label = names[mid]
                        if label in classes:
                            events.writerow([clip, onset, offset, label])
                            positives += 1
                        else:
                            dropped[label] += 1
                embeddings = audio_batch_to_features(model, audios, device=device)
                for clip, embedding in zip(batch_clips, embeddings, strict=True):
                    np.save(features / f"{clip}.npy", embedding.astype(np.float16))
                seen += len(rows)
            check_equal(seen, spec["rows"], f"{path} feature input rows")
            total += seen
            print(
                f"{i}/{len(audit['test_shards'])} {path.name} ({total} clips)",
                flush=True,
            )
    return {"clips": total, "reference_events": positives}


def verify_eval_cache(cache: Path, bank: Path, audit: dict, audit_sha256: str) -> None:
    for name in ("queries.npz", "ontology.json"):
        check_equal(
            _sha256(cache / name), _sha256(bank / name), f"{cache / name} bank hash"
        )
    test = cache / "test"
    expected = set(audit["test_clips"])
    check_ids(clip_ids(test / "clips.tsv", "audioset"), expected, f"{test} clip IDs")
    check_ids(files(test / "features"), expected, f"{test} features")
    durations = list(tsv_rows(test / "durations.tsv"))
    check_equal(len(durations), len(expected), f"{test} duration count")
    check_ids({row["clip"] for row in durations}, expected, f"{test} duration IDs")
    if any(not 0 < float(row["duration"]) < float("inf") for row in durations):
        raise ValueError(f"{test} contains an invalid audio duration")
    classes = (cache / "classes.txt").read_text().splitlines()
    check_equal(len(set(classes)), 379, f"{cache} class coverage")
    check_equal(len(classes), 379, f"{cache} class count")
    check_ids(
        set(classes) - set(_load_bank(bank)), set(), f"{cache} classes outside the bank"
    )
    manifest = json.loads((cache / "manifest.json").read_text())
    check_equal(manifest["encoder_sha256"], ENCODER_SHA256, f"{cache} encoder")
    check_equal(manifest["revision"], REVISION, f"{cache} revision")
    check_equal(manifest["source_audit_sha256"], audit_sha256, f"{cache} source audit")
    check_equal(
        manifest["counts"]["clips"], len(expected), f"{cache} manifest clip count"
    )
    present = set()
    events = 0
    for row in tsv_rows(test / "events.tsv"):
        if (
            row["clip"] not in expected
            or row["label"] not in classes
            or not 0 <= float(row["onset"]) < float(row["offset"]) <= 10
        ):
            raise ValueError(f"{test} invalid reference event: {row}")
        present.add(row["label"])
        events += 1
    check_ids(present, set(classes), f"{test} represented classes")
    check_equal(
        events, manifest["counts"]["reference_events"], f"{test} reference event count"
    )
    print(
        f"Verified {len(expected)} cached test clips and {events} reference events",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("download", "build"))
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", default=8, type=int)
    args = parser.parse_args()
    root = args.data_root.resolve()
    raw = root / "data/raw" / CACHE_NAME
    raw.mkdir(parents=True, exist_ok=True)
    if args.phase == "download":
        audit_mirror(root, raw, args.workers)
    else:
        cache_test(root, raw, args.device)


if __name__ == "__main__":
    main()
