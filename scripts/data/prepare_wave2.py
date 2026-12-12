"""Download the pinned target-corpus archives (DESED, UrbanSED, RealDESED, DESED synthetic)
and build and verify their feature caches."""

import argparse
import csv
import filecmp
import hashlib
import json
import math
import subprocess
import sys
import tarfile
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from scripts.data.cache_clip_dataset import LABEL_MAPS, _desed, _strong_tsv, _urbansed
from scripts.data.cache_longform_dataset import (
    REALDESED_MAP,
    REALDESED_ORDER,
    _realdesed,
)
from scripts.data.efficientsed_features import (
    FEATURE_DIM,
    FEATURE_FPS,
    FEATURE_MODEL,
    sha256_file,
)
from src.pipelines.longform import window_starts

ENCODER_SHA256 = "20510a4235433d3d0867a812fbb1f985c4221e54eb338f5a5842f50d9cff2683"
REAL_VAL_EXCLUSION = "004834"


@dataclass(frozen=True)
class Archive:
    record: int
    name: str
    size: int
    md5: str


@dataclass(frozen=True)
class Split:
    name: str
    recordings: int
    source_split: str | None = None


@dataclass(frozen=True)
class Dataset:
    cache: str
    source: str
    archives: tuple[Archive, ...]
    splits: tuple[Split, ...]


DATASETS = (
    Dataset(
        "desed_eval",
        "desed",
        (
            Archive(
                4560759,
                "DESED_public_eval.tar.gz",
                889698336,
                "c1bf328257523f7e93244f3c1b160eb4",
            ),
        ),
        (Split("test", 692),),
    ),
    Dataset(
        "urbansed",
        "urbansed",
        (
            Archive(
                1324404,
                "URBAN-SED_v2.0.0.tar.gz",
                6641129513,
                "a2d24a2148ece7c021fcc079ee87c2dc",
            ),
        ),
        (
            Split("train", 6000, source_split="train"),
            Split("val", 2000, source_split="validate"),
            Split("test", 2000, source_split="test"),
        ),
    ),
    Dataset(
        "realdesed_train",
        "realdesed",
        (
            Archive(
                20056072, "train.zip", 5647895421, "8d3f30f04949cd481a7fb14e2e73333a"
            ),
            Archive(
                20056072,
                "validation.zip",
                1586397692,
                "5170442e1c17373ea008e980699a24b6",
            ),
        ),
        (
            Split("train", 3704, source_split="train"),
            Split("val", 999, source_split="validation"),
        ),
    ),
    Dataset(
        "realdesed",
        "realdesed",
        (
            Archive(
                20056072, "test.zip", 1508251418, "d11e8379ba6f9ddf12e50a3d089ec1c2"
            ),
        ),
        (Split("test", 1007, source_split="test"),),
    ),
    Dataset(
        "desed_synth",
        "desed_synth",
        (
            Archive(
                6026841,
                "dcase_synth.zip",
                20424158921,
                "897d616a237a146e2b95b11a3292aa44",
            ),
        ),
        (
            Split("train", 10000, source_split="train"),
            Split("val", 2500, source_split="validation"),
        ),
    ),
)


def check_equal(actual, expected, context):
    if actual != expected:
        raise ValueError(f"{context}: expected {expected!r}, found {actual!r}")


def check_ids(actual, expected, context):
    if actual != expected:
        raise ValueError(
            f"{context}: missing {sorted(expected - actual)[:5]}, "
            f"unexpected {sorted(actual - expected)[:5]}"
        )


def verify_archive(path: Path, archive: Archive) -> None:
    check_equal(path.stat().st_size, archive.size, f"{path} size in bytes")
    with path.open("rb") as handle:
        md5 = hashlib.file_digest(handle, "md5").hexdigest()
    check_equal(md5, archive.md5, f"{path} published MD5")
    print(f"Verified {path.name}: {archive.size} bytes, MD5 {md5}", flush=True)


def download_archive(directory: Path, archive: Archive) -> None:
    filename = directory / archive.name
    if filename.exists():
        verify_archive(filename, archive)
        return
    directory.mkdir(parents=True, exist_ok=True)
    url = (
        f"https://zenodo.org/api/records/{archive.record}/files/{archive.name}/content"
    )
    with TemporaryDirectory(prefix=".download-", dir=directory) as temp:
        partial = Path(temp) / archive.name
        print(f"Downloading {url} ({archive.size} bytes)", flush=True)
        subprocess.run(
            [
                "curl",
                "--fail",
                "--silent",
                "--show-error",
                "--location",
                "--retry",
                "3",
                "--connect-timeout",
                "30",
                "--speed-limit",
                "1024",
                "--speed-time",
                "120",
                "--max-filesize",
                str(archive.size),
                "--output",
                str(partial),
                url,
            ],
            check=True,
        )
        verify_archive(partial, archive)
        partial.rename(filename)


def unpack(path: Path, dest: Path) -> None:
    if path.suffix == ".zip":
        with ZipFile(path) as archive:
            archive.extractall(dest)
    else:
        with tarfile.open(path) as archive:
            archive.extractall(dest, filter="data")


def tsv_rows(path: Path):
    with path.open(newline="") as handle:
        yield from csv.DictReader(handle, delimiter="\t")


def files(directory: Path) -> set[str]:
    entries = set()
    for path in directory.glob("*.npy"):
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"missing or empty cache array: {path}")
        entries.add(path.stem)
    return entries


def clip_ids(path: Path, source: str) -> set[str]:
    ids = set()
    for row in tsv_rows(path):
        clip = row["clip"]
        if not clip or clip in ids or Path(clip).name != clip:
            raise ValueError(f"{path}: invalid or duplicate clip ID {clip!r}")
        check_equal(row.get("source"), source, f"{path} source for {clip}")
        ids.add(clip)
    return ids


def recording_ids(windows: set[str]) -> set[str]:
    by_recording = defaultdict(set)
    for name in windows:
        clip, separator, index = name.rpartition("__w")
        if (
            not separator
            or not clip
            or not index.isdecimal()
            or str(int(index)) != index
        ):
            raise ValueError(f"invalid RealDESED window ID: {name}")
        by_recording[clip].add(int(index))
    for clip, indices in by_recording.items():
        check_ids(indices, set(range(len(indices))), f"windows for {clip}")
    return set(by_recording)


def verify_longform(directory: Path, clips: set[str], entry: dict) -> None:
    durations = {}
    for row in tsv_rows(directory / "durations.tsv"):
        clip, seconds = row["clip"], float(row["duration"])
        if clip in durations or not (0 < seconds < math.inf):
            raise ValueError(f"{directory}: invalid or duplicate duration row {row}")
        durations[clip] = round(seconds * 16000)
    check_ids(set(durations), clips, f"{directory} duration IDs")
    planned = {}
    for clip, samples in durations.items():
        for i, start in enumerate(window_starts(samples, 160000, 80000)):
            planned[f"{clip}__w{i}"] = (start, min(start + 160000, samples))

    windows = set()
    for row in tsv_rows(directory / "windows.tsv"):
        name = f"{row['clip']}__w{row['window']}"
        if name in windows or name not in planned:
            raise ValueError(f"{directory}: invalid or duplicate window {name}")
        actual = tuple(round(float(row[key]) * 16000) for key in ("start_s", "end_s"))
        check_equal(actual, planned[name], f"{directory}/{name} window bounds")
        windows.add(name)
    check_ids(windows, set(planned), f"{directory} window coverage")
    check_ids(files(directory / "features"), windows, f"{directory} window features")
    check_ids(files(directory / "targets"), clips, f"{directory} targets")
    for clip, samples in durations.items():
        path = directory / "targets" / f"{clip}.npy"
        expected_shape = (round((samples / 16000) * FEATURE_FPS), len(REALDESED_ORDER))
        targets = np.load(path, mmap_mode="r", allow_pickle=False)
        check_equal(targets.shape, expected_shape, str(path))
    check_equal(len(windows), entry["windows"], f"{directory} windows in manifest")
    check_equal(
        (directory / "classes.txt").read_text().splitlines(),
        [REALDESED_MAP[name] for name in REALDESED_ORDER],
        f"{directory} target column order",
    )


def task_classes(dataset: Dataset) -> set[str]:
    mapping = (
        REALDESED_MAP if dataset.source == "realdesed" else LABEL_MAPS[dataset.source]
    )
    return set(mapping.values())


def verify_cache(cache: Path, dataset: Dataset, bank: Path) -> None:
    releases = json.loads((cache / "archives.json").read_text())
    check_equal(
        releases,
        [asdict(archive) for archive in dataset.archives],
        f"{cache} source archives",
    )
    for name in ("queries.npz", "ontology.json"):
        if not filecmp.cmp(cache / name, bank / name, shallow=False):
            raise ValueError(
                f"{cache / name} differs from the pinned asset bank {bank}"
            )
    classes = task_classes(dataset)
    check_equal(
        (cache / "classes.txt").read_text().splitlines(),
        sorted(classes),
        f"{cache} task vocabulary",
    )
    manifest = json.loads((cache / "manifest.json").read_text())
    check_ids(
        set(manifest),
        {split.name for split in dataset.splits},
        str(cache / "manifest.json"),
    )
    for split in dataset.splits:
        directory = cache / split.name
        entry = manifest[split.name]
        spec = {
            "dataset": dataset.source,
            "split": split.name,
            "source_split": split.source_split,
            "checkpoint_sha256": ENCODER_SHA256,
            "limited": False,
            "feature_fps": FEATURE_FPS,
            "feature_dim": FEATURE_DIM,
        }
        for name, value in spec.items():
            check_equal(entry[name], value, f"{directory} manifest {name}")
        clips = clip_ids(directory / "clips.tsv", dataset.source)
        if dataset.cache == "realdesed":
            check_equal(
                entry["windows"], 4258, f"{directory} RealDESED test window count"
            )
            verify_longform(directory, clips, entry)
            recordings = clips
        else:
            check_ids(
                files(directory / "features"), clips, f"{directory} clip features"
            )
            recordings = (
                recording_ids(clips) if dataset.cache == "realdesed_train" else clips
            )
        count_name = "recordings" if dataset.cache == "realdesed_train" else "clips"
        check_equal(len(recordings), split.recordings, f"{directory} recording count")
        check_equal(
            entry[count_name], split.recordings, f"{directory} manifest {count_name}"
        )
        if dataset.cache == "realdesed_train":
            check_equal(len(clips), entry["windows"], f"{directory} window count")
            check_equal(
                (entry["window"], entry["hop"]),
                (10.0, 5.0),
                f"{directory} window and hop duration",
            )
            check_equal(
                entry["excluded_unannotated"],
                [REAL_VAL_EXCLUSION] if split.name == "val" else [],
                f"{directory} excluded unannotated recordings",
            )
        seen_labels = set()
        events_path = directory / "events.tsv"
        events = 0
        for row in tsv_rows(events_path):
            clip, label = row["clip"], row["label"]
            onset, offset = float(row["onset"]), float(row["offset"])
            if (
                clip not in clips
                or label not in classes
                or not (0 <= onset < offset and math.isfinite(offset))
            ):
                raise ValueError(f"{events_path}: invalid event {row}")
            seen_labels.add(label)
            events += 1
        check_ids(seen_labels, classes, f"{events_path} reference labels")
        check_equal(events, entry["events"], f"{events_path} event count")
        print(
            f"Verified {directory}: {len(recordings)} recordings, {len(clips)} clip IDs, {events} events",
            flush=True,
        )


def split_builder(dataset: Dataset, split: Split, raw: Path) -> tuple[str, list[str]]:
    source = dataset.source
    if source == "realdesed":
        args = ["--root", str(raw), "--split", split.source_split]
        items = list(_realdesed(raw, split.source_split))
        excluded = {REAL_VAL_EXCLUSION} if split.name == "val" else set()
        check_ids(
            {clip for clip, _, events in items if not events},
            excluded,
            f"RealDESED {split.source_split} recordings without reference",
        )
        check_equal(
            len(items),
            split.recordings + len(excluded),
            f"RealDESED {split.source_split} WAV count",
        )
        if dataset.cache == "realdesed":
            return "cache_longform_dataset.py", ["--format", source, *args]
        if excluded:
            args.extend(["--exclude-unannotated", REAL_VAL_EXCLUSION])
        return "cache_realdesed_train.py", args
    if source == "urbansed":
        root = raw / "URBAN-SED_v2.0.0"
        items = list(_urbansed(root, split.source_split))
        args = ["--root", str(root), "--split", split.source_split]
    elif source == "desed_synth":
        subset = f"synthetic21_{split.source_split}"
        root = raw / "dcase_synth"
        audio = root / "audio" / split.source_split / subset / "soundscapes"
        strong_tsv = root / "metadata" / split.source_split / subset / "soundscapes.tsv"
        items = list(_strong_tsv(audio, strong_tsv))
        args = [
            "--root",
            str(audio),
            "--strong-tsv",
            str(strong_tsv),
            "--split",
            split.source_split,
        ]
    else:
        items = list(_desed(raw))
        args = ["--root", str(raw)]
    check_equal(len(items), split.recordings, f"{dataset.cache}/{split.name} WAV count")
    for clip, _, events in items:
        for onset, offset, label in events:
            if source == "desed" and (clip, onset, offset, label) == (
                "sdHVFACi42A_16_27",
                0.858,
                11.0,
                "Frying",
            ):
                print(
                    f"{clip}: published Frying event ends at 11 s; scoring the standard 10 s grid",
                    flush=True,
                )
            elif not 0 <= onset < offset <= 10.000001:
                raise ValueError(
                    f"{dataset.cache}/{split.name}/{clip}: invalid {label!r} interval {onset}, {offset}"
                )
    return "cache_clip_dataset.py", ["--format", source, *args]


def build_dataset(dataset: Dataset, data_root: Path, device: str) -> None:
    if FEATURE_MODEL or FEATURE_DIM != 256:
        raise ValueError("the target caches require the pinned fmn10 encoder with 256 features")
    assets = data_root / "assets"
    checkpoint = assets / "fmn10-tf-256_strong.pt"
    bank = assets / "combined_bank" / "v1"
    cache = data_root / "data" / "cache" / dataset.cache / "v1"
    if cache.exists():
        verify_cache(cache, dataset, bank)
        return
    download_dir = data_root / "data" / "raw" / "target_archives"
    cache.parent.mkdir(parents=True, exist_ok=True)
    check_equal(sha256_file(checkpoint), ENCODER_SHA256, str(checkpoint))
    with TemporaryDirectory(prefix=f".{dataset.cache}-", dir=cache.parent) as temp:
        raw = Path(temp) / "raw"
        staged = Path(temp) / "cache"
        for i, archive in enumerate(dataset.archives):
            path = download_dir / archive.name
            verify_archive(path, archive)
            print(f"Extracting {path.name}", flush=True)
            dest = (
                raw / dataset.splits[i].source_split
                if dataset.source == "realdesed"
                else raw
            )
            unpack(path, dest)
        for split in dataset.splits:
            builder, args = split_builder(dataset, split, raw)
            print(f"Caching {dataset.cache}/{split.name}", flush=True)
            subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts/data" / builder),
                    *args,
                    "--out",
                    str(staged),
                    "--bank",
                    str(bank),
                    "--repo",
                    str(assets / "EfficientSED"),
                    "--checkpoint",
                    str(checkpoint),
                    "--device",
                    device,
                ],
                check=True,
            )
        (staged / "classes.txt").write_text(
            "\n".join(sorted(task_classes(dataset))) + "\n"
        )
        (staged / "archives.json").write_text(
            json.dumps([asdict(archive) for archive in dataset.archives], indent=2)
            + "\n"
        )
        verify_cache(staged, dataset, bank)
        staged.rename(cache)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("download", "build"))
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--datasets", choices=("all", "transfer", "additional"), default="all"
    )
    args = parser.parse_args()
    root = args.data_root.resolve()
    datasets = (
        DATASETS
        if args.datasets == "all"
        else tuple(
            dataset
            for dataset in DATASETS
            if any(split.name == "test" for split in dataset.splits)
            == (args.datasets == "transfer")
        )
    )
    if args.phase == "build":
        for dataset in datasets:
            build_dataset(dataset, root, args.device)
    else:
        for dataset in datasets:
            cache = root / "data" / "cache" / dataset.cache / "v1"
            if cache.exists():
                print(f"{cache} exists; verifying cache in the build stage", flush=True)
                continue
            for archive in dataset.archives:
                download_archive(root / "data" / "raw" / "target_archives", archive)


if __name__ == "__main__":
    main()
