"""Score the released EfficientSED head on the mirror with the paper's PSDS1 protocol."""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import median_filter

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from scripts.data.prepare_as_strong_eval import CACHE_NAME, MIRROR_ROWS, metadata
from scripts.data.prepare_wave2 import check_equal, check_ids, tsv_rows
from scripts.data.efficientsed_features import sha256_file
from src.metrics import psds_full, score_dataframe
from src.pipelines.efficientsed_baseline import EfficientSEDStrongHead, source_classes
from src.utils.io_utils import save_json

DURATION_SHA256 = "7dc5bf0e37726a30dbee1bf1bb95b984e9c85bc8294f312820cbe2ead7c29bfd"
CLASS_BATCH = 32
MEDIAN_WIDTH = 9


def merge_references(reference, label_names, allowed) -> list:
    grouped = {}
    for onset, offset, mid in reference:
        label = label_names[mid]
        if label in allowed:
            grouped.setdefault(label, []).append((onset, offset))
    result = []
    for label, intervals in grouped.items():
        merged = []
        for onset, offset in sorted(intervals):
            if merged and onset <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(offset, merged[-1][1]))
            else:
                merged.append((onset, offset))
        result.extend((onset, offset, label) for onset, offset in merged)
    return result


def reference_view(root: Path, test: Path, classes: list[str]):
    label_names, _, catalog = metadata(root / "data/raw" / CACHE_NAME)
    resource = root / "assets/EfficientSED/resources/eval_durations.csv"
    check_equal(sha256_file(resource), DURATION_SHA256, str(resource))
    with resource.open(newline="") as handle:
        published_durations = {clip: float(value) for clip, value in csv.reader(handle)}
    check_equal(len(published_durations), 16935, str(resource))
    mirror_durations = {
        row["clip"]: float(row["duration"]) for row in tsv_rows(test / "durations.tsv")
    }
    check_equal(len(mirror_durations), MIRROR_ROWS["test"], "mirror duration count")
    available = set(classes)
    references, durations = {}, {}
    mirror_duration_count = 0
    for clip, duration in sorted(mirror_durations.items()):
        video = clip.rsplit("_", 1)[0]
        original, events = catalog[video]
        check_equal(clip, original, f"{test} segment ID")
        if not 0 < duration < float("inf"):
            raise ValueError(f"{test}: invalid mirror duration for {clip}: {duration}")
        reference = merge_references(events, label_names, available)
        if reference:
            references[clip] = reference
            upstream_key = f"Y{video}"
            durations[clip] = published_durations.get(upstream_key, duration)
            mirror_duration_count += upstream_key not in published_durations
    check_ids(
        {label for events in references.values() for _, _, label in events},
        available,
        "classes with references in the mirror",
    )
    return references, durations, mirror_duration_count


@torch.inference_mode()
def infer(model, feature_dir: Path, clips: list[str]) -> np.ndarray:
    scores = np.empty((len(clips), 250, len(model.labels)), dtype=np.float32)
    ids = torch.arange(len(model.labels))
    for start in range(0, len(clips), 64):
        features = np.stack(
            [
                np.load(feature_dir / f"{clip}.npy", allow_pickle=False)
                for clip in clips[start : start + 64]
            ]
        )
        if features.shape[1:] != (250, 256) or not np.isfinite(features).all():
            raise ValueError(
                f"{feature_dir}: invalid features starting at {clips[start]}"
            )
        presence = model(torch.from_numpy(features).float(), query_ids=ids)["presence"]
        if not torch.isfinite(presence).all():
            raise ValueError(
                f"non-finite EfficientSED scores starting at {clips[start]}"
            )
        scores[start : start + len(features)] = presence.numpy()
    return scores


def published_psds(scores, references, durations, classes) -> dict[str, float]:
    """Keep the same reference-positive clips in every class block."""
    timestamps = np.arange(251, dtype=np.float64) / 25
    per_class = {}
    for start in range(0, len(classes), CLASS_BATCH):
        block = classes[start : start + CLASS_BATCH]
        labels = set(block)
        gt = {
            clip: [e for e in events if e[2] in labels]
            for clip, events in references.items()
        }
        score_data = {
            clip: score_dataframe(
                median_filter(
                    scores[i, :, start : start + len(block)], size=(MEDIAN_WIDTH, 1)
                ),
                timestamps,
                block,
            )
            for i, clip in enumerate(references)
        }
        per_class.update(psds_full(score_data, gt, durations)["per_class"])
        del score_data
        print(
            f"Published-protocol PSDS classes {len(per_class)}/{len(classes)}",
            flush=True,
        )
    check_ids(set(per_class), set(classes), "scored published PSDS classes")
    return per_class


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--json", required=True, type=Path)
    args = parser.parse_args()
    root = args.data_root.resolve()
    test = root / "data/cache" / CACHE_NAME / "v1/test"
    repo = root / "assets/EfficientSED"
    _, classes = source_classes(repo)
    refs, durations, fallback = reference_view(root, test, classes)
    model = EfficientSEDStrongHead(
        repo, root / "assets/fmn10-tf-256_strong.pt", classes
    )
    per_class = published_psds(
        infer(model, test / "features", list(refs)), refs, durations, classes
    )
    result = {
        "psds1_macro": float(np.mean(list(per_class.values()))),
        "per_class_psds": per_class,
        "classes": classes,
        "mirror_clips": MIRROR_ROWS["test"],
        "scored_clips": len(refs),
        "clips_without_references_after_class_filter": MIRROR_ROWS["test"] - len(refs),
        "clips_using_mirror_durations": fallback,
        "paper_available_clips": 16935,
        "protocol": {
            "dtc": 0.7,
            "gtc": 0.7,
            "alpha_ct": 0,
            "alpha_st": 0,
            "max_efpr": 100,
            "median_width": MEDIAN_WIDTH,
            "median_padding": "reflect",
            "fps": 25,
            "references": "official timestamp events merged by class within each clip",
        },
    }
    save_json(result, args.json)
    print(
        f"EfficientSED paper-protocol PSDS1 macro on {len(refs)} mirror clips: {result['psds1_macro']:.4f}"
    )


if __name__ == "__main__":
    main()
