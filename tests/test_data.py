import csv
import json

import numpy as np
import pytest
import torch

from src.data import (
    CachedFeatureDataset,
    EpisodeCollator,
    corpus_weights,
    FullVocabCollator,
    load_query_bank,
    make_synthetic_cache,
)


def test_synthetic_cache_roundtrip(tmp_path):
    root = make_synthetic_cache(
        tmp_path, n_train=10, n_val=4, n_classes=5, feat_dim=8, query_dim=6
    )
    bank = load_query_bank(root)
    assert len(bank.labels) == 5 and bank.text.shape == (5, 6)
    ds = CachedFeatureDataset(root / "train", bank, out_fps=25.0)
    item = ds[0]
    assert item["features"].shape == (250, 8)
    assert item["targets"].shape == (250, 5)
    assert item["targets"].sum() > 0


def test_episode_collator_vocab_and_masks(tmp_path):
    root = make_synthetic_cache(
        tmp_path, n_train=8, n_val=2, n_classes=6, feat_dim=8, query_dim=6
    )
    bank = load_query_bank(root)
    ds = CachedFeatureDataset(root / "train", bank, out_fps=25.0)
    col = EpisodeCollator(bank, allowed=range(6), k=4, seed=0)
    batch = col([ds[i] for i in range(4)])
    V = len(batch["query_ids"])
    assert V == 4
    assert batch["targets"].shape == (4, 250, V)
    assert batch["valid"].shape == (4, V) and batch["valid"].all()


def test_allowed_labels_restrict_episode(tmp_path):
    root = make_synthetic_cache(
        tmp_path, n_train=8, n_val=2, n_classes=6, feat_dim=8, query_dim=6
    )
    bank = load_query_bank(root)
    ds = CachedFeatureDataset(root / "train", bank, out_fps=25.0)
    batch = EpisodeCollator(bank, allowed=[0, 1, 2], k=10)([ds[i] for i in range(8)])
    assert set(batch["query_ids"].tolist()) <= {0, 1, 2}


def test_ontology_and_corpus_masks(tmp_path):
    root = make_synthetic_cache(
        tmp_path, n_train=4, n_val=2, n_classes=3, feat_dim=8, query_dim=6
    )
    # class_1 is a child of class_0; class_2 belongs to another corpus
    (root / "ontology.json").write_text(json.dumps({"class_1": ["class_0"]}))
    with np.load(root / "queries.npz") as z:
        np.savez(
            root / "queries.npz",
            labels=z["labels"],
            text=z["text"],
            corpus=np.array(["default", "default", "other"]),
        )
    bank = load_query_bank(root)
    item = {
        "clip": "x",
        "corpus": "default",
        "features": torch.zeros(250, 8),
        "targets": torch.zeros(250, 3, dtype=torch.uint8),
    }
    item["targets"][10:20, 1] = 1  # only the child is annotated
    batch = FullVocabCollator(bank, [0, 1, 2])([item])
    # parent unannotated but related -> ignored; other-corpus query -> ignored
    assert batch["valid"][0].tolist() == [0.0, 1.0, 0.0]


def test_clip_only_corpus_and_frame_valid(tmp_path):
    root = make_synthetic_cache(
        tmp_path, n_train=4, n_val=2, n_classes=3, feat_dim=8, query_dim=6
    )
    train = root / "train"
    lines = (train / "events.tsv").read_text().splitlines()
    keep = [lines[0]] + [
        ln for ln in lines[1:] if ln.split("\t")[0] in ("train_00000", "train_00001")
    ]
    (train / "events.tsv").write_text("\n".join(keep) + "\n")
    with open(train / "clips.tsv", "w") as f:
        f.write("clip\tcorpus\tlabels\n")
        for i in range(4):
            label = "class_0" if i == 2 else ""
            f.write(f"train_{i:05d}\tcap\t{label}\n")

    with np.load(root / "queries.npz") as z:
        np.savez(
            root / "queries.npz",
            labels=z["labels"],
            text=z["text"],
            corpus=np.array(["cap"] * len(z["labels"])),
        )
    bank = load_query_bank(root)
    ds = CachedFeatureDataset(train, bank, out_fps=25.0)
    assert ds.has_timing["train_00002"] is False
    assert ds.clip_targets["train_00002"][0].item() == 1
    assert ds.has_timing["train_00000"] is True

    batch = FullVocabCollator(bank, [0, 1, 2])([ds[2]])
    assert batch["frame_valid"].shape == (1, 250)
    assert batch["frame_valid"].sum().item() == 0
    assert batch["clip_targets"][0, 0].item() == 1
    assert batch["targets"].sum().item() == 0
    # Caption labels are incomplete: unmentioned queries are not negatives.
    assert batch["valid"].tolist() == [[1.0, 0.0, 0.0]]
    all_neg = FullVocabCollator(bank, [0, 1, 2], caption_negative="all")([ds[2]])
    assert all_neg["valid"].tolist() == [[1.0, 1.0, 1.0]]

    unknown = {**ds[2], "corpus": "not-in-bank"}
    with pytest.raises(ValueError, match="not in query bank"):
        FullVocabCollator(bank, [0, 1, 2])([unknown])


def test_ancestor_augmentation_only_for_class_queries(tmp_path):
    root = make_synthetic_cache(
        tmp_path, n_train=4, n_val=2, n_classes=3, feat_dim=8, query_dim=6
    )
    (root / "ontology.json").write_text(json.dumps({"class_1": ["class_0"]}))
    with np.load(root / "queries.npz") as z:
        np.savez(
            root / "queries.npz",
            labels=z["labels"],
            text=z["text"],
            kind=np.array(["class", "class", "caption"]),
        )
    bank = load_query_bank(root)
    item = {
        "clip": "x",
        "corpus": "default",
        "features": torch.zeros(250, 8),
        "targets": torch.zeros(250, 3, dtype=torch.uint8),
    }
    item["targets"][10:20, 1] = 1  # only class_1 is annotated

    batch = FullVocabCollator(bank, [0, 1, 2], ancestor_aug=True)([item])
    # class_0 is the hypernym of the annotated class_1: positive on the same frames
    assert batch["targets"][0, 10:20, 0].all()
    # caption queries are never ancestor-augmented
    assert batch["targets"][0, :, 2].sum().item() == 0


def test_dataset_ignores_appledouble_files(tmp_path):
    from src.data import CachedFeatureDataset, load_query_bank, make_synthetic_cache

    cache = make_synthetic_cache(tmp_path, n_train=3, n_val=2, n_classes=2)
    feat_dir = cache / "train" / "features"
    (feat_dir / "._ghost.npy").write_bytes(b"not a numpy file")
    bank = load_query_bank(cache)
    ds = CachedFeatureDataset(cache / "train", bank, 25.0)
    assert ds.clips
    assert all(not clip.startswith("._") for clip in ds.clips)


def test_feature_augment_preserves_shapes_and_is_optional():
    from src.data import apply_feature_augment

    feats = torch.randn(250, 8)
    targets = torch.zeros(250, 3)
    out_f, out_t = apply_feature_augment(feats, targets, None)
    assert torch.equal(out_f, feats) and torch.equal(out_t, targets)
    cfg = {
        "time_shift": 10,
        "time_mask": 20,
        "time_mask_prob": 1.0,
        "feature_dropout": 0.5,
        "noise_std": 0.01,
    }
    out_f, out_t = apply_feature_augment(feats, targets, cfg)
    assert out_f.shape == feats.shape and out_t.shape == targets.shape


def test_mixup_union_of_targets():
    from src.data import mixup_batch

    feats = torch.zeros(4, 10, 8)
    targets = torch.zeros(4, 10, 3)
    targets[0, :, 0] = 1
    targets[1, :, 1] = 1
    clip_targets = torch.zeros(4, 3)
    clip_targets[0, 0] = 1
    clip_targets[1, 1] = 1
    valid = torch.ones(4, 3)
    frame_valid = torch.ones(4)
    out = mixup_batch(
        feats,
        targets,
        clip_targets,
        valid,
        frame_valid,
        {"mixup_prob": 1.0, "mixup_alpha": 0.4},
    )
    assert out[0].shape == feats.shape
    assert out[1].shape == targets.shape


def test_prepare_backgrounds_normalizes_and_manifests(tmp_path):
    sf = pytest.importorskip("soundfile")
    librosa = pytest.importorskip("librosa")
    from src.data import prepare_backgrounds

    src = tmp_path / "src"
    src.mkdir()
    sr = 16000
    for i, seconds in enumerate([3.0, 12.0]):
        t = np.arange(int(sr * seconds)) / sr
        sf.write(src / f"clip{i}.wav", 0.1 * np.sin(2 * np.pi * 220 * t), sr)

    out = tmp_path / "bank"
    paths = prepare_backgrounds([src], out, duration=5.0, seed=3)

    assert len(paths) == 2
    assert all(p.exists() and p.parent == out for p in paths)
    audio, _ = librosa.load(str(paths[0]), sr=sr, mono=True)
    assert audio.shape == (sr * 5,)
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["clips"] == 2 and manifest["duration"] == 5.0
    assert len(manifest["sources"]) == 1


def test_prepare_backgrounds_rejects_bad_args(tmp_path):
    from src.data import prepare_backgrounds

    with pytest.raises(ValueError):
        prepare_backgrounds([tmp_path], tmp_path / "out", duration=0)
    with pytest.raises(ValueError):
        prepare_backgrounds([tmp_path], tmp_path / "out", mode="middle")


def _write_cache(root, split, clips):
    d = root / split
    (d / "features").mkdir(parents=True)
    rows = []
    for clip in clips:
        (d / "features" / f"{clip}.npy").write_bytes(b"")
        rows.append((clip, 0.0, 1.0, "Speech"))
    with open(d / "events.tsv", "w") as f:
        f.write("clip\tonset\toffset\tlabel\n")
        for clip, onset, offset, label in rows:
            f.write(f"{clip}\t{onset}\t{offset}\t{label}\n")
    with open(d / "clips.tsv", "w") as f:
        f.write("clip\tcorpus\tsource\tlabels\n")
        for c, _, _, _ in rows:
            f.write(f"{c}\taudioset\taudioset\t\n")


def test_source_column_drives_corpus_weights(tmp_path):
    root = make_synthetic_cache(
        tmp_path, n_train=4, n_val=2, n_classes=3, feat_dim=8, query_dim=6
    )
    path = root / "train" / "clips.tsv"
    clips = sorted(p.stem for p in (root / "train" / "features").glob("*.npy"))
    with open(path, "w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["clip", "corpus", "source", "labels"])
        for i, clip in enumerate(clips):
            source = "desed_synth" if i % 2 else "audioset"
            w.writerow([clip, "audioset", source, ""])
    ds = CachedFeatureDataset(root / "train", load_query_bank(root), out_fps=25.0)
    assert set(ds.source.values()) == {"audioset", "desed_synth"}
    weights = corpus_weights(ds, {"audioset": 1.0, "desed_synth": 3.0})
    assert weights.max().item() == 3.0
