"""Training must stop, not carry on, when its numbers would be wrong."""

import json
import math
from dataclasses import asdict
from pathlib import Path

import pytest
import torch

from scripts.data.add_source import add_source
from scripts.training import run_queue
from src.data import (
    CachedFeatureDataset,
    corpus_weights,
    load_query_bank,
    make_synthetic_cache,
)
from src.modules.loss import LossWeights, YOLIOLoss
from src.optim import build_optimizer
from src.pipelines.config import TrainingConfig, load_training_config
from src.pipelines.train import train


@pytest.fixture
def cache(tmp_path):
    return make_synthetic_cache(
        tmp_path / "cache",
        n_train=8,
        n_val=4,
        n_classes=4,
        feat_dim=8,
        query_dim=6,
    )


def _config(cache, tmp_path, **overrides):
    base = {
        "cache_dir": str(cache),
        "ckpt_dir": str(tmp_path / "ckpt"),
        "result_dir": str(tmp_path / "results"),
        "run_name": "r",
        "epochs": 1,
        "batch_size": 4,
        "episode_k": 0,
        "event_panel": False,
        "arch": {"d_model": 16, "embed_dim": 16},
    }
    return TrainingConfig(**{**base, **overrides})


def _rewrite_features(split_dir: Path, value: float):
    import numpy as np

    path = sorted((split_dir / "features").glob("*.npy"))[0]
    data = np.load(path)
    data[0, 0] = value
    np.save(path, data)


def test_a_finished_run_records_its_config_and_is_not_overwritten(cache, tmp_path):
    cfg = _config(cache, tmp_path)
    train(cfg)
    done = tmp_path / "ckpt" / "r" / "done.json"
    assert json.loads(done.read_text())["epochs"] == 1
    with pytest.raises(FileExistsError, match="earlier run"):
        train(cfg)


def test_non_finite_features_stop_training(cache, tmp_path):
    _rewrite_features(cache / "train", math.nan)
    with pytest.raises(ValueError, match="non-finite features"):
        train(_config(cache, tmp_path))


def test_non_finite_loss_stops_training(cache, tmp_path, monkeypatch):
    forward = YOLIOLoss.forward

    def broken(self, *args, **kwargs):
        terms = forward(self, *args, **kwargs)
        terms["total"] = terms["total"] * float("nan")
        return terms

    monkeypatch.setattr(YOLIOLoss, "forward", broken)
    with pytest.raises(FloatingPointError, match="non-finite loss"):
        train(_config(cache, tmp_path))
    assert not (tmp_path / "ckpt" / "r" / "done.json").exists()


def test_clips_without_a_feature_file_need_an_explicit_opt_in(cache):
    bank = load_query_bank(cache)
    sorted((cache / "train" / "features").glob("*.npy"))[0].unlink()
    with pytest.raises(FileNotFoundError, match="no feature file"):
        CachedFeatureDataset(cache / "train", bank, 25.0)
    ds = CachedFeatureDataset(
        cache / "train", bank, 25.0, allow_missing_features=True
    )
    assert len(ds) == 7


def test_broken_feature_links_are_an_error(cache, tmp_path):
    bank = load_query_bank(cache)
    (cache / "train" / "features" / "gone.npy").symlink_to(tmp_path / "nothing")
    with pytest.raises(FileNotFoundError, match="broken feature links"):
        CachedFeatureDataset(cache / "train", bank, 25.0)


def _add_event(split_dir: Path, onset: float, offset: float):
    bank = load_query_bank(split_dir.parent)
    clip = sorted((split_dir / "features").glob("*.npy"))[0].stem
    with open(split_dir / "events.tsv", "a") as f:
        f.write(f"{clip}\t{onset}\t{offset}\t{bank.labels[0]}\n")
    return bank, clip


@pytest.mark.parametrize(
    "onset,offset",
    [(10.0, 11.0), (12.0, 13.0), (5.0, 4.0), (-2.0, -1.0), (0.0, 0.0), (-1.0, 0.0)],
)
def test_an_event_no_frame_can_hold_is_an_error(cache, onset, offset):
    bank, _ = _add_event(cache / "train", onset, offset)
    with pytest.raises(ValueError, match="outside the 10 s clip"):
        CachedFeatureDataset(cache / "train", bank, 25.0)


@pytest.mark.parametrize(
    "onset,offset,frames",
    [(9.26, 9.26, [231]), (9.0, 12.0, list(range(225, 250))), (-1.0, 0.04, [0])],
)
def test_zero_length_and_overhanging_events_are_kept(cache, onset, offset, frames):
    (cache / "train" / "events.tsv").write_text("clip\tonset\toffset\tlabel\n")
    bank, clip = _add_event(cache / "train", onset, offset)
    ds = CachedFeatureDataset(cache / "train", bank, 25.0)
    assert ds.targets_for(clip)[:, 0].nonzero().flatten().tolist() == frames


def test_partial_labels_need_a_source_column(cache, tmp_path):
    (cache / "train" / "clips.tsv").unlink()
    with pytest.raises(ValueError, match="add_source"):
        train(_config(cache, tmp_path))
    assert add_source(cache / "train", "urbansed") == 8
    ds = CachedFeatureDataset(cache / "train", load_query_bank(cache), 25.0)
    assert ds.has_source and set(ds.source.values()) == {"urbansed"}
    with pytest.raises(ValueError, match="another source"):
        add_source(cache / "train", "desed")
    with pytest.raises(ValueError, match="corpus_weights"):
        corpus_weights(ds, {"urban_sed": 2.0})


def test_clip_level_only_clips_without_a_clip_loss_are_refused(cache, tmp_path):
    bank = load_query_bank(cache)
    split = cache / "train"
    clips = sorted(p.stem for p in (split / "features").glob("*.npy"))
    (split / "events.tsv").write_text(
        "clip\tonset\toffset\tlabel\n"
        + "".join(f"{c}\t1.0\t2.0\t{bank.labels[0]}\n" for c in clips[1:])
    )
    (split / "clips.tsv").write_text(
        "clip\tcorpus\tsource\tlabels\n"
        + f"{clips[0]}\t{bank.corpus[0]}\tcustom\t{bank.labels[1]}\n"
        + "".join(f"{c}\t{bank.corpus[0]}\tsynthetic\t\n" for c in clips[1:])
    )
    with pytest.raises(ValueError, match="clip-level labels only"):
        train(_config(cache, tmp_path))
    arch = {"d_model": 16, "embed_dim": 16, "clip_head": True}
    train(_config(cache, tmp_path, arch=arch))


def test_a_configured_but_missing_split_is_an_error(cache, tmp_path):
    with pytest.raises(FileNotFoundError, match="configured split"):
        train(_config(cache, tmp_path, test_split="test_typo"))


def test_clip_gate_outside_frame_heads_is_refused(cache, tmp_path):
    arch = {
        "head": "event",
        "d_model": 16,
        "embed_dim": 16,
        "event_hidden": 8,
        "clip_head": True,
        "clip_gate": True,
    }
    with pytest.raises(ValueError, match="clip_gate"):
        train(_config(cache, tmp_path, arch=arch))


@pytest.mark.parametrize(
    "block", ["augment", "ema", "wd_schedule", "lr_scheduler"]
)
def test_misspelled_block_keys_are_errors(block):
    with pytest.raises(ValueError, match=f"unknown {block} keys"):
        TrainingConfig(**{block: {"time_shfit": 3}})


def test_queue_skips_only_the_same_finished_run(tmp_path):
    config = tmp_path / "c.yaml"
    config.write_text(f"ckpt_dir: {tmp_path / 'ckpt'}\nepochs: 3\n")
    job = {"name": "a", "config": str(config), "seed": 0}
    assert run_queue.check_existing(job, num_workers=2) == "run"
    run_dir = tmp_path / "ckpt" / "a"
    run_dir.mkdir(parents=True)
    (run_dir / "epoch_1.pt").write_bytes(b"")
    with pytest.raises(ValueError, match="no done.json"):
        run_queue.check_existing(job, num_workers=2)
    saved = load_training_config(config, seed=0, run_name="a", num_workers=8)
    (run_dir / "done.json").write_text(json.dumps(asdict(saved)))
    assert run_queue.check_existing(job, num_workers=2) == "skip"
    config.write_text(f"ckpt_dir: {tmp_path / 'ckpt'}\nepochs: 5\n")
    with pytest.raises(ValueError, match="different config"):
        run_queue.check_existing(job, num_workers=2)


def test_boundary_weight_ignores_the_step_into_padding():
    loss = YOLIOLoss("frame", 25.0, 10.0, LossWeights(boundary_weight=2.0))
    targets = torch.zeros(1, 12, 1)
    targets[0, 4:8] = 1  # runs to the real end of an 8-frame clip
    weight = loss._edge_weight(targets, torch.tensor([8]))[0, :, 0]
    unpadded = loss._edge_weight(targets[:, :8], torch.tensor([8]))[0, :, 0]
    assert torch.equal(weight[:8], unpadded)


