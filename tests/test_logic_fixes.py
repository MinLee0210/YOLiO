"""Regression tests for label masking, decoder inference and resume."""

import csv
import json

import numpy as np
import pytest
import torch

from src.callbacks.base import TrainContext, TrainerState
from src.callbacks.checkpoint import BestCheckpoint
from src.callbacks.ema import EMA
from src.callbacks.lr_scheduler import build_lr_scheduler
from src.config import YOLIOConfig
from src.data import (
    CachedFeatureDataset,
    FullVocabCollator,
    event_frames,
    load_query_bank,
    make_synthetic_cache,
    source_coverage,
)
from src.modules.loss import LossWeights, YOLIOLoss, focal_from_probs
from src.modules.model import YOLIO
from src.pipelines.train import load_resume_state
from src.utils.tensor_utils import prob_to_logit

# class_0 "Speech" > class_1 "Male speech", class_2 "Female speech"; 3 "Dog"
ONTOLOGY = {"class_1": ["class_0"], "class_2": ["class_0"]}


def _cache(tmp_path, n_train=4):
    root = make_synthetic_cache(
        tmp_path, n_train=n_train, n_val=2, n_classes=4, feat_dim=8, query_dim=6
    )
    (root / "ontology.json").write_text(json.dumps(ONTOLOGY))
    return root


def _item(events, source="audioset"):
    targets = torch.zeros(250, 4, dtype=torch.uint8)
    for start, end, c in events:
        targets[start:end, c] = 1
    return {
        "clip": "x",
        "corpus": "default",
        "source": source,
        "features": torch.randn(250, 8),
        "targets": targets,
    }


def test_annotated_child_is_a_positive_for_its_parent(tmp_path):
    bank = load_query_bank(_cache(tmp_path))
    batch = FullVocabCollator(bank, range(4), ancestor_aug=True)(
        [_item([(10, 20, 1)])]
    )
    # parent: known positive; sibling "Female speech": still a usable negative
    assert batch["valid"][0].tolist() == [1.0, 1.0, 1.0, 1.0]
    assert batch["targets"][0, 10:20, 0].all()
    assert batch["clip_targets"][0].tolist() == [1.0, 1.0, 0.0, 0.0]


def test_parent_covers_child_frames_when_both_are_annotated(tmp_path):
    bank = load_query_bank(_cache(tmp_path))
    batch = FullVocabCollator(bank, range(4), ancestor_aug=True)(
        [_item([(10, 20, 1), (100, 120, 0)])]
    )
    parent = batch["targets"][0, :, 0]
    assert parent[10:20].all() and parent[100:120].all() and parent.sum() == 30
    # generic "Speech" says nothing about the other child
    assert batch["valid"][0].tolist() == [1.0, 1.0, 0.0, 1.0]


def test_partial_source_only_provides_negatives_for_its_own_classes(tmp_path):
    root = _cache(tmp_path)
    clips = sorted(p.stem for p in (root / "train" / "features").glob("*.npy"))
    with open(root / "train" / "events.tsv", "w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["clip", "onset", "offset", "label"])
        w.writerow([clips[0], 0.0, 1.0, "class_0"])  # the synth set labels Speech
        w.writerow([clips[1], 0.0, 1.0, "class_3"])  # audioset labels Dog
    with open(root / "train" / "clips.tsv", "w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["clip", "corpus", "source", "labels"])
        for i, clip in enumerate(clips):
            source = "desed_synth" if i == 0 else "audioset"
            w.writerow([clip, "default", source, ""])
    bank = load_query_bank(root)
    ds = CachedFeatureDataset(root / "train", bank, out_fps=25.0)
    coverage = source_coverage(ds, ["desed_synth", "urbansed"])
    # Speech plus its children (absent parent => absent child); Dog is unknown
    assert list(coverage) == ["desed_synth"]
    assert coverage["desed_synth"].tolist() == [True, True, True, False]

    col = FullVocabCollator(bank, range(4), coverage=coverage)
    silent = _item([], source="desed_synth")
    assert col([silent])["valid"][0].tolist() == [1.0, 1.0, 1.0, 0.0]
    assert col([_item([])])["valid"][0].tolist() == [1.0] * 4


def test_full_vocab_collator_applies_mixup(tmp_path):
    bank = load_query_bank(_cache(tmp_path))
    items = [_item([(0, 50, 1)]), _item([(100, 150, 3)])]
    cfg = {"mixup_prob": 1.0, "mixup_alpha": 0.4}
    plain = FullVocabCollator(bank, range(4))(items)
    torch.manual_seed(1)  # seed 1 permutes the two items
    mixed = FullVocabCollator(bank, range(4), augment=cfg)(items)
    assert not torch.equal(mixed["features"], plain["features"])
    assert mixed["targets"].sum() > plain["targets"].sum()


def test_time_shift_drops_the_clip_label_of_a_lost_event(tmp_path, monkeypatch):
    root = _cache(tmp_path)
    clips = sorted(p.stem for p in (root / "train" / "features").glob("*.npy"))
    with open(root / "train" / "events.tsv", "w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["clip", "onset", "offset", "label"])
        w.writerow([clips[0], 9.8, 10.0, "class_3"])
    bank = load_query_bank(root)
    ds = CachedFeatureDataset(
        root / "train", bank, out_fps=25.0, augment={"time_shift": 25}
    )
    monkeypatch.setattr("src.data._randint", lambda high: high)
    item = ds[0]
    assert item["targets"].sum() == 0
    assert item["clip_targets"].sum() == 0
    assert ds.clip_targets[clips[0]][3] == 1  # the stored labels are untouched


def _decoder(**kwargs):
    torch.manual_seed(0)
    cfg = dict(
        feat_dim=8,
        d_model=16,
        embed_dim=16,
        head="decoder",
        decoder_heads=4,
        learned_queries=6,
    )
    cfg.update(kwargs)
    return YOLIO(YOLIOConfig(**cfg)).eval()


def test_decoder_subset_scores_match_the_full_vocabulary():
    model = _decoder(clip_head=True, clip_gate=True)
    x = torch.randn(2, 50, 8)
    ids = torch.tensor([4, 1])
    with torch.no_grad():
        full = model(x, query_ids=torch.arange(6))
        part = model(x, query_ids=ids)
        queries, columns = model.vocabulary(ids)
        compiled = model(x, queries=queries, columns=columns)
    for key in ("presence", "frame_logits"):
        assert torch.allclose(part[key], full[key][:, :, ids], atol=1e-6)
        assert torch.equal(compiled[key], part[key])
    assert torch.allclose(part["clip_presence"], full["clip_presence"][:, ids])
    assert compiled["query_emb"].shape == (2, 16)


def test_only_self_attending_decoders_need_the_full_vocabulary():
    assert _decoder().scores_depend_on_vocabulary
    assert not _decoder(decoder_self=False).scores_depend_on_vocabulary
    assert not _decoder(head="frame").scores_depend_on_vocabulary
    training = _decoder().train()
    assert training.vocabulary(torch.tensor([1]))[1] is None


def test_longform_ensemble_uses_each_models_own_queries():
    from scripts.training.evaluate_longform import AveragedModels

    models = []
    for seed in (0, 1):
        torch.manual_seed(seed)
        cfg = YOLIOConfig(feat_dim=8, d_model=16, embed_dim=16, learned_queries=6)
        models.append(YOLIO(cfg).eval())
    x = torch.randn(1, 50, 8)
    ids = torch.tensor([2, 5])
    with torch.no_grad():
        queries = [m.vocabulary(ids)[0] for m in models]
        got = AveragedModels(models)(x, queries=queries)["presence"]
        want = sum(m(x, query_ids=ids)["presence"] for m in models) / 2
    assert torch.allclose(got, want)


def _run(tmp_path, lr, sched, name):
    model = torch.nn.Linear(2, 2)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    callbacks = [
        build_lr_scheduler(opt, sched),
        BestCheckpoint(monitor="frame_map", mode="max"),
        EMA(decay=0.9),
    ]
    ctx = TrainContext(model=model, optimizer=opt, ckpt_dir=tmp_path / name)
    for cb in callbacks:
        cb.on_train_start(ctx)
    return model, opt, callbacks, ctx


def _train_and_save(tmp_path, epochs=4):
    sched = {"type": "cosine", "t_max": 4, "eta_min": 1e-5}
    model, opt, callbacks, ctx = _run(tmp_path, 1e-3, sched, "run")
    for epoch in range(1, epochs + 1):
        model(torch.randn(3, 2)).sum().backward()
        opt.step()
        state = TrainerState(
            step=epoch, train_loss=0.0, epoch=epoch, extra={"frame_map": 0.5}
        )
        for cb in callbacks:
            cb.on_step_end(ctx, state)
            cb.on_validation_end(ctx, state)
            cb.on_epoch_end(ctx, state)
    path = tmp_path / "run" / "epoch.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "step": epochs,
            "extra": {
                "epoch": epochs,
                "rng": {"torch": torch.get_rng_state()},
                "callbacks": {
                    type(c).__name__: c.state_dict()
                    for c in callbacks
                    if c.state_dict()
                },
            },
        },
        path,
    )
    return path, sched, opt, callbacks


def test_resume_continues_the_same_schedule(tmp_path):
    path, sched, opt, callbacks = _train_and_save(tmp_path, epochs=2)
    model2, opt2, cbs2, ctx2 = _run(tmp_path, 1e-3, sched, "run")
    step, epoch = load_resume_state(
        path, model2, opt2, None, cbs2, ctx2, torch.device("cpu")
    )
    assert (step, epoch) == (2, 3)
    assert opt2.param_groups[0]["lr"] == opt.param_groups[0]["lr"]
    assert cbs2[0].scheduler.last_epoch == 2
    assert cbs2[1].best == 0.5
    for k, v in callbacks[2].shadow.items():
        assert torch.equal(cbs2[2].shadow[k], v)


def test_extension_run_uses_its_configured_lr(tmp_path):
    path, _, _, _ = _train_and_save(tmp_path)  # ends at eta_min
    sched = {"type": "cosine", "t_max": 2, "eta_min": 1e-5}
    model2, opt2, cbs2, ctx2 = _run(tmp_path, 5e-4, sched, "ext")
    load_resume_state(path, model2, opt2, None, cbs2, ctx2, torch.device("cpu"))
    assert opt2.param_groups[0]["lr"] == 5e-4
    cbs2[0].on_epoch_end(ctx2, TrainerState(step=1, train_loss=0.0, epoch=5))
    assert 1e-5 < opt2.param_groups[0]["lr"] < 5e-4
    assert cbs2[1].best is None  # a new run name keeps its own best.pt


def test_resume_without_ema_state_starts_from_resumed_weights(tmp_path):
    path, sched, _, _ = _train_and_save(tmp_path)
    raw = torch.load(path, weights_only=False)
    del raw["extra"]["callbacks"]
    torch.save(raw, path)
    model2, opt2, cbs2, ctx2 = _run(tmp_path, 1e-3, sched, "run")
    cpu = torch.device("cpu")
    with pytest.raises(ValueError, match="no state for"):
        load_resume_state(path, model2, opt2, None, cbs2, ctx2, cpu)
    load_resume_state(
        path, model2, opt2, None, cbs2, ctx2, cpu, allow_partial=True
    )
    for k, v in model2.state_dict().items():
        assert torch.equal(cbs2[2].shadow[k], v)


def test_saturated_float16_probabilities_give_finite_losses():
    p = torch.sigmoid(torch.tensor([9.0], dtype=torch.float16))
    assert p.item() == 1.0  # the failure mode under AMP
    for y in (0.0, 1.0):
        assert torch.isfinite(focal_from_probs(p, torch.tensor([y]), 2.0)).all()
    assert torch.isfinite(prob_to_logit(p)).all()
    gated = {
        "frame_logits": torch.zeros(1, 4, 1),
        "presence": p.view(1, 1, 1).expand(1, 4, 1),
        "gated_presence": True,
    }
    loss = YOLIOLoss("frame", 25.0, 10.0, LossWeights())
    terms = loss(gated, torch.ones(1, 4, 1), torch.ones(1, 1))
    assert torch.isfinite(terms["total"])


def test_clip_gate_and_red_presence_stay_float32_under_autocast():
    x = torch.randn(1, 20, 8)
    for kwargs in ({"clip_head": True, "clip_gate": True}, {"head": "red"}):
        cfg = YOLIOConfig(
            feat_dim=8, d_model=16, embed_dim=16, learned_queries=3, **kwargs
        )
        model = YOLIO(cfg).eval()
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            out = model(x, query_ids=torch.arange(3))
        assert out["presence"].dtype == torch.float32, kwargs


def test_exact_frame_boundaries_do_not_gain_a_frame():
    assert event_frames(1.16, 2.2, 25.0, 250) == (29, 55)
    assert event_frames(5.0, 5.3, 25.0, 250) == (125, 133)  # partial frame kept
    for k in range(250):
        assert event_frames(k * 4 / 100, (k + 1) * 4 / 100, 25.0, 250) == (k, k + 1)
