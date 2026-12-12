import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from src.callbacks import (
    EMA,
    BestCheckpoint,
    EarlyStopping,
    LRSchedulerCallback,
    TrainContext,
    TrainerState,
    build_lr_scheduler,
)
from src.config import YOLIOConfig
from src.data import (
    CachedFeatureDataset,
    EpisodeCollator,
    FullVocabCollator,
    load_query_bank,
    make_synthetic_cache,
)
from src.modules.model import YOLIO
from src.pipelines._utils import announce_training
from src.pipelines.config import TrainingConfig
from src.pipelines.eval import evaluate, format_report
from src.pipelines.train import load_best_weights
from src.utils.io_utils import save_checkpoint
from src.utils.tensor_utils import align_time


# --- eval ----------------------------------------------------------------------


def _setup(tmp_path):
    root = make_synthetic_cache(
        tmp_path, n_train=4, n_val=6, n_classes=4, feat_dim=8, query_dim=6
    )
    bank = load_query_bank(root)
    ds = CachedFeatureDataset(root / "val", bank, out_fps=25.0)
    loader = DataLoader(
        ds, batch_size=3, collate_fn=FullVocabCollator(bank, ds.labels_present())
    )
    model = YOLIO(YOLIOConfig(feat_dim=8, query_dim=6, d_model=16, embed_dim=16)).eval()
    return bank, loader, model


def test_evaluate_finite_and_saves_scores(tmp_path):
    bank, loader, model = _setup(tmp_path)
    out = tmp_path / "scores.npz"
    res = evaluate(model, loader, torch.device("cpu"), bank.text, save_scores=out)
    assert np.isfinite(res["frame_map"]) and 0 <= res["frame_map"] <= 1
    assert res["n_queries"] > 0
    with np.load(out) as z:
        assert z["scores"].shape[0] == 6
        assert z["timestamps"].shape[0] == z["scores"].shape[1] + 1
        assert z["targets"].shape == z["scores"].shape
        assert float(z["fps"]) == 25.0
    assert "frame-mAP" in format_report(res, bank.labels)


def test_compact_evaluation_preserves_the_panel_and_score_dump(tmp_path):
    bank, loader, model = _setup(tmp_path)
    kwargs = {
        "classes": [bank.labels[i] for i in loader.collate_fn.query_ids.tolist()],
        "psds_max_clips": 0,
        "psds_class_batch_size": 2,
    }
    full, compact = tmp_path / "full.npz", tmp_path / "compact.npz"
    inputs = (model, loader, torch.device("cpu"), bank.text)
    expected = evaluate(*inputs, save_scores=full, **kwargs)
    actual = evaluate(*inputs, save_scores=compact, compact_storage=True, **kwargs)
    assert json.dumps(actual, sort_keys=True) == json.dumps(expected, sort_keys=True)
    assert compact.read_bytes() == full.read_bytes()


def test_align_time_nearest():
    x = torch.arange(10).view(1, 10, 1).float()
    assert align_time(x, 10).equal(x)
    assert align_time(x, 5).shape == (1, 5, 1)


# --- callbacks -----------------------------------------------------------------


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(2, 2)


def make_ctx(tmp_path):
    model = Tiny()
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    return model, opt, TrainContext(model=model, optimizer=opt, ckpt_dir=tmp_path)


def test_best_checkpoint_saves_and_improves(tmp_path):
    model, opt, ctx = make_ctx(tmp_path)
    cb = BestCheckpoint(monitor="auc", mode="max")
    cb.on_validation_end(ctx, TrainerState(step=1, train_loss=1.0, extra={"auc": 0.5}))
    assert (tmp_path / "best.pt").exists()
    first_mtime = (tmp_path / "best.pt").stat().st_mtime_ns
    cb.on_validation_end(ctx, TrainerState(step=2, train_loss=1.0, extra={"auc": 0.4}))
    assert (tmp_path / "best.pt").stat().st_mtime_ns == first_mtime
    cb.on_validation_end(ctx, TrainerState(step=3, train_loss=1.0, extra={"auc": 0.9}))
    assert cb.best == 0.9


def test_best_checkpoint_tie_breaker(tmp_path):
    model, opt, ctx = make_ctx(tmp_path)
    cb = BestCheckpoint(
        monitor="psds1", mode="max", tie_breaker="frame_map", tie_mode="max"
    )
    cb.on_validation_end(
        ctx,
        TrainerState(step=1, train_loss=1.0, extra={"psds1": 0.0, "frame_map": 0.20}),
    )
    assert cb.best_tie == 0.20
    first = (tmp_path / "best.pt").stat().st_mtime_ns
    cb.on_validation_end(
        ctx,
        TrainerState(step=2, train_loss=1.0, extra={"psds1": 0.0, "frame_map": 0.10}),
    )
    assert (tmp_path / "best.pt").stat().st_mtime_ns == first
    cb.on_validation_end(
        ctx,
        TrainerState(step=3, train_loss=1.0, extra={"psds1": 0.0, "frame_map": 0.30}),
    )
    assert cb.best_tie == 0.30
    cb.on_validation_end(
        ctx,
        TrainerState(step=4, train_loss=1.0, extra={"psds1": 0.1, "frame_map": 0.05}),
    )
    assert cb.best == 0.1 and cb.best_tie == 0.05


def test_best_checkpoint_fails_fast_on_unknown_monitor(tmp_path):
    _, _, ctx = make_ctx(tmp_path)
    cb = BestCheckpoint(monitor="nope", mode="max")
    with pytest.raises(KeyError):
        cb.on_validation_end(ctx, TrainerState(step=1, train_loss=1.0))


def test_best_checkpoint_skips_nan(tmp_path):
    _, _, ctx = make_ctx(tmp_path)
    cb = BestCheckpoint(monitor="psds1", mode="max")
    cb.on_validation_end(
        ctx, TrainerState(step=1, train_loss=1.0, extra={"psds1": float("nan")})
    )
    assert not (tmp_path / "best.pt").exists()


def test_ema_updates_validation_weights_and_restores(tmp_path):
    model, _, ctx = make_ctx(tmp_path)
    ema = EMA(decay=0.5, warmup=0)
    ema.on_train_start(ctx)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(1.0)
    stepped = {k: v.detach().clone() for k, v in model.state_dict().items()}
    ema.on_step_end(ctx, TrainerState(step=1, train_loss=1.0))
    # decay 0.5 gives the midpoint between the initial and the stepped weights
    assert not torch.allclose(ema.shadow["lin.weight"], stepped["lin.weight"])
    ema.on_validation_start(ctx)
    assert torch.allclose(model.state_dict()["lin.weight"], ema.shadow["lin.weight"])
    ema.on_validation_end(ctx, TrainerState(step=1, train_loss=1.0))
    assert torch.allclose(model.state_dict()["lin.weight"], stepped["lin.weight"])


def test_early_stopping_triggers(tmp_path):
    _, _, ctx = make_ctx(tmp_path)
    es = EarlyStopping(monitor="auc", mode="max", patience=2)
    es.on_validation_end(ctx, TrainerState(step=1, train_loss=1.0, extra={"auc": 0.5}))
    assert not es.should_stop
    es.on_validation_end(ctx, TrainerState(step=2, train_loss=1.0, extra={"auc": 0.4}))
    assert not es.should_stop
    es.on_validation_end(ctx, TrainerState(step=3, train_loss=1.0, extra={"auc": 0.3}))
    assert es.should_stop


def test_cosine_scheduler_respects_start_epoch(tmp_path):
    model, opt, ctx = make_ctx(tmp_path)
    cb = build_lr_scheduler(
        opt, {"type": "cosine", "t_max": 10, "eta_min": 0.0, "start_epoch": 2}
    )
    assert isinstance(cb, LRSchedulerCallback)
    initial = opt.param_groups[0]["lr"]
    opt.step()
    cb.on_step_end(ctx, TrainerState(step=1, train_loss=1.0, epoch=0))
    assert opt.param_groups[0]["lr"] == initial
    cb.on_epoch_end(ctx, TrainerState(step=2, train_loss=1.0, epoch=0))
    assert opt.param_groups[0]["lr"] == initial
    opt.step()
    cb.on_epoch_end(ctx, TrainerState(step=3, train_loss=1.0, epoch=2))
    assert opt.param_groups[0]["lr"] < initial


def test_build_lr_scheduler_none():
    model = Tiny()
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    assert build_lr_scheduler(opt, None) is None
    assert build_lr_scheduler(opt, {"type": "none"}) is None


# --- pipeline utils ------------------------------------------------------------


def test_load_best_weights_restores_selection_checkpoint(tmp_path):
    model = Tiny()
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    with torch.no_grad():
        model.lin.weight.fill_(1.0)
        model.lin.bias.fill_(2.0)
    save_checkpoint(model, opt, step=3, path=tmp_path / "best.pt", extra={})
    with torch.no_grad():
        model.lin.weight.zero_()
        model.lin.bias.zero_()
    loaded = load_best_weights(model, None, tmp_path, torch.device("cpu"))
    assert loaded == tmp_path / "best.pt"
    assert torch.allclose(model.lin.weight, torch.ones_like(model.lin.weight))
    assert torch.allclose(model.lin.bias, torch.full_like(model.lin.bias, 2.0))
    with pytest.raises(FileNotFoundError, match="selection checkpoint"):
        load_best_weights(model, None, tmp_path / "missing", torch.device("cpu"))


def test_training_config_rejects_psds_monitor_without_psds():
    with pytest.raises(ValueError, match="psds_every > 0"):
        TrainingConfig(best_metric="psds1", psds_every=0)
    TrainingConfig(best_metric="psds1", psds_every=2)  # coherent


def test_announce_training_prints_config_data_and_model(tmp_path, capsys):
    root = make_synthetic_cache(
        tmp_path, n_train=6, n_val=2, n_classes=4, feat_dim=8, query_dim=6
    )
    bank = load_query_bank(root)
    ds = CachedFeatureDataset(root / "train", bank, out_fps=25.0)
    loader = DataLoader(
        ds, batch_size=3, collate_fn=EpisodeCollator(bank, range(4), k=3)
    )
    cfg = YOLIOConfig(feat_dim=8, query_dim=6, d_model=16, embed_dim=16)
    announce_training(
        model=YOLIO(cfg),
        model_cfg=cfg,
        train_cfg=TrainingConfig(seed=7),
        train_loader=loader,
        train_dataset=ds,
        device=torch.device("cpu"),
        run_name="run-x",
        ckpt_dir=Path("ckpt"),
        result_dir=Path("res"),
        text_bank=bank.text,
    )
    out = capsys.readouterr().out
    for s in (
        "RUN  run-x",
        "YOLIOConfig",
        "TrainingConfig",
        "train episode",
        "TOTAL",
        "frame_logits",
    ):
        assert s in out
