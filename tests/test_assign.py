"""Tests for the TAL assignment and its wiring into the loss."""

import torch

from src.config import YOLIOConfig
from src.modules.assign import task_aligned_assign
from src.modules.loss import (
    LossWeights,
    YOLIOLoss,
    boundary_targets,
)
from src.modules.model import YOLIO

FPS = 10.0
T = 20


def _scene(events, presence=0.9, perfect=True):
    """One clip, one query, given events as (start_frame, end_frame) pairs."""
    targets = torch.zeros(1, T, 1)
    for s, e in events:
        targets[0, s:e, 0] = 1
    pres = torch.full((1, T, 1), 0.05)
    pres[targets > 0] = presence
    dist = torch.full((1, T, 1, 2), 2.0)  # deliberately wrong: 4 s intervals
    centres = (torch.arange(T, dtype=torch.float32) + 0.5) / FPS
    if perfect:
        for s, e in events:
            on, off = s / FPS, e / FPS
            dist[0, s:e, 0, 0] = centres[s:e] - on
            dist[0, s:e, 0, 1] = off - centres[s:e]
    return targets, pres, dist


def _assign(targets, pres, dist, valid=None, topk=10, alpha=0.5, beta=6.0):
    bt = boundary_targets(targets, FPS)
    if valid is None:
        valid = torch.ones(1, 1)
    return task_aligned_assign(pres, dist, bt, valid, FPS, topk, alpha, beta)


def test_tal_selects_topk_inside_the_event():
    targets, pres, dist = _scene([(4, 9)])
    out = _assign(targets, pres, dist, topk=3)
    idx = out["fg"][0, :, 0].nonzero().flatten().tolist()
    assert len(idx) == 3
    assert all(4 <= t < 9 for t in idx)
    # perfect boxes: every selected frame has max alignment, target ~ u_max = 1
    assert torch.allclose(out["assign"][0, idx, 0], torch.ones(3), atol=1e-5)


def test_tal_topk_is_capped_by_event_length():
    targets, pres, dist = _scene([(4, 6)])  # 2 frames
    out = _assign(targets, pres, dist, topk=10)
    assert out["fg"][0, :, 0].sum().item() == 2


def test_tal_skips_invalid_pairs():
    targets, pres, dist = _scene([(4, 9)])
    out = _assign(targets, pres, dist, valid=torch.zeros(1, 1), topk=3)
    assert out["fg"].sum().item() == 0
    assert out["assign"].sum().item() == 0


def test_tal_gives_each_event_its_own_topk():
    targets, pres, dist = _scene([(2, 5), (10, 15)])
    out = _assign(targets, pres, dist, topk=2)
    first = out["fg"][0, 2:5, 0].sum().item()
    second = out["fg"][0, 10:15, 0].sum().item()
    assert (first, second) == (2, 2)


def test_tal_prefers_the_best_aligned_frame():
    """The known failure mode: top-k keeps the easiest frame, not the edges."""
    targets, pres, dist = _scene([(4, 9)], perfect=False)
    centres = (torch.arange(T, dtype=torch.float32) + 0.5) / FPS
    dist[0, 6, 0, 0] = centres[6] - 4 / FPS
    dist[0, 6, 0, 1] = 9 / FPS - centres[6]
    out = _assign(targets, pres, dist, topk=1)
    assert out["fg"][0, :, 0].nonzero().flatten().tolist() == [6]
    assert out["fg"][0, 4, 0].item() is False  # the onset frame is not selected


def test_tal_soft_target_is_renormalised_to_u_max():
    targets, pres, dist = _scene([(4, 9)], perfect=False)
    centres = (torch.arange(T, dtype=torch.float32) + 0.5) / FPS
    # frame 6 perfect (u = 1), frame 7 covers too much (u < 1)
    dist[0, 6, 0, 0] = centres[6] - 4 / FPS
    dist[0, 6, 0, 1] = 9 / FPS - centres[6]
    dist[0, 7, 0, 0] = centres[7] - 4 / FPS
    dist[0, 7, 0, 1] = 1.5
    out = _assign(targets, pres, dist, topk=2)
    a = out["assign"][0, :, 0]
    assert torch.isclose(a.max(), torch.tensor(1.0), atol=1e-5)
    assert a[7] < a[6]


def test_tal_leaves_dense_frames_unselected():
    """TAL does not mark every in-event frame positive; dense does."""
    targets, pres, dist = _scene([(4, 9)])
    out = _assign(targets, pres, dist, topk=2)
    assert out["fg"][0, 4:9, 0].sum().item() == 2  # not 5


# --- wiring into the loss ------------------------------------------------------


def _model_and_batch(head="event"):
    torch.manual_seed(0)
    cfg = YOLIOConfig(
        feat_dim=8,
        query_dim=6,
        d_model=16,
        embed_dim=16,
        head=head,
        event_hidden=4,
    )
    model = YOLIO(cfg)
    out = model(torch.randn(2, 25, 8), text=torch.randn(3, 6))
    targets = torch.zeros(2, 25, 3)
    targets[0, 5:10, 1] = 1
    targets[1, 12:20, 2] = 1
    valid = torch.ones(2, 3)
    return model, out, targets, valid


def test_tal_loss_is_finite_and_backward():
    _, out, targets, valid = _model_and_batch()
    crit = YOLIOLoss("event", 25.0, 10.0, LossWeights(assignment="tal", tal_topk=3))
    terms = crit(out, targets, valid)
    assert set(terms) >= {"presence", "iou", "dfl", "total"}
    assert all(torch.isfinite(v) for k, v in terms.items() if k != "stats")
    terms["total"].backward()


def test_tal_loss_ignores_masked_pairs():
    _, out, targets, valid = _model_and_batch()
    crit = YOLIOLoss("event", 25.0, 10.0, LossWeights(assignment="tal", tal_topk=3))
    # Same validity in both runs; only the targets of the masked pair differ.
    valid2 = valid.clone()
    valid2[1, 0] = 0
    flipped = targets.clone()
    flipped[1, :, 0] = 1
    a = crit(out, targets, valid2)
    b = crit(out, flipped, valid2)
    assert torch.allclose(a["total"], b["total"])


def test_tal_rejects_frame_head():
    try:
        YOLIOLoss("frame", 25.0, 10.0, LossWeights(assignment="tal"))
    except ValueError as exc:
        assert "dist" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("frame head with tal should raise")


def test_tal_cls_needs_tal():
    try:
        YOLIOLoss("event", 25.0, 10.0, LossWeights(tal_cls=True))
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("tal_cls without assignment='tal' should raise")


def test_tal_cls_switch_runs():
    _, out, targets, valid = _model_and_batch()
    crit = YOLIOLoss(
        "event", 25.0, 10.0, LossWeights(assignment="tal", tal_cls=True, tal_topk=2)
    )
    terms = crit(out, targets, valid)
    assert torch.isfinite(terms["total"])
