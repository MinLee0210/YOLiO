"""Regression tests for the 1-D loss targets and normalisation contract."""

import pytest
import torch

from src.config import YOLIOConfig
from src.modules.loss import (
    LossWeights,
    YOLIOLoss,
    boundary_targets,
    dfl_bin_centers,
    dfl_loss,
    iou_1d,
)
from src.modules.model import YOLIO


def _general_interval_iou(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Reference IoU from absolute endpoints, with both intervals at centre 0."""
    a_on, a_off = -pred[..., 0], pred[..., 1]
    b_on, b_off = -target[..., 0], target[..., 1]
    inter = (torch.minimum(a_off, b_off) - torch.maximum(a_on, b_on)).clamp_min(0.0)
    union = torch.maximum(a_off, b_off) - torch.minimum(a_on, b_on)
    return inter / union.clamp_min(1e-6)


def test_iou_1d_is_exact_for_same_anchor_intervals():
    torch.manual_seed(0)
    pred = torch.rand(200, 2) * 3.0 + 0.05
    target = torch.rand(200, 2) * 3.0 + 0.05
    assert torch.allclose(
        iou_1d(pred, target), _general_interval_iou(pred, target), atol=1e-6
    )

    # A 2x over-prediction has IoU 0.5, not 1/3.
    assert (
        abs(iou_1d(torch.tensor([[2.0, 2.0]]), torch.tensor([[1.0, 1.0]])).item() - 0.5)
        < 1e-6
    )
    # Asymmetric extents are still true interval IoU.
    assert (
        abs(
            iou_1d(torch.tensor([[1.0, 4.0]]), torch.tensor([[2.0, 1.0]])).item()
            - 1 / 3
        )
        < 1e-6
    )
    # A perfect prediction and a nested prediction.
    t = torch.tensor([[1.0, 1.0]])
    assert iou_1d(t, t).item() == 1.0
    assert abs(iou_1d(torch.tensor([[0.5, 0.5]]), t).item() - 0.5) < 1e-6


def test_boundary_targets_merge_only_short_gaps():
    pres = torch.zeros(1, 7, 1)
    pres[0, 0, 0] = 1
    pres[0, 3, 0] = 1  # two zero frames between the runs

    raw = boundary_targets(pres, fps=1.0, merge_gap=0)
    assert raw["onset"].flatten().nonzero().flatten().tolist() == [0, 3]
    assert raw["offset"].flatten().nonzero().flatten().tolist() == [1, 4]

    merged = boundary_targets(pres, fps=1.0, merge_gap=1)
    assert merged["onset"].flatten().nonzero().flatten().tolist() == [0, 3]

    merged2 = boundary_targets(pres, fps=1.0, merge_gap=2)
    assert merged2["onset"].flatten().nonzero().flatten().tolist() == [0]
    assert merged2["offset"].flatten().nonzero().flatten().tolist() == [4]
    assert merged2["seg_len"][0, 1, 0].item() == 4


def test_boundary_targets_edge_mask():
    pres = torch.zeros(1, 10, 1)
    pres[0, 2:6, 0] = 1
    bt = boundary_targets(pres, fps=1.0, edge_ignore=2)
    assert bt["edge"].tolist() == [[0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0]]
    # The event is interior, so its onset/offset survive.
    assert bt["onset"].flatten().nonzero().flatten().tolist() == [2]
    assert bt["offset"].flatten().nonzero().flatten().tolist() == [6]

    truncated = torch.zeros(1, 10, 1)
    truncated[0, 0:4, 0] = 1
    bt2 = boundary_targets(truncated, fps=1.0, edge_ignore=2)
    assert bt2["onset"].sum().item() == 0
    assert bt2["edge"][0, :2].sum().item() == 0


def test_dfl_grid_and_round_trip():
    centres = dfl_bin_centers(10.0, 64, "log", 1.0)
    widths = centres.diff()
    assert torch.all(widths > 0)
    assert widths.min().item() >= 0.03  # ~1 frame at 25 fps
    assert widths.max().item() <= 0.5

    k = 30
    logits = torch.full((1, 64), -20.0)
    logits[0, k] = 20.0
    target = centres[k].reshape(1)
    assert dfl_loss(logits, target, 10.0, "log", 1.0).item() < 1e-3
    decoded = (logits.softmax(-1) * centres).sum(-1)
    assert torch.allclose(decoded, centres[k].reshape(1), atol=1e-5)
    # Overshoot clamps to the last bin instead of producing a NaN.
    assert torch.isfinite(dfl_loss(logits, torch.tensor([20.0]), 10.0, "log", 1.0))


def test_align_frame_valid_resamples_and_applies_feature_mask():
    from src.utils.tensor_utils import align_frame_valid

    frame_valid = torch.ones(1, 4)
    feat_mask = torch.ones(1, 8)
    feat_mask[0, 6:] = 0
    out = align_frame_valid(frame_valid, feat_mask, 8)
    assert out.shape == (1, 8)
    assert out[0, 6:].sum().item() == 0.0
    assert out[0, :6].sum().item() == 6.0

    legacy = align_frame_valid(torch.tensor([0.0]), None, 5)
    assert legacy.shape == (1, 5)
    assert legacy.sum().item() == 0.0


def test_frame_valid_bt_masks_padded_frames():
    torch.manual_seed(0)
    B, T, V = 2, 8, 2
    logits = torch.randn(B, T, V, requires_grad=True)
    out = {
        "frame_logits": logits,
        "presence": torch.sigmoid(logits),
        "cos": torch.zeros_like(logits),
    }
    targets = torch.zeros(B, T, V)
    targets[0, 2:4, 0] = 1
    valid = torch.ones(B, V)
    frame_valid = torch.ones(B, T)
    frame_valid[0, 5:] = 0
    frame_valid[1] = 0

    terms = YOLIOLoss("frame", 25.0, 10.0, LossWeights())(
        out, targets, valid, frame_valid=frame_valid
    )
    terms["total"].backward()
    assert logits.grad is not None
    assert logits.grad[0, 5:].abs().sum().item() == 0.0
    assert logits.grad[1].abs().sum().item() == 0.0
    assert logits.grad[0, :5].abs().sum().item() > 0.0


def test_loss_stats_match_terms():
    cfg = YOLIOConfig(
        feat_dim=8,
        query_dim=6,
        d_model=16,
        embed_dim=16,
        head="event",
        event_hidden=4,
    )
    model = YOLIO(cfg)
    out = model(torch.randn(2, 25, 8), text=torch.randn(3, 6))
    targets = torch.zeros(2, 25, 3)
    targets[0, 5:10, 1] = 1
    terms = YOLIOLoss("event", 25.0, 10.0, LossWeights())(
        out, targets, torch.ones(2, 3)
    )
    stats = terms["stats"]
    # Main mode is the YOLO core only: presence + IoU + DFL.
    for name in ("presence", "iou", "dfl"):
        assert name in stats
        value = stats[name]["num"] / max(stats[name]["den"], 1.0)
        assert abs(value - float(terms[name].detach())) < 1e-5
    assert "ool" not in stats and "quality" not in stats

    legacy = YOLIOLoss("event", 25.0, 10.0, LossWeights(mode="legacy"))(
        out, targets, torch.ones(2, 3)
    )["stats"]
    for name in ("presence", "ool", "iou", "dfl", "quality"):
        assert name in legacy


def test_quality_weight_and_qfl_beta_are_configurable():
    assert LossWeights().quality == 0.25
    assert LossWeights().quality_qfl_beta == 2.0
    assert LossWeights(quality_qfl_beta=0.0).quality_qfl_beta == 0.0


def test_duration_balance_upweights_short_events():
    from src.modules.loss import YOLIOLoss

    targets = torch.zeros(1, 8, 2)
    targets[0, 0, 0] = 1  # one-frame event
    targets[0, 3:7, 1] = 1  # four-frame event
    criterion = YOLIOLoss(
        "frame",
        4.0,
        10.0,
        LossWeights(duration_balance=1.0, duration_ref_frames=4.0),
    )
    weight = criterion._duration_weight(targets)
    assert weight is not None
    assert weight[0, 0, 0].item() > weight[0, 3, 1].item() == 1.0
    assert weight[0, 1, 0].item() == 1.0  # background stays unweighted
    assert weight[0, 0, 1].item() == 1.0


def test_asl_presence_is_finite_and_configurable():
    import pytest

    from src.modules.loss import asl_from_logits

    torch.manual_seed(0)
    logits = torch.randn(2, 8, 2) + 1.5
    targets = torch.zeros(2, 8, 2)
    targets[0, 2:5, 0] = 1
    loss = asl_from_logits(logits, targets, gamma_pos=0.0, gamma_neg=4.0, clip=0.05)
    assert torch.isfinite(loss).all()
    assert loss[targets > 0].sum() > 0
    assert loss[targets == 0].sum() > 0

    cfg = YOLIOConfig(feat_dim=8, query_dim=6, d_model=16, embed_dim=16)
    model = YOLIO(cfg)
    out = model(torch.randn(2, 25, 8), text=torch.randn(3, 6))
    terms = YOLIOLoss("frame", 25.0, 10.0, LossWeights(presence_loss="asl"))(
        out, torch.zeros(2, 25, 3), torch.ones(2, 3)
    )
    assert torch.isfinite(terms["total"])
    terms["total"].backward()

    with pytest.raises(ValueError, match="presence_loss"):
        LossWeights(presence_loss="nope")


def test_boundary_weight_marks_frames_around_onsets_and_offsets():
    from src.modules.loss import YOLIOLoss

    targets = torch.zeros(1, 14, 2)
    targets[0, 4:12, 0] = 1  # eight-frame event, frames 4 to 11
    criterion = YOLIOLoss(
        "frame", 4.0, 10.0, LossWeights(boundary_weight=2.0, boundary_weight_frames=1)
    )
    weight = criterion._edge_weight(targets)
    assert weight is not None
    assert weight[0, 3, 0].item() == pytest.approx(3.0)  # before onset
    assert weight[0, 4, 0].item() == pytest.approx(3.0)  # onset frame
    assert weight[0, 11, 0].item() == pytest.approx(3.0)  # offset frame
    assert weight[0, 12, 0].item() == pytest.approx(3.0)  # after offset
    assert weight[0, 7, 0].item() == pytest.approx(1.0)  # event interior
    assert weight[0, 0, 0].item() == pytest.approx(1.0)  # far background


def test_boundary_weight_is_off_by_default():
    from src.modules.loss import YOLIOLoss

    criterion = YOLIOLoss("frame", 4.0, 10.0, LossWeights())
    assert criterion._edge_weight(torch.zeros(1, 8, 2)) is None


def test_class_weight_scales_one_class_only():
    import torch

    from src.modules.loss import LossWeights, YOLIOLoss

    out = {"frame_logits": torch.zeros(1, 6, 3)}
    targets = torch.zeros(1, 6, 3)
    targets[0, 2:5, 0] = 1
    targets[0, 2:5, 1] = 1
    valid = torch.ones(1, 3)

    def run(weight):
        criterion = YOLIOLoss("frame", 4.0, 10.0, LossWeights())
        if weight is not None:
            criterion.class_weight = torch.tensor([weight, 1.0, 1.0])
        return criterion(out, targets, valid)["presence"]

    plain = run(None)
    boosted = run(4.0)
    assert boosted > plain


def test_clip_gate_loss_uses_gated_presence_and_clip_term():
    from src.modules.loss import LossWeights, YOLIOLoss

    torch.manual_seed(0)
    out = {
        "frame_logits": torch.randn(1, 6, 3),
        "clip_logits": torch.randn(1, 3),
        "clip_presence": torch.sigmoid(torch.randn(1, 3)),
    }
    out["presence"] = torch.sigmoid(out["frame_logits"]) * out["clip_presence"].unsqueeze(1)
    out["gated_presence"] = True
    targets = torch.zeros(1, 6, 3)
    targets[0, 2:4, 0] = 1
    clip_targets = torch.zeros(1, 3)
    clip_targets[0, 0] = 1
    criterion = YOLIOLoss("frame", 4.0, 10.0, LossWeights(clip=0.5))
    result = criterion(
        out, targets, torch.ones(1, 3), clip_targets=clip_targets
    )
    assert torch.isfinite(result["total"])
    assert "clip" in result


def test_class_weights_follow_the_episode_query_subset():
    from src.modules.loss import LossWeights, YOLIOLoss

    out = {"frame_logits": torch.zeros(1, 4, 3)}
    targets = torch.zeros(1, 4, 3)
    targets[0, 1:3, 1] = 1  # the boosted class is at subset index 1
    criterion = YOLIOLoss("frame", 4.0, 10.0, LossWeights())
    criterion.class_weight = torch.tensor([1.0, 4.0, 1.0])
    criterion.class_ids = torch.tensor([2, 1, 0])
    plain = YOLIOLoss("frame", 4.0, 10.0, LossWeights())
    boosted = criterion(out, targets, torch.ones(1, 3))["presence"]
    base = plain(out, targets, torch.ones(1, 3))["presence"]
    assert boosted > base


def test_hierarchy_penalises_parent_below_child():
    import torch

    from src.modules.loss import LossWeights, YOLIOLoss

    loss = YOLIOLoss("frame", 25.0, 10.0, LossWeights(hierarchy=1.0))
    loss.ancestors = {1: {0}}  # query 1 is a descendant of query 0
    logits = torch.tensor([[[-4.0, 2.0], [3.0, -1.0]]], requires_grad=True)
    vmask = torch.ones(1, 2, 2)
    stats = {}
    value = loss._hierarchy(logits, vmask, stats)
    child, parent = torch.sigmoid(logits[0, :, 1]), torch.sigmoid(logits[0, :, 0])
    expected = torch.relu(child - parent).mean()
    assert torch.isclose(value, expected)
    value.backward()
    # Only the hypernym is pushed; the descendant is detached.
    assert logits.grad[0, 0, 0] < 0 and logits.grad[0, 0, 1] == 0
    # A hypernym already at least as high costs nothing.
    zero = loss._hierarchy(torch.tensor([[[3.0, 1.0]]]), torch.ones(1, 1, 2), {})
    assert zero == 0


def test_hierarchy_respects_vocabulary_subset_and_mask():
    import torch

    from src.modules.loss import LossWeights, YOLIOLoss

    loss = YOLIOLoss("frame", 25.0, 10.0, LossWeights(hierarchy=1.0))
    loss.ancestors = {7: {3}, 9: {3}}
    loss.class_ids = torch.tensor([3, 7])  # 9 is not in this batch's vocabulary
    logits = torch.tensor([[[-5.0, 5.0]]])
    assert loss._hierarchy_pairs(2, logits.device).tolist() == [[1, 0]]
    masked = loss._hierarchy(logits, torch.tensor([[[1.0, 0.0]]]), {})
    assert masked == 0
