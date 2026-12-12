import numpy as np
import pytest

from src.metrics import (
    abs_fpr_at_tpr,
    ece_brier,
    event_f1,
    event_f1_macro,
    event_metrics,
    event_metrics_from_arrays,
    present_absent_auc,
    psds_available,
    psds_from_targets_full,
    score_dataframe,
    threshold_transfer,
)


def test_event_f1_perfect_and_missed():
    ref = [(1.0, 2.0), (4.0, 5.0)]
    assert event_f1(ref, ref)["f1"] == 1.0
    assert event_f1(ref, [(1.0, 2.0)])["recall"] == 0.5
    assert event_f1(ref, [])["f1"] == 0.0
    assert event_f1([], [])["f1"] == 1.0


def test_event_f1_collar_rejects_distant_boundary():
    ref = [(1.0, 2.0)]
    assert event_f1(ref, [(1.1, 2.1)], onset_collar=0.2)["f1"] == 1.0
    assert event_f1(ref, [(1.5, 2.5)], onset_collar=0.2)["f1"] == 0.0


def test_event_f1_macro():
    ref = {"a": [(0.0, 1.0)], "b": []}
    est = {"a": [(0.0, 1.0)], "b": []}
    assert event_f1_macro(ref, est)["f1"] == 1.0


def test_event_metrics_boundaries_and_count():
    ref = [(1.0, 2.0), (3.0, 3.5)]
    est = [(1.05, 2.05), (2.95, 3.45)]
    m = event_metrics(ref, est)
    assert m["tp"] == 2
    assert m["f1"] == pytest.approx(1.0)
    assert m["onset_mae"] == pytest.approx(0.05)
    assert m["offset_mae"] == pytest.approx(0.05)
    assert m["count_abs_error"] == 0.0
    assert m["mean_iou"] > 0.8


def test_event_metrics_counts_false_alarm_and_miss():
    m = event_metrics([(1.0, 2.0)], [(1.1, 2.1), (4.0, 5.0)])
    assert (m["tp"], m["fp"], m["fn"]) == (1.0, 1.0, 0.0)
    assert m["precision"] == pytest.approx(0.5)
    assert m["recall"] == pytest.approx(1.0)
    assert m["count_abs_error"] == 1.0
    empty = event_metrics([], [(1.0, 2.0)])
    assert empty["f1"] == 0.0 and empty["fp"] == 1.0


def test_event_metrics_from_arrays_macro_micro_and_valid():
    fps = 10.0
    probs = np.zeros((2, 100, 2), dtype=np.float32)
    targets = np.zeros((2, 100, 2), dtype=np.uint8)
    targets[0, 20:40, 0] = 1
    targets[1, 50:60, 1] = 1
    probs[:, :, :] = targets * 0.8 + 0.1
    out = event_metrics_from_arrays(
        probs, targets, np.ones((2, 2)), fps, ["dog", "car"], median_width=1
    )
    assert out["event_f1_macro"] == pytest.approx(1.0)
    assert out["event_f1_micro"] == pytest.approx(1.0)
    assert out["onset_mae"] == pytest.approx(0.0)
    assert out["count_mae"] == pytest.approx(0.0)
    assert out["n_pairs"] == 4

    skipped = event_metrics_from_arrays(
        probs,
        targets,
        np.array([[0, 1], [1, 1]]),
        fps,
        ["dog", "car"],
        median_width=1,
    )
    assert skipped["n_pairs"] == 3

    empty = event_metrics_from_arrays(
        np.zeros((1, 10, 1)), np.zeros((1, 10, 1)), None, fps, ["dog"]
    )
    assert np.isnan(empty["event_f1_micro"])
    assert np.isnan(empty["event_f1_macro"])


def test_ece_is_zero_for_calibrated_half():
    probs = np.array([0.5, 0.5, 0.5, 0.5])
    targets = np.array([1, 0, 1, 0])
    out = ece_brier(probs, targets, n_bins=2)
    assert out["ece"] == pytest.approx(0.0)
    assert out["brier"] == pytest.approx(0.25)


def test_ece_detects_overconfidence():
    probs = np.array([0.99, 0.99, 0.99, 0.99])
    targets = np.array([1, 0, 0, 0])
    assert ece_brier(probs, targets, n_bins=1)["ece"] > 0.7


def test_present_absent_auc_and_abs_fpr():
    pos, neg = [0.9, 0.8, 0.7], [0.1, 0.2, 0.3]
    assert present_absent_auc(pos, neg) == 1.0
    out = abs_fpr_at_tpr(pos, neg, tpr=0.95)
    assert out["abs_fpr"] == 0.0


def test_threshold_transfer_gap_when_scales_differ():
    rng = np.random.default_rng(0)
    per_query = {}
    for i, scale in enumerate([0.2, 0.8]):
        y = rng.integers(0, 2, size=200).astype(float)
        p = np.clip(scale * y + 0.1 * rng.normal(size=200), 0.0, 1.0)
        per_query[f"q{i}"] = (p, y)
    out = threshold_transfer(per_query, grid=np.linspace(0, 1, 51))
    assert out["oracle_f1"] >= out["global_f1"] - 1e-9
    assert (
        out["global_threshold"] != out["per_query"]["q0"]["threshold"]
        or out["gap"] >= 0
    )


@pytest.mark.skipif(not psds_available(), reason="sed_scores_eval not installed")
def test_psds_perfect_detection_is_one():
    t = np.arange(101) * 0.1
    probs = np.zeros((100, 1))
    probs[20:40, 0] = 0.99
    probs[(t[:-1] < 2.0) | (t[:-1] >= 4.0), 0] = 0.01
    scores = {"clip": score_dataframe(probs, t, ["dog"])}
    gt = {"clip": [(2.0, 4.0, "dog")]}
    from src.metrics import psds

    value = psds(scores, gt, {"clip": 10.0}, cttc_threshold=None)
    assert value == pytest.approx(1.0, abs=1e-6)


@pytest.mark.skipif(not psds_available(), reason="sed_scores_eval not installed")
def test_psds_includes_empty_clips_and_rejects_partial_annotations():
    from src.metrics import psds1_from_targets

    targets = np.zeros((2, 100, 1))
    targets[0, 20:40, 0] = 1
    probs = targets * 0.8 + 0.1
    perfect = psds1_from_targets(probs, targets, np.ones((2, 1)), 10, ["dog"])
    assert psds1_from_targets(probs, targets, None, 10, ["dog"]) == pytest.approx(
        perfect
    )
    probs[1, 20:40, 0] = 0.99
    false_alarm = psds1_from_targets(probs, targets, np.ones((2, 1)), 10, ["dog"])
    assert false_alarm < perfect
    with pytest.raises(ValueError, match="all scored"):
        psds1_from_targets(probs, targets, np.array([[1], [0]]), 10, ["dog"])


@pytest.mark.skipif(not psds_available(), reason="sed_scores_eval not installed")
def test_psds_full_reports_macro_and_alpha_st():
    targets = np.zeros((2, 100, 2))
    targets[0, 20:40, 0] = 1
    targets[1, 50:70, 1] = 1
    probs = targets * 0.8 + 0.1
    full = psds_from_targets_full(probs, targets, None, 10, ["dog", "cat"])
    assert set(full) == {"psds", "psds_macro", "per_class"}
    assert full["psds"] == pytest.approx(1.0, abs=1e-6)
    assert full["psds_macro"] == pytest.approx(1.0, abs=1e-6)
    assert set(full["per_class"]) == {"dog", "cat"}
    alt = psds_from_targets_full(probs, targets, None, 10, ["dog", "cat"], alpha_st=1.0)
    assert np.isfinite(alt["psds"])


@pytest.mark.skipif(not psds_available(), reason="sed_scores_eval not installed")
def test_class_batched_psds_retains_false_alarms_on_reference_free_clips():
    targets = np.zeros((3, 100, 2))
    targets[0, 20:40, 0] = 1
    targets[1, 50:70, 1] = 1
    probs = targets * 0.8 + 0.1
    probs[2, 20:40, 0] = 0.99
    args = (probs, targets, None, 10, ["dog", "cat"])
    full = psds_from_targets_full(*args)
    batched = psds_from_targets_full(*args, class_batch_size=1)
    assert batched == full


@pytest.mark.skipif(not psds_available(), reason="sed_scores_eval not installed")
def test_psds_lengths_trim_padded_longform():
    from src.metrics import psds, psds1_from_targets

    # Two clips with different lengths, zero-padded to a common width.
    lengths = np.array([100, 60])
    targets = np.zeros((2, 100, 1))
    targets[0, 20:40, 0] = 1
    targets[1, 10:30, 0] = 1
    probs = targets * 0.8 + 0.05
    padded = psds1_from_targets(
        probs, targets, np.ones((2, 1)), 10, ["dog"], lengths=lengths
    )

    scores, gt = {}, {}
    for i, n in enumerate(lengths):
        t = np.arange(n + 1, dtype=np.float64) / 10
        scores[f"clip{i}"] = score_dataframe(probs[i, :n], t, ["dog"])
        gt[f"clip{i}"] = [(2.0, 4.0, "dog")] if i == 0 else [(1.0, 3.0, "dog")]
    reference = psds(scores, gt, {"clip0": 10.0, "clip1": 6.0}, cttc_threshold=None)
    assert padded == pytest.approx(reference, abs=1e-6)

    with pytest.raises(ValueError, match="lengths must be one value"):
        psds1_from_targets(
            probs, targets, np.ones((2, 1)), 10, ["dog"], lengths=np.array([100, 101])
        )


def test_event_macro_scope_excludes_detection_only_classes():
    from src.metrics import event_metrics_from_arrays

    probs = np.zeros((1, 20, 2), dtype=np.float32)
    targets = np.zeros((1, 20, 2), dtype=np.float32)
    targets[0, 4:8, 0] = 1.0
    probs[0, 4:8, 0] = 0.9
    probs[0, 12:16, 1] = 0.9  # detection-only class, no reference
    valid = np.ones((1, 2), dtype=np.float32)
    ref = event_metrics_from_arrays(
        probs,
        targets,
        valid=valid,
        fps=25.0,
        classes=["a", "b"],
        threshold=0.5,
        median_width=1,
        macro_scope="ref",
    )
    both = event_metrics_from_arrays(
        probs,
        targets,
        valid=valid,
        fps=25.0,
        classes=["a", "b"],
        threshold=0.5,
        median_width=1,
        macro_scope="ref_or_est",
    )
    assert ref["event_f1_macro"] == pytest.approx(1.0)
    assert both["event_f1_macro"] < ref["event_f1_macro"]


def test_collar_exact_boundary_is_compared_in_frames():
    from src.metrics import event_f1

    ref = [(0.0, 1.0)]
    at_collar = event_f1(ref, [(0.2, 1.2)], fps=25.0)
    one_frame_over = event_f1(ref, [(0.24, 1.24)], fps=25.0)
    assert at_collar["f1"] == pytest.approx(1.0)
    assert one_frame_over["f1"] == 0.0
