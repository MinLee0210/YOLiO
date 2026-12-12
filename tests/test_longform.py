import numpy as np
import pytest
import torch

from src.config import YOLIOConfig
from src.modules.model import YOLIO
from src.pipelines.longform import (
    chunk_feature_sequence,
    predict_feature_sequence,
    stitch_probabilities,
    triangular_weights,
    window_starts,
)


def test_window_starts_cover_tail_without_short_window():
    assert window_starts(100, 250, 125) == [0]
    assert window_starts(1000, 250, 125) == [0, 125, 250, 375, 500, 625, 750]
    assert window_starts(300, 250, 125) == [0, 50]


def test_triangular_weights_ramp():
    assert triangular_weights(1, 0.3).tolist() == pytest.approx([1.0])
    assert triangular_weights(3, 0.3).tolist() == pytest.approx([0.3, 1.0, 0.3])
    assert triangular_weights(5, 0.3).tolist() == pytest.approx(
        [0.3, 0.65, 1.0, 0.65, 0.3]
    )
    with pytest.raises(ValueError):
        triangular_weights(3, 0.0)


def test_stitch_overlap_uses_triangular_average():
    w1 = np.full((3, 1), 0.2)
    w2 = np.full((3, 1), 0.8)
    out = stitch_probabilities([w1, w2], [0, 2], 4)
    assert out[:, 0].tolist() == pytest.approx([0.2, 0.2, 0.5, 0.8])


def test_stitch_leaves_uncovered_frames_at_zero():
    out = stitch_probabilities([np.ones((2, 2))], [0], 4)
    assert out[:2].tolist() == [[1.0, 1.0], [1.0, 1.0]]
    assert out[2:].tolist() == [[0.0, 0.0], [0.0, 0.0]]


def test_chunk_feature_sequence_shapes():
    features = np.arange(600 * 4, dtype=np.float32).reshape(600, 4)
    windows, starts = chunk_feature_sequence(features, 250, 125)
    assert starts == [0, 125, 250, 350]
    assert [w.shape for w in windows] == [(250, 4), (250, 4), (250, 4), (250, 4)]


def test_predict_feature_sequence_runs_end_to_end():
    cfg = YOLIOConfig(
        feat_dim=8,
        d_model=16,
        embed_dim=16,
        learned_queries=3,
        neck="bigru",
        neck_layers=1,
        dropout=0.0,
    )
    model = YOLIO(cfg).eval()
    queries = model.compile_vocabulary(query_ids=torch.arange(3))
    features = np.random.default_rng(0).normal(size=(600, 8)).astype(np.float32)
    out = predict_feature_sequence(model, features, queries, 250, 125)
    assert out["presence"].shape == (600, 3)
    assert out["total_frames"] == 600
    assert np.isfinite(out["presence"]).all()


def test_eval_longform_returns_psds_and_event_panel():
    from src.pipelines.longform import eval_longform

    cfg = YOLIOConfig(
        feat_dim=8,
        d_model=16,
        embed_dim=16,
        learned_queries=2,
        neck="bigru",
        neck_layers=1,
        dropout=0.0,
    )
    model = YOLIO(cfg).eval()
    queries = model.compile_vocabulary(query_ids=torch.arange(2))
    rng = np.random.default_rng(0)
    recordings = []
    for k in range(2):
        features = rng.normal(size=(600, 8)).astype(np.float32)
        windows, starts = chunk_feature_sequence(features, 250, 125)
        targets = np.zeros((600, 2), dtype=np.uint8)
        targets[100:150, 0] = 1
        recordings.append(
            {
                "clip": f"clip{k}",
                "windows": windows,
                "starts": starts,
                "targets": targets,
            }
        )
    out = eval_longform(model, recordings, queries, ["a", "b"])
    assert np.isfinite(out["psds1"])
    assert np.isfinite(out["psds1_macro"])
    assert np.isfinite(out["event_f1_macro"])
    assert out["n_pairs"] == 4
