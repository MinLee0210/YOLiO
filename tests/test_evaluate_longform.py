import numpy as np
import pytest
import torch

from scripts.training.evaluate_longform import load_recordings
from src.pipelines.longform import eval_longform


class _FakeYOLIO(torch.nn.Module):
    """Minimal scorer with the ``presence`` contract eval_longform reads."""

    def __init__(self, feat_dim: int = 8, n_classes: int = 2):
        super().__init__()
        self.lin = torch.nn.Linear(feat_dim, n_classes)

    def forward(self, x, feat_mask=None, queries=None):
        return {"presence": torch.sigmoid(self.lin(x))}


def test_load_recordings_reads_windows_and_targets(tmp_path):
    split = tmp_path / "test"
    (split / "features").mkdir(parents=True)
    (split / "targets").mkdir()
    (split / "classes.txt").write_text("a\nb\n")
    (split / "windows.tsv").write_text(
        "clip\twindow\tstart_s\tend_s\nclip0\t0\t0.0\t10.0\nclip0\t1\t5.0\t15.0\n"
    )
    np.save(split / "features" / "clip0__w0.npy", np.zeros((250, 256), np.float16))
    np.save(split / "features" / "clip0__w1.npy", np.zeros((250, 256), np.float16))
    np.save(split / "targets" / "clip0.npy", np.zeros((400, 2), np.uint8))
    recordings, classes = load_recordings(tmp_path, "test")
    assert classes == ["a", "b"]
    assert len(recordings) == 1
    assert recordings[0]["clip"] == "clip0"
    assert recordings[0]["starts"] == [0, 125]
    assert recordings[0]["targets"].shape == (400, 2)
    assert recordings[0]["windows"][0].shape == (250, 256)


def test_excluded_classes_remove_target_columns_without_reordering(tmp_path):
    split = tmp_path / "test"
    (split / "features").mkdir(parents=True)
    (split / "targets").mkdir()
    (split / "classes.txt").write_text("z\nunsupported\na\n")
    (split / "windows.tsv").write_text(
        "clip\twindow\tstart_s\tend_s\nclip0\t0\t0.0\t10.0\n"
    )
    targets = np.zeros((250, 3), np.uint8)
    targets[:25, 0] = targets[25:50, 1] = targets[50:75, 2] = 1
    np.save(split / "features" / "clip0__w0.npy", np.zeros((250, 256), np.float16))
    np.save(split / "targets" / "clip0.npy", targets)
    recordings, classes = load_recordings(
        tmp_path, "test", excluded_classes=("unsupported",)
    )
    assert classes == ["z", "a"]
    np.testing.assert_array_equal(recordings[0]["targets"], targets[:, [0, 2]])
    with pytest.raises(ValueError, match="unknown excluded classes"):
        load_recordings(tmp_path, "test", excluded_classes=("typo",))


def test_eval_longform_score_dump_pads_and_records_lengths(tmp_path):
    model = _FakeYOLIO()
    classes = ["a", "b"]
    recordings = []
    for clip, n in (("clip0", 40), ("clip1", 25)):
        targets = np.zeros((n, 2), dtype=np.uint8)
        targets[5:15, 0] = 1
        targets[12:20, 1] = 1
        recordings.append(
            {
                "clip": clip,
                "windows": [np.zeros((n, 8), dtype=np.float32)],
                "starts": [0],
                "targets": targets,
            }
        )
    out_path = tmp_path / "scores.npz"
    out = eval_longform(
        model,
        recordings,
        queries=None,
        classes=classes,
        fps=25.0,
        device=torch.device("cpu"),
        save_scores=out_path,
    )
    assert np.isfinite(out["psds1"])
    with np.load(out_path) as z:
        assert z["scores"].shape == (2, 40, 2)
        assert z["targets"].shape == (2, 40, 2)
        assert z["lengths"].tolist() == [40, 25]
        assert z["fps"] == 25.0
        # The second clip is zero-padded past its true length.
        assert not z["scores"][1, 25:].any()
        assert not z["targets"][1, 25:].any()
