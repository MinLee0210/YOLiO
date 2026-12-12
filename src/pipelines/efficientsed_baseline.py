"""Evaluate the released EfficientSED classifier on its cached penultimate features."""

import ast
from pathlib import Path

import torch

from scripts.data.efficientsed_features import sha256_file
from scripts.data.prepare_wave2 import ENCODER_SHA256
from src.config import YOLIOConfig

CLASS_FILE_SHA256 = "771adb63768b349171a1668b4b0c2f932f6db1b21e10450c7e9136c0397e076f"
LABEL_ALIASES = {"Blender": "Blender, food processor"}


def source_classes(repo: Path) -> tuple[list[str], list[str]]:
    path = repo / "data_util/audioset_classes.py"
    if sha256_file(path) != CLASS_FILE_SHA256:
        raise ValueError(
            f"{path}: class lists differ from the pinned EfficientSED release"
        )
    names = {}
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign):
            for name in node.targets:
                if isinstance(name, ast.Name) and name.id in (
                    "as_strong_train_classes",
                    "as_strong_eval_classes",
                ):
                    names[name.id] = ast.literal_eval(node.value)
    train = names["as_strong_train_classes"]
    eval_classes = names["as_strong_eval_classes"]
    if len(train) != 447 or len(set(train)) != 447:
        raise ValueError(f"{path}: expected 447 unique upstream output labels")
    common = sorted(set(train) & set(eval_classes))
    if len(common) != 407:
        raise ValueError(f"{path}: expected 407 published evaluation classes")
    return train, common


class EfficientSEDStrongHead(torch.nn.Module):
    def __init__(self, repo: Path, checkpoint: Path, labels: list[str]):
        super().__init__()
        if sha256_file(checkpoint) != ENCODER_SHA256:
            raise ValueError(
                f"{checkpoint}: expected the pinned fmn10+TF:256 checkpoint"
            )
        train, self.published_classes = source_classes(repo)
        raw = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.head = torch.nn.Linear(256, len(train))
        self.head.load_state_dict(
            {
                "weight": raw["net.strong_head.weight"],
                "bias": raw["net.strong_head.bias"],
            }
        )
        self.labels = labels
        lookup = {name: idx for idx, name in enumerate(train)}
        self.register_buffer(
            "output_indices",
            torch.tensor(
                [lookup.get(LABEL_ALIASES.get(name, name), -1) for name in labels],
                dtype=torch.long,
            ),
        )
        self.cfg = YOLIOConfig(
            feat_dim=256, feat_fps=25.0, out_fps=25.0, learned_queries=len(labels)
        )
        self.eval()

    def selected_outputs(self, ids: torch.Tensor) -> torch.Tensor:
        indices = self.output_indices[ids.to(self.output_indices.device)]
        unsupported = indices < 0
        if unsupported.any():
            missing = sorted(
                self.labels[i] for i in ids[unsupported.to(ids.device)].tolist()
            )
            raise ValueError(
                f"EfficientSED has no upstream output for {len(missing)} scored classes: {missing}"
            )
        if len(indices.unique()) != len(indices):
            raise ValueError(
                "more than one scored class maps to the same EfficientSED output"
            )
        return indices

    def vocabulary(self, query_ids, related=None, bank_related=None):
        return self.selected_outputs(query_ids), None

    def forward(
        self,
        features,
        feat_mask=None,
        *,
        query_ids=None,
        queries=None,
        related=None,
        bank_related=None,
    ):
        columns = self.selected_outputs(query_ids) if queries is None else queries
        return {
            "presence": torch.sigmoid(self.head(features)).index_select(-1, columns)
        }
