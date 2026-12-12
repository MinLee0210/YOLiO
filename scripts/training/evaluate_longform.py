"""Evaluate a checkpoint on a long-form feature cache (RealDESED).

    uv run python scripts/training/evaluate_longform.py \
        --ckpt checkpoints/<run>/best.pt \
        --cache_dir data/cache/realdesed/v1 --split test
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import load_query_bank  # noqa: E402
from src.pipelines.infer import check_labels, load_model  # noqa: E402
from src.pipelines.longform import eval_longform  # noqa: E402
from src.utils.io_utils import save_json  # noqa: E402
from src.utils.model_utils import detect_device  # noqa: E402

CACHE_FPS = 25.0


class AveragedModels(torch.nn.Module):
    """Score a window with several checkpoints and average their presence maps."""

    def __init__(self, models):
        super().__init__()
        self.models = torch.nn.ModuleList(models)
        self.cfg = models[0].cfg

    def forward(self, features, feat_mask=None, queries=None, columns=None):
        if len(queries) != len(self.models):
            raise ValueError(
                "long-form ensemble requires one compiled vocabulary per checkpoint"
            )
        if columns is not None and len(columns) != len(self.models):
            raise ValueError(
                "long-form ensemble requires one column selector per checkpoint"
            )
        selectors = [None] * len(self.models) if columns is None else columns
        outs = [
            m(features, feat_mask=feat_mask, queries=q, columns=selector)
            for m, q, selector in zip(self.models, queries, selectors)
        ]
        out = dict(outs[0])
        out["presence"] = torch.stack([o["presence"] for o in outs]).mean(0)
        return out


def compile_queries(model, bank, query_ids):
    """(queries, columns) as `run_batch` builds them for clip evaluation."""
    ids = query_ids.cpu()
    related = None
    if bank.related is not None and bank.related.numel():
        related = bank.related[ids][:, ids].to(query_ids.device)
    if model.cfg.learned_queries > 0:
        full = bank.related
        if full is not None:
            full = full.to(query_ids.device) if full.numel() else None
        return model.vocabulary(query_ids, related, full)
    text = bank.text[ids].to(query_ids.device)
    with torch.no_grad():
        return model.compile_vocabulary(text=text, related=related), None


def load_recordings(
    cache_dir: Path, split: str, limit: int = 0, excluded_classes: tuple[str, ...] = ()
):
    """Read the windows/targets written by cache_longform_dataset.py."""
    split_dir = cache_dir / split
    cache_classes = [
        line.strip()
        for line in (split_dir / "classes.txt").read_text().splitlines()
        if line.strip()
    ]
    excluded = set(excluded_classes)
    unknown = excluded - set(cache_classes)
    if len(excluded) != len(excluded_classes) or unknown:
        raise ValueError(
            f"{split_dir}: duplicate or unknown excluded classes: {excluded_classes}"
        )
    columns = [i for i, name in enumerate(cache_classes) if name not in excluded]
    if not columns or len(set(cache_classes)) != len(cache_classes):
        raise ValueError(f"{split_dir}: expected a nonempty, unique scoring vocabulary")
    classes = [cache_classes[i] for i in columns]
    grouped: dict[str, list[tuple[int, float]]] = {}
    with open(split_dir / "windows.tsv", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            grouped.setdefault(row["clip"], []).append(
                (int(row["window"]), float(row["start_s"]))
            )
    recordings = []
    for clip in sorted(grouped):
        windows = [
            np.load(split_dir / "features" / f"{clip}__w{k}.npy").astype(np.float32)
            for k, _ in grouped[clip]
        ]
        starts = [int(round(start_s * CACHE_FPS)) for _, start_s in grouped[clip]]
        targets = np.load(split_dir / "targets" / f"{clip}.npy")
        if (
            targets.ndim != 2
            or targets.shape[1] != len(cache_classes)
            or not ((targets == 0) | (targets == 1)).all()
        ):
            raise ValueError(f"{split_dir}: invalid target array for {clip}")
        recordings.append(
            {
                "clip": clip,
                "windows": windows,
                "starts": starts,
                "targets": targets[:, columns] if excluded else targets,
            }
        )
        if limit and len(recordings) >= limit:
            break
    return recordings, classes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", type=Path, nargs="+", required=True)
    p.add_argument("--efficientsed-repo", type=Path)
    p.add_argument("--device", choices=("auto", "cpu"), default="auto")
    p.add_argument("--cache_dir", type=Path, required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--median_width", type=int, default=9)
    p.add_argument("--alpha_st", type=float, default=0.0)
    p.add_argument("--exclude-class", action="append", default=[])
    p.add_argument("--out", type=Path, default=None)
    p.add_argument(
        "--scores",
        type=Path,
        default=None,
        help="write the padded score dump tooling",
    )
    args = p.parse_args()
    if args.split == "test" and args.limit:
        p.error("the test split must be evaluated in full")

    device = torch.device("cpu") if args.device == "cpu" else detect_device()
    models = []
    bank = load_query_bank(args.cache_dir)
    if args.efficientsed_repo and len(args.ckpt) != 1:
        p.error("EfficientSED baseline requires one encoder checkpoint")
    for path in args.ckpt:
        if args.efficientsed_repo:
            from src.pipelines.efficientsed_baseline import EfficientSEDStrongHead

            model = EfficientSEDStrongHead(
                args.efficientsed_repo, path, bank.labels
            ).to(device)
            cfg = model.cfg
        else:
            model, cfg, ckpt_labels = load_model(path, device)
            check_labels(ckpt_labels, bank.labels, cfg.learned_queries)
        if cfg.feat_fps != CACHE_FPS or cfg.out_fps != CACHE_FPS:
            raise ValueError(
                f"long-form cache requires feature and output fps to both be {CACHE_FPS:g}"
            )
        if models and (cfg.backbone, cfg.feat_dim) != (
            models[0].cfg.backbone,
            models[0].cfg.feat_dim,
        ):
            raise ValueError(
                "long-form ensemble checkpoints require the same feature encoder and dimension"
            )
        models.append(model)
    model = models[0] if len(models) == 1 else AveragedModels(models).to(device)
    recordings, classes = load_recordings(
        args.cache_dir, args.split, args.limit, tuple(args.exclude_class)
    )
    missing = [c for c in classes if c not in bank.index]
    if missing:
        raise ValueError(f"cache classes not in bank: {missing}")
    query_ids = torch.as_tensor([bank.index[c] for c in classes], device=device)
    compiled = [compile_queries(m, bank, query_ids) for m in models]
    if len(models) > 1:
        queries, columns = zip(*compiled)
    else:
        queries, columns = compiled[0]
    out = eval_longform(
        model,
        recordings,
        queries,
        classes,
        fps=CACHE_FPS,
        threshold=args.threshold,
        median_width=args.median_width,
        psds_kwargs={"alpha_st": args.alpha_st},
        device=device,
        save_scores=args.scores,
        columns=columns,
    )
    print(
        f"{args.split}: PSDS1={out['psds1'] * 100:.2f}  "
        f"PSDS1-M={out['psds1_macro'] * 100:.2f}  "
        f"event-F1={out['event_f1_macro'] * 100:.2f}  "
        f"clips={len(recordings)}  classes={len(classes)}"
    )
    if args.out is not None:
        if args.exclude_class:
            out["evaluation_scope"] = {
                "scored_class_count": len(classes),
                "scored_classes": classes,
                "excluded_classes": sorted(args.exclude_class),
            }
        save_json(out, args.out)


if __name__ == "__main__":
    main()
