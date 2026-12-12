"""Inference: one clip's cached features and a vocabulary -> events.

    uv run python -m src.pipelines.infer --ckpt best.pt --cache_dir data/cache/... \\
        --features clip.npy --queries "Dog bark" "Siren"
"""

import argparse
from dataclasses import fields
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from src.config import YOLIOConfig
from src.data import load_query_bank
from src.modules.decode import frames_to_events, proposals_to_events
from src.modules.model import YOLIO
from src.utils.io_utils import save_json
from src.utils.model_utils import detect_device


def config_from_checkpoint(ckpt: dict) -> YOLIOConfig:
    saved = ckpt.get("extra", {}).get("cfg", {})
    known = {f.name for f in fields(YOLIOConfig)}
    return YOLIOConfig(**{k: v for k, v in saved.items() if k in known})


def check_labels(
    ckpt_labels: Optional[Sequence[str]],
    bank_labels: Sequence[str],
    learned_queries: int,
) -> None:
    """Require the cache to address the same learned query rows as the checkpoint."""
    if learned_queries <= 0:
        return
    if ckpt_labels is None or len(ckpt_labels) == 0:
        raise ValueError(
            "learned-query checkpoint has no _labels to verify against the cache bank"
        )
    labels = list(ckpt_labels)
    if len(labels) != learned_queries or len(set(labels)) != len(labels):
        raise ValueError(
            "checkpoint _labels must identify every learned query exactly once"
        )
    if labels != list(bank_labels):
        raise ValueError(
            "learned-query checkpoint _labels differ from the cache bank labels or order"
        )


def load_model(
    ckpt_path: Path, device: torch.device
) -> tuple[YOLIO, YOLIOConfig, list]:
    ckpt_path = Path(ckpt_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"checkpoint not found: {ckpt_path}")
    raw = torch.load(ckpt_path, map_location=str(device), weights_only=False)
    cfg = config_from_checkpoint(raw)
    model = YOLIO(cfg).to(device)
    model.load_state_dict(raw["model"])
    model.eval()
    saved = raw.get("extra", {}).get("cfg", {})
    model.train_ancestor_aug = saved.get("_ancestor_aug")
    return model, cfg, saved.get("_labels", [])


@torch.no_grad()
def detect(
    model: YOLIO,
    features: torch.Tensor,
    queries: torch.Tensor,
    threshold: float = 0.5,
    median_width: int = 1,
    clip_seconds: Optional[float] = None,
    columns: Optional[torch.Tensor] = None,
) -> List[List[tuple]]:
    """features (T_feat, feat_dim); queries (V, E) compiled vocabulary and
    optional `columns` (see `YOLIO.vocabulary`).
    Returns, per query, a list of (onset_s, offset_s, score)."""
    out = model(features.unsqueeze(0), queries=queries, columns=columns)
    fps = model.cfg.out_fps
    key = "proposal_presence" if model.cfg.head == "proposal" else "presence"
    pres = out[key][0].cpu().numpy()  # (T, V)
    if not np.isfinite(pres).all():
        raise ValueError("non-finite presence during inference")
    events = []
    for v in range(pres.shape[1]):
        if model.cfg.head in ("frame", "decoder", "frame_mlp"):
            events.append(frames_to_events(pres[:, v], fps, threshold, median_width))
        else:
            q = out.get("quality_logits") if model.cfg.quality_rank else None
            quality = torch.sigmoid(q[0, :, v]).cpu().numpy() if q is not None else None
            distances = out["dist"][0, :, v].cpu().numpy()
            if not np.isfinite(distances).all() or (
                quality is not None and not np.isfinite(quality).all()
            ):
                raise ValueError(
                    "non-finite proposal distances or quality during inference"
                )
            events.append(
                proposals_to_events(
                    pres[:, v],
                    distances,
                    fps,
                    min_score=threshold,
                    quality=quality,
                    clip_seconds=clip_seconds,
                )
            )
    return events


def infer(
    ckpt_path: Path,
    cache_dir: Path,
    features_path: Path,
    query_names: Sequence[str],
    threshold: float = 0.5,
    median_width: int = 9,
    out_path: Optional[Path] = None,
) -> Dict[str, list]:
    device = detect_device()
    model, cfg, ckpt_labels = load_model(ckpt_path, device)
    bank = load_query_bank(cache_dir)
    check_labels(ckpt_labels, bank.labels, cfg.learned_queries)
    index = bank.index
    missing = [q for q in query_names if q not in index]
    if missing:
        raise ValueError(
            f"queries not in the bank (free text needs the text tower): {missing}"
        )
    ids = torch.as_tensor([index[q] for q in query_names], device=device)
    related = None
    if bank.related is not None and bank.related.numel():
        cpu_ids = ids.cpu()
        related = bank.related[cpu_ids][:, cpu_ids].to(device)
    columns = None
    if cfg.learned_queries > 0:
        full = bank.related
        if full is not None:
            full = full.to(device)
        queries, columns = model.vocabulary(ids, related, full)
    else:
        queries = model.compile_vocabulary(
            text=bank.text.to(device)[ids], related=related
        )
    feats = torch.as_tensor(np.load(features_path).astype(np.float32), device=device)
    events = detect(
        model,
        feats,
        queries,
        threshold=threshold,
        median_width=median_width,
        columns=columns,
    )
    result = {q: [list(e) for e in ev] for q, ev in zip(query_names, events)}
    for q, ev in result.items():
        print(
            f"{q}: {len(ev)} events "
            + " ".join(f"[{a:.2f}-{b:.2f} {s:.2f}]" for a, b, s in ev)
        )
    if out_path is not None:
        save_json(result, out_path)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--cache_dir", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--queries", nargs="+", required=True)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--median_width", type=int, default=9)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    infer(
        args.ckpt,
        args.cache_dir,
        args.features,
        args.queries,
        threshold=args.threshold,
        median_width=args.median_width,
        out_path=args.out,
    )
