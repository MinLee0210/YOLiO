"""Evaluate a checkpoint on a cached split and save frame scores.

    uv run python scripts/training/evaluate.py --ckpt best.pt --cache_dir <cache> \
        --split val --scores results/<run>/val_scores.npz [--psds]
"""

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.data import CachedFeatureDataset, FullVocabCollator, load_query_bank
from src.pipelines.eval import evaluate, format_report
from src.pipelines.infer import check_labels, load_model
from src.utils.io_utils import read_label_list
from src.utils.model_utils import detect_device


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--efficientsed-repo", type=Path)
    parser.add_argument("--cache_dir", type=Path, required=True)
    parser.add_argument("--split", type=str, default="val")
    parser.add_argument("--labels_file", type=Path, default=None)
    parser.add_argument("--clip_seconds", type=float, default=10.0)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--device", choices=("auto", "cpu"), default="auto")
    parser.add_argument("--compact-storage", action="store_true")
    parser.add_argument("--json", type=Path, default=None)
    parser.add_argument("--scores", type=Path, default=None)
    parser.add_argument(
        "--psds", action="store_true", help="also compute PSDS1 (memory-heavy)"
    )
    parser.add_argument(
        "--max_clips", type=int, default=0, help="PSDS clip limit (0 = all clips)"
    )
    parser.add_argument(
        "--psds_class_batch_size",
        type=int,
        default=0,
        help="evaluate unpenalized PSDS one block of classes at a time to limit memory",
    )
    parser.add_argument(
        "--psds_alpha_st",
        type=float,
        default=0.0,
        help="PSDS1 class-variance penalty: 0 for AudioSet-Strong, 1 (DCASE) for target sets",
    )
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--median_width", type=int, default=9)
    parser.add_argument("--eval_max_clips", type=int, default=0)
    parser.add_argument("--event_max_clips", type=int, default=0)
    parser.add_argument(
        "--ancestor_aug",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="count an annotated child as a positive for its hypernyms "
        "(default: what the checkpoint's training validation used)",
    )
    args = parser.parse_args()
    if args.split == "test" and (
        args.max_clips or args.eval_max_clips or args.event_max_clips
    ):
        parser.error("the test split must be evaluated in full")

    device = torch.device("cpu") if args.device == "cpu" else detect_device()
    bank = load_query_bank(args.cache_dir)
    if args.efficientsed_repo:
        from src.pipelines.efficientsed_baseline import EfficientSEDStrongHead

        model = EfficientSEDStrongHead(
            args.efficientsed_repo, args.ckpt, bank.labels
        ).to(device)
        cfg = model.cfg
        model.train_ancestor_aug = False
    else:
        model, cfg, ckpt_labels = load_model(args.ckpt, device)
        check_labels(ckpt_labels, bank.labels, cfg.learned_queries)
    if args.ancestor_aug is None:
        args.ancestor_aug = model.train_ancestor_aug
        if args.ancestor_aug is None:
            parser.error(
                "checkpoint does not record ancestor_aug; specify --ancestor_aug or --no-ancestor_aug"
            )
    print(f"ancestor_aug: {args.ancestor_aug}")
    ds = CachedFeatureDataset(
        args.cache_dir / args.split, bank, cfg.out_fps, args.clip_seconds
    )
    if args.labels_file:
        vocab = [bank.index[n] for n in read_label_list(args.labels_file)]
    else:
        vocab = ds.labels_present()
    if args.efficientsed_repo:
        model.selected_outputs(torch.as_tensor(vocab, dtype=torch.long, device=device))
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        collate_fn=FullVocabCollator(bank, vocab, ancestor_aug=args.ancestor_aug),
    )
    result = evaluate(
        model,
        loader,
        device,
        bank.text.to(device),
        save_json_path=args.json,
        save_scores=args.scores,
        labels=bank.labels,
        classes=[bank.labels[i] for i in loader.collate_fn.query_ids.tolist()],
        fps=cfg.out_fps,
        psds_max_clips=args.max_clips if args.psds else None,
        psds_class_batch_size=args.psds_class_batch_size,
        eval_max_clips=args.eval_max_clips,
        event_max_clips=args.event_max_clips,
        event_threshold=args.threshold,
        event_median_width=args.median_width,
        compact_storage=args.compact_storage,
        psds_alpha_st=args.psds_alpha_st,
    )
    print(format_report(result, bank.labels))


if __name__ == "__main__":
    main()
