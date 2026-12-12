"""Write a small learnable synthetic feature cache for smoke runs."""

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.data import make_synthetic_cache

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=REPO_ROOT / "data/cache/synthetic/v0")
    p.add_argument("--n_train", type=int, default=400)
    p.add_argument("--n_val", type=int, default=100)
    p.add_argument("--n_classes", type=int, default=12)
    p.add_argument("--feat_dim", type=int, default=64)
    p.add_argument("--query_dim", type=int, default=48)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    root = make_synthetic_cache(
        a.out, a.n_train, a.n_val, a.n_classes, a.feat_dim, a.query_dim, seed=a.seed
    )
    print(f"wrote synthetic cache to {root}")
