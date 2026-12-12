"""Verify and materialize the unified closed-set bank for combined training.

Every source label must map to a label in the AudioSet-Strong bank. The script
writes a provenance `label_map.json`, copies the bank's `queries.npz` and
`ontology.json`, and appends any missing source labels as extras (normally none
for DESED/UrbanSED/RealDESED).

    uv run python scripts/data/build_combined_bank.py \
        --bank data/cache/closedset_bank/v1 \
        --out data/cache/combined_bank/v1
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.data.cache_clip_dataset import LABEL_MAPS  # noqa: E402
from scripts.data.cache_longform_dataset import REALDESED_MAP  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bank", type=Path, default=Path("data/cache/closedset_bank/v1"))
    p.add_argument("--out", type=Path, default=Path("data/cache/combined_bank/v1"))
    args = p.parse_args()

    with np.load(args.bank / "queries.npz", allow_pickle=False) as z:
        labels = [str(x) for x in z["labels"]]
        text = z["text"]
        corpus = [str(x) for x in z["corpus"]]
        kind = [str(x) for x in z["kind"]]
    label_set = set(labels)

    maps = {name: dict(m) for name, m in LABEL_MAPS.items() if m}
    maps["realdesed"] = dict(REALDESED_MAP)
    missing = sorted(
        {target for m in maps.values() for target in m.values() if target not in label_set}
    )
    if missing:
        labels.extend(missing)
        text = np.zeros((len(labels), 0), dtype=np.float32)
        corpus = corpus + ["audioset"] * len(missing)
        kind = kind + ["class"] * len(missing)

    args.out.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.out / "queries.npz",
        labels=np.array(labels),
        text=text,
        corpus=np.array(corpus),
        kind=np.array(kind),
    )
    for name in ("ontology.json",):
        if (args.bank / name).exists():
            shutil.copy2(args.bank / name, args.out / name)
    (args.out / "label_map.json").write_text(json.dumps(maps, indent=2) + "\n")
    manifest = {
        "labels": len(labels),
        "extras_added": missing,
        "sources": {name: len(m) for name, m in maps.items()},
        "bank": str(args.bank),
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
