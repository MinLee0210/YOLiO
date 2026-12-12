"""Build the unified closed-set query bank (AS-Strong 407 + task-only labels).

    uv run python scripts/data/build_closedset_bank.py \
        --state state.json --ontology ontology.json \
        --out data/cache/closedset_bank/v1

The bank is the label space for every closed-set cache. It contains the 407
AudioSet-Strong labels plus task-only labels that have no
AudioSet-Strong training annotations (for example DESED's blender and
RealDESED's coffee machine). Learned queries ignore the text array, so the
text field is written with width 0; `learned_queries` must equal the bank size.
"""

import argparse
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

DEFAULT_EXTRAS = (
    "Blender",
    "Coffee machine",
    "Light switch",
    "Window opening or closing",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def ancestor_names(nodes: List[dict], selected: List[str]) -> Dict[str, List[str]]:
    """Map each selected label name to its selected ancestor names."""
    by_id = {node["id"]: node for node in nodes}
    name_by_id = {node["id"]: node["name"] for node in nodes}
    # AudioSet ontology.json stores child_ids; accept parent_ids as well.
    parents: Dict[str, List[str]] = {node["id"]: [] for node in nodes}
    for node in nodes:
        for parent in node.get("parent_ids", []):
            if parent in by_id and parent not in parents[node["id"]]:
                parents[node["id"]].append(parent)
        for child in node.get("child_ids", []):
            if child in by_id and node["id"] not in parents[child]:
                parents[child].append(node["id"])
    selected_set = set(selected)
    out: Dict[str, List[str]] = {}
    for node in nodes:
        if node["name"] not in selected_set:
            continue
        found: List[str] = []
        stack = list(parents[node["id"]])
        seen = set()
        while stack:
            pid = stack.pop()
            if pid in seen:
                continue
            seen.add(pid)
            name = name_by_id.get(pid)
            if name in selected_set:
                found.append(name)
            stack.extend(parents.get(pid, []))
        out[node["name"]] = sorted(set(found))
    return out


def build_bank(
    state: Dict[str, str],
    ontology_nodes: Optional[List[dict]],
    extras: List[str],
    out: Path,
) -> List[str]:
    labels = sorted(state) + [e for e in extras if e not in state]
    seen = set()
    for label in labels:
        if label in seen:
            raise ValueError(f"duplicate label in bank: {label!r}")
        seen.add(label)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(
        out / "queries.npz",
        labels=np.array(labels),
        text=np.zeros((len(labels), 0), dtype=np.float32),
        corpus=np.array(["audioset"] * len(labels)),
        kind=np.array(["class"] * len(labels)),
    )
    if ontology_nodes is not None:
        mapping = ancestor_names(ontology_nodes, labels)
        (out / "ontology.json").write_text(json.dumps(mapping, indent=2) + "\n")
    return labels


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--state", type=Path, required=True, help="JSON object keyed by the AudioSet-Strong label names")
    p.add_argument("--ontology", type=Path, default=None, help="AudioSet ontology.json")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--extras",
        default="|".join(DEFAULT_EXTRAS),
        help="'|'-separated task-only labels appended after the AS-Strong labels",
    )
    args = p.parse_args()
    state = json.loads(args.state.read_text())
    if not isinstance(state, dict):
        raise ValueError("state.json must map label -> common/rare")
    ontology_nodes = (
        json.loads(args.ontology.read_text()) if args.ontology is not None else None
    )
    extras = [x.strip() for x in args.extras.split("|") if x.strip()]
    labels = build_bank(state, ontology_nodes, extras, args.out)
    manifest = {
        "labels": len(labels),
        "as_strong": len(state),
        "extras": [e for e in extras if e not in state],
        "fields": ["labels", "text(width=0, learned queries)", "corpus", "kind"],
        "state_sha256": sha256_file(args.state),
        "ontology_sha256": (
            sha256_file(args.ontology) if args.ontology is not None else None
        ),
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {len(labels)} labels to {args.out}")


if __name__ == "__main__":
    main()
