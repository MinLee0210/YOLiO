"""The fast batch assembly must give the labels the plain definition gives."""

import numpy as np
import pytest
import torch

from src.data import (
    CachedFeatureDataset,
    FullVocabCollator,
    QueryBank,
    ResidentLoader,
)


def _bank(n: int, seed: int) -> QueryBank:
    g = torch.Generator().manual_seed(seed)
    # A random forest: each class may hang under an earlier one.
    parent = [
        int(torch.randint(0, i, (1,), generator=g)) if i and i % 3 else None
        for i in range(n)
    ]
    descendants = {i: set() for i in range(n)}
    related = torch.zeros(n, n, dtype=torch.bool)
    for child in range(n):
        up = parent[child]
        while up is not None:
            descendants[up].add(child)
            related[child, up] = related[up, child] = True
            up = parent[up]
    return QueryBank(
        labels=[f"c{i}" for i in range(n)],
        text=torch.zeros(n, 4),
        corpus=["audioset"] * n,
        kind=["class" if i % 7 else "prompt" for i in range(n)],
        ancestors={
            c: {p for p in range(n) if c in descendants[p]} for c in range(n)
        },
        descendants=descendants,
        related=related,
    )


def _items(n_items: int, n_frames: int, n_classes: int, seed: int):
    g = torch.Generator().manual_seed(seed)
    return [
        {
            "clip": f"clip{b}",
            "features": torch.zeros(n_frames, 4),
            "targets": (torch.rand(n_frames, n_classes, generator=g) < 0.03).to(
                torch.uint8
            ),
            "corpus": "audioset",
        }
        for b in range(n_items)
    ]


def _expected(items, vocab, bank):
    full = torch.stack([it["targets"] for it in items]) > 0
    out = full[:, :, vocab].float()
    for v, q in enumerate(vocab):
        if bank.is_class(q):
            for d in bank.descendants[q]:
                out[:, :, v] = torch.maximum(out[:, :, v], full[:, :, d].float())
    return out


def test_targets_match_definition_for_full_and_partial_vocabularies():
    n = 40
    for seed in range(5):
        bank = _bank(n, seed)
        items = _items(6, 25, n, seed)
        for vocab in (list(range(n)), list(range(0, n, 3)), [n - 1, 0, 5]):
            batch = FullVocabCollator(bank, vocab, ancestor_aug=True)(items)
            ids = sorted(vocab)
            assert torch.equal(batch["targets"], _expected(items, ids, bank))


def test_targets_without_ancestors_are_the_annotations():
    bank = _bank(20, 0)
    items = _items(3, 10, 20, 0)
    batch = FullVocabCollator(bank, range(20))(items)
    assert torch.equal(
        batch["targets"], torch.stack([it["targets"] for it in items]).float()
    )


def _write_cache(root, n_classes: int, lengths: list[int]):
    bank = _bank(n_classes, 1)
    split = root / "train"
    (split / "features").mkdir(parents=True)
    g = torch.Generator().manual_seed(3)
    rows = ["clip\tonset\toffset\tlabel"]
    for i, t in enumerate(lengths):
        feats = torch.randn(t, 8, generator=g).half().numpy()
        np.save(split / "features" / f"clip{i:02d}.npy", feats)
        for _ in range(i % 4):  # every fourth clip has no events
            on = float(torch.rand(1, generator=g)) * 8
            label = int(torch.randint(0, n_classes, (1,), generator=g))
            rows.append(f"clip{i:02d}\t{on:.3f}\t{on + 1.3:.3f}\tc{label}")
    (split / "events.tsv").write_text("\n".join(rows) + "\n")
    return bank, CachedFeatureDataset(split, bank, out_fps=25.0)


@pytest.mark.parametrize("workers", [0, 2])
def test_resident_loader_gives_the_collator_batches(tmp_path, workers):
    n = 30
    bank, ds = _write_cache(tmp_path, n, [250] * 9 + [200, 250, 120])
    collate = FullVocabCollator(bank, range(n), ancestor_aug=True)
    loader = ResidentLoader(
        ds,
        collate,
        4,
        torch.device("cpu"),
        num_workers=workers,
        build_batch_size=5,
    )
    assert len(loader) == 3
    for indices in ([0, 1, 2, 3], [11, 9, 4], [7], [9, 11]):
        want = collate([ds[i] for i in indices])
        got = loader.batch(indices)
        assert got.keys() == want.keys()
        assert got["clips"] == want["clips"]
        for key in want:
            if torch.is_tensor(want[key]):
                assert got[key].dtype == want[key].dtype, key
                assert torch.equal(got[key], want[key]), key
    torch.manual_seed(0)
    seen = [c for batch in loader for c in batch["clips"]]
    assert sorted(seen) == ds.clips


def test_resident_loader_leaves_the_global_rng_alone(tmp_path):
    bank, ds = _write_cache(tmp_path, 6, [250] * 4)
    collate = FullVocabCollator(bank, range(6))
    torch.manual_seed(5)
    before = torch.get_rng_state()
    ResidentLoader(ds, collate, 2, torch.device("cpu"), num_workers=2)
    assert torch.equal(torch.get_rng_state(), before)


def test_resident_loader_refuses_what_it_cannot_reproduce(tmp_path):
    bank, ds = _write_cache(tmp_path, 6, [250] * 4)
    device = torch.device("cpu")
    mixup = FullVocabCollator(bank, range(6), augment={"mixup_prob": 0.5})
    with pytest.raises(ValueError, match="augment"):
        ResidentLoader(ds, mixup, 2, device)
    np.save(
        ds.split_dir / "features" / "clip00.npy",
        np.full((250, 8), 0.1, dtype=np.float32),
    )
    with pytest.raises(ValueError, match="float16"):
        ResidentLoader(ds, FullVocabCollator(bank, range(6)), 2, device)
