"""Cached frozen-encoder features, strong labels and the query bank.

    <cache_dir>/
      queries.npz            labels (C,), text (C, query_dim), corpus/kind [optional]
      ontology.json          {label: [ancestor labels]}                  [optional]
      <split>/
        features/<clip>.npy  (T_feat, feat_dim) at feat_fps
        events.tsv           clip \t onset_s \t offset_s \t label
        clips.tsv            clip \t corpus \t labels \t source   [optional]

`clips.tsv` labels are "|"-separated clip-level labels for untimed corpora;
those clips get an all-zero `frame_valid` row (B, T). `valid` (B, V) masks
corpus-scoped negatives, ontology conflicts and classes a partially annotated
source does not label; `frame_valid` masks frame supervision (caption-only clips
and, after `align_frame_valid`, padding). `source` is the dataset a clip came
from (`audioset`, `desed_synth`, `urbansed`, `realdesed`), used for sampling
weights and `source_coverage`; `corpus` remains the query-bank scope.
"""

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import BatchSampler, DataLoader, Dataset, RandomSampler

DEFAULT_CORPUS = "default"

AUDIO_EXTENSIONS = {".wav", ".flac", ".ogg", ".mp3", ".m4a"}


def prepare_backgrounds(
    sources: Sequence[str | Path],
    out: str | Path,
    duration: float = 10.0,
    sample_rate: int = 16000,
    limit_per_source: int = 200,
    mode: str = "random",
    seed: int = 0,
) -> List[Path]:
    """Normalize background-noise recordings into a flat 16 kHz training bank.

    Walks each source (file or directory), resamples to ``sample_rate`` and
    writes ``duration``-second PCM16 wavs plus a manifest. The output directory
    is directly usable as the background bank of a synthetic mixture.

    Optional dependencies: ``librosa`` and ``soundfile`` (``uv sync --extra
    audio``).
    """
    import librosa
    import random
    import soundfile as sf

    if duration <= 0 or sample_rate <= 0:
        raise ValueError("duration and sample_rate must be > 0")
    if mode not in ("first", "random"):
        raise ValueError(f"mode must be 'first' or 'random', got {mode!r}")

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    samples = int(round(duration * sample_rate))
    rows: List[tuple[str, str]] = []
    written_paths: List[Path] = []

    for source_index, source in enumerate(sources):
        source = Path(source)
        files = (
            [source]
            if source.is_file()
            else [
                p
                for p in sorted(source.rglob("*"))
                if p.suffix.lower() in AUDIO_EXTENSIONS and not p.name.startswith(".")
            ]
        )
        written = 0
        for path in files:
            if written >= limit_per_source:
                break
            try:
                audio, _ = librosa.load(str(path), sr=sample_rate, mono=True)
            except Exception as e:  # noqa: BLE001 - name the file, then stop
                raise RuntimeError(f"unreadable background source: {path}") from e
            if audio.size == 0:
                continue
            if len(audio) >= samples:
                if mode == "first":
                    audio = audio[:samples]
                else:
                    start = rng.randint(0, len(audio) - samples)
                    audio = audio[start : start + samples]
            else:
                reps = int(np.ceil(samples / max(len(audio), 1)))
                audio = np.tile(audio, reps)[:samples]
            name = f"s{source_index:02d}_{source.stem or 'bg'}_{written:05d}.wav"
            dest = out / name
            sf.write(dest, audio.astype(np.float32), sample_rate, subtype="PCM_16")
            rows.append((name, str(path)))
            written_paths.append(dest)
            written += 1
        print(f"{source}: {written} clips", flush=True)

    with open(out / "manifest.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["clip", "source"])
        writer.writerows(rows)
    (out / "manifest.json").write_text(
        json.dumps(
            {
                "clips": len(rows),
                "duration": duration,
                "sample_rate": sample_rate,
                "sources": [str(s) for s in sources],
                "seed": seed,
                "mode": mode,
            },
            indent=2,
        )
        + "\n"
    )
    return written_paths

def event_frames(
    onset: float, offset: float, fps: float, n_frames: int
) -> tuple[int, int]:
    """[start, end) frames touched by an event.

    The 1e-6 frame tolerance keeps float error from adding a frame on exact
    boundaries (2.2 s * 25 = 55.000000000000007).
    """
    start = max(0, int(np.floor(onset * fps + 1e-6)))
    end = min(n_frames, int(np.ceil(offset * fps - 1e-6)))
    return start, end


def _randint(high: int) -> int:
    if high <= 0:
        return 0
    return int(torch.randint(-high, high + 1, (1,)).item())


def apply_feature_augment(
    features: torch.Tensor, targets: torch.Tensor, cfg: Optional[dict]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Time shift, time masking, feature dropout and noise on cached features.

    features (T, D), targets (T, C). Targets move with the time shift but are
    never masked: masking is an input-only regularizer (SpecAugment style).
    """
    if not cfg:
        return features, targets
    if int(cfg.get("time_shift", 0)) and features.shape[0] != targets.shape[0]:
        # One frame offset is applied to both; different grids would misalign.
        raise ValueError(
            f"time_shift needs equal feature and label frame counts, got "
            f"{features.shape[0]} and {targets.shape[0]}"
        )
    features = features.clone()
    targets = targets.clone()
    shift = _randint(int(cfg.get("time_shift", 0)))
    if shift:
        f = torch.zeros_like(features)
        t = torch.zeros_like(targets)
        if shift > 0:
            f[shift:] = features[:-shift]
            t[shift:] = targets[:-shift]
        else:
            f[:shift] = features[-shift:]
            t[:shift] = targets[-shift:]
        features, targets = f, t

    mask_max = int(cfg.get("time_mask", 0))
    if mask_max and torch.rand(1).item() < float(cfg.get("time_mask_prob", 0.5)):
        width = int(torch.randint(1, mask_max + 1, (1,)).item())
        start = int(torch.randint(0, max(1, features.shape[0] - width + 1), (1,)).item())
        features[start : start + width] = 0.0

    dropout = float(cfg.get("feature_dropout", 0.0))
    if dropout > 0:
        keep = (torch.rand(features.shape[-1]) >= dropout).to(features.dtype)
        features = features * keep

    noise = float(cfg.get("noise_std", 0.0))
    if noise > 0:
        features = features + noise * torch.randn_like(features)
    return features, targets


def mixup_batch(
    features: torch.Tensor,
    targets: torch.Tensor,
    clip_targets: torch.Tensor,
    valid: torch.Tensor,
    frame_valid: torch.Tensor,
    cfg: Optional[dict],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mixed-sample augmentation: convex feature mix, union of labels."""
    if not cfg or torch.rand(1).item() >= float(cfg.get("mixup_prob", 0.0)):
        return features, targets, clip_targets, valid, frame_valid
    alpha = float(cfg.get("mixup_alpha", 0.4))
    lam = float(torch.distributions.Beta(alpha, alpha).sample())
    perm = torch.randperm(features.shape[0], device=features.device)
    features = lam * features + (1.0 - lam) * features[perm]
    targets = torch.maximum(targets, targets[perm])
    clip_targets = torch.maximum(clip_targets, clip_targets[perm])
    valid = torch.minimum(valid, valid[perm])
    frame_valid = torch.minimum(frame_valid, frame_valid[perm])
    return features, targets, clip_targets, valid, frame_valid


# --- query bank ---------------------------------------------------------------


@dataclass
class QueryBank:
    labels: List[str]
    text: torch.Tensor  # (C, query_dim)
    corpus: List[str]
    ancestors: Dict[int, set]  # label idx -> ancestor label idxs
    kind: Optional[List[str]] = None  # "class" | "caption"; None = all class
    descendants: Dict[int, set] = field(default_factory=dict)
    related: Optional[torch.Tensor] = None  # (C, C) bool, symmetric
    corpus_ids: Optional[torch.Tensor] = None  # (C,) long

    @property
    def index(self) -> Dict[str, int]:
        return {name: i for i, name in enumerate(self.labels)}

    def related_pair(self, i: int, j: int) -> bool:
        return j in self.ancestors.get(i, ()) or i in self.ancestors.get(j, ())

    def is_class(self, i: int) -> bool:
        return self.kind is None or self.kind[i] == "class"


def load_query_bank(cache_dir: str | Path) -> QueryBank:
    cache_dir = Path(cache_dir)
    with np.load(cache_dir / "queries.npz", allow_pickle=False) as z:
        labels = [str(x) for x in z["labels"]]
        text = torch.as_tensor(np.asarray(z["text"], dtype=np.float32))
        corpus = (
            [str(x) for x in z["corpus"]]
            if "corpus" in z
            else [DEFAULT_CORPUS] * len(labels)
        )
        kind = [str(x) for x in z["kind"]] if "kind" in z else ["class"] * len(labels)
    index = {n: i for i, n in enumerate(labels)}
    ancestors: Dict[int, set] = {}
    onto = cache_dir / "ontology.json"
    if onto.exists():
        raw = json.loads(onto.read_text())
        for child, parents in raw.items():
            if child in index:
                ancestors[index[child]] = {index[p] for p in parents if p in index}

    descendants: Dict[int, set] = {i: set() for i in range(len(labels))}
    related = torch.zeros(len(labels), len(labels), dtype=torch.bool)
    for child, parents in ancestors.items():
        for parent in parents:
            descendants[parent].add(child)
            related[child, parent] = True
            related[parent, child] = True
    corpus_names = sorted(set(corpus))
    corpus_ids = torch.as_tensor(
        [corpus_names.index(c) for c in corpus], dtype=torch.long
    )
    return QueryBank(
        labels,
        text,
        corpus,
        ancestors,
        kind=kind,
        descendants=descendants,
        related=related,
        corpus_ids=corpus_ids,
    )


# --- dataset --------------------------------------------------------------------


class CachedFeatureDataset(Dataset):
    def __init__(
        self,
        split_dir: str | Path,
        bank: QueryBank,
        out_fps: float,
        clip_seconds: float = 10.0,
        augment: Optional[dict] = None,
        allow_missing_features: bool = False,
    ):
        self.split_dir = Path(split_dir)
        self.bank = bank
        self.out_fps = out_fps
        self.clip_seconds = clip_seconds
        self.augment = augment
        self.t_out = int(round(clip_seconds * out_fps))

        feat_dir = self.split_dir / "features"
        if not feat_dir.is_dir():
            raise FileNotFoundError(f"no features/ under {self.split_dir}")
        paths = [p for p in feat_dir.glob("*.npy") if not p.name.startswith(".")]
        broken = sorted(p.name for p in paths if not p.is_file())
        if broken:
            raise FileNotFoundError(
                f"{len(broken)} broken feature links in {feat_dir}, e.g. {broken[:3]}"
            )
        self.clips = sorted(p.stem for p in paths)
        if not self.clips:
            raise ValueError(f"no .npy features in {feat_dir}")

        index = bank.index
        self.events: Dict[str, List[tuple]] = {c: [] for c in self.clips}
        unknown = set()
        missing = set()  # clips named by a tsv that have no feature file
        unusable = []  # events no frame of the clip can hold
        with open(self.split_dir / "events.tsv", newline="") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                clip, label = row["clip"], row["label"]
                if label not in index:
                    unknown.add(label)
                    continue
                if clip not in self.events:
                    missing.add(clip)
                    continue
                onset, offset = float(row["onset"]), float(row["offset"])
                start, end = event_frames(onset, offset, out_fps, self.t_out)
                # An event no frame can hold means wrong timestamps or a cache
                # cut to another length. Dropping it would train and score that
                # time as silent.
                if not (
                    onset <= offset
                    and 0.0 <= offset
                    and onset < clip_seconds
                    and start < self.t_out
                    and (end > start or offset > 0.0)
                ):
                    unusable.append((clip, onset, offset, label))
                    continue
                # A zero-length event gets one frame.
                if end <= start:
                    offset = (start + 1) / out_fps
                self.events[clip].append((onset, offset, index[label]))
        if unknown:
            raise ValueError(f"labels missing from queries.npz: {sorted(unknown)[:10]}")
        if unusable:
            raise ValueError(
                f"{len(unusable)} events in {self.split_dir / 'events.tsv'} end "
                f"before they start or fall outside the {clip_seconds:g} s clip, "
                f"e.g. {unusable[:3]}"
            )

        # Caches without clips.tsv (closed-set target caches) inherit the bank's
        # first corpus instead of a sentinel the collator would reject.
        default_corpus = bank.corpus[0] if bank.corpus else DEFAULT_CORPUS
        self.corpus = {c: default_corpus for c in self.clips}
        # `source` is the corpus a clip came from, independent of the query
        # bank's label scope. It is what `corpus_weights` samples over.
        self.source = {c: default_corpus for c in self.clips}
        # Clip-level labels for untimed captions (open-world corpora). The
        # events.tsv timing is absent for those clips; `has_timing` then masks
        # the frame losses while the clip loss stays active.
        clip_only: Dict[str, set] = {c: set() for c in self.clips}
        # True only when clips.tsv names a source for every clip.
        self.has_source = False
        clips_tsv = self.split_dir / "clips.tsv"
        if clips_tsv.exists():
            listed_clips, sourced = set(), True
            with open(clips_tsv, newline="") as f:
                for row in csv.DictReader(f, delimiter="\t"):
                    clip = row["clip"]
                    if clip not in self.corpus:
                        missing.add(clip)
                        continue
                    listed_clips.add(clip)
                    sourced = sourced and bool(row.get("source"))
                    self.corpus[clip] = row.get("corpus") or DEFAULT_CORPUS
                    self.source[clip] = (
                        row.get("source") or self.corpus[clip] or DEFAULT_CORPUS
                    )
                    for name in (row.get("labels") or "").split("|"):
                        name = name.strip()
                        if name in index:
                            clip_only[clip].add(index[name])
                        elif name:
                            # Dropping it would turn a caption clip into an
                            # exhaustively annotated, all-negative one.
                            unknown.add(name)
            unlisted = sorted(set(self.clips) - listed_clips)
            if unlisted:
                # No row means no labels, which would train as all-negative.
                raise ValueError(
                    f"{len(unlisted)} features have no row in {clips_tsv}, "
                    f"e.g. {unlisted[:3]}"
                )
            self.has_source = sourced
        if unknown:
            raise ValueError(f"labels missing from queries.npz: {sorted(unknown)[:10]}")
        if missing:
            message = (
                f"{len(missing)} clips in {self.split_dir}'s tsv files have no "
                f"feature file, e.g. {sorted(missing)[:3]}"
            )
            if not allow_missing_features:
                raise FileNotFoundError(
                    message + "; finish the cache, or set allow_missing_features"
                )
            print(f"  allow_missing_features: {message}")

        self.has_timing: Dict[str, bool] = {}
        self.clip_targets: Dict[str, torch.Tensor] = {}
        self.untimed: Dict[str, torch.Tensor] = {}  # labels listed in clips.tsv
        for clip in self.clips:
            listed = torch.zeros(len(bank.labels), dtype=torch.bool)
            if clip_only[clip]:
                listed[torch.as_tensor(sorted(clip_only[clip]))] = True
            self.untimed[clip] = listed
            timed = {e[2] for e in self.events[clip]}
            labels = timed | clip_only[clip]
            t = torch.zeros(len(bank.labels), dtype=torch.uint8)
            if labels:
                t[torch.as_tensor(sorted(labels))] = 1
            self.clip_targets[clip] = t
            self.has_timing[clip] = bool(timed) or not clip_only[clip]

    def __len__(self) -> int:
        return len(self.clips)

    @property
    def feat_dim(self) -> int:
        return int(
            np.load(
                self.split_dir / "features" / f"{self.clips[0]}.npy", mmap_mode="r"
            ).shape[1]
        )

    def labels_present(self) -> List[int]:
        return sorted({e[2] for evs in self.events.values() for e in evs})

    def targets_for(self, clip: str) -> torch.Tensor:
        """(t_out, C) uint8 presence at out_fps."""
        y = torch.zeros(self.t_out, len(self.bank.labels), dtype=torch.uint8)
        for on, off, c in self.events[clip]:
            s, e = event_frames(on, off, self.out_fps, self.t_out)
            if e > s:
                y[s:e, c] = 1
        return y

    def __getitem__(self, i: int) -> dict:
        """Keys: clip, features, targets, corpus, clip_targets, has_timing."""
        clip = self.clips[i]
        feats = np.load(self.split_dir / "features" / f"{clip}.npy", mmap_mode="r")
        features = torch.as_tensor(np.asarray(feats, dtype=np.float32))
        if not torch.isfinite(features).all():
            raise ValueError(f"non-finite features in {self.split_dir} clip {clip}")
        targets = self.targets_for(clip)
        clip_targets = self.clip_targets[clip]
        if self.augment:
            before = (targets > 0).any(0)
            features, targets = apply_feature_augment(features, targets, self.augment)
            # A time shift can push an event out of the crop; drop its clip label
            # too, unless clips.tsv asserts it independently of the timing.
            lost = before & ~(targets > 0).any(0) & ~self.untimed[clip]
            if lost.any():
                clip_targets = clip_targets.clone()
                clip_targets[lost] = 0
        return {
            "clip": clip,
            "features": features,
            "targets": targets,
            "corpus": self.corpus[clip],
            "source": self.source[clip],
            "clip_targets": clip_targets,
            "has_timing": torch.tensor(1.0 if self.has_timing[clip] else 0.0),
        }


# --- collators ------------------------------------------------------------------


def _stack_features(items: Sequence[dict]):
    t_max = max(it["features"].shape[0] for it in items)
    d = items[0]["features"].shape[1]
    feats = torch.zeros(len(items), t_max, d)
    mask = torch.zeros(len(items), t_max)
    for b, it in enumerate(items):
        t = it["features"].shape[0]
        feats[b, :t] = it["features"]
        mask[b, :t] = 1
    return feats, mask


def _valid_mask(
    items,
    query_ids: torch.Tensor,
    bank: QueryBank,
    clip_targets,
    caption_negative: str = "mask",
    ancestor_aug: bool = False,
    coverage: Optional[Dict[str, torch.Tensor]] = None,
) -> torch.Tensor:
    """(B, V): 1 = usable as positive or negative; 0 = unknown, ignore.

    A query related to an annotated class (hypernym or hyponym) is unknown. With
    `ancestor_aug`, hypernyms of annotated classes are known positives instead.
    Conflicts are always derived from the original annotations, so an implied
    "Speech" does not hide the sibling classes of the annotated one.

    `coverage` (see `source_coverage`) restricts the negatives of a partially
    annotated source to the classes that source labels. Caption clips have incomplete labels, so `caption_negative="mask"` never
    treats an unmentioned query as a negative for them. Timed clips keep the
    usual "everything not annotated is a negative" rule.
    """
    if caption_negative not in ("mask", "all"):
        raise ValueError(
            f"caption_negative must be 'mask' or 'all', got {caption_negative!r}"
        )
    full = clip_targets
    present = (full > 0).any(dim=1) if full.dim() == 3 else (full > 0)
    present = present.clone()
    for b, it in enumerate(items):
        ct = it.get("clip_targets")
        if ct is not None:
            present[b] = present[b] | (ct > 0)

    corpus_names = sorted(set(bank.corpus))
    unknown = {it["corpus"] for it in items} - set(corpus_names)
    if unknown:
        raise ValueError(
            f"clip corpus not in query bank: {sorted(unknown)}. "
            "Add it to queries.npz before training."
        )
    name_to_id = {name: i for i, name in enumerate(corpus_names)}
    query_corpus = torch.as_tensor(
        [name_to_id[c] for c in bank.corpus], dtype=torch.long
    )[query_ids]
    item_corpus = torch.as_tensor(
        [name_to_id[it["corpus"]] for it in items], dtype=torch.long
    )
    corpus_ok = query_corpus.unsqueeze(0) == item_corpus.unsqueeze(1)

    annotated = present[:, query_ids]  # (B, V)
    implied = (
        _implied_ancestors(present, query_ids, bank)
        if ancestor_aug
        else torch.zeros_like(annotated)
    )
    related_to = present.float() @ bank.related.float()  # (B, C)
    conflict = (~annotated) & (related_to[:, query_ids] > 0) & ~implied
    valid = corpus_ok & ~conflict

    if coverage:
        for b, it in enumerate(items):
            covered = coverage.get(it.get("source"))
            if covered is not None:
                valid[b] &= covered[query_ids] | annotated[b] | implied[b]

    if caption_negative == "mask":
        has_timing = torch.as_tensor(
            [float(it.get("has_timing", torch.tensor(1.0))) for it in items]
        )
        mentioned = annotated | implied
        valid = valid & ((has_timing[:, None] > 0) | mentioned)
    return valid.float()


class EpisodeCollator:
    """Training batches with one shared episode vocabulary of size k.

    `ancestor_aug` adds hypernyms as positives for class queries only.
    `coverage` is the per-source class mask from `source_coverage`.
    """

    def __init__(
        self,
        bank: QueryBank,
        allowed: Sequence[int],
        k: int,
        seed: int = 0,
        ancestor_aug: bool = False,
        caption_negative: str = "mask",
        augment: Optional[dict] = None,
        coverage: Optional[Dict[str, torch.Tensor]] = None,
    ):
        if k < 1:
            raise ValueError("episode size k must be >= 1")
        self.bank = bank
        self.allowed = torch.as_tensor(sorted(set(allowed)), dtype=torch.long)
        self.allowed_set = set(self.allowed.tolist())
        self.k = k
        self.seed = seed
        self.gen = torch.Generator().manual_seed(seed)
        self._seeded_worker: int | None = None
        self.ancestor_aug = ancestor_aug
        self.caption_negative = caption_negative
        self.augment = augment
        self.coverage = coverage

    def __call__(self, items: List[dict]) -> dict:
        """Batch keys: features, feat_mask, query_ids, targets, clip_targets,
        frame_valid, query_related, valid."""
        # DataLoader workers each get a copy of this collator. `info.seed`
        # differs per worker and per epoch (it comes from the loader's base
        # seed), so episodes repeat across neither.
        info = torch.utils.data.get_worker_info()
        if info is not None and self._seeded_worker != info.id:
            self.gen.manual_seed(info.seed)
            self._seeded_worker = info.id
        feats, mask = _stack_features(items)
        full = torch.stack([it["targets"] for it in items])  # (B, T, C)
        clip_full = _stack_clip_targets(items)  # (B, C)
        present = set(torch.nonzero(full.any(1).any(0)).flatten().tolist())
        present |= set(torch.nonzero(clip_full.any(0)).flatten().tolist())
        present = [c for c in sorted(present) if c in self.allowed_set]
        if len(present) > self.k:
            perm = torch.randperm(len(present), generator=self.gen)[: self.k]
            vocab = [present[i] for i in perm.tolist()]
        else:
            vocab = list(present)
            pool = [c for c in self.allowed.tolist() if c not in set(vocab)]
            if pool and len(vocab) < self.k:
                perm = torch.randperm(len(pool), generator=self.gen)[
                    : self.k - len(vocab)
                ]
                vocab += [pool[i] for i in perm.tolist()]
        query_ids = torch.as_tensor(sorted(vocab), dtype=torch.long)
        return _assemble(
            items,
            feats,
            mask,
            full,
            clip_full,
            query_ids,
            self.bank,
            ancestor_aug=self.ancestor_aug,
            caption_negative=self.caption_negative,
            coverage=self.coverage,
            augment=self.augment,
            # Objectness is class-agnostic: an event whose class was not sampled
            # is still an event. Held-out classes stay excluded.
            any_active=(full[:, :, self.allowed] > 0).any(-1),
        )


class FullVocabCollator:
    """Batches scored against a fixed vocabulary.

    Used for evaluation, and for closed-set training (`episode_k: 0`), which is
    the only case that passes `augment` (mixup) and `coverage`.
    """

    def __init__(
        self,
        bank: QueryBank,
        vocab: Sequence[int],
        ancestor_aug=False,
        caption_negative: str = "mask",
        augment: Optional[dict] = None,
        coverage: Optional[Dict[str, torch.Tensor]] = None,
    ):
        self.bank = bank
        self.query_ids = torch.as_tensor(sorted(set(vocab)), dtype=torch.long)
        self.ancestor_aug = ancestor_aug
        self.caption_negative = caption_negative
        self.augment = augment
        self.coverage = coverage

    def __call__(self, items: List[dict]) -> dict:
        """Batch keys: features, feat_mask, query_ids, targets, clip_targets,
        frame_valid, query_related, valid."""
        feats, mask = _stack_features(items)
        full = torch.stack([it["targets"] for it in items])
        return _assemble(
            items,
            feats,
            mask,
            full,
            _stack_clip_targets(items),
            self.query_ids,
            self.bank,
            ancestor_aug=self.ancestor_aug,
            caption_negative=self.caption_negative,
            coverage=self.coverage,
            augment=self.augment,
        )


def _assemble(
    items: List[dict],
    feats: torch.Tensor,
    mask: torch.Tensor,
    full: torch.Tensor,
    clip_full: torch.Tensor,
    query_ids: torch.Tensor,
    bank: QueryBank,
    *,
    ancestor_aug: bool,
    caption_negative: str,
    coverage: Optional[Dict[str, torch.Tensor]],
    augment: Optional[dict],
    any_active: Optional[torch.Tensor] = None,
) -> dict:
    """Labels, masks and mixup for one vocabulary; shared by both collators."""
    # The whole bank in order needs no column selection, only the float copy.
    if torch.equal(query_ids, torch.arange(full.shape[2])):
        targets = full.float()
    else:
        targets = full[:, :, query_ids].float()
    clip_targets = clip_full[:, query_ids].float()
    if ancestor_aug:
        _add_ancestors(targets, full, query_ids, bank)
        present = (full > 0).any(dim=1) | (clip_full > 0)
        implied = _implied_ancestors(present, query_ids, bank)
        clip_targets = torch.maximum(clip_targets, implied.float())
    frame_valid = _stack_frame_valid(items, full.shape[1])
    valid = _valid_mask(
        items,
        query_ids,
        bank,
        full,
        caption_negative=caption_negative,
        ancestor_aug=ancestor_aug,
        coverage=coverage,
    )
    if any_active is not None:
        # Carried as an extra column so mixup combines it like any other label.
        targets = torch.cat([targets, any_active.unsqueeze(-1).float()], dim=-1)
    feats, targets, clip_targets, valid, frame_valid = mixup_batch(
        feats, targets, clip_targets, valid, frame_valid, augment
    )
    extra = {}
    if any_active is not None:
        targets, extra["any_active"] = targets[..., :-1], targets[..., -1]
    return {
        **extra,
        "clips": [it["clip"] for it in items],
        "features": feats,
        "feat_mask": mask,
        "query_ids": query_ids,
        "targets": targets,
        "clip_targets": clip_targets,
        "frame_valid": frame_valid,
        "query_related": _related_subset(bank, query_ids),
        "bank_related": bank.related,
        "valid": valid,
    }


class ResidentLoader:
    """A training set held on the training device and batched there.

    Every clip passes once through the collator a DataLoader would call, so a
    batch holds the same values as the DataLoader's batch for the same clips.
    Features are kept as float16 and frame targets as the positions of their
    ones. Random augmentation cannot be computed once and is refused.
    """

    def __init__(
        self,
        dataset: "CachedFeatureDataset",
        collate_fn: "FullVocabCollator",
        batch_size: int,
        device: torch.device,
        sampler=None,
        drop_last: bool = False,
        num_workers: int = 0,
        build_batch_size: int = 256,
    ):
        if not isinstance(collate_fn, FullVocabCollator):
            raise ValueError("data_on_device needs episode_k: 0")
        if dataset.augment or collate_fn.augment:
            raise ValueError("data_on_device cannot apply `augment`; unset one")
        self.dataset = dataset
        self.collate_fn = collate_fn
        self.device = device
        self.batches = BatchSampler(
            sampler if sampler is not None else RandomSampler(dataset),
            batch_size,
            drop_last,
        )
        # Its own generator: building must not move the global RNG, which seeds
        # the model weights next.
        build = DataLoader(
            dataset,
            batch_size=build_batch_size,
            shuffle=False,
            collate_fn=collate_fn,
            num_workers=num_workers,
            generator=torch.Generator(),
        )
        n = len(dataset)
        self.features = None
        lengths, counts, cells, clip_targets, valid, timed = [], [], [], [], [], []
        at = 0
        for batch in build:
            feats = batch["features"]
            b, t, d = feats.shape
            if self.features is None:
                self.features = torch.empty(n, t, d, dtype=torch.float16, device=device)
                self.query_ids = batch["query_ids"]
                self.query_related = batch["query_related"]
                self.bank_related = batch["bank_related"]
            if t > self.features.shape[1]:
                raise ValueError(
                    f"data_on_device: a clip has {t} feature frames, more than the "
                    f"{self.features.shape[1]} of the first clips"
                )
            half = feats.half()
            if not torch.equal(half.float(), feats):
                raise ValueError(
                    "data_on_device stores float16, which would change these features"
                )
            self.features[at : at + b].zero_()
            self.features[at : at + b, :t] = half.to(device)
            lengths.append(batch["feat_mask"].sum(1).long())

            targets = batch["targets"]
            if not torch.equal(targets, (targets > 0).float()):
                raise ValueError("data_on_device needs targets of 0 and 1 only")
            self.target_shape = targets.shape[1:]
            rows = targets.reshape(b, -1).numpy()
            row, cell = rows.nonzero()
            counts.append(torch.from_numpy(np.bincount(row, minlength=b)))
            cells.append(torch.from_numpy(cell.astype(np.int32)))
            frame_valid = batch["frame_valid"]
            if not (frame_valid == frame_valid[:, :1]).all():
                raise ValueError("data_on_device needs one timing flag per clip")
            timed.append(frame_valid[:, 0].clone())
            clip_targets.append(batch["clip_targets"].clone())
            valid.append(batch["valid"].clone())
            at += b
        if at != n:
            raise ValueError(f"data_on_device read {at} of {n} clips")
        counts_all = torch.cat(counts)
        offsets = torch.zeros(n + 1, dtype=torch.long)
        offsets[1:] = counts_all.cumsum(0)
        self.offsets = offsets.to(device)
        self.cells = torch.cat(cells).to(device)
        self.lengths = torch.cat(lengths).to(device)
        self.clip_targets = torch.cat(clip_targets).to(device)
        self.valid = torch.cat(valid).to(device)
        self.timed = torch.cat(timed).to(device)

    def __len__(self) -> int:
        return len(self.batches)

    def __iter__(self):
        for indices in self.batches:
            yield self.batch(indices)

    def batch(self, indices: Sequence[int]) -> dict:
        """The collator's batch for these dataset indices, on the device."""
        idx = torch.as_tensor(indices, dtype=torch.long, device=self.device)
        b = len(indices)
        lengths = self.lengths[idx]
        t = int(lengths.max())
        n_frames, n_queries = self.target_shape
        per_clip = n_frames * n_queries

        starts = self.offsets[idx]
        counts = self.offsets[idx + 1] - starts
        total = int(counts.sum())
        rows = torch.repeat_interleave(torch.arange(b, device=self.device), counts)
        before = counts.cumsum(0) - counts
        positions = torch.arange(total, device=self.device) + (starts - before)[rows]
        targets = torch.zeros(b * per_clip, device=self.device)
        targets[rows * per_clip + self.cells[positions].long()] = 1.0

        steps = torch.arange(t, device=self.device)
        return {
            "clips": [self.dataset.clips[i] for i in indices],
            "features": self.features[idx, :t].float(),
            "feat_mask": (steps < lengths[:, None]).float(),
            "query_ids": self.query_ids,
            "targets": targets.reshape(b, n_frames, n_queries),
            "clip_targets": self.clip_targets[idx],
            "frame_valid": self.timed[idx][:, None].expand(b, n_frames).clone(),
            "query_related": self.query_related,
            "bank_related": self.bank_related,
            "valid": self.valid[idx],
        }


def _stack_clip_targets(items: Sequence[dict]) -> torch.Tensor:
    """(B, C) uint8 clip-level labels; falls back to the frame targets' union."""
    rows = []
    for it in items:
        ct = it.get("clip_targets")
        rows.append(ct if ct is not None else it["targets"].any(0).to(torch.uint8))
    return torch.stack(rows)


def _stack_frame_valid(items: Sequence[dict], n_frames: int) -> torch.Tensor:
    """(B, n_frames): 1 for frames that carry timed supervision.

    Caption-only clips get an all-zero row. The feature mask is applied later,
    in `align_frame_valid`, so this stays independent of the feature rate.
    """
    rows = [
        torch.full(
            (n_frames,),
            float(it.get("has_timing", torch.tensor(1.0))),  # type: ignore[arg-type]
        )
        for it in items
    ]
    return torch.stack(rows)


def _related_subset(bank: QueryBank, query_ids: torch.Tensor):
    """(V, V) ontology adjacency restricted to the current vocabulary."""
    if bank.related is None or bank.related.numel() == 0:
        return None
    return bank.related[query_ids][:, query_ids]


def _add_ancestors(
    targets: torch.Tensor,
    full: torch.Tensor,
    query_ids: torch.Tensor,
    bank: QueryBank,
) -> None:
    """In-place: mark hypernym frames positive where a descendant is annotated."""
    # class -> vocabulary columns of its class hypernyms
    columns: Dict[int, List[int]] = {}
    for v, q in enumerate(query_ids.tolist()):
        if bank.is_class(q):
            for d in bank.descendants.get(q, ()):
                columns.setdefault(d, []).append(v)
    if not columns:
        return
    width = max(len(v) for v in columns.values())
    table = torch.full((full.shape[2], width), -1, dtype=torch.long)
    for d, cols in columns.items():
        table[d, : len(cols)] = torch.as_tensor(cols)
    # Annotated cells are few, so start from them rather than scan the whole
    # batch once per hypernym.
    b, t, c = (full > 0).numpy().nonzero()
    cols = table[torch.from_numpy(c)]
    keep = cols >= 0
    b = torch.from_numpy(b).unsqueeze(1).expand_as(cols)[keep]
    t = torch.from_numpy(t).unsqueeze(1).expand_as(cols)[keep]
    targets[b, t, cols[keep]] = 1.0


def _implied_ancestors(
    present: torch.Tensor, query_ids: torch.Tensor, bank: QueryBank
) -> torch.Tensor:
    """(B, V) bool: class queries with an annotated descendant; present is (B, C)."""
    out = torch.zeros(present.shape[0], len(query_ids), dtype=torch.bool)
    for v, q in enumerate(query_ids.tolist()):
        desc = sorted(bank.descendants.get(q, ()))
        if desc and bank.is_class(q):
            out[:, v] = present[:, desc].any(-1)
    return out


def source_coverage(
    dataset: "CachedFeatureDataset", sources: Optional[Sequence[str]]
) -> Dict[str, torch.Tensor]:
    """{source: (C,) bool} classes a partially annotated source can speak for.

    Such a source labels only its own taxonomy, so another class that is missing
    from one of its clips is unknown, not a negative. Coverage is every class the
    source annotates anywhere in `dataset`, plus the descendants of those classes
    (an absent parent implies an absent child). Sources not listed, or absent from
    `dataset`, are treated as exhaustively annotated.
    """
    wanted = set(sources or ())
    out: Dict[str, torch.Tensor] = {}
    for clip in dataset.clips:
        name = dataset.source[clip]
        if name not in wanted:
            continue
        labels = dataset.clip_targets[clip] > 0
        out[name] = labels.clone() if name not in out else out[name] | labels
    for covered in out.values():
        for c in torch.nonzero(covered).flatten().tolist():
            desc = sorted(dataset.bank.descendants.get(c, ()))
            if desc:
                covered[desc] = True
    return out


def corpus_weights(dataset, weights: Dict[str, float]) -> torch.Tensor:
    """Per-clip `WeightedRandomSampler` weights for source oversampling."""
    source = getattr(dataset, "source", dataset.corpus)
    unused = sorted(set(weights) - {source[c] for c in dataset.clips})
    if unused:
        raise ValueError(f"corpus_weights names no clip has as source: {unused}")
    return torch.as_tensor(
        [float(weights.get(source[c], 1.0)) for c in dataset.clips],
        dtype=torch.double,
    )


# --- synthetic cache (smoke tests) -----------------------------------------------


def make_synthetic_cache(
    root: str | Path,
    n_train: int = 200,
    n_val: int = 60,
    n_classes: int = 8,
    feat_dim: int = 32,
    query_dim: int = 24,
    feat_fps: float = 25.0,
    clip_seconds: float = 10.0,
    max_events: int = 3,
    noise: float = 0.5,
    seed: int = 0,
) -> Path:
    """Write a learnable toy cache: features = noise + class prototypes inside events;
    text embeddings = a fixed linear map of the prototypes (+ noise)."""
    root = Path(root)
    rng = np.random.default_rng(seed)
    protos = rng.normal(size=(n_classes, feat_dim)).astype(np.float32)
    mix = rng.normal(size=(feat_dim, query_dim)).astype(np.float32) / np.sqrt(feat_dim)
    text = protos @ mix + 0.05 * rng.normal(size=(n_classes, query_dim)).astype(
        np.float32
    )
    labels = np.array([f"class_{i}" for i in range(n_classes)])
    root.mkdir(parents=True, exist_ok=True)
    np.savez(root / "queries.npz", labels=labels, text=text.astype(np.float32))

    t_feat = int(round(clip_seconds * feat_fps))
    for split, n in (("train", n_train), ("val", n_val)):
        fdir = root / split / "features"
        fdir.mkdir(parents=True, exist_ok=True)
        rows = []
        for i in range(n):
            clip = f"{split}_{i:05d}"
            x = noise * rng.normal(size=(t_feat, feat_dim)).astype(np.float32)
            for _ in range(rng.integers(1, max_events + 1)):
                c = int(rng.integers(n_classes))
                dur = float(rng.uniform(0.3, 3.0))
                on = float(rng.uniform(0, clip_seconds - dur))
                off = on + dur
                s, e = int(on * feat_fps), int(np.ceil(off * feat_fps))
                x[s:e] += protos[c]
                rows.append((clip, f"{on:.3f}", f"{off:.3f}", labels[c]))
            np.save(fdir / f"{clip}.npy", x.astype(np.float16))
        with open(root / split / "events.tsv", "w", newline="") as f:
            w = csv.writer(f, delimiter="\t")
            w.writerow(["clip", "onset", "offset", "label"])
            w.writerows(rows)
        with open(root / split / "clips.tsv", "w", newline="") as f:
            w = csv.writer(f, delimiter="\t")
            w.writerow(["clip", "corpus", "source", "labels"])
            for path in sorted((root / split / "features").glob("*.npy")):
                w.writerow([path.stem, DEFAULT_CORPUS, "synthetic", ""])
    return root
