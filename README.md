# YOLiO

YOLiO is a sound event detector built on a frozen pretrained audio encoder.
The encoder (EfficientSED fmn10 + tf256, 4.80M parameters) is never updated;
only a small head is trained: an input projection, a two-layer bidirectional GRU
or a Transformer neck, and one learned query per class that is scored against
every frame by cosine similarity.

![YOLiO on one clip: a frozen encoder, a Transformer head and one learned query per class](docs/yolio_system.png)

*The released Transformer head on one clip (synthetic signals, 16 of 250 frames
drawn). A frozen encoder turns the waveform into frame vectors `f_t`. Only the
dashed region is trained: the Transformer gives an embedding `z_t` per frame (the
arcs show the attention links of one frame), and each class owns a query `q_c`
whose cosine with `z_t` is the score `s_c(t)`. Bars under each curve are the
events above the threshold.*

This repository contains the code for the paper *Listening with a Frozen
Encoder: A Query-Based Head for Sound Event Detection*: feature caching,
head training with a sigmoid focal loss, and evaluation with PSDS1 and
event-based F1.

## Use the trained model

The model on Hugging Face, https://huggingface.co/minhleduc/YOLiO-v0, holds the
encoder and the head in one file. Running it needs neither this repository nor
EfficientSED:

```bash
pip install -U huggingface_hub
hf download minhleduc/YOLiO-v0 --local-dir yolio-v0
pip install -r yolio-v0/requirements.txt
python yolio-v0/inference.py my_audio.wav
```

That downloads the default model, the Transformer head with d = 256 (also tag
`transformer`). The bidirectional GRU head with d = 256 is kept under tag `bigru`:

```bash
hf download minhleduc/YOLiO-v0 --revision bigru --local-dir yolio-v0-bigru
```

The rest of this page is for training and evaluating heads.

## Install

Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync                                  # core: training and evaluation
uv sync --extra audio --extra audioset   # + data preparation
uv sync --extra efficientsed             # + frozen-encoder feature extraction
```

Run every command from the repository root.

## Frozen encoder

Feature extraction uses the EfficientSED code and checkpoint:

```bash
git clone https://github.com/theMoro/EfficientSED data/cache/upstream/EfficientSED
git -C data/cache/upstream/EfficientSED checkout e3449bfd1f4922b81d82410ed842653f462bfca8

mkdir -p checkpoints/pretrained
curl -L -o checkpoints/pretrained/fmn10-tf-256_strong.pt \
  "https://github.com/theMoro/EfficientSED/releases/download/v0.0.1/fmn10%2Btf-256_strong.pt"
echo "20510a4235433d3d0867a812fbb1f985c4221e54eb338f5a5842f50d9cff2683  checkpoints/pretrained/fmn10-tf-256_strong.pt" | shasum -a 256 -c
```

The target-corpus and AudioSet-Strong evaluation steps below expect these under
`<data-root>/assets/` instead (`EfficientSED/`, `fmn10-tf-256_strong.pt`, and
`combined_bank/v1/`, see step 2).

## Data

Every training and test set is cached as frozen-encoder features (250 frames
at 25 fps per 10 s clip, 256 dimensions) before any head is trained.

1. **AudioSet-Strong (training).** Download the parquet shards and cache them:

   ```bash
   uv run python scripts/data/fetch_as_strong.py --split train --out data/raw/audioset_strong
   hf download minhleduc/YOLiO-v0 labels.txt --local-dir data/labels
   python -c "import json; names = open('data/labels/labels.txt').read().splitlines()[:407]; json.dump({n: 'common' for n in names}, open('state.json', 'w'))"
   uv run python scripts/data/build_closedset_bank.py \
       --state state.json --ontology ontology.json --out data/cache/closedset_bank/v1
   uv run python scripts/data/cache_as_strong.py \
       --shards 'data/raw/audioset_strong/data/train/train-batch*.parquet' \
       --out data/cache/efficientsed/v1 --bank data/cache/closedset_bank/v1 \
       --repo data/cache/upstream/EfficientSED \
       --checkpoint checkpoints/pretrained/fmn10-tf-256_strong.pt \
       --workers 12 --val-fraction 0.1
   ```

   `state.json` lists the 407 AudioSet-Strong labels used by the paper, the first
   407 lines of the model's `labels.txt`. `ontology.json` is the AudioSet
   ontology (https://github.com/audioset/ontology), which is not shipped here.

2. **Layout for the remaining steps.** Create `assets/` under a data root and
   link the encoder and the bank into it:

   ```bash
   mkdir -p assets
   ln -s "$PWD/data/cache/upstream/EfficientSED" assets/EfficientSED
   ln -s "$PWD/checkpoints/pretrained/fmn10-tf-256_strong.pt" assets/fmn10-tf-256_strong.pt
   uv run python scripts/data/build_combined_bank.py \
       --bank data/cache/closedset_bank/v1 --out assets/combined_bank/v1
   ```

3. **DESED, UrbanSED, RealDESED and DESED synthetic (in-domain and test sets).**
   The archives are downloaded from Zenodo and checked against their published
   sizes and MD5 values:

   ```bash
   uv run python scripts/data/prepare_wave2.py download --data-root .
   uv run python scripts/data/prepare_wave2.py build --data-root . --device cpu --datasets all
   ```

   This writes `data/cache/{desed_eval,urbansed,realdesed,realdesed_train,desed_synth}/v1`.

4. **AudioSet-Strong evaluation split (official, 379 scored classes).**

   ```bash
   uv run python scripts/data/prepare_as_strong_eval.py download --data-root .
   uv run python scripts/data/prepare_as_strong_eval.py build --data-root . --device cpu
   ```

   This writes `data/cache/audioset_strong_eval/v1`.

## Train

The configurations for the paper's runs are in `configs/audioset_strong/` and
`configs/indomain/`. The queue files list each run with its seed:

```bash
uv run python scripts/training/run_queue.py --list configs/queues/audioset_strong.tsv --jobs 2 --num-workers 4
uv run python scripts/training/run_queue.py --list configs/queues/indomain.tsv --jobs 2 --num-workers 4
```

A single run:

```bash
uv run python scripts/training/train.py --config configs/audioset_strong/bigru_d128.yaml --seed 0 --run_name bigru_d128_s0
```

Checkpoints go to `checkpoints/<run_name>/best.pt`; the best one is selected by
validation PSDS1 (AudioSet-Strong) or by the configured validation metric
(target corpora).

To check the install without any real data, a synthetic cache and a short run:

```bash
uv run python scripts/data/make_synthetic.py --out data/cache/synthetic/v0
uv run python scripts/training/train.py --config configs/smoke_synthetic.yaml --seed 0 --run_name smoke
```

## Evaluate

PSDS1 uses DTC and GTC thresholds of 0.7 on the raw frame scores; event-based F1
uses a 9-frame median filter and threshold 0.5. `alpha_ST` is 0 for
AudioSet-Strong (the protocol of the encoder's authors) and 1 (DCASE) for DESED,
UrbanSED and RealDESED. Pass `--no-ancestor_aug` as below: without it,
`evaluate.py` applies the parent-label rule that the checkpoint was trained with.

```bash
# AudioSet-Strong official evaluation split
uv run python scripts/training/evaluate.py --ckpt checkpoints/bigru_d128_s0/best.pt \
    --cache_dir data/cache/audioset_strong_eval/v1 --split test --psds \
    --labels_file data/cache/audioset_strong_eval/v1/classes.txt --no-ancestor_aug \
    --psds_class_batch_size 32 --device cpu --compact-storage \
    --eval_max_clips 0 --max_clips 0 --event_max_clips 0 \
    --json results/bigru_d128_s0/audioset.json --scores results/bigru_d128_s0/audioset.npz

# Zero-shot or in-domain on DESED, UrbanSED (PSDS1 with alpha_ST = 1)
uv run python scripts/training/evaluate.py --ckpt checkpoints/bigru_d128_s0/best.pt \
    --cache_dir data/cache/urbansed/v1 --split test --psds --psds_alpha_st 1 \
    --labels_file data/cache/urbansed/v1/classes.txt --no-ancestor_aug \
    --eval_max_clips 0 --max_clips 0 --event_max_clips 0 \
    --json results/bigru_d128_s0/urbansed.json --scores results/bigru_d128_s0/urbansed.npz

# AudioSet-Strong with alpha_ST = 1: too large for one call, so it is computed
# from the saved scores, class block by class block
uv run python scripts/eval/psds_from_dump.py \
    --dumps results/bigru_d128_s0/audioset.npz --out results/bigru_d128_s0/audioset_alpha.json

# RealDESED (long-form windows, alpha_ST = 1)
uv run python scripts/training/evaluate_longform.py --ckpt checkpoints/bigru_d128_s0/best.pt \
    --cache_dir data/cache/realdesed/v1 --split test --alpha_st 1 \
    --out results/bigru_d128_s0/realdesed.json --scores results/bigru_d128_s0/realdesed.npz
```

Use `data/cache/desed_eval/v1` (split `test`) for the DESED public evaluation
set. The published EfficientSED head is scored with the paper's protocol by:

```bash
uv run python scripts/training/evaluate_efficientsed_published.py --data-root . \
    --json results/efficientsed_published.json
```

For a zero-shot row, score the AudioSet-Strong checkpoints on a target cache; for
an in-domain row, score the checkpoint trained on that target's training split.

## Results

Copied from the paper's AudioSet-Strong table (official evaluation, 379 classes,
mean ± s.d. over repeated runs; PSDS1 with alpha_ST = 0):

| Head | Trainable parameters | PSDS1 | Event-F1 |
|---|---:|---:|---:|
| EfficientSED head (published encoder head) | n/r | 44.18 | 7.08 |
| Transformer, d = 256 | 0.63M | 43.30 ± 0.38 | 15.83 ± 0.32 |
| BiGRU, d = 256 | 0.83M | 42.30 ± 0.07 | 15.07 ± 0.24 |
| BiGRU, d = 128 | 0.25M | 41.40 ± 0.19 | 13.80 ± 0.31 |
| Transformer, d = 128 | 0.24M | 41.71 ± 0.17 | 15.29 ± 0.31 |

The paper also reports zero-shot and in-domain PSDS1 on DESED, UrbanSED and
RealDESED. See the paper for those tables and their protocol notes.

## Tests

```bash
uv run pytest tests
```

## License

MIT (see `LICENSE`). Third-party code and checkpoints keep their own licenses;
see `NOTICE`.
