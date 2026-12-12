"""Official EfficientSED fmn10+tf256 feature extractor.

Requires a checkout of the upstream EfficientSED repository and its checkpoint.
Only the fmn and transformer classes are imported: the upstream
`PredictionsWrapper` unconditionally imports unused CUDA-only Mamba code.

The model expects 16 kHz mono audio, 10 s (160,000 samples), and returns
(250, 256) frame embeddings at 25 fps.
"""

import contextlib
import hashlib
import io
import os
import sys
import types
from pathlib import Path
from typing import Union

import librosa
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SAMPLE_RATE = 16000
CLIP_SECONDS = 10.0
CLIP_SAMPLES = int(SAMPLE_RATE * CLIP_SECONDS)
FEATURE_FPS = 25.0
# Set YOLIO_FEATURE_MODEL="fmn30+gru-768" (and the matching dim) to swap the
# frozen encoder without touching the cache builders.
FEATURE_MODEL = os.environ.get("YOLIO_FEATURE_MODEL", "")
FEATURE_DIM = int(os.environ.get("YOLIO_FEATURE_DIM", "256"))


def sha256_file(path: Union[str, Path]) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _build_feature_model(repo: Path, checkpoint: Path) -> nn.Module:
    import sys

    repo = Path(repo).resolve()
    if not (repo / "models").is_dir():
        raise FileNotFoundError(f"not an EfficientSED checkout: {repo}")
    sys.path.insert(0, str(repo))
    from models.efficient_cnns.fmn.fmn_wrapper import FrameMNWrapper
    from models.sequence_models.roformer.transformer_block import TransformerBlock

    class FeatureModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = FrameMNWrapper(1.0)
            self.seq_model = nn.Sequential(
                nn.Linear(960, 256),
                TransformerBlock(
                    dim=256,
                    depth=2,
                    heads=8,
                    dim_head=32,
                    attn_dropout=0.2,
                    ff_dropout=0.2,
                    pos_encoding_type="rotary",
                    ff_mult=4,
                    norm_output=True,
                    gating=True,
                ),
            )
            self.strong_head = nn.Linear(256, 447)
            self.weak_head = nn.Linear(256, 447)

        def forward(self, audio):
            x = self.model(self.model.mel_forward(audio))
            if x.shape[1] > 250:
                x = F.adaptive_avg_pool1d(x.transpose(1, 2), 250).transpose(1, 2)
            elif x.shape[1] < 250:
                x = F.interpolate(x.transpose(1, 2), size=250, mode="linear").transpose(
                    1, 2
                )
            return self.seq_model(x)

    model = FeatureModel()
    original = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = {}
    for key, value in original.items():
        if key.startswith("net.model."):
            key = "model.fmn." + key[len("net.model.") :]
        elif key.startswith("net."):
            key = key[len("net.") :]
        state[key] = value
    model.load_state_dict(state, strict=True)
    return model


def _stub_mamba() -> None:
    """The upstream wrapper imports CUDA-only Mamba2 even for GRU models."""
    if "mamba_ssm" in sys.modules:
        return
    module = types.ModuleType("mamba_ssm")
    module.Mamba2 = type("Mamba2", (nn.Module,), {})
    sys.modules["mamba_ssm"] = module


def _build_generic(
    repo: Path, model_name: str, device: str
) -> nn.Module:
    """Build any fmn+seq checkpoint by name, e.g. 'fmn30+gru-768'."""
    _stub_mamba()
    repo = Path(repo).resolve()
    sys.path.insert(0, str(repo))
    from models.efficient_cnns.fmn.utils import NAME_TO_WIDTH  # noqa: PLC0415
    from models.efficient_cnns.fmn.fmn_wrapper import FrameMNWrapper  # noqa: PLC0415
    from models.prediction_wrapper import PredictionsWrapper  # noqa: PLC0415

    base, _, seq = model_name.partition("+")
    seq_type, _, seq_dim = seq.partition("-")
    checkpoint_name = model_name if model_name.endswith("_strong") else f"{model_name}_strong"
    width = NAME_TO_WIDTH(base)
    with contextlib.redirect_stdout(io.StringIO()):
        fmn = FrameMNWrapper(width)
    embed_dim = int(fmn.state_dict()["fmn.features.16.1.bias"].shape[0])
    previous = Path.cwd()
    os.chdir(repo)  # load_checkpoint resolves ./resources relative to cwd
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            model = PredictionsWrapper(
                fmn,
                checkpoint=checkpoint_name,
                seq_model_type=seq_type or None,
                seq_model_dim=int(seq_dim or 256),
                embed_dim=embed_dim,
                head_type=None,
            )
    finally:
        os.chdir(previous)
    return model.to(device).eval()


def build_feature_model(
    repo: Union[str, Path], checkpoint: Union[str, Path], device: str = "cpu"
) -> nn.Module:
    """Load the frozen feature model; architecture prints are suppressed."""
    if FEATURE_MODEL:
        return _build_generic(Path(repo), FEATURE_MODEL, device)
    with contextlib.redirect_stdout(io.StringIO()):
        model = _build_feature_model(Path(repo), Path(checkpoint))
    return model.to(device).eval()


def load_audio(
    path: Union[str, Path], seconds: float = CLIP_SECONDS, sr: int = SAMPLE_RATE
) -> np.ndarray:
    """Mono float32 audio, resampled and fixed to ``seconds``."""
    audio, _ = librosa.load(str(path), sr=sr, mono=True)
    return librosa.util.fix_length(audio, size=int(round(seconds * sr)))


@torch.no_grad()
def audio_to_features(
    model: nn.Module, audio: np.ndarray, device: str = "cpu"
) -> np.ndarray:
    """(samples,) -> (250, 256) float32 at 25 fps."""
    x = torch.as_tensor(np.asarray(audio, dtype=np.float32), device=device)[None]
    if FEATURE_MODEL:
        x = model.model.mel_forward(x)
    emb = model(x).squeeze(0)
    if tuple(emb.shape) != (250, FEATURE_DIM):
        raise ValueError(f"unexpected feature shape {tuple(emb.shape)}")
    if not torch.isfinite(emb).all():
        raise ValueError("non-finite features")
    return emb.float().cpu().numpy()


@torch.no_grad()
def audio_batch_to_features(
    model: nn.Module, audios, device: str = "cpu"
) -> np.ndarray:
    """(B, samples) -> (B, 250, 256) float32 at 25 fps."""
    x = torch.as_tensor(
        np.stack([np.asarray(a, dtype=np.float32) for a in audios]), device=device
    )
    if FEATURE_MODEL:
        x = model.model.mel_forward(x)
    emb = model(x)
    if tuple(emb.shape[1:]) != (250, FEATURE_DIM):
        raise ValueError(f"unexpected feature shape {tuple(emb.shape)}")
    if not torch.isfinite(emb).all():
        raise ValueError("non-finite features")
    return emb.float().cpu().numpy()


def extract_file(
    model: nn.Module,
    path: Union[str, Path],
    device: str = "cpu",
    seconds: float = CLIP_SECONDS,
) -> np.ndarray:
    return audio_to_features(model, load_audio(path, seconds=seconds), device=device)
