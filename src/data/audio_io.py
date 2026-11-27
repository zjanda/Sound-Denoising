"""Audio file I/O built on ``soundfile``.

``torchaudio.load``/``save`` are deliberately not used: recent torchaudio releases moved
their I/O to optional back-ends. The only torchaudio function used here is
``torchaudio.functional.resample``.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import soundfile as sf
import torch


def audio_info(path) -> tuple[int, int]:
    """Return ``(frames, sample_rate)`` of an audio file without reading the samples."""
    info = sf.info(str(path))
    return int(info.frames), int(info.samplerate)


def resample(waveform: torch.Tensor, orig_sr: int, new_sr: int) -> torch.Tensor:
    """Resample ``waveform`` (``[..., T]``) from ``orig_sr`` to ``new_sr``."""
    if int(orig_sr) == int(new_sr):
        return waveform
    import torchaudio.functional as AF

    return AF.resample(waveform, int(orig_sr), int(new_sr))


def load_audio(path, sample_rate: int | None = None, mono: bool = True,
               start: int = 0, frames: int = -1) -> tuple[torch.Tensor, int]:
    """Load audio as a ``[C, T]`` float32 tensor.

    Args:
        path: audio file.
        sample_rate: resample to this rate if given (``None`` keeps the native rate).
        mono: average channels to one.
        start, frames: region to read, in samples at the file's *native* rate
            (``frames=-1`` reads to the end).

    Returns:
        ``(waveform, sr)`` where ``sr`` is the rate of the returned tensor.
    """
    data, sr = sf.read(str(path), start=int(start), frames=int(frames),
                       dtype="float32", always_2d=True)
    waveform = torch.from_numpy(np.ascontiguousarray(data.T))  # [C, T]
    if mono and waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sample_rate is not None and int(sample_rate) != int(sr):
        waveform = resample(waveform, sr, sample_rate)
        sr = int(sample_rate)
    return waveform.contiguous(), int(sr)


def save_audio(path, waveform, sample_rate: int) -> None:
    """Save ``waveform`` (``[C, T]``, ``[T]`` or numpy) as 16-bit PCM, creating folders."""
    if isinstance(waveform, torch.Tensor):
        waveform = waveform.detach().cpu().float().numpy()
    waveform = np.asarray(waveform, dtype=np.float32)
    if waveform.ndim == 1:
        waveform = waveform[None, :]
    if waveform.ndim != 2:
        raise ValueError(f"expected [C, T] audio, got shape {waveform.shape}")
    waveform = np.clip(waveform, -1.0, 1.0)
    path = Path(path)
    if path.parent and not path.parent.exists():
        os.makedirs(path.parent, exist_ok=True)
    sf.write(str(path), waveform.T, int(sample_rate), subtype="PCM_16")
