"""Paired noisy/clean speech dataset."""
from __future__ import annotations

import math
import random

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from .audio_io import audio_info, load_audio, resample


class AudioDataset(Dataset):
    """Returns ``(noisy, clean)`` pairs of ``[C, T]`` float32 tensors.

    Args:
        manifest: list of ``{'noisy_path': ..., 'clean_path': ...}`` dicts.
        transform: optional callable applied to both waveforms.
        segment_ms: crop length in milliseconds; ``None`` returns the full utterance.
        sample_rate: output sample rate (files are resampled if needed).
        mono: average channels to one.
        max_samples: keep only the first N manifest entries.
        random_crop: random crop position (training) or centre crop (``False``).
        augment: re-mix the noise (``noisy - clean``) at a random gain of +-5 dB and apply a
            random overall gain, keeping both signals within [-1, 1].

    One crop position is chosen per item and the *same* region is read from both files, so
    the noisy and clean segments are always aligned. Only that region is read from disk (at
    the file's native rate) and then resampled. Files shorter than the segment are
    zero-padded at the end.
    """

    def __init__(self, manifest, transform=None, segment_ms=2000, sample_rate=16000,
                 mono=True, max_samples=None, random_crop=True, augment=False):
        if manifest is None:
            raise ValueError("Manifest is required.")
        self.manifest = list(manifest[:max_samples]) if max_samples else list(manifest)
        self.transform = transform
        self.sample_rate = int(sample_rate)
        self.segment_ms = segment_ms
        self.segment_length = (None if segment_ms is None
                               else int(round(self.sample_rate * segment_ms / 1000.0)))
        self.mono = mono
        self.random_crop = random_crop
        self.augment = augment

    def __len__(self):
        return len(self.manifest)

    # ------------------------------------------------------------------ helpers
    def _choose_region(self, total_frames: int, native_sr: int) -> tuple[int, int]:
        """Return ``(start, frames)`` in native-rate samples for one crop."""
        if self.segment_length is None:
            return 0, total_frames
        seg_native = int(math.ceil(self.segment_length * native_sr / self.sample_rate))
        if total_frames <= seg_native:
            return 0, total_frames
        max_start = total_frames - seg_native
        start = random.randint(0, max_start) if self.random_crop else max_start // 2
        return start, seg_native

    def _fit_length(self, x: torch.Tensor) -> torch.Tensor:
        if self.segment_length is None:
            return x
        T = x.shape[-1]
        if T > self.segment_length:
            return x[..., :self.segment_length]
        if T < self.segment_length:
            return F.pad(x, (0, self.segment_length - T))
        return x

    def _read(self, path: str, start: int, frames: int) -> tuple[torch.Tensor, int]:
        return load_audio(path, sample_rate=None, mono=self.mono, start=start, frames=frames)

    @staticmethod
    def _augment(noisy: torch.Tensor, clean: torch.Tensor):
        noise = noisy - clean
        noise_gain = 10.0 ** (random.uniform(-5.0, 5.0) / 20.0)
        noisy = clean + noise_gain * noise
        gain = 10.0 ** (random.uniform(-6.0, 6.0) / 20.0)
        peak = float(torch.maximum(noisy.abs().max(), clean.abs().max()))
        if peak * gain > 0.99:
            gain = 0.99 / max(peak, 1e-8)
        return noisy * gain, clean * gain

    # -------------------------------------------------------------- interface
    def __getitem__(self, idx):
        item = self.manifest[idx]
        noisy_path, clean_path = item["noisy_path"], item["clean_path"]
        n_frames, n_sr = audio_info(noisy_path)
        c_frames, c_sr = audio_info(clean_path)
        if n_sr != c_sr:
            raise ValueError(f"sample rates differ for {noisy_path} ({n_sr}) and {clean_path} ({c_sr})")
        total = min(n_frames, c_frames)
        start, frames = self._choose_region(total, n_sr)

        noisy, _ = self._read(noisy_path, start, frames)
        clean, _ = self._read(clean_path, start, frames)
        noisy = resample(noisy, n_sr, self.sample_rate)
        clean = resample(clean, c_sr, self.sample_rate)
        noisy, clean = self._fit_length(noisy), self._fit_length(clean)

        if self.augment:
            noisy, clean = self._augment(noisy, clean)
        if self.transform:
            noisy = self.transform(noisy)
            clean = self.transform(clean)
        return noisy, clean


def pad_collate(batch):
    """Collate variable-length ``(noisy, clean)`` pairs by zero-padding to the longest.

    Returns ``(noisy [B, C, T], clean [B, C, T], lengths [B])``. Module-level so it can be
    pickled by DataLoader workers on Windows (spawn).
    """
    lengths = torch.tensor([n.shape[-1] for n, _ in batch], dtype=torch.long)
    T = int(lengths.max())
    noisy = torch.stack([F.pad(n, (0, T - n.shape[-1])) for n, _ in batch])
    clean = torch.stack([F.pad(c, (0, T - c.shape[-1])) for _, c in batch])
    return noisy, clean, lengths
