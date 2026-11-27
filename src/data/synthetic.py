"""Synthetic stand-in for VoiceBank-DEMAND, so everything runs without the real corpus.

    python -m src.data.synthetic --out-dir data/synthetic

Clean signals are speech-like: a harmonic series on a gliding fundamental (90-260 Hz), shaped
by moving formant peaks and a syllable-rate amplitude envelope with pauses. Noise is a mix
of coloured (1/f^a) noise, mains hum with harmonics, and sparse clicks, added at a random
SNR. Files use the VoiceBank-DEMAND layout::

    clean_trainset_28spk_wav/p226_001.wav   noisy_trainset_28spk_wav/p226_001.wav
    clean_testset_wav/p232_001.wav          noisy_testset_wav/p232_001.wav

Training speakers include ``p226`` and ``p287`` so the default validation split works.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .audio_io import save_audio

TRAIN_SPEAKERS = ["p226", "p227", "p228", "p230", "p231", "p233", "p236", "p239", "p243", "p287"]
TEST_SPEAKERS = ["p232", "p257"]


def _speech_like(rng: np.random.Generator, n: int, sr: int) -> np.ndarray:
    t = np.arange(n) / sr
    f0_base = rng.uniform(90, 260)
    # slowly gliding pitch with a little vibrato
    glide = np.interp(t, np.linspace(0, t[-1] + 1e-9, 6), rng.uniform(0.85, 1.15, 6))
    f0 = f0_base * glide * (1 + 0.01 * np.sin(2 * np.pi * rng.uniform(4, 7) * t))
    phase = 2 * np.pi * np.cumsum(f0) / sr
    # two moving formants
    f1 = np.interp(t, np.linspace(0, t[-1] + 1e-9, 5), rng.uniform(300, 900, 5))
    f2 = np.interp(t, np.linspace(0, t[-1] + 1e-9, 5), rng.uniform(1000, 2600, 5))
    sig = np.zeros(n)
    n_harm = int(min(40, (sr / 2 - 200) // f0_base))
    for k in range(1, n_harm + 1):
        fk = k * f0
        amp = (np.exp(-((fk - f1) / 180.0) ** 2) + 0.6 * np.exp(-((fk - f2) / 250.0) ** 2)
               + 0.05 / k)
        amp = amp * (fk < sr / 2 - 100)
        sig += amp * np.sin(k * phase + rng.uniform(0, 2 * np.pi))
    # syllable envelope: 3-6 Hz bursts with occasional pauses
    syl_rate = rng.uniform(3, 6)
    env = np.clip(np.sin(2 * np.pi * syl_rate * t + rng.uniform(0, 2 * np.pi)), 0, None) ** 0.7
    n_blocks = max(1, int(t[-1] * 2))
    gate = np.repeat(rng.random(n_blocks + 1) > 0.2, int(np.ceil(n / (n_blocks + 1))))[:n]
    gate = np.convolve(gate.astype(float), np.ones(400) / 400, mode="same")
    sig = sig * env * gate
    return sig / (np.abs(sig).max() + 1e-8)


def _coloured_noise(rng: np.random.Generator, n: int, alpha: float) -> np.ndarray:
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.arange(spec.size, dtype=float)
    f[0] = 1.0
    spec = spec / f ** (alpha / 2)
    x = np.fft.irfft(spec, n)
    return x / (x.std() + 1e-8)


def _noise(rng: np.random.Generator, n: int, sr: int) -> np.ndarray:
    t = np.arange(n) / sr
    noise = _coloured_noise(rng, n, rng.uniform(0.0, 2.0))
    if rng.random() < 0.6:  # mains hum with harmonics
        mains = rng.choice([50.0, 60.0])
        hum = sum(np.sin(2 * np.pi * mains * k * t + rng.uniform(0, 2 * np.pi)) / k for k in range(1, 6))
        noise = noise + rng.uniform(0.3, 1.5) * hum / (hum.std() + 1e-8)
    if rng.random() < 0.5:  # sparse clicks
        clicks = np.zeros(n)
        idx = rng.integers(0, n, size=max(1, int(rng.uniform(2, 10) * t[-1])))
        clicks[idx] = rng.choice([-1.0, 1.0], size=idx.size) * rng.uniform(3, 8, size=idx.size)
        clicks = np.convolve(clicks, np.exp(-np.arange(40) / 6.0), mode="same")
        noise = noise + clicks
    return noise / (noise.std() + 1e-8)


def make_pair(rng: np.random.Generator, sr: int, duration_s, snr_db) -> tuple[np.ndarray, np.ndarray]:
    n = int(rng.uniform(*duration_s) * sr)
    clean = _speech_like(rng, n, sr)
    noise = _noise(rng, n, sr)
    snr = rng.uniform(*snr_db)
    p_clean = np.mean(clean ** 2) + 1e-12
    noise = noise * np.sqrt(p_clean / (np.mean(noise ** 2) * 10 ** (snr / 10)))
    noisy = clean + noise
    scale = rng.uniform(0.3, 0.9) / (max(np.abs(noisy).max(), np.abs(clean).max()) + 1e-8)
    return (noisy * scale).astype(np.float32), (clean * scale).astype(np.float32)


def make_synthetic_dataset(out_dir, n_train: int = 400, n_test: int = 40, sample_rate: int = 16000,
                           duration_s=(1.5, 3.5), snr_db=(-5.0, 15.0), seed: int = 0,
                           train_speakers=None, test_speakers=None) -> Path:
    """Write a synthetic dataset to ``out_dir`` and return its path.

    Utterances are spread round-robin over the speakers; names are ``pNNN_XXX.wav``.
    """
    out_dir = Path(out_dir)
    rng = np.random.default_rng(seed)
    splits = [("trainset_28spk_wav", n_train, train_speakers or TRAIN_SPEAKERS),
              ("testset_wav", n_test, test_speakers or TEST_SPEAKERS)]
    for subset, count, speakers in splits:
        for i in range(count):
            spk = speakers[i % len(speakers)]
            name = f"{spk}_{i // len(speakers) + 1:03d}.wav"
            noisy, clean = make_pair(rng, sample_rate, duration_s, snr_db)
            save_audio(out_dir / f"clean_{subset}" / name, clean, sample_rate)
            save_audio(out_dir / f"noisy_{subset}" / name, noisy, sample_rate)
    return out_dir


def main(argv=None):
    p = argparse.ArgumentParser(description="Write a synthetic VoiceBank-DEMAND-style dataset.")
    p.add_argument("--out-dir", default="data/synthetic")
    p.add_argument("--n-train", type=int, default=400)
    p.add_argument("--n-test", type=int, default=40)
    p.add_argument("--sample-rate", type=int, default=16000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    out = make_synthetic_dataset(args.out_dir, args.n_train, args.n_test, args.sample_rate, seed=args.seed)
    print(f"wrote synthetic dataset to {out}")


if __name__ == "__main__":
    main()
