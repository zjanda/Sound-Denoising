"""Objective speech-enhancement metrics."""
from __future__ import annotations

import warnings

import numpy as np
import torch

from .loss_functions import si_sdr


def _to_numpy(x) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().float().numpy()
    return np.asarray(x, dtype=np.float64).reshape(-1)


def snr_db(estimate, reference, eps=1e-10) -> float:
    """Plain SNR of ``estimate`` w.r.t. ``reference`` in dB (not scale-invariant)."""
    est, ref = _to_numpy(estimate), _to_numpy(reference)
    n = min(est.size, ref.size)
    est, ref = est[:n], ref[:n]
    return float(10 * np.log10((np.sum(ref ** 2) + eps) / (np.sum((ref - est) ** 2) + eps)))


def _si_sdr(estimate, reference) -> float:
    est, ref = _to_numpy(estimate), _to_numpy(reference)
    n = min(est.size, ref.size)
    return float(si_sdr(torch.from_numpy(est[:n]), torch.from_numpy(ref[:n])))


def _stoi(ref, est, sr):
    try:
        from pystoi import stoi
    except ImportError:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return float(stoi(ref, est, sr, extended=False))


def _pesq(ref, est, sr):
    if sr not in (8000, 16000):
        return None
    try:
        from pesq import pesq
    except ImportError:
        return None
    try:
        return float(pesq(sr, ref, est, 'wb' if sr == 16000 else 'nb'))
    except Exception:  # pesq raises on silent / too-short input
        return None


def compute_metrics(noisy, denoised, clean, sample_rate, perceptual=True) -> dict:
    """Metrics for one utterance (1-D or ``[1, T]`` arrays/tensors).

    Always returns ``si_sdr_noisy``, ``si_sdr_denoised``, ``si_sdr_improvement``,
    ``snr_noisy``, ``snr_denoised``, ``snr_improvement``. With ``perceptual=True`` it adds
    ``stoi_*`` if ``pystoi`` imports and ``pesq_*`` if ``pesq`` imports (8/16 kHz only).
    """
    noisy, denoised, clean = _to_numpy(noisy), _to_numpy(denoised), _to_numpy(clean)
    n = min(noisy.size, denoised.size, clean.size)
    noisy, denoised, clean = noisy[:n], denoised[:n], clean[:n]
    m = {
        'si_sdr_noisy': _si_sdr(noisy, clean),
        'si_sdr_denoised': _si_sdr(denoised, clean),
        'snr_noisy': snr_db(noisy, clean),
        'snr_denoised': snr_db(denoised, clean),
    }
    m['si_sdr_improvement'] = m['si_sdr_denoised'] - m['si_sdr_noisy']
    m['snr_improvement'] = m['snr_denoised'] - m['snr_noisy']
    if perceptual:
        for name, fn in (('stoi', _stoi), ('pesq', _pesq)):
            a, b = fn(clean, noisy, sample_rate), fn(clean, denoised, sample_rate)
            if a is not None and b is not None:
                m[f'{name}_noisy'], m[f'{name}_denoised'] = a, b
                m[f'{name}_improvement'] = b - a
    return m


def average_metrics(metrics_list) -> dict:
    """Mean of each key over a list of metric dicts (keys missing in some items are averaged
    over the items that have them)."""
    keys = []
    for m in metrics_list:
        keys.extend(k for k in m if k not in keys)
    out = {}
    for k in keys:
        vals = [m[k] for m in metrics_list if k in m and m[k] is not None]
        if vals:
            out[k] = float(np.mean(vals))
    return out
