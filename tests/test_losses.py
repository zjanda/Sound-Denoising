import math

import pytest
import torch

from src.training import (compute_metrics, denoise_loss, l1_loss, mr_stft_loss, mse_loss,
                          si_sdr, si_sdr_loss, spectral_l1)
from src.training.metrics import average_metrics, snr_db


def _signals(T=8000, seed=0):
    g = torch.Generator().manual_seed(seed)
    t = torch.arange(T) / 16000
    clean = (0.3 * torch.sin(2 * math.pi * 220 * t) + 0.1 * torch.sin(2 * math.pi * 660 * t)).view(1, 1, T)
    noise = 0.1 * torch.randn(1, 1, T, generator=g)
    return clean.repeat(2, 1, 1), noise.repeat(2, 1, 1)


@pytest.mark.parametrize('fn', [denoise_loss, mr_stft_loss, spectral_l1, l1_loss, mse_loss])
def test_zero_for_identical(fn):
    clean, _ = _signals()
    assert float(fn(clean, clean)) == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize('fn', [denoise_loss, mr_stft_loss, spectral_l1, si_sdr_loss])
def test_lower_for_better_estimates(fn):
    clean, noise = _signals()
    assert float(fn(clean + 0.2 * noise, clean)) < float(fn(clean + 1.0 * noise, clean))


def test_si_sdr_scale_invariance_and_sign():
    clean, noise = _signals()
    est = clean + noise
    base = si_sdr(est, clean)
    assert base.shape == (2,)
    assert torch.allclose(si_sdr(3.0 * est, clean), base, atol=1e-4)
    assert torch.allclose(si_sdr(est, 0.25 * clean), base, atol=1e-4)
    assert torch.allclose(si_sdr_loss(est, clean), -base.mean())
    # a DC offset does not matter either (zero-mean)
    assert torch.allclose(si_sdr(est + 0.5, clean), base, atol=1e-3)


@pytest.mark.parametrize('target_db', [-5.0, 0.0, 10.0, 20.0])
def test_si_sdr_known_value(target_db):
    clean, noise = _signals(seed=1)
    c = clean[0, 0] - clean[0, 0].mean()
    n = noise[0, 0] - noise[0, 0].mean()
    n = n - (n @ c) / (c @ c) * c  # orthogonal to the target
    n = n * torch.sqrt((c @ c) / (n @ n) / 10 ** (target_db / 10))
    assert float(si_sdr(c + n, c)) == pytest.approx(target_db, abs=1e-3)


@pytest.mark.parametrize('fn', [denoise_loss, si_sdr_loss, mr_stft_loss])
def test_finite_gradients(fn):
    clean, noise = _signals()
    for pred0 in (clean + noise, torch.zeros_like(clean)):
        pred = pred0.clone().requires_grad_(True)
        loss = fn(pred, clean)
        loss.backward()
        assert torch.isfinite(loss)
        assert torch.isfinite(pred.grad).all()


def test_metrics():
    clean, noise = _signals()
    clean, noise = clean[0, 0], noise[0, 0]
    noisy = clean + noise
    m = compute_metrics(noisy, clean + 0.3 * noise, clean, 16000)
    assert m['si_sdr_improvement'] > 5
    assert m['snr_improvement'] == pytest.approx(-20 * math.log10(0.3), abs=1e-3)
    assert 'stoi_noisy' in m  # pystoi is a requirement
    same = compute_metrics(noisy, noisy, clean, 16000, perceptual=False)
    assert same['si_sdr_improvement'] == pytest.approx(0.0, abs=1e-6)
    assert 'stoi_noisy' not in same
    assert snr_db(clean, clean) > 80
    avg = average_metrics([{'a': 1.0, 'b': 2.0}, {'a': 3.0}])
    assert avg == {'a': 2.0, 'b': 2.0}
