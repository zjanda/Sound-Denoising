import numpy as np
import pytest
import torch

from src.inference.denoise import Denoiser, StreamingDenoiser
from src.models import AudioUNet_v3

SMALL_V3 = dict(base_channels=8, depth=3, max_channels=32)


@pytest.fixture
def identity_denoiser():
    # an untrained v3 is the identity, which makes chunking/cross-fade errors visible
    return Denoiser(AudioUNet_v3(device='cpu', **SMALL_V3), sample_rate=16000, device='cpu',
                    chunk_seconds=0.25, overlap_seconds=0.05)


def test_chunked_denoise_is_seamless(identity_denoiser):
    x = 0.3 * torch.randn(2, 16000 + 123)  # stereo, many chunks
    y = identity_denoiser.denoise(x, 16000)
    assert y.shape == x.shape
    assert torch.allclose(y, x, atol=1e-5)


def test_denoise_any_rate_and_type(identity_denoiser):
    x = (0.3 * np.sin(np.linspace(0, 300, 22050))).astype(np.float32)
    y = identity_denoiser.denoise(x, 22050)
    assert isinstance(y, np.ndarray) and y.shape == x.shape
    # a low-frequency tone survives 22.05 -> 16 -> 22.05 kHz resampling
    assert np.abs(y[200:-200] - x[200:-200]).max() < 1e-2


def test_streaming_block_sizes(identity_denoiser):
    s = StreamingDenoiser(identity_denoiser, context_seconds=0.1)
    for n in (160, 1600, 333):
        block = (0.1 * np.random.randn(n)).astype(np.float32)
        out = s.process(block)
        assert out.shape == (n,) and out.dtype == np.float32
        assert np.allclose(out, block, atol=1e-5)
