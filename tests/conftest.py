import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')

import pytest  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.synthetic import make_synthetic_dataset  # noqa: E402

torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))


@pytest.fixture(scope='session')
def synthetic_dir(tmp_path_factory):
    """Small synthetic VoiceBank-DEMAND-layout dataset (16 kHz, short files)."""
    out = tmp_path_factory.mktemp('synthetic')
    make_synthetic_dataset(out, n_train=20, n_test=3, sample_rate=16000,
                           duration_s=(0.6, 1.2), seed=123)
    return out
