import json
import os
import random

import numpy as np
import pytest
import torch

from src.data import (AudioDataset, audio_info, create_manifest, get_data_dir, load_audio,
                      load_manifest, pad_collate, reroot_manifest, save_audio, split_by_speaker)


def _write_pair(root, name, clean, noisy, sr, subset='trainset_28spk_wav'):
    save_audio(root / f'clean_{subset}' / name, clean, sr)
    save_audio(root / f'noisy_{subset}' / name, noisy, sr)


def _ramp_pair(n, scale=0.5):
    """A clean signal that is unique at every position, and noisy = scale * clean."""
    rng = np.random.default_rng(0)
    clean = (0.8 * np.cumsum(rng.standard_normal(n)) / np.sqrt(n)).astype(np.float32)
    clean = 0.9 * clean / np.abs(clean).max()
    return clean, (scale * clean).astype(np.float32)


def _manifest(root, name, subset='trainset_28spk_wav'):
    return [{'clean_path': str(root / f'clean_{subset}' / name),
             'noisy_path': str(root / f'noisy_{subset}' / name)}]


# ----------------------------------------------------------------------------- audio io
def test_audio_io_round_trip(tmp_path):
    x = (0.5 * np.sin(np.linspace(0, 200, 4800))).astype(np.float32)
    stereo = np.stack([x, -x])
    save_audio(tmp_path / 'deep' / 'a.wav', stereo, 48000)
    assert audio_info(tmp_path / 'deep' / 'a.wav') == (4800, 48000)
    y, sr = load_audio(tmp_path / 'deep' / 'a.wav', mono=False)
    assert sr == 48000 and y.shape == (2, 4800) and y.dtype == torch.float32
    assert np.allclose(y.numpy(), stereo, atol=1e-4)
    mono, _ = load_audio(tmp_path / 'deep' / 'a.wav')
    assert mono.shape == (1, 4800) and mono.abs().max() < 1e-4
    part, _ = load_audio(tmp_path / 'deep' / 'a.wav', mono=False, start=100, frames=50)
    assert np.allclose(part.numpy(), stereo[:, 100:150], atol=1e-4)
    r, sr16 = load_audio(tmp_path / 'deep' / 'a.wav', sample_rate=16000)
    assert sr16 == 16000 and r.shape == (1, 1600)


# ------------------------------------------------------------------------------ dataset
@pytest.mark.parametrize('native_sr', [16000, 48000])
def test_random_crop_keeps_noisy_and_clean_aligned(tmp_path, native_sr):
    """Regression test: the original code cropped noisy and clean at different offsets."""
    clean, noisy = _ramp_pair(native_sr * 2)
    _write_pair(tmp_path, 'p226_001.wav', clean, noisy, native_sr)
    ds = AudioDataset(_manifest(tmp_path, 'p226_001.wav'), segment_ms=250, sample_rate=16000,
                      random_crop=True)
    random.seed(0)
    starts = set()
    for _ in range(20):
        n, c = ds[0]
        assert n.shape == c.shape == (1, 4000)
        assert torch.allclose(n, 0.5 * c, atol=2e-4), 'noisy and clean crops are misaligned'
        starts.add(round(float(c[0, 0]), 4))
    assert len(starts) > 5, 'crop position should vary'


def test_centre_crop_is_deterministic(tmp_path):
    clean, noisy = _ramp_pair(16000)
    _write_pair(tmp_path, 'p226_001.wav', clean, noisy, 16000)
    ds = AudioDataset(_manifest(tmp_path, 'p226_001.wav'), segment_ms=250, random_crop=False)
    a, b = ds[0], ds[0]
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    start = (16000 - 4000) // 2
    assert np.allclose(a[1][0].numpy(), clean[start:start + 4000], atol=1e-4)


def test_short_files_are_zero_padded(tmp_path):
    clean, noisy = _ramp_pair(1000)
    _write_pair(tmp_path, 'p226_001.wav', clean, noisy, 16000)
    n, c = AudioDataset(_manifest(tmp_path, 'p226_001.wav'), segment_ms=250)[0]
    assert n.shape == c.shape == (1, 4000)
    assert torch.count_nonzero(c[0, 1000:]) == 0
    assert np.allclose(c[0, :1000].numpy(), clean, atol=1e-4)


def test_resampling_and_full_length(tmp_path):
    clean, noisy = _ramp_pair(48000 + 300)  # 1.00625 s at 48 kHz
    _write_pair(tmp_path, 'p226_001.wav', clean, noisy, 48000)
    m = _manifest(tmp_path, 'p226_001.wav')
    n, c = AudioDataset(m, segment_ms=500, sample_rate=16000)[0]
    assert n.shape == c.shape == (1, 8000)
    n, c = AudioDataset(m, segment_ms=None, sample_rate=16000)[0]
    assert n.shape == c.shape == (1, 16100)
    assert torch.allclose(n, 0.5 * c, atol=2e-4)


def test_augmentation(tmp_path):
    rng = np.random.default_rng(1)
    clean = (0.4 * np.sin(np.linspace(0, 400, 16000))).astype(np.float32)
    noise = (0.3 * rng.standard_normal(16000)).astype(np.float32)
    _write_pair(tmp_path, 'p226_001.wav', clean, np.clip(clean + noise, -1, 1), 16000)
    m = _manifest(tmp_path, 'p226_001.wav')
    plain_n, plain_c = AudioDataset(m, segment_ms=None)[0]
    ds = AudioDataset(m, segment_ms=None, augment=True)
    random.seed(3)
    ratios = []
    for _ in range(10):
        n, c = ds[0]
        assert n.abs().max() <= 1.0 and c.abs().max() <= 1.0
        g = float((c * plain_c).sum() / (plain_c * plain_c).sum())
        assert torch.allclose(c, g * plain_c, atol=1e-4)  # clean only gets the overall gain
        noise_gain = float((n - c).norm() / (g * (plain_n - plain_c).norm()))
        assert 10 ** (-5.01 / 20) <= noise_gain <= 10 ** (5.01 / 20)
        ratios.append(noise_gain)
    assert np.std(ratios) > 0.01


def test_pad_collate():
    batch = [(torch.ones(1, 5), torch.ones(1, 5)), (torch.ones(1, 3), torch.ones(1, 3))]
    n, c, lengths = pad_collate(batch)
    assert n.shape == c.shape == (2, 1, 5)
    assert lengths.tolist() == [5, 3]
    assert n[1, 0, 3:].abs().sum() == 0


# ----------------------------------------------------------------------------- manifest
def test_manifest_pairing_and_split(synthetic_dir, tmp_path):
    out = tmp_path / 'm.json'
    m = create_manifest(str(out), synthetic_dir, 'trainset_28spk_wav')
    assert len(m) == 20
    assert m == sorted(m, key=lambda d: d['clean_path'])
    for item in m:
        assert os.path.basename(item['clean_path']) == os.path.basename(item['noisy_path'])
        assert '/clean_trainset_28spk_wav/' in item['clean_path']
        assert '/noisy_trainset_28spk_wav/' in item['noisy_path']
    assert json.loads(out.read_text()) == m
    assert load_manifest(out) == m
    assert create_manifest(None, synthetic_dir, 'clean_trainset_28spk_wav') == m

    train, val = split_by_speaker(m, ['p226', 'p287'])
    assert len(train) + len(val) == 20 and len(val) == 4
    assert all(os.path.basename(v['clean_path'])[:4] in ('p226', 'p287') for v in val)
    assert not any(os.path.basename(t['clean_path'])[:4] in ('p226', 'p287') for t in train)


def test_manifest_missing_folder(tmp_path):
    (tmp_path / 'clean_testset_wav').mkdir()
    with pytest.raises(FileNotFoundError):
        create_manifest(None, tmp_path, 'testset_wav')
    with pytest.raises(FileNotFoundError):
        create_manifest(None, tmp_path, 'trainset_28spk_wav')


def test_reroot_manifest_windows_paths(tmp_path):
    m = [{'clean_path': 'D:\\old\\root\\clean_testset_wav\\p232_001.wav',
          'noisy_path': 'D:/old/root/noisy_testset_wav/p232_001.wav'}]
    r = reroot_manifest(m, '/new/place')
    assert r[0]['clean_path'] == '/new/place/clean_testset_wav/p232_001.wav'
    assert r[0]['noisy_path'] == '/new/place/noisy_testset_wav/p232_001.wav'
    p = tmp_path / 'm.json'
    p.write_text(json.dumps(m))
    assert load_manifest(p, data_dir='/new/place') == r


def test_get_data_dir(monkeypatch, tmp_path):
    cwd = os.getcwd()
    monkeypatch.setenv('VOICEBANK_DEMAND_DIR', str(tmp_path))
    assert get_data_dir() == str(tmp_path)
    monkeypatch.delenv('VOICEBANK_DEMAND_DIR')
    # falls back to the second folder of the repo's workspace file
    assert get_data_dir().rstrip('/').endswith('clean_noisy_sound_dataset')
    assert os.getcwd() == cwd
