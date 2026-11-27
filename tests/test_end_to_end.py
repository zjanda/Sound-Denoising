"""train -> resume -> evaluate -> denoise CLI on a tiny synthetic dataset (CPU)."""
import json
import subprocess
import sys
from pathlib import Path

from src.data.audio_io import audio_info
from src.models import load_checkpoint
from src.training import evaluate, train

ROOT = Path(__file__).resolve().parents[1]

TRAIN_ARGS = ['--segment-ms', '500', '--batch-size', '4', '--num-workers', '0', '--device', 'cpu',
              '--base-channels', '8', '--depth', '2', '--steps-per-epoch', '2', '--seed', '1']


def test_train_resume_evaluate_denoise(synthetic_dir, tmp_path):
    run = tmp_path / 'run'
    common = ['--data-dir', str(synthetic_dir), '--out-dir', str(run), *TRAIN_ARGS]

    history = train.main([*common, '--epochs', '1'])
    assert history['epoch'] == [1]
    for name in ('best.pt', 'last.pt', 'history.json', 'config.json', 'training_curves.png'):
        assert (run / name).is_file(), name
    config = json.loads((run / 'config.json').read_text())
    assert config['val_speakers'] == ['p226', 'p287'] and config['val_files'] == 4

    history = train.main([*common, '--epochs', '2', '--resume'])
    assert history['epoch'] == [1, 2]
    assert json.loads((run / 'history.json').read_text())['epoch'] == [1, 2]
    _, last = load_checkpoint(run / 'last.pt', device='cpu')
    assert last['epoch'] == 2 and 'optimizer' in last and 'scheduler' in last
    assert all(abs(v) < 1e6 for v in history['val_loss'])

    eval_dir = tmp_path / 'eval'
    result = evaluate.main(['--checkpoint', str(run / 'best.pt'), '--data-dir', str(synthetic_dir),
                            '--out-dir', str(eval_dir), '--num-samples', '1', '--device', 'cpu'])
    assert result['n_files'] == 3
    assert 'si_sdr_improvement' in result['average']
    assert (eval_dir / 'metrics.json').is_file()
    pngs = list(eval_dir.glob('*_spectrogram.png'))
    wavs = sorted(p.name for p in eval_dir.glob('*.wav'))
    assert len(pngs) == 1 and len(wavs) == 3
    assert any(w.endswith('_denoised.wav') for w in wavs)

    # denoise CLI, run as a real subprocess, on a file and a directory
    noisy_dir = synthetic_dir / 'noisy_testset_wav'
    one_file = sorted(noisy_dir.glob('*.wav'))[0]
    out = tmp_path / 'denoised'
    proc = subprocess.run(
        [sys.executable, '-m', 'src.inference.denoise', str(one_file), str(noisy_dir),
         '--checkpoint', str(run / 'best.pt'), '--out-dir', str(out), '--device', 'cpu'],
        cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr
    outputs = sorted(out.glob('*.wav'))
    assert len(outputs) == 3
    for f in outputs:
        assert audio_info(f) == audio_info(noisy_dir / f.name)
