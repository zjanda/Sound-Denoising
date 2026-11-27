"""Evaluate a checkpoint on full test utterances.

    python -m src.training.evaluate --checkpoint runs/v3/best.pt --data-dir D:/vbd_16k

Prints a noisy / denoised / change table, and writes ``metrics.json`` plus, for the first
``--num-samples`` files, ``<name>_noisy.wav``, ``<name>_denoised.wav``, ``<name>_clean.wav``
and a three-panel spectrogram figure ``<name>_spectrogram.png`` to ``--out-dir``
(default: ``<checkpoint folder>/eval``).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')

import torch  # noqa: E402
from tqdm import tqdm  # noqa: E402

from src.data.audio_io import load_audio, save_audio  # noqa: E402
from src.data.manifest import create_manifest, get_data_dir  # noqa: E402
from src.demonstrative.data_visualization import plot_spectrogram_comparison  # noqa: E402
from src.inference.denoise import Denoiser  # noqa: E402
from src.training.metrics import average_metrics, compute_metrics  # noqa: E402

TABLE_ROWS = [('SI-SDR (dB)', 'si_sdr'), ('SNR (dB)', 'snr'), ('STOI', 'stoi'), ('PESQ', 'pesq')]


def format_table(avg: dict) -> str:
    lines = [f"{'metric':<14}{'noisy':>10}{'denoised':>10}{'change':>10}", '-' * 44]
    for label, key in TABLE_ROWS:
        if f'{key}_noisy' in avg:
            a, b = avg[f'{key}_noisy'], avg[f'{key}_denoised']
            lines.append(f'{label:<14}{a:>10.3f}{b:>10.3f}{b - a:>+10.3f}')
    return '\n'.join(lines)


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--data-dir', default=None,
                   help='dataset root (default: $VOICEBANK_DEMAND_DIR or the workspace file)')
    p.add_argument('--subset', default='testset_wav')
    p.add_argument('--out-dir', default=None)
    p.add_argument('--num-samples', type=int, default=5, help='files to save audio and figures for')
    p.add_argument('--max-files', type=int, default=None)
    p.add_argument('--device', default=None)
    p.add_argument('--no-perceptual', action='store_true', help='skip STOI/PESQ')
    args = p.parse_args(argv)

    data_dir = Path(args.data_dir or get_data_dir())
    out_dir = Path(args.out_dir) if args.out_dir else Path(args.checkpoint).parent / 'eval'
    out_dir.mkdir(parents=True, exist_ok=True)
    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')

    denoiser = Denoiser.from_checkpoint(args.checkpoint, device=device)
    sr = denoiser.sample_rate
    manifest = create_manifest(None, data_dir, args.subset, save=False)
    if args.max_files:
        manifest = manifest[:args.max_files]
    if not manifest:
        raise SystemExit(f'no files found in {data_dir} / {args.subset}')

    per_file = []
    for i, item in enumerate(tqdm(manifest, desc='Evaluating')):
        noisy, _ = load_audio(item['noisy_path'], sample_rate=sr)
        clean, _ = load_audio(item['clean_path'], sample_rate=sr)
        n = min(noisy.shape[-1], clean.shape[-1])
        noisy, clean = noisy[..., :n], clean[..., :n]
        denoised = denoiser.denoise(noisy, sr)
        m = compute_metrics(noisy, denoised, clean, sr, perceptual=not args.no_perceptual)
        name = Path(item['clean_path']).stem
        per_file.append({'file': name, **m})
        if i < args.num_samples:
            save_audio(out_dir / f'{name}_noisy.wav', noisy, sr)
            save_audio(out_dir / f'{name}_denoised.wav', denoised, sr)
            save_audio(out_dir / f'{name}_clean.wav', clean, sr)
            plot_spectrogram_comparison(noisy, clean, denoised, sr,
                                        title=f"{name}: SI-SDR {m['si_sdr_noisy']:.1f} -> "
                                              f"{m['si_sdr_denoised']:.1f} dB",
                                        save_path=out_dir / f'{name}_spectrogram.png')

    avg = average_metrics([{k: v for k, v in f.items() if k != 'file'} for f in per_file])
    result = {'checkpoint': str(args.checkpoint), 'data_dir': str(data_dir), 'subset': args.subset,
              'sample_rate': sr, 'n_files': len(per_file), 'average': avg, 'per_file': per_file}
    (out_dir / 'metrics.json').write_text(json.dumps(result, indent=2))
    print(f'\n{len(per_file)} files from {data_dir}/{args.subset}\n')
    print(format_table(avg))
    print(f'\nwrote {out_dir / "metrics.json"}')
    return result


if __name__ == '__main__':
    main()
