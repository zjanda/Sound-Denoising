"""Write a resampled copy of a VoiceBank-DEMAND style dataset.

    python -m src.data.prepare --data-dir D:/clean_noisy_sound_dataset --out-dir D:/vbd_16k

Every ``clean_*`` and ``noisy_*`` folder under ``--data-dir`` is copied to ``--out-dir``
with each wav resampled to ``--sample-rate`` (16-bit PCM). Existing output files are kept
unless ``--overwrite`` is given. The source is only read.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from tqdm import tqdm

from .audio_io import audio_info, load_audio, save_audio


def prepare_dataset(data_dir, out_dir, sample_rate: int = 16000, overwrite: bool = False,
                    subsets=None) -> int:
    """Resample every wav in the ``clean_*``/``noisy_*`` folders. Returns files written."""
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    if data_dir.resolve() == out_dir.resolve():
        raise ValueError("--out-dir must differ from --data-dir")
    folders = sorted(d for d in data_dir.iterdir()
                     if d.is_dir() and (d.name.startswith("clean_") or d.name.startswith("noisy_")))
    if subsets:
        folders = [d for d in folders if d.name.split("_", 1)[1] in subsets]
    if not folders:
        raise FileNotFoundError(f"no clean_*/noisy_* folders in {data_dir}")
    written = 0
    for folder in folders:
        files = sorted(folder.rglob("*.wav"))
        for src in tqdm(files, desc=folder.name):
            dst = out_dir / folder.name / src.relative_to(folder)
            if dst.exists() and not overwrite:
                try:
                    if audio_info(dst)[1] == sample_rate:
                        continue
                except RuntimeError:
                    pass  # unreadable partial file: rewrite it
            wav, sr = load_audio(src, sample_rate=sample_rate, mono=False)
            save_audio(dst, wav, sr)
            written += 1
    return written


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--sample-rate", type=int, default=16000)
    p.add_argument("--subsets", nargs="*", default=None,
                   help="limit to these subsets, e.g. trainset_28spk_wav testset_wav")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args(argv)
    n = prepare_dataset(args.data_dir, args.out_dir, args.sample_rate, args.overwrite, args.subsets)
    print(f"wrote {n} files to {args.out_dir}")
    return n


if __name__ == "__main__":
    main()
