"""Denoise audio with a trained checkpoint.

    python -m src.inference.denoise noisy.wav more_noisy/ --checkpoint runs/v3/best.pt --out-dir denoised

Files keep their sample rate and channel count. Directories are searched recursively for
``.wav`` files and their relative layout is kept under ``--out-dir``.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from src.data.audio_io import load_audio, resample, save_audio
from src.models.checkpoint import load_checkpoint


class Denoiser:
    """Run a model on audio of any length, sample rate and channel count.

    Long inputs are processed in chunks of ``chunk_seconds`` that overlap by
    ``overlap_seconds`` and are cross-faded linearly, which bounds memory use.
    """

    def __init__(self, model, sample_rate: int = 16000, device=None,
                 chunk_seconds: float = 4.0, overlap_seconds: float = 0.5):
        self.device = torch.device(device) if device is not None else next(model.parameters()).device
        self.model = model.to(self.device).eval()
        self.sample_rate = int(sample_rate)
        self.chunk = int(chunk_seconds * self.sample_rate)
        self.overlap = int(overlap_seconds * self.sample_rate)
        if not 0 <= self.overlap < self.chunk:
            raise ValueError('need 0 <= overlap < chunk')

    @classmethod
    def from_checkpoint(cls, path, device=None, **kw) -> 'Denoiser':
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        model, ckpt = load_checkpoint(path, device=device)
        return cls(model, sample_rate=ckpt.get('sample_rate', 16000), device=device, **kw)

    @torch.no_grad()
    def _run(self, x: torch.Tensor) -> torch.Tensor:
        """``x``: ``[C, T]`` at the model rate -> ``[C, T]``."""
        C, T = x.shape
        x = x.to(self.device)
        if T <= self.chunk:
            return self.model(x.unsqueeze(1)).squeeze(1)
        hop = self.chunk - self.overlap
        out = torch.zeros_like(x)
        weight = torch.zeros(T, device=self.device)
        start = 0
        while True:
            end = min(start + self.chunk, T)
            seg = self.model(x[:, start:end].unsqueeze(1)).squeeze(1)
            w = torch.ones(end - start, device=self.device)
            ov = min(self.overlap, end - start)
            if start > 0 and ov > 0:
                w[:ov] = torch.linspace(0, 1, ov + 2, device=self.device)[1:-1]
            if end < T and ov > 0:
                w[-ov:] = torch.minimum(w[-ov:], torch.linspace(1, 0, ov + 2, device=self.device)[1:-1])
            out[:, start:end] += seg * w
            weight[start:end] += w
            if end >= T:
                break
            start += hop
        return out / weight.clamp_min(1e-8)

    def denoise(self, waveform, sr: int):
        """Denoise ``waveform`` (``[T]`` or ``[C, T]``, tensor or numpy) recorded at ``sr``.

        Returns the same type and shape, at the same sample rate.
        """
        is_numpy = not isinstance(waveform, torch.Tensor)
        x = torch.as_tensor(np.asarray(waveform) if is_numpy else waveform).float()
        one_d = x.dim() == 1
        if one_d:
            x = x.unsqueeze(0)
        T = x.shape[-1]
        y = resample(x.cpu(), sr, self.sample_rate)
        y = self._run(y).cpu()
        y = resample(y, self.sample_rate, sr)
        if y.shape[-1] < T:
            y = torch.nn.functional.pad(y, (0, T - y.shape[-1]))
        y = y[..., :T]
        if one_d:
            y = y.squeeze(0)
        return y.numpy() if is_numpy else y

    def denoise_file(self, in_path, out_path) -> Path:
        wav, sr = load_audio(in_path, sample_rate=None, mono=False)
        save_audio(out_path, self.denoise(wav, sr), sr)
        return Path(out_path)


class StreamingDenoiser:
    """Block-in, same-size-block-out denoising for live audio at the model's sample rate.

    Each call runs the model on ``context_seconds`` of past audio plus the new block and
    returns the part corresponding to the new block. The model sees no future samples, so
    quality near block edges is lower than offline; larger contexts cost more compute.
    """

    def __init__(self, denoiser: Denoiser, context_seconds: float = 1.0):
        self.denoiser = denoiser
        self.context = int(context_seconds * denoiser.sample_rate)
        self.reset()

    def reset(self):
        self._buffer = np.zeros(self.context, dtype=np.float32)

    @torch.no_grad()
    def process(self, block) -> np.ndarray:
        """``block``: 1-D float array (mono). Returns a denoised array of the same size."""
        block = np.asarray(block, dtype=np.float32).reshape(-1)
        n = block.size
        audio = np.concatenate([self._buffer, block])
        self._buffer = audio[-self.context:] if self.context > 0 else self._buffer
        x = torch.from_numpy(audio).to(self.denoiser.device).view(1, 1, -1)
        y = self.denoiser.model(x).view(-1)[-n:]
        return y.cpu().numpy().astype(np.float32)


def collect_inputs(inputs) -> list[tuple[Path, Path]]:
    """Expand files/directories into ``(input_path, relative_output_path)`` pairs."""
    pairs = []
    for item in inputs:
        p = Path(item)
        if p.is_dir():
            for f in sorted(p.rglob('*.wav')):
                pairs.append((f, f.relative_to(p)))
        elif p.is_file():
            pairs.append((p, Path(p.name)))
        else:
            raise FileNotFoundError(p)
    return pairs


def main(argv=None) -> list[Path]:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('inputs', nargs='+', help='wav files and/or directories')
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--out-dir', default='denoised')
    p.add_argument('--device', default=None)
    p.add_argument('--chunk-seconds', type=float, default=4.0)
    args = p.parse_args(argv)

    denoiser = Denoiser.from_checkpoint(args.checkpoint, device=args.device,
                                        chunk_seconds=args.chunk_seconds)
    out_dir = Path(args.out_dir)
    written = []
    for src, rel in collect_inputs(args.inputs):
        dst = out_dir / rel
        if dst.resolve() == src.resolve():
            raise ValueError(f'refusing to overwrite the input {src}; choose another --out-dir')
        written.append(denoiser.denoise_file(src, dst))
        print(f'{src} -> {dst}')
    return written


if __name__ == '__main__':
    main()
