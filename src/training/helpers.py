"""Data loading, the training loss, and one-epoch train/evaluate loops."""
from __future__ import annotations

import os

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

GRAD_CLIP = 5.0
STFT_RESOLUTIONS = ((256, 64), (512, 128), (1024, 256))


def get_dataloader(dataset, batch_size, shuffle, num_workers=None,
                   device="cuda" if torch.cuda.is_available() else "cpu",
                   debug=False, drop_last=None, collate_fn=None):
    """DataLoader with sensible defaults.

    ``num_workers=None`` picks ``min(4, cpu_count // 2)``; ``debug=True`` forces 0 workers.
    ``drop_last`` defaults to ``shuffle`` (drop the ragged batch for training only).
    """
    if num_workers is None:
        num_workers = min(4, max(1, (os.cpu_count() or 2) // 2))
    if debug:
        num_workers = 0
    if drop_last is None:
        drop_last = bool(shuffle)
    pin = torch.cuda.is_available() and 'cuda' in str(device)
    return DataLoader(dataset,
                      batch_size=batch_size,
                      shuffle=shuffle,
                      num_workers=num_workers,
                      persistent_workers=(num_workers > 0),
                      prefetch_factor=2 if num_workers > 0 else None,
                      pin_memory=pin,
                      drop_last=drop_last,
                      collate_fn=collate_fn)


def stft_mag(x, n_fft, hop):
    win = torch.hann_window(n_fft, device=x.device, dtype=x.dtype)
    X = torch.stft(x.reshape(-1, x.shape[-1]), n_fft=n_fft, hop_length=hop, window=win,
                   return_complex=True, center=True)
    return X.abs()


def mr_stft_loss(pred, target, eps=1e-5):
    """Multi-resolution STFT loss: L1 on magnitudes + 0.1 x L1 on log-magnitudes,
    averaged over (n_fft, hop) = (256, 64), (512, 128), (1024, 256)."""
    loss = 0.0
    for n_fft, hop in STFT_RESOLUTIONS:
        p, t = stft_mag(pred, n_fft, hop), stft_mag(target, n_fft, hop)
        loss = loss + F.l1_loss(p, t) + 0.1 * F.l1_loss(torch.log(p.clamp_min(eps)),
                                                        torch.log(t.clamp_min(eps)))
    return loss / len(STFT_RESOLUTIONS)


def rms(x, eps=1e-8):
    return torch.sqrt(torch.mean(x**2, dim=(-1, -2), keepdim=True) + eps)


def denoise_loss(pred, target):
    """Default training/validation loss: time-domain L1+MSE, MR-STFT, and a small gain term."""
    L_time = 0.5 * F.l1_loss(pred, target) + 0.5 * F.mse_loss(pred, target)
    L_spec = mr_stft_loss(pred, target)
    L_gain = F.mse_loss(rms(pred), rms(target))
    return L_time + 0.5 * L_spec + 0.01 * L_gain


def model_device(model):
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device('cpu')


def _unpack(batch, device):
    noisy, clean = batch[0], batch[1]
    B = noisy.shape[0]
    noisy = noisy.reshape(B, 1, -1).to(device, non_blocking=True)
    clean = clean.reshape(B, 1, -1).to(device, non_blocking=True)
    return noisy, clean


def train_model(model, loader, optimizer, loss_fn=None, plot_updater=None, max_batches=None):
    """One training epoch. Returns the sample-weighted mean loss.

    ``loss_fn`` defaults to :func:`denoise_loss`; the model's own ``loss_fn`` is never
    swapped in implicitly. Gradients are clipped to norm 5.0.
    """
    loss_fn = loss_fn or denoise_loss
    device = model_device(model)
    model.train()
    total_loss, samples = 0.0, 0
    total = len(loader) if max_batches is None else min(len(loader), max_batches)
    pbar = tqdm(loader, desc='Training', total=total, leave=False)
    for i, batch in enumerate(pbar):
        if max_batches is not None and i >= max_batches:
            break
        noisy, clean = _unpack(batch, device)
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model(noisy), clean)
        if not torch.isfinite(loss):
            raise FloatingPointError(f'non-finite training loss at batch {i}: {loss.item()}')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()

        samples += noisy.shape[0]
        total_loss += loss.item() * noisy.shape[0]
        avg_loss = total_loss / max(1, samples)
        pbar.set_postfix(loss=f'{avg_loss:.4f}')
        if plot_updater is not None:
            plot_updater(avg_loss)
    return total_loss / max(1, samples)


@torch.no_grad()
def evaluate_model(model, loader, loss_fn=None, plot_updater=None):
    """Mean loss over ``loader`` in eval mode (``loss_fn`` defaults to :func:`denoise_loss`)."""
    loss_fn = loss_fn or denoise_loss
    device = model_device(model)
    model.eval()
    total_loss, samples = 0.0, 0
    for batch in tqdm(loader, desc='Validating', leave=False):
        noisy, clean = _unpack(batch, device)
        loss = loss_fn(model(noisy), clean)
        samples += noisy.shape[0]
        total_loss += float(loss) * noisy.shape[0]
        if plot_updater is not None:
            plot_updater(total_loss / max(1, samples))
    return total_loss / max(1, samples)
