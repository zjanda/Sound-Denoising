"""Train a denoiser.

    python -m src.training.train --data-dir D:/vbd_16k --out-dir runs/v3
    python -m src.training.train --synthetic --epochs 12 --out-dir runs/synthetic

Uses AdamW + ReduceLROnPlateau(factor=0.5, patience=3) and ``denoise_loss`` for both
training and validation, reports validation SI-SDR improvement every epoch, and stops early
after ``--patience`` epochs without a better validation loss. Every epoch writes ``best.pt``,
``last.pt`` (with optimizer/scheduler/history for ``--resume``), ``history.json``,
``config.json`` and ``training_curves.png`` to ``--out-dir``.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
import warnings
from pathlib import Path

import numpy as np
import torch

from src.data.dataset import AudioDataset
from src.data.manifest import create_manifest, get_data_dir, split_by_speaker
from src.data.synthetic import make_synthetic_dataset
from src.models.checkpoint import build_model, load_checkpoint, save_checkpoint
from src.training.helpers import denoise_loss, get_dataloader, model_device, train_model
from src.training.loss_functions import si_sdr

DEFAULT_SYNTHETIC_DIR = 'data/synthetic'


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    d = p.add_argument_group('data')
    d.add_argument('--data-dir', default=None,
                   help='dataset root (default: $VOICEBANK_DEMAND_DIR or the workspace file; '
                        f'with --synthetic: {DEFAULT_SYNTHETIC_DIR})')
    d.add_argument('--subset', nargs='+', default=['trainset_28spk_wav'],
                   help='one or more training subsets, combined (validation speakers are taken from all of them)')
    d.add_argument('--val-speakers', nargs='+', default=['p226', 'p287'])
    d.add_argument('--synthetic', action='store_true',
                   help='use (and create if missing) a synthetic dataset at --data-dir')
    d.add_argument('--max-samples', type=int, default=None, help='limit the number of training files')
    d.add_argument('--segment-ms', type=int, default=2000)
    d.add_argument('--sample-rate', type=int, default=16000)
    d.add_argument('--no-augment', action='store_true')
    d.add_argument('--num-workers', type=int, default=None)
    m = p.add_argument_group('model')
    m.add_argument('--model', default='v3', choices=['v1', 'v2', 'v3'])
    m.add_argument('--base-channels', type=int, default=32, help='v3 only')
    m.add_argument('--depth', type=int, default=4, help='v3 only')
    o = p.add_argument_group('optimisation')
    o.add_argument('--epochs', type=int, default=50)
    o.add_argument('--batch-size', type=int, default=16)
    o.add_argument('--lr', type=float, default=3e-4)
    o.add_argument('--weight-decay', type=float, default=1e-4)
    o.add_argument('--patience', type=int, default=8, help='early-stopping patience (epochs)')
    o.add_argument('--steps-per-epoch', type=int, default=None, help='limit training batches per epoch')
    o.add_argument('--scheduler', default='plateau', choices=['plateau', 'cosine'],
                   help='plateau: ReduceLROnPlateau(factor=0.5, patience=3) on validation loss; '
                        'cosine: linear warm-up, then cosine decay to --min-lr at --epochs')
    o.add_argument('--warmup-epochs', type=int, default=0, help='cosine only')
    o.add_argument('--min-lr', type=float, default=1e-6, help='cosine only: final learning rate')
    o.add_argument('--seed', type=int, default=0)
    o.add_argument('--device', default=None, help="default: 'cuda' if available else 'cpu'")
    o.add_argument('--out-dir', default='runs/v3')
    o.add_argument('--resume', nargs='?', const='auto', default=None,
                   help='resume from a last.pt (default: <out-dir>/last.pt)')
    return p


def build_scheduler(optimizer, args):
    """Learning-rate schedule stepped once per epoch (see ``--scheduler``)."""
    if args.scheduler == 'plateau':
        return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)
    floor = args.min_lr / args.lr

    def factor(step: int) -> float:  # step = number of epochs already finished
        if step < args.warmup_epochs:
            return (step + 1) / (args.warmup_epochs + 1)
        # first epoch after warm-up trains at the full rate, the last one at --min-lr
        span = max(1, args.epochs - args.warmup_epochs - 1)
        progress = min(1.0, (step - args.warmup_epochs) / span)
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def resolve_data_dir(args) -> Path:
    if args.synthetic:
        data_dir = Path(args.data_dir or DEFAULT_SYNTHETIC_DIR)
        if not (data_dir / f'clean_{args.subset[0]}').is_dir():
            print(f'Creating synthetic dataset in {data_dir} ...')
            make_synthetic_dataset(data_dir, sample_rate=args.sample_rate, seed=args.seed)
        return data_dir
    return Path(args.data_dir or get_data_dir())


def build_datasets(args, data_dir: Path):
    manifest = [item for subset in args.subset
                for item in create_manifest(None, data_dir, subset, save=False)]
    train_m, val_m = split_by_speaker(manifest, args.val_speakers)
    if not val_m:
        warnings.warn(f'no files from validation speakers {args.val_speakers}; '
                      'holding out the last 10% of files instead')
        n_val = max(1, len(manifest) // 10)
        train_m, val_m = manifest[:-n_val], manifest[-n_val:]
    if args.max_samples:
        val_m = val_m[:max(1, args.max_samples // 5)]
    train_ds = AudioDataset(train_m, segment_ms=args.segment_ms, sample_rate=args.sample_rate,
                            max_samples=args.max_samples, random_crop=True,
                            augment=not args.no_augment)
    val_ds = AudioDataset(val_m, segment_ms=args.segment_ms, sample_rate=args.sample_rate,
                          random_crop=False, augment=False)
    return train_ds, val_ds


@torch.no_grad()
def validate(model, loader, loss_fn=denoise_loss):
    """Return ``(mean loss, mean SI-SDR improvement in dB)`` over ``loader``."""
    device = model_device(model)
    model.eval()
    total_loss, total_imp, n = 0.0, 0.0, 0
    for batch in loader:
        noisy, clean = batch[0], batch[1]
        B = noisy.shape[0]
        noisy, clean = noisy.reshape(B, 1, -1).to(device), clean.reshape(B, 1, -1).to(device)
        pred = model(noisy)
        total_loss += float(loss_fn(pred, clean)) * B
        total_imp += float((si_sdr(pred, clean) - si_sdr(noisy, clean)).sum())
        n += B
    return total_loss / max(1, n), total_imp / max(1, n)


def plot_curves(history: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ep = history['epoch']
    ax1.plot(ep, history['train_loss'], 'o-', label='train')
    ax1.plot(ep, history['val_loss'], 'o-', label='validation')
    ax1.set_xlabel('epoch'); ax1.set_ylabel('denoise_loss'); ax1.set_title('Loss')
    ax1.legend(); ax1.grid(alpha=0.3)
    ax2.plot(ep, history['val_si_sdri'], 'o-', color='tab:green')
    ax2.axhline(0, color='gray', lw=0.8)
    ax2.set_xlabel('epoch'); ax2.set_ylabel('dB'); ax2.set_title('Validation SI-SDR improvement')
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _empty_history():
    return {'epoch': [], 'train_loss': [], 'val_loss': [], 'val_si_sdri': [], 'lr': [], 'seconds': []}


def main(argv=None) -> dict:
    args = build_parser().parse_args(argv)
    seed_everything(args.seed)
    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data_dir = resolve_data_dir(args)
    train_ds, val_ds = build_datasets(args, data_dir)
    print(f'data: {data_dir}  train files: {len(train_ds)}  validation files: {len(val_ds)}')
    train_loader = get_dataloader(train_ds, args.batch_size, shuffle=True,
                                  num_workers=args.num_workers, device=device)
    val_loader = get_dataloader(val_ds, args.batch_size, shuffle=False,
                                num_workers=args.num_workers, device=device)

    model_kw = {'base_channels': args.base_channels, 'depth': args.depth} if args.model == 'v3' else {}
    history, start_epoch, best_val, bad_epochs = _empty_history(), 1, float('inf'), 0

    if args.resume:
        resume_path = out_dir / 'last.pt' if args.resume == 'auto' else Path(args.resume)
        model, ckpt = load_checkpoint(resume_path, device=device)
        model_name = ckpt['model_name']
    else:
        model_name = args.model
        model = build_model(model_name, device=device, **model_kw)
        ckpt = None

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = build_scheduler(optimizer, args)
    if ckpt is not None:
        optimizer.load_state_dict(ckpt['optimizer'])
        scheduler.load_state_dict(ckpt['scheduler'])
        history = ckpt['history']
        start_epoch = int(ckpt['epoch']) + 1
        best_val = float(ckpt['best_val_loss'])
        bad_epochs = int(ckpt['bad_epochs'])
        print(f'resumed from {resume_path} at epoch {start_epoch - 1}')

    n_params = sum(p.numel() for p in model.parameters())
    config = {**vars(args), 'data_dir': str(data_dir), 'device': device, 'model': model_name,
              'model_config': getattr(model, 'config', {}), 'parameters': n_params,
              'train_files': len(train_ds), 'val_files': len(val_ds)}
    (out_dir / 'config.json').write_text(json.dumps(config, indent=2))
    print(f'model {model} ({n_params / 1e6:.2f} M parameters) on {device}')

    for epoch in range(start_epoch, args.epochs + 1):
        if bad_epochs >= args.patience:
            print(f'early stopping: no improvement for {bad_epochs} epochs')
            break
        t0 = time.time()
        train_loss = train_model(model, train_loader, optimizer, loss_fn=denoise_loss,
                                 max_batches=args.steps_per_epoch)
        val_loss, val_imp = validate(model, val_loader)
        lr = optimizer.param_groups[0]['lr']  # the rate this epoch was trained with
        if args.scheduler == 'plateau':
            scheduler.step(val_loss)
        else:
            scheduler.step()
        seconds = time.time() - t0

        for k, v in (('epoch', epoch), ('train_loss', train_loss), ('val_loss', val_loss),
                     ('val_si_sdri', val_imp), ('lr', lr), ('seconds', seconds)):
            history[k].append(v)
        improved = val_loss < best_val
        if improved:
            best_val, bad_epochs = val_loss, 0
        else:
            bad_epochs += 1

        extra = dict(epoch=epoch, history=history, val_loss=val_loss, val_si_sdri=val_imp,
                     best_val_loss=best_val, bad_epochs=bad_epochs)
        if improved:
            save_checkpoint(out_dir / 'best.pt', model, model_name, args.sample_rate, **extra)
        save_checkpoint(out_dir / 'last.pt', model, model_name, args.sample_rate,
                        optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), **extra)
        (out_dir / 'history.json').write_text(json.dumps(history, indent=2))
        plot_curves(history, out_dir / 'training_curves.png')
        print(f'epoch {epoch:3d}  train {train_loss:.4f}  val {val_loss:.4f}  '
              f'val SI-SDRi {val_imp:+.2f} dB  lr {lr:.2e}  {seconds:.0f}s' + ('  *' if improved else ''))

    return history


if __name__ == '__main__':
    main()
