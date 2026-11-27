"""Build models by name and save/load self-describing checkpoints."""
from __future__ import annotations

from pathlib import Path

import torch

from .model_classes import AudioUNet_v1, AudioUNet_v2, AudioUNet_v3

MODELS = {
    'v1': AudioUNet_v1,
    'v2': AudioUNet_v2,
    'v3': AudioUNet_v3,
}


def _default_device():
    return 'cuda' if torch.cuda.is_available() else 'cpu'


def build_model(name: str, device=None, **kw):
    """Instantiate ``MODELS[name](**kw)`` on ``device`` (default: CUDA if available)."""
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}; choose from {sorted(MODELS)}")
    device = str(device) if device is not None else _default_device()
    return MODELS[name](device=device, **kw)


def save_checkpoint(path, model, model_name: str, sample_rate: int = 16000, **extra) -> None:
    """Save weights plus everything needed to rebuild the model.

    ``extra`` (e.g. ``optimizer``, ``scheduler``, ``history``, ``epoch``) is stored as-is.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        'model_name': model_name,
        'config': dict(getattr(model, 'config', {}) or {}),
        'sample_rate': int(sample_rate),
        'state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }
    state.update(extra)
    tmp = path.with_suffix(path.suffix + '.tmp')
    torch.save(state, tmp)
    tmp.replace(path)


def load_checkpoint(path, device=None):
    """Return ``(model, checkpoint_dict)``; the model is in eval mode on ``device``."""
    ckpt = torch.load(str(path), map_location='cpu', weights_only=True)
    model = build_model(ckpt['model_name'], device=device, **ckpt.get('config', {}))
    model.load_state_dict(ckpt['state_dict'])
    model.eval()
    return model, ckpt
