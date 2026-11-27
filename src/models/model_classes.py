"""Waveform-domain denoising models.

``AudioUNet_v1`` and ``AudioUNet_v2`` are the original experiments, kept (with fixes) for
comparison. ``AudioUNet_v3`` is the current model: a real U-Net with strided down-sampling,
skip connections and a dilated residual bottleneck.
"""
from __future__ import annotations

from typing import Callable, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

_DEFAULT_DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


class LossMixin:
    """Optional per-model weighted loss.

    ``loss_fn`` is ``None`` unless ``loss_fns`` were given, in which case it is a callable
    returning ``sum(w_i * fn_i(pred, target)) / sum(w_i)``. Training code never swaps it in
    silently; pass ``model.loss_fn`` explicitly if you want it.
    """

    loss_fns: Optional[List[Callable]] = None
    weights: Optional[List[float]] = None

    def _init_loss(self, loss_fns, weights):
        if loss_fns is not None:
            loss_fns = list(loss_fns)
            weights = [1.0] * len(loss_fns) if weights is None else list(weights)
            if len(loss_fns) != len(weights):
                raise ValueError('Number of loss functions and weights must match')
        self.loss_fns = loss_fns
        self.weights = weights

    def _weighted_loss(self, pred, target):
        total = 0.0
        for w, fn in zip(self.weights, self.loss_fns):
            total = total + w * fn(pred, target)
        return total / sum(self.weights)

    @property
    def loss_fn(self):
        if not self.loss_fns:
            return None
        return self._weighted_loss


def _pad_to_multiple(x: torch.Tensor, multiple: int) -> tuple[torch.Tensor, int]:
    T = x.shape[-1]
    pad = (-T) % multiple
    if pad:
        x = F.pad(x, (0, pad))
    return x, T


def conv_block(cin, cout):
    return nn.Sequential(
        nn.Conv1d(cin, cout, 3, padding=1), nn.ReLU(),
        nn.GroupNorm(8, cout, affine=True),
        nn.Dropout(0.2),
    )


class AudioUNet_v1(LossMixin, nn.Module):
    """Original v1: eight same-resolution k=3 convs, no down-sampling, no skips (~1 ms RF)."""

    def __init__(
        self,
        transforms: Optional[Callable] = None,
        device: str = _DEFAULT_DEVICE,
        loss_fns: Optional[List[Callable]] = None,
        weights: Optional[List[float]] = None
    ) -> None:
        super().__init__()

        self.transforms = transforms
        self.device = device
        self._init_loss(loss_fns, weights)
        self.config = {}
        self.norm_layer = lambda x: nn.GroupNorm(8, x, affine=True)
        self.dropout = nn.Dropout(0.0)
        self.activation = nn.ReLU()

        self.encoder = nn.Sequential(
            nn.Conv1d(1, 64, 3, padding=1), nn.ReLU(), self.norm_layer(64), self.dropout,
            nn.Conv1d(64, 128, 3, padding=1), nn.ReLU(), self.norm_layer(128), self.dropout,
            nn.Conv1d(128, 256, 3, padding=1), nn.ReLU(), self.norm_layer(256), self.dropout,
            nn.Conv1d(256, 512, 3, padding=1), nn.ReLU(), self.norm_layer(512), self.dropout
        )
        self.decoder = nn.Sequential(
            nn.Conv1d(512, 256, 3, padding=1), nn.ReLU(), self.norm_layer(256), self.dropout,
            nn.Conv1d(256, 128, 3, padding=1), nn.ReLU(), self.norm_layer(128), self.dropout,
            nn.Conv1d(128, 64, 3, padding=1), nn.ReLU(), self.norm_layer(64), self.dropout,
            nn.Conv1d(64, 1, 3, padding=1), nn.Tanh()
        )
        self.to(self.device)

    def forward(self, X):
        if self.transforms is not None:
            X = self.transforms(X)
        return self.decoder(self.encoder(X))

    def __str__(self):
        return 'AudioUNet_v1()'


class AudioUNet_v2(LossMixin, nn.Module):
    """Original v2: 3 down-samplings by 2, no skips (82-sample, ~5 ms RF), residual noise head.

    Inputs of any length are zero-padded to a multiple of 8 and the output is cropped back.
    The noise head is zero-initialised, so an untrained model is the identity.
    """

    def __init__(self,
                 transforms=None,
                 device=_DEFAULT_DEVICE,
                 loss_fns=None,
                 weights=None):
        super().__init__()

        self.transforms = transforms
        self.device = device
        self._init_loss(loss_fns, weights)
        self.config = {}

        self.encoder = nn.Sequential(
            conv_block(1, 64),
            nn.Conv1d(64, 64, 4, stride=2, padding=1),
            conv_block(64, 128),
            nn.Conv1d(128, 128, 4, stride=2, padding=1),
            conv_block(128, 256),
            nn.Conv1d(256, 256, 4, stride=2, padding=1),
            conv_block(256, 512),
        )
        self.bottleneck = conv_block(512, 512)
        self.decoder = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.Conv1d(512, 512, 1),
            conv_block(512, 256),
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.Conv1d(256, 256, 1),
            conv_block(256, 128),
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.Conv1d(128, 128, 1),
            conv_block(128, 64),
        )

        # Predict noise (residual); no Tanh
        self.noise_head = nn.Conv1d(64, 1, 1)
        nn.init.zeros_(self.noise_head.weight)
        nn.init.zeros_(self.noise_head.bias)
        self.res_scale = nn.Parameter(torch.tensor(1.0))

        self.to(self.device)

    def forward(self, x):
        if self.transforms is not None:
            x = self.transforms(x)
        x, T = _pad_to_multiple(x, 8)
        h = self.decoder(self.bottleneck(self.encoder(x)))
        noise = self.noise_head(h)
        return (x - self.res_scale * noise)[..., :T]

    def __str__(self):
        return 'AudioUNet_v2()'


# ----------------------------------------------------------------------------- v3
def _norm(ch: int) -> nn.GroupNorm:
    groups = 8
    while ch % groups:
        groups //= 2
    return nn.GroupNorm(groups, ch)


def _conv_norm_act(cin, cout, k, stride=1, padding=0, dilation=1):
    return nn.Sequential(
        nn.Conv1d(cin, cout, k, stride=stride, padding=padding, dilation=dilation),
        _norm(cout), nn.GELU())


class _ResBlock(nn.Module):
    def __init__(self, ch: int, dilation: int):
        super().__init__()
        self.conv1 = nn.Conv1d(ch, ch, 3, padding=dilation, dilation=dilation)
        self.norm1 = _norm(ch)
        self.conv2 = nn.Conv1d(ch, ch, 1)
        self.norm2 = _norm(ch)
        self.act = nn.GELU()

    def forward(self, x):
        h = self.act(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        return self.act(x + h)


class _Down(nn.Module):
    def __init__(self, cin, cout, kernel_size, stride):
        super().__init__()
        pad = (kernel_size - stride) // 2
        self.down = _conv_norm_act(cin, cout, kernel_size, stride=stride, padding=pad)
        self.conv = _conv_norm_act(cout, cout, 3, padding=1)

    def forward(self, x):
        return self.conv(self.down(x))


class _Up(nn.Module):
    def __init__(self, cin, cout, kernel_size, stride):
        super().__init__()
        pad = (kernel_size - stride) // 2
        self.up = nn.ConvTranspose1d(cin, cout, kernel_size, stride=stride, padding=pad)
        self.up_norm = _norm(cout)
        self.act = nn.GELU()
        self.fuse = _conv_norm_act(2 * cout, cout, 3, padding=1)

    def forward(self, x, skip):
        h = self.act(self.up_norm(self.up(x)))
        h = h[..., :skip.shape[-1]]
        return self.fuse(torch.cat([h, skip], dim=1))


class AudioUNet_v3(LossMixin, nn.Module):
    """1-D U-Net denoiser.

    stem conv (k=7) -> ``depth`` strided conv stages (channels double, capped at
    ``max_channels``) -> dilated residual bottleneck (dilations 1, 2, 4, ...) ->
    transposed-conv decoder, each stage concatenated with the encoder features of the same
    resolution -> 1x1 head initialised to zero and added to the input, so an untrained
    model is the identity. GroupNorm + GELU throughout.

    With ``normalize=True`` the input is divided by its standard deviation and the output
    multiplied back, so the model is level-invariant. Inputs of any length are padded to a
    multiple of ``stride**depth`` and cropped back. Input ``[B, 1, T]`` (or ``[B, T]``).
    """

    def __init__(self, base_channels=32, depth=4, kernel_size=8, stride=4, max_channels=512,
                 bottleneck_blocks=3, normalize=True, transforms=None, device=_DEFAULT_DEVICE,
                 loss_fns=None, weights=None):
        super().__init__()
        if (kernel_size - stride) % 2:
            raise ValueError('kernel_size - stride must be even')
        self.config = dict(base_channels=base_channels, depth=depth, kernel_size=kernel_size,
                           stride=stride, max_channels=max_channels,
                           bottleneck_blocks=bottleneck_blocks, normalize=normalize)
        self.transforms = transforms
        self.device = device
        self.normalize = normalize
        self.multiple = stride ** depth
        self._init_loss(loss_fns, weights)

        self.stem = _conv_norm_act(1, base_channels, 7, padding=3)
        chans = [base_channels]
        for i in range(depth):
            chans.append(min(base_channels * 2 ** (i + 1), max_channels))
        self.encoder = nn.ModuleList(
            _Down(chans[i], chans[i + 1], kernel_size, stride) for i in range(depth))
        self.bottleneck = nn.Sequential(
            *[_ResBlock(chans[-1], 2 ** (i % 3)) for i in range(bottleneck_blocks)])
        self.decoder = nn.ModuleList(
            _Up(chans[i + 1], chans[i], kernel_size, stride) for i in reversed(range(depth)))
        self.head = nn.Conv1d(base_channels, 1, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.to(self.device)

    def forward(self, x):
        squeeze = x.dim() == 2
        if squeeze:
            x = x.unsqueeze(1)
        if self.transforms is not None:
            x = self.transforms(x)
        if self.normalize:
            scale = x.flatten(1).std(dim=1, correction=0).clamp_min(1e-5).view(-1, 1, 1)
            x = x / scale
        xp, T = _pad_to_multiple(x, self.multiple)

        h = self.stem(xp)
        skips = [h]
        for down in self.encoder:
            h = down(h)
            skips.append(h)
        h = self.bottleneck(skips.pop())
        for up in self.decoder:
            h = up(h, skips.pop())
        out = (xp + self.head(h))[..., :T]

        if self.normalize:
            out = out * scale
        return out.squeeze(1) if squeeze else out

    def __str__(self):
        args = ', '.join(f'{k}={v}' for k, v in self.config.items())
        return f'AudioUNet_v3({args})'


class ModelWrapper:
    """Legacy helper used by the archived notebooks (optimizer + StepLR bookkeeping)."""

    def __init__(self, model, lr, weight_decay=None, step_size=None, gamma=None, optimizer=None,
                 scheduler=None, device=_DEFAULT_DEVICE):
        self.model = model
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay) if optimizer is None else optimizer
        self.scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, step_size=step_size, gamma=gamma) if scheduler is None else scheduler
        self.train_losses = []
        self.val_losses = []
        self.best_val_loss = float('inf')
        self.best_epoch = 0
        self.patience_counter = 0
        self.device = device
        self.parameters = model.parameters
        self.stopped_early = False
        self.name = str(model)

    def __call__(self, x):
        return self.model(x)

    def __str__(self):
        return str(self.model)

    def train(self):
        self.model.train()

    def eval(self):
        self.model.eval()
