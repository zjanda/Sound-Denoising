import argparse

import torch

from src.training.train import build_scheduler


def _lrs(epochs, warmup, lr=3e-4, min_lr=1e-6):
    args = argparse.Namespace(scheduler='cosine', lr=lr, min_lr=min_lr, epochs=epochs,
                              warmup_epochs=warmup)
    opt = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=lr)
    sched = build_scheduler(opt, args)
    out = []
    for _ in range(epochs):
        out.append(opt.param_groups[0]['lr'])
        opt.step()
        sched.step()
    return out


def test_cosine_warmup_peak_and_floor():
    lrs = _lrs(epochs=10, warmup=2)
    assert lrs[0] < lrs[1] < lrs[2]                      # linear warm-up
    assert abs(lrs[2] - 3e-4) < 1e-12                    # first post-warm-up epoch at full rate
    assert all(a >= b for a, b in zip(lrs[2:], lrs[3:]))  # then never increases
    assert abs(lrs[-1] - 1e-6) < 1e-12                   # last epoch at --min-lr


def test_cosine_without_warmup_starts_at_full_rate():
    lrs = _lrs(epochs=5, warmup=0)
    assert abs(lrs[0] - 3e-4) < 1e-12
    assert abs(lrs[-1] - 1e-6) < 1e-12
