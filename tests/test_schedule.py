import argparse
from pathlib import Path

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


def test_several_training_subsets_are_combined(synthetic_dir):
    from src.training.train import build_datasets, build_parser

    one = build_parser().parse_args(['--subset', 'trainset_28spk_wav'])
    two = build_parser().parse_args(['--subset', 'trainset_28spk_wav', 'testset_wav'])
    train1, val1 = build_datasets(one, synthetic_dir)
    train2, val2 = build_datasets(two, synthetic_dir)
    assert len(train2) + len(val2) > len(train1) + len(val1)
    # every pair still matches by file name
    for item in train2.manifest:
        assert Path(item['noisy_path']).name == Path(item['clean_path']).name
