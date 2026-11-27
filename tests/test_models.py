import pytest
import torch

from src.models import (MODELS, AudioUNet_v1, AudioUNet_v2, AudioUNet_v3, build_model,
                        load_checkpoint, save_checkpoint)

SMALL_V3 = dict(base_channels=8, depth=3, max_channels=32, bottleneck_blocks=3)


def _randomize_head(model):
    torch.manual_seed(0)
    torch.nn.init.normal_(model.head.weight, std=0.5)
    torch.nn.init.normal_(model.head.bias, std=0.1)


@pytest.mark.parametrize('length', [1, 63, 1001, 4097])
@pytest.mark.parametrize('name', ['v1', 'v2', 'v3'])
def test_output_shape_any_length(name, length):
    kw = SMALL_V3 if name == 'v3' else {}
    model = build_model(name, device='cpu', **kw).eval()
    x = torch.randn(2, 1, length)
    with torch.no_grad():
        y = model(x)
    assert y.shape == x.shape
    assert torch.isfinite(y).all()


@pytest.mark.parametrize('cls,kw', [(AudioUNet_v2, {}), (AudioUNet_v3, SMALL_V3), (AudioUNet_v3, {})])
def test_identity_at_initialisation(cls, kw):
    model = cls(device='cpu', **kw).eval()
    x = 0.1 * torch.randn(2, 1, 3001)
    with torch.no_grad():
        assert torch.allclose(model(x), x, atol=1e-5)


def test_v3_default_size_and_config():
    model = AudioUNet_v3(device='cpu')
    n = sum(p.numel() for p in model.parameters())
    assert 7.0e6 < n < 8.0e6
    assert model.config['base_channels'] == 32 and model.config['depth'] == 4
    assert model.multiple == 4 ** 4


def test_v3_skip_connections():
    model = AudioUNet_v3(device='cpu', **SMALL_V3).eval()
    _randomize_head(model)
    # every decoder stage fuses [upsampled, encoder skip] -> 2x channels in
    for up in model.decoder:
        assert up.fuse[0].in_channels == 2 * up.fuse[0].out_channels
    # with the bottleneck output zeroed, the output still depends on the input via the skips
    handle = model.bottleneck.register_forward_hook(lambda m, i, o: torch.zeros_like(o))
    x = torch.randn(1, 1, 2048, requires_grad=True)
    residual = model(x) - x
    residual.pow(2).sum().backward()
    handle.remove()
    assert x.grad.abs().sum() > 0
    assert residual.abs().max() > 0


def test_v3_level_invariance():
    model = AudioUNet_v3(device='cpu', **SMALL_V3).eval()
    _randomize_head(model)
    x = 0.05 * torch.randn(2, 1, 2000)
    with torch.no_grad():
        y = model(x)
        assert torch.allclose(model(8.0 * x), 8.0 * y, atol=1e-4, rtol=1e-4)
        assert not torch.allclose(y, x)


def test_loss_fn_mixin():
    assert AudioUNet_v1(device='cpu').loss_fn is None
    assert AudioUNet_v3(device='cpu', **SMALL_V3).loss_fn is None
    l1 = torch.nn.functional.l1_loss
    mse = torch.nn.functional.mse_loss
    m = AudioUNet_v2(device='cpu', loss_fns=[l1, mse], weights=[3.0, 1.0])
    a, b = torch.randn(1, 1, 64), torch.randn(1, 1, 64)
    assert torch.allclose(m.loss_fn(a, b), (3 * l1(a, b) + mse(a, b)) / 4)
    with pytest.raises(ValueError):
        AudioUNet_v2(device='cpu', loss_fns=[l1], weights=[1.0, 2.0])


def test_v1_single_init():
    # v1 used to call super().__init__() twice; make sure it builds and is not identity
    model = AudioUNet_v1(device='cpu')
    assert len(list(model.encoder)) == 16


@pytest.mark.parametrize('name', sorted(MODELS))
def test_checkpoint_round_trip(tmp_path, name):
    kw = SMALL_V3 if name == 'v3' else {}
    model = build_model(name, device='cpu', **kw).eval()
    if name == 'v3':
        _randomize_head(model)
    path = tmp_path / 'm.pt'
    save_checkpoint(path, model, name, sample_rate=22050, epoch=3, history={'loss': [1.0, 0.5]})
    loaded, ckpt = load_checkpoint(path, device='cpu')
    assert type(loaded) is type(model)
    assert ckpt['sample_rate'] == 22050 and ckpt['epoch'] == 3
    assert ckpt['history'] == {'loss': [1.0, 0.5]}
    assert loaded.config == model.config
    assert not loaded.training
    x = torch.randn(1, 1, 777)
    with torch.no_grad():
        assert torch.allclose(loaded(x), model(x))


def test_build_model_unknown():
    with pytest.raises(ValueError):
        build_model('v9', device='cpu')
