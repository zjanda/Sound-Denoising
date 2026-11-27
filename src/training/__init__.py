# __init__.py for training package
#
# ``TkLossPlotter`` needs Tk and switches matplotlib to the TkAgg backend, so it is loaded
# lazily (on first attribute access) to keep headless use working.

from .helpers import (
    get_dataloader,
    train_model,
    evaluate_model,
    denoise_loss,
    mr_stft_loss
)
from .loss_functions import (
    si_sdr,
    si_sdr_loss,
    gain_loss_rms_db,
    spectral_l1,
    l1_loss,
    mse_loss
)
from .metrics import average_metrics, compute_metrics, snr_db

__all__ = [
    'get_dataloader',
    'train_model',
    'evaluate_model',
    'denoise_loss',
    'mr_stft_loss',
    'TkLossPlotter',
    'si_sdr',
    'si_sdr_loss',
    'gain_loss_rms_db',
    'spectral_l1',
    'l1_loss',
    'mse_loss',
    'compute_metrics',
    'average_metrics',
    'snr_db',
]


def __getattr__(name):
    if name == 'TkLossPlotter':
        from .loss_plots import TkLossPlotter
        return TkLossPlotter
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
