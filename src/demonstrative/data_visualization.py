"""Waveform and spectrogram plots for noisy / clean / denoised audio."""
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.data.audio_io import load_audio


def _as_numpy(x):
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().float().numpy()
    return np.asarray(x, dtype=np.float32).squeeze()


def visually_compare_audio_waveforms(front_waveform, back_waveform, sample_rate, title='Waveform Comparison', front_label='Front', back_label='Back', save_path=None):
    front_waveform = _as_numpy(front_waveform)
    duration_front = front_waveform.shape[-1] / sample_rate
    time_axis_front = np.linspace(0, duration_front, front_waveform.shape[-1])

    back_waveform = _as_numpy(back_waveform)
    duration_back = back_waveform.shape[-1] / sample_rate
    time_axis_back = np.linspace(0, duration_back, back_waveform.shape[-1])

    plt.figure(figsize=(12, 4))
    plt.plot(time_axis_back, back_waveform, label=back_label)
    plt.plot(time_axis_front, front_waveform, label=front_label)
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.title(title)
    plt.legend()
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    else:
        plt.show()
    plt.close()


def visually_compare_noisyandclean(data_dir, dataset, file_name, title='Waveform Comparison', front_label='Front', back_label='Back'):
    """Plot the clean and noisy versions of ``file_name`` from ``<data_dir>/{clean,noisy}_<dataset>/``."""
    clean_file = f'{data_dir}/clean_{dataset}/{file_name}'
    noisy_file = f'{data_dir}/noisy_{dataset}/{file_name}'
    waveform_front, front_sample_rate = load_audio(clean_file)
    waveform_back, back_sample_rate = load_audio(noisy_file)
    assert front_sample_rate == back_sample_rate, 'Sample rates must match'
    visually_compare_audio_waveforms(front_waveform=waveform_front,
                                     back_waveform=waveform_back,
                                     title=title,
                                     front_label=front_label,
                                     back_label=back_label,
                                     sample_rate=front_sample_rate)


def _spectrogram_db(x, n_fft=512, hop=128):
    x = torch.as_tensor(_as_numpy(x)).reshape(-1)
    spec = torch.stft(x, n_fft=n_fft, hop_length=hop, window=torch.hann_window(n_fft),
                      return_complex=True).abs()
    return (20 * torch.log10(spec.clamp_min(1e-6))).numpy()


def plot_spectrogram_comparison(noisy, clean, denoised, sample_rate, title='', save_path=None):
    """Three stacked spectrograms (noisy, denoised, clean) on a shared colour scale.

    Saves to ``save_path`` if given (and closes the figure); otherwise returns the figure.
    """
    specs = [('Noisy', _spectrogram_db(noisy)), ('Denoised', _spectrogram_db(denoised)),
             ('Clean', _spectrogram_db(clean))]
    vmax = max(s.max() for _, s in specs)
    vmin = vmax - 80
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    hop = 128
    for ax, (name, s) in zip(axes, specs):
        extent = [0, s.shape[1] * hop / sample_rate, 0, sample_rate / 2000]
        im = ax.imshow(s, origin='lower', aspect='auto', extent=extent, vmin=vmin, vmax=vmax,
                       cmap='magma')
        ax.set_title(name)
        ax.set_ylabel('kHz')
    axes[-1].set_xlabel('Time (s)')
    fig.colorbar(im, ax=axes, label='dB', shrink=0.8)
    if title:
        fig.suptitle(title, y=1.04)
    if save_path:
        fig.savefig(save_path, dpi=120, bbox_inches='tight')
        plt.close(fig)
        return None
    return fig


if __name__ == '__main__':
    from src.data.manifest import get_data_dir

    visually_compare_noisyandclean(get_data_dir(),
                                   'trainset_28spk_wav',
                                   'p226_001.wav',
                                   title='Clean vs Noisy Waveform Comparison',
                                   front_label='Clean',
                                   back_label='Noisy')
