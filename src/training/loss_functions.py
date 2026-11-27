import torch
# Loss functions
def si_sdr(pred, target, eps=1e-8):
    """Scale-invariant signal-to-distortion ratio in dB, one value per batch item.

    Both signals are made zero-mean over time first. Higher is better. Accepts
    ``[B, 1, T]``, ``[B, T]`` or ``[T]`` (returns shape ``[B]``, or a scalar for ``[T]``).
    """
    single = pred.dim() == 1
    pred = pred.reshape(1 if single else pred.shape[0], -1)
    target = target.reshape(1 if single else target.shape[0], -1)
    pred = pred - pred.mean(dim=-1, keepdim=True)
    target = target - target.mean(dim=-1, keepdim=True)
    target_energy = torch.sum(target**2, dim=-1, keepdim=True) + eps
    alpha = torch.sum(pred * target, dim=-1, keepdim=True) / target_energy
    target_scaled = alpha * target
    noise = pred - target_scaled
    value = 10 * torch.log10(
        (torch.sum(target_scaled**2, dim=-1) + eps) /
        (torch.sum(noise**2, dim=-1) + eps)
    )
    return value[0] if single else value


def si_sdr_loss(pred, target, eps=1e-8):
    """Negative mean SI-SDR (dB). Already a loss: minimise it, do not negate it again."""
    return -si_sdr(pred, target, eps).mean()

def spectral_l1(pred, target, n_fft=512, hop_length=128):
    """
    Spectral L1 loss is a measure of the difference between the magnitude spectra of the predicted and target signals.
        It is calculated as the L1 norm of the difference between the magnitude spectra of the predicted and target signals.
        The lower the spectral L1 loss, the better the denoising model.
    
    STFT stands for Short-Time Fourier Transform.
        This is the magnitude spectrum of the predicted and target signals.
    """
    window = torch.hann_window(n_fft, device=pred.device, dtype=pred.dtype)
    pred_mag = torch.stft(pred.reshape(-1, pred.shape[-1]),
                          n_fft=n_fft,
                          hop_length=hop_length,
                          window=window,
                          return_complex=True).abs()

    target_mag = torch.stft(target.reshape(-1, target.shape[-1]),
                            n_fft=n_fft,
                            hop_length=hop_length,
                            window=window,
                            return_complex=True).abs()
    
    return torch.mean(torch.abs(pred_mag - target_mag))

def l1_loss(pred, target):
    """L1 loss is a measure of the *absolute difference* between the predicted and target signals.
    It is calculated as the L1 norm of the difference between the predicted and target signals.
    The lower the L1 loss, the better the denoising model.

    Formula: torch.mean(torch.abs(pred - target))
    """
    return torch.nn.functional.l1_loss(pred, target)

def mse_loss(pred, target):
    """MSE loss is a measure of the *squared difference* between the predicted and target signals.
    It is calculated as the *mean squared error* between the predicted and target signals.
    The lower the MSE loss, the better the denoising model.

    Formula: torch.mean((pred - target) ** 2)
    """
    return torch.nn.functional.mse_loss(pred, target)

def gain_loss_rms_db(pred, target, eps=1e-8):
    """Gain loss is a measure of the difference in gain between the predicted and target signals.
    It is calculated as the *mean squared error* of the *difference in gain* between the predicted and target signals.
    The lower the gain loss, the better the denoising model.
    """
    # x: (batch_size, 1, time_steps)
    def rms(x, eps=1e-8):
        """Root Mean Square (RMS) is a measure of the *power* of a signal.
        It is calculated as the *square root of the mean of the squared values* of the signal.
        The lower the RMS, the better the denoising model.
        """
        return torch.sqrt(torch.mean(x**2, dim=(-1, -2)) + eps)  # (batch_size,)
    
    r_pred = rms(pred, eps)
    r_tgt  = rms(target, eps)
    delta_db = 20.0 * torch.log10((r_pred + eps) / (r_tgt + eps))
    return (delta_db**2).mean()
