import math

import torch
import numpy as np

def ipd(X_l,X_r):
    """
    Retun the interaural phase difference
    """
    phase_difference = torch.angle(X_l * X_r.conj()) #type: ignore
    ipd_cos = torch.cos(phase_difference)
    ipd_sin = torch.sin(phase_difference)
    return phase_difference, ipd_cos, ipd_sin

def ild(X_l,X_r):
    """
    Return interaural level differences as a ration of L/R
    """
    left_power = X_l.abs().square().clamp_min(1e-10)
    right_power = X_r.abs().square().clamp_min(1e-10)
    ild_db = 10 * torch.log10(left_power / right_power)
    return ild_db


def GCC_PHAT(X_l, X_r, n_fft, fs, num_peaks=1, max_delay=0.0008,
             min_peak_separation=0.0001, min_peak_height=0.2, eps=1e-10):
    """Return GCC-PHAT and strongest separated positive peak lags in seconds. 
    Positive ILD means left channel is louder.

    Inputs have shape (batch, frequency, frames). Peak times have shape
    (batch, num_peaks, frames), with NaN where no candidate remains.
    """
    if X_l.ndim != 3 or X_l.shape != X_r.shape:
        raise ValueError("STFTs must have matching (batch, frequency, frames) shapes")
    if not isinstance(n_fft, int) or n_fft < 3 or X_l.shape[-2] != n_fft // 2 + 1:
        raise ValueError("Frequency dimension must match n_fft (at least 3)")
    if not isinstance(num_peaks, int) or num_peaks < 1:
        raise ValueError("num_peaks must be a positive integer")
    if fs <= 0 or max_delay < 0 or min_peak_separation < 0 or eps <= 0:
        raise ValueError("Invalid fs, max_delay, min_peak_separation, or eps")
             
    G_LR = X_l * X_r.conj()

    G_phat = G_LR / G_LR.abs().clamp_min(eps)

    gcc_phat = torch.fft.irfft(
        G_phat,
        n=n_fft,
        dim=-2
    )

    gcc_phat = torch.fft.fftshift(
        gcc_phat,
        dim=-2
    )

    lag_samples = torch.arange(n_fft, device=gcc_phat.device) - n_fft // 2
    lag_times = lag_samples.to(gcc_phat.dtype) / fs
    is_peak = (
        (gcc_phat > torch.roll(gcc_phat, 1, dims=-2))
        & (gcc_phat > torch.roll(gcc_phat, -1, dims=-2))
        & (gcc_phat > min_peak_height)
        & (lag_times.abs()[None, :, None] <= max_delay)
    )
    scores = gcc_phat.masked_fill(~is_peak, float('-inf'))
    separation = math.ceil(min_peak_separation * fs)
    indices = torch.arange(n_fft, device=gcc_phat.device)[None, :, None]
    peak_times = []
    for _ in range(num_peaks):
        best_scores, best_indices = scores.max(dim=-2, keepdim=True)
        times = lag_times[best_indices].masked_fill(~torch.isfinite(best_scores), float('nan'))
        peak_times.append(times)
        # Suppress the selected sample even when separation is zero.
        suppressed = (indices - best_indices).abs() < max(1, separation)
        scores = scores.masked_fill(suppressed, float('-inf'))

    return gcc_phat, torch.cat(peak_times, dim=-2)

def masked_mean(X, mask):
    return (X * mask).sum(dim=-1) / (
        mask.sum(dim=-1).clamp_min(1)
    )

def coherence(X_L, X_R, mask, eps=1e-12):

    S_LR = masked_mean(X_L * X_R.conj(), mask)

    S_LL = masked_mean(X_L.abs().square(), mask)

    S_RR = masked_mean(X_R.abs().square(), mask)

    return S_LR.abs().square() / (S_LL * S_RR).clamp_min(eps)

def log_magnitude(X_l, X_r, eps=1e-10):
    mag_l = 20 * torch.log10(X_l.abs().clamp_min(eps))
    mag_r = 20 * torch.log10(X_r.abs().clamp_min(eps))

    return mag_l, mag_r