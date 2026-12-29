import torch

def stft_frame_mask(lengths, n_frames, n_fft, hop_length):
    """
    Generate a boolean mask identifying valid STFT frames
    for a batch of variable-length audio signals.
    Assumes the STFT was calculated with center=False.

    lengths : torch.Tensor
        Original audio lengths in samples before batch padding.
        Shape: (B,).

    n_frames : int
        Total number of STFT time frames in the padded batch.

    n_fft : int
        FFT length in samples used to calculate the STFT.

    hop_length : int
        Number of samples between consecutive STFT frames.
    """

    valid_frames = (
        (lengths - n_fft) // hop_length + 1
    ).clamp_min(0)

    indices = torch.arange(
        n_frames,
        device=lengths.device
    )

    return (
        indices[None, :] < valid_frames[:, None]
    ).unsqueeze(1)