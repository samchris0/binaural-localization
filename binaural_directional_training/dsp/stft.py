import torch

def stft(audio,
        n_fft,
        window_size,
        hop_length,
        window_type = 'hann'):
    """
    Return the complex left and right channels of a stft
    """
    assert audio.shape[1]==2 and audio.shape[0]==30

    if window_type not in ['hann']:
        raise ValueError("Invalid window function passed to stft")

    B, C, N = audio.shape #Batch, Channel, Index

    audio = audio.reshape(B*C,N)

    if window_type == "hann":
        window = torch.hann_window(window_size,device=audio.device)

    X = torch.stft(
        audio,
        n_fft,
        hop_length,
        window_size,
        window, #type: ignore
        center=False,
        return_complex=True
    )

    # Restore channel dimensions
    F, T = X.shape[-2:]
    X = X.reshape(B, C, F, T)   

    X_L = X[:, 0, :, :]
    X_R = X[:, 1, :, :]

    return X_L, X_R

