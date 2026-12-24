"""Log-mel features. Numpy only, so training and listening share the same code."""

import numpy as np

from .config import FRAME, HOP, N_FFT, N_MELS, SAMPLE_RATE


def _mel_filters() -> np.ndarray:
    def to_mel(hz):
        return 2595 * np.log10(1 + hz / 700)

    points = 700 * (10 ** (np.linspace(to_mel(60), to_mel(7600), N_MELS + 2) / 2595) - 1)
    freqs = np.arange(N_FFT // 2 + 1) * SAMPLE_RATE / N_FFT
    low, mid, high = points[:-2, None], points[1:-1, None], points[2:, None]
    rise = (freqs - low) / (mid - low)
    fall = (high - freqs) / (high - mid)
    return np.maximum(0, np.minimum(rise, fall)).astype(np.float32)


_FILTERS = _mel_filters().T
_HANN = np.hanning(FRAME + 1)[:-1].astype(np.float32)


def log_mel(audio: np.ndarray) -> np.ndarray:
    """Float audio in [-1, 1] to (frames, N_MELS). Frame i starts at sample i * HOP."""
    if len(audio) < FRAME:
        return np.zeros((0, N_MELS), np.float32)
    frames = np.lib.stride_tricks.sliding_window_view(audio.astype(np.float32), FRAME)[::HOP]
    out = np.empty((len(frames), N_MELS), np.float32)
    for i in range(0, len(frames), 10_000):  # in parts, so hours of audio fit in memory
        power = np.abs(np.fft.rfft(frames[i : i + 10_000] * _HANN, N_FFT)) ** 2
        out[i : i + 10_000] = np.log(power.astype(np.float32) @ _FILTERS + 1e-6)
    return out


class StreamingLogMel:
    """Same output as log_mel, for audio that arrives in chunks of any size."""

    def __init__(self):
        self._rest = np.zeros(0, np.float32)

    def __call__(self, chunk: np.ndarray) -> np.ndarray:
        audio = np.concatenate([self._rest, chunk.astype(np.float32)])
        out = log_mel(audio)
        self._rest = audio[len(out) * HOP :]
        return out
