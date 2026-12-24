import numpy as np
import pytest

from tinywake.config import N_MELS, WINDOW_FRAMES, WINDOW_SAMPLES
from tinywake.features import StreamingLogMel, log_mel

NOISE = np.random.default_rng(0).normal(0, 0.1, 20_000).astype(np.float32)


def test_window_samples_give_window_frames():
    assert log_mel(np.zeros(WINDOW_SAMPLES)).shape == (WINDOW_FRAMES, N_MELS)


@pytest.mark.parametrize("chunk", [1, 7, 159, 160, 399, 1280, 20_000])
def test_streaming_equals_whole_file(chunk):
    audio = NOISE[:3000] if chunk < 100 else NOISE
    mel = StreamingLogMel()
    parts = [mel(audio[i : i + chunk]) for i in range(0, len(audio), chunk)]
    np.testing.assert_allclose(np.concatenate(parts), log_mel(audio), atol=1e-4)


def test_short_and_silent_audio():
    assert log_mel(np.zeros(100)).shape == (0, N_MELS)
    assert np.isfinite(log_mel(np.zeros(16_000))).all()


def test_tone_lands_in_a_matching_band():
    t = np.arange(16_000) / 16_000
    low = log_mel(np.sin(2 * np.pi * 300 * t)).mean(0).argmax()
    high = log_mel(np.sin(2 * np.pi * 3000 * t)).mean(0).argmax()
    assert 0 < low < high < N_MELS - 1
