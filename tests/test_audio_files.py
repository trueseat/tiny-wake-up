import numpy as np
import pytest
import soundfile as sf

from tinywake.evaluate import read_audio


@pytest.mark.parametrize("rate", [8_000, 16_000, 44_100, 48_000])
def test_stereo_at_any_rate_becomes_mono_16k(tmp_path, rate):
    t = np.arange(rate) / rate
    tone = 0.5 * np.sin(2 * np.pi * 440 * t)
    sf.write(tmp_path / "a.wav", np.stack([tone, tone], 1), rate)
    audio = read_audio(tmp_path / "a.wav")
    assert audio.shape == (16_000,)
    assert np.abs(np.fft.rfft(audio)).argmax() == 440


def test_sound_above_8k_is_removed_not_folded(tmp_path):
    t = np.arange(48_000) / 48_000
    sf.write(tmp_path / "a.wav", 0.5 * np.sin(2 * np.pi * 12_000 * t), 48_000)
    assert np.abs(read_audio(tmp_path / "a.wav")).max() < 0.01


def test_placed_clip_ends_where_asked():
    pytest.importorskip("scipy")
    from tinywake.data import place

    rng = np.random.default_rng(0)
    quiet = lambda n: np.zeros(n, np.float32)
    out = place(np.ones(100, np.float32), 500, 1000, quiet, rng)
    assert np.flatnonzero(out).tolist() == list(range(400, 500))
    out = place(np.ones(900, np.float32), 500, 1000, quiet, rng)
    assert np.flatnonzero(out).tolist() == list(range(500))
