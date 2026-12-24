"""Makes clean clips sound like a microphone in a room."""

from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve, lfilter

from .config import SAMPLE_RATE


def rms(audio: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(audio, dtype=np.float64)) + 1e-12))


def split_of(name: str) -> str:
    """Puts a file in train, val or test by name, so it never changes sides."""
    import zlib

    bucket = zlib.crc32(name.encode()) % 10
    return {0: "val", 1: "test"}.get(bucket, "train")


class Room:
    """Noise and room echo from one split of RIRS_NOISES."""

    def __init__(self, folder: Path, split: str):
        noises = sorted((folder / "pointsource_noises").glob("*.wav"))
        self.noises = [p for p in noises if split_of(p.name) == split]
        # A simulated "Room" is a folder of positions, so split by room.
        rooms = sorted((folder / "simulated_rirs").glob("*room/Room*"))
        self.rooms = [p for p in rooms if split_of(f"{p.parent.name}/{p.name}") == split]
        self._cache: dict = {}

    def _read(self, path: Path) -> np.ndarray:
        if path not in self._cache:
            audio, rate = sf.read(path, dtype="float32", always_2d=True)
            assert rate == SAMPLE_RATE, path
            self._cache[path] = audio[:, 0]
        return self._cache[path]

    def noise(self, n: int, rng) -> np.ndarray:
        audio = self._read(self.noises[rng.integers(len(self.noises))])
        start = rng.integers(len(audio))
        return np.take(audio, np.arange(start, start + n), mode="wrap")

    def echo(self, audio: np.ndarray, rng) -> np.ndarray:
        room = self.rooms[rng.integers(len(self.rooms))]
        files = sorted(room.glob("*.wav"))
        response = self._read(files[rng.integers(len(files))])
        # Start at the direct sound, so the echo does not shift the phrase.
        response = response[np.abs(response).argmax() :][: SAMPLE_RATE // 2]
        wet = fftconvolve(audio, response)[: len(audio)].astype(np.float32)
        return wet * (rms(audio) / rms(wet))


def augment(
    audio: np.ndarray, room: Room, rng, *, speech_level: float | None = None,
    echo: float = 0.5, noisy: float = 0.8, snr=(0, 25),
) -> np.ndarray:
    """echo and noisy are probabilities. speech_level is the RMS that SNR refers to."""
    level = speech_level if speech_level is not None else rms(audio)
    if rng.random() < echo:
        audio = room.echo(audio, rng)
    if rng.random() < noisy:
        noise = room.noise(len(audio), rng)
        audio = audio + noise * (level / rms(noise) * 10 ** (-rng.uniform(*snr) / 20))
    # Microphones differ in tone: tilt the spectrum a little.
    audio = lfilter([1, rng.uniform(-0.4, 0.4)], [1], audio)
    gain = 10 ** (rng.uniform(-40, -14) / 20) / max(level, 1e-4)
    hiss = 10 ** (rng.uniform(-85, -60) / 20)
    audio = audio * gain + rng.normal(0, hiss, len(audio))
    return np.clip(audio, -1, 1).astype(np.float32)
