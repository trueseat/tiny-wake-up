"""Synthetic speech from Piper voices."""

import multiprocessing as mp
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import SAMPLE_RATE

VOICES_URL = "https://huggingface.co/rhasspy/piper-voices/resolve/main/en"

# Voices heard in training. The last 104 libritts_r speakers are kept for validation.
MAIN_VOICE = "en_US-libritts_r-medium"
MAIN_SPEAKERS = 904
VALIDATION_SPEAKERS = 104
EXTRA_TRAIN_VOICES = [
    "en_US-hfc_female-medium", "en_US-hfc_male-medium", "en_GB-aru-medium",
    "en_GB-semaine-medium", "en_GB-northern_english_male-medium",
    "en_GB-jenny_dioco-medium", "en_US-kusal-medium",
]
# Never used for training or for choosing the threshold.
TEST_VOICES = [
    "en_GB-vctk-medium", "en_US-l2arctic-medium", "en_US-lessac-medium",
    "en_US-ryan-medium", "en_US-amy-medium", "en_GB-alba-medium", "en_GB-alan-medium",
]


@dataclass(frozen=True)
class Line:
    voice: str
    speaker: int | None
    text: str
    speed: float  # above 1 is slower
    variation: float


def fetch_voice(folder: Path, name: str) -> Path:
    path = folder / f"{name}.onnx"
    locale, speaker, quality = name.split("-")
    for suffix in (".onnx.json", ".onnx"):
        target = folder / f"{name}{suffix}"
        if not target.exists():
            folder.mkdir(parents=True, exist_ok=True)
            part = target.with_name(target.name + ".part")
            url = f"{VOICES_URL}/{locale}/{speaker}/{quality}/{target.name}"
            urllib.request.urlretrieve(url, part)
            part.rename(target)
    return path


def speaker_count(voice_path: Path) -> int:
    import json

    return json.loads(Path(f"{voice_path}.json").read_text()).get("num_speakers", 1)


def trim_silence(audio: np.ndarray, floor_db: float = -40) -> np.ndarray:
    """Cut leading and trailing parts more than floor_db below the loudest 10 ms."""
    step = SAMPLE_RATE // 100
    n = len(audio) // step
    if n == 0:
        return audio
    level = np.sqrt((audio[: n * step].reshape(n, step) ** 2).mean(1))
    loud = np.flatnonzero(level > level.max() * 10 ** (floor_db / 20))
    if len(loud) == 0:
        return audio[:0]
    return audio[loud[0] * step : (loud[-1] + 1) * step]


_folder: Path
_voices: dict = {}


def _start_worker(folder: Path, cores) -> None:
    global _folder
    _folder = folder
    # One core per worker, otherwise every worker starts a thread per core.
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {cores.get()})


def _speak(line: Line) -> np.ndarray:
    from piper_tts import PiperVoice, SynthesisConfig
    from scipy.signal import resample_poly

    if line.voice not in _voices:
        _voices.clear()  # lines are grouped by voice, so keep only one loaded
        _voices[line.voice] = PiperVoice.load(_folder / f"{line.voice}.onnx")
    config = SynthesisConfig(
        speaker_id=line.speaker, length_scale=line.speed,
        noise_scale=line.variation, noise_w_scale=line.variation,
    )
    chunks = list(_voices[line.voice].synthesize(line.text, config))
    audio = np.concatenate([c.audio_float_array for c in chunks])
    if chunks[0].sample_rate != SAMPLE_RATE:
        audio = resample_poly(audio, SAMPLE_RATE, chunks[0].sample_rate)
    return trim_silence(audio.astype(np.float32)).astype(np.float16)


def speak_all(folder: Path, lines: list[Line]) -> list[np.ndarray]:
    """Audio for every line, in order."""
    order = sorted(range(len(lines)), key=lambda i: lines[i].voice)
    context = mp.get_context("spawn")
    cores = context.Queue()
    workers = os.cpu_count() or 1
    for core in range(workers):
        cores.put(core)
    out: list = [None] * len(lines)
    with context.Pool(workers, _start_worker, (folder, cores)) as pool:
        for i, audio in zip(order, pool.imap(_speak, [lines[i] for i in order], chunksize=16)):
            out[i] = audio
    return out
