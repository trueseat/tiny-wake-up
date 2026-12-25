"""Synthetic speech from Piper voices."""

import multiprocessing as mp
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import SAMPLE_RATE

VOICES_URL = "https://huggingface.co/rhasspy/piper-voices/resolve/main"

# (voice, clips of the phrase per speaker). Voices from other languages add many
# speakers; they are given the sounds of the phrase, not its spelling.
# Every voice here, and the model it was built from, has a stated licence that allows
# commercial use. experiments/voice_licences.py checks that against the model cards.
TRAIN_VOICES = [
    ("en_US-libritts-high", 4), ("de_DE-mls-medium", 6), ("nl_NL-mls-medium", 10),
    ("pl_PL-gosia-medium", 300), ("pl_PL-mc_speech-medium", 300),
    ("cs_CZ-jirka-medium", 120), ("sk_SK-lili-medium", 120), ("de_DE-thorsten-medium", 120),
    ("ru_RU-dmitri-medium", 120), ("ru_RU-natasha-medium", 120),
    ("en_US-joe-medium", 40), ("en_US-kathleen-medium", 40), ("en_US-mike-medium", 40),
    ("fr_FR-gilles-medium", 40), ("hu_HU-berta-medium", 40), ("nl_BE-nathalie-medium", 40),
    ("en_GB-aru-medium", 40),
]
# The last speakers of these training voices are kept for validation.
VALIDATION_SPEAKERS = {"en_US-libritts-high": 104, "de_DE-mls-medium": 36}
# Never used for training or for choosing the threshold.
TEST_VOICES = [
    ("pl_PL-darkman-medium", 80), ("ru_RU-denis-medium", 30), ("de_DE-kerstin-medium", 30),
    ("nl_NL-pim-medium", 30), ("en_GB-vctk-medium", 3), ("en_GB-alba-medium", 20),
    ("en_US-sam-medium", 20), ("en_US-reza_ibrahim-medium", 20),
]
# These only spell: their phoneme settings are used, not their sound.
SPELLERS = {"pl": "pl_PL-gosia-medium", "en": "en_US-libritts-high"}


@dataclass(frozen=True)
class Line:
    voice: str
    speaker: int | None
    sounds: str  # phonemes, from `sounds`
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
            url = f"{VOICES_URL}/{locale[:2]}/{locale}/{speaker}/{quality}/{target.name}"
            urllib.request.urlretrieve(url, part)
            part.rename(target)
    return path


def speaker_count(voice_path: Path) -> int:
    import json

    return json.loads(Path(f"{voice_path}.json").read_text()).get("num_speakers", 1)


def sounds(folder: Path, texts: list[tuple[str, str]]) -> dict[tuple[str, str], str]:
    """Phonemes for each (language, text)."""
    from piper_tts import PiperVoice

    spell = {k: PiperVoice.load(fetch_voice(folder, v)) for k, v in SPELLERS.items()}
    return {
        (lang, text): " ".join("".join(s) for s in spell[lang].phonemize(text))
        for lang, text in texts
    }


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
    chunks = list(_voices[line.voice].synthesize(f"[[ {line.sounds} ]]", config))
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
