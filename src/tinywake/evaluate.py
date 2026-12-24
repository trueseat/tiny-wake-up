"""Scores an exported model the way the listener runs it, on data it never saw."""

import multiprocessing as mp
import os
from pathlib import Path

import numpy as np
import soundfile as sf

from .config import SAMPLE_RATE
from .detector import Detector, count_triggers

LEAD, TAIL = 2.0, 1.5  # seconds around each test clip
# name: (chance of echo, chance of noise, signal-to-noise range in dB)
CONDITIONS = {
    "clean": (0, 0, (0, 0)),
    "room echo, light noise (20 dB)": (1, 1, (20, 20)),
    "room echo, noise (10 dB)": (1, 1, (10, 10)),
    "room echo, loud noise (5 dB)": (1, 1, (5, 5)),
}


def read_audio(path) -> np.ndarray:
    """Any file as mono 16 kHz."""
    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    audio = audio.mean(1)
    if rate != SAMPLE_RATE:
        n = int(len(audio) * SAMPLE_RATE / rate)
        if rate > SAMPLE_RATE:  # remove what 16 kHz cannot hold
            spectrum = np.fft.rfft(audio)
            spectrum[int(len(spectrum) * SAMPLE_RATE / rate) :] = 0
            audio = np.fft.irfft(spectrum, len(audio))
        audio = np.interp(np.arange(n) * rate / SAMPLE_RATE, np.arange(len(audio)), audio)
    return audio.astype(np.float32)


_state: dict = {}


def _start(model: Path, data: Path) -> None:
    from .augment import Room

    _state["detector"] = Detector(model)
    _state["room"] = Room(data / "audio" / "rirs_noises" / "RIRS_NOISES", "test")


def _clip_fires(job) -> bool:
    from .augment import augment, rms

    clip, condition, seed = job
    rng = np.random.default_rng(seed)
    echo, noisy, snr = CONDITIONS[condition]
    audio = np.pad(clip, (int(LEAD * SAMPLE_RATE), int(TAIL * SAMPLE_RATE)))
    audio = augment(audio, _state["room"], rng, speech_level=rms(clip), echo=echo, noisy=noisy, snr=snr)
    _state["detector"].reset()
    return len(_state["detector"](audio)) > 0


def _file_scores(path: Path) -> tuple[float, np.ndarray]:
    from .data import read_speech

    audio = read_speech(path)
    _state["detector"].reset()
    return len(audio) / SAMPLE_RATE / 3600, np.array([s for _, s in _state["detector"].scores(audio)])


def evaluate(model: Path, data: Path) -> dict:
    from .data import LANGUAGES, load_clips, speech_files

    clips, labels, voices, texts = load_clips(data, "test")
    threshold = Detector(model).threshold
    report: dict = {"model": model.name, "bytes": model.stat().st_size, "threshold": threshold}
    with mp.get_context("spawn").Pool(os.cpu_count(), _start, (model, data)) as pool:
        for name in CONDITIONS:
            fired = np.array(pool.map(
                _clip_fires, [(c, name, (i, 9)) for i, c in enumerate(clips)], chunksize=16))
            report[name] = {
                "missed": round(float(1 - fired[labels == 1].mean()), 4),
                "fires_on_other_phrases": round(float(fired[labels == 0].mean()), 4),
                "fires_on_names_starting_with_it": round(float(fired[labels == 2].mean()), 4),
                "missed_by_voice": {
                    str(v): round(float(1 - fired[(labels == 1) & (voices == v)].mean()), 3)
                    for v in np.unique(voices)
                },
                "phrases_that_wrongly_fire": {
                    str(t): f"{fired[texts == t].sum()} of {(texts == t).sum()}"
                    for t in np.unique(texts[labels == 0]) if fired[texts == t].any()
                },
            }
        for language in LANGUAGES:
            results = pool.map(_file_scores, speech_files(data, "test", language), chunksize=16)
            total = sum(h for h, _ in results)
            count = sum(count_triggers(s, threshold) for _, s in results)
            report[f"real speech ({language})"] = {
                "hours": round(total, 2), "false_triggers": count,
                "per_hour": round(count / total, 2),
            }
    return report
