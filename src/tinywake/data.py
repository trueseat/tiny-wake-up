"""Downloads speech and noise, speaks the phrases, and writes training features."""

import multiprocessing as mp
import os
import shutil
import tarfile
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf

from . import tts
from .augment import Room, augment, rms
from .config import NEAR_MISSES, PHRASE, SAMPLE_RATE, WINDOW_FRAMES, WINDOW_SAMPLES, HOP
from .features import log_mel

SOURCES = {
    "dev-clean": "12/dev-clean.tar.gz",
    "test-clean": "12/test-clean.tar.gz",
    "test-other": "12/test-other.tar.gz",
    "train-clean-100": "12/train-clean-100.tar.gz",
    "rirs_noises": "28/rirs_noises.zip",
}
SPEECH = {"train": ["train-clean-100"], "val": ["dev-clean"], "test": ["test-clean", "test-other"]}

SENTENCES = [
    "What time does the meeting start tomorrow?", "I left my keys on the kitchen table.",
    "Turn the lights down a little, please.", "The train was late again this morning.",
    "Could you pass me the salt?", "We should paint the fence in June.",
    "Hey, are you coming to dinner?", "She planted a new tree by the gate.",
    "Play something quiet.", "He never told her about the letter.",
    "It is going to rain later today.", "Hey, look at that.",
    "The computer needs a new battery.", "Do you need paper or a pen?",
    "They ordered soup and a sandwich.", "Set a timer for ten minutes.",
]
PHRASE_FORMS = [PHRASE, f"{PHRASE}.", f"{PHRASE}!", f"{PHRASE}?", PHRASE.replace(" ", ", ", 1)]

SLACK_FRAMES = 40  # the phrase may end up to 0.4 s before the window does
CLIP_SAMPLES = WINDOW_SAMPLES + SLACK_FRAMES * HOP
CLIP_FRAMES = WINDOW_FRAMES + SLACK_FRAMES
COPIES = 4  # augmented versions of each training clip


def phrase_folder(data: Path, kind: str) -> Path:
    """Data that depends on the phrase has its own folder, so the rest is reused."""
    return data / kind / "-".join("".join(c if c.isalnum() else " " for c in PHRASE).lower().split())


def download(data: Path, name: str) -> None:
    raw, out = data / "raw", data / "audio" / name
    if out.exists():
        return
    raw.mkdir(parents=True, exist_ok=True)
    archive = raw / Path(SOURCES[name]).name
    if not archive.exists():
        print("downloading", archive.name, flush=True)
        part = archive.with_name(archive.name + ".part")
        urllib.request.urlretrieve(f"https://www.openslr.org/resources/{SOURCES[name]}", part)
        part.rename(archive)
    print("unpacking", archive.name, flush=True)
    temporary = out.with_name(name + ".part")
    shutil.rmtree(temporary, ignore_errors=True)
    temporary.mkdir(parents=True)
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as z:
            z.extractall(temporary)
    else:
        with tarfile.open(archive) as t:
            t.extractall(temporary, filter="data")
    temporary.rename(out)


def script(split: str, voices: Path, rng) -> tuple[list[tts.Line], np.ndarray]:
    """What each voice says. Labels: 1 for the phrase, 0 for anything else."""
    if split == "test":
        speakers = [
            (v, s) for v in tts.TEST_VOICES
            for s in _speakers(voices / f"{v}.onnx") for _ in range(15 if s is None else 4)
        ]
    else:
        cut = tts.MAIN_SPEAKERS - tts.VALIDATION_SPEAKERS
        ids = range(cut) if split == "train" else range(cut, tts.MAIN_SPEAKERS)
        speakers = [(tts.MAIN_VOICE, s) for s in ids for _ in range(5)]
        if split == "train":
            speakers += [
                (v, s) for v in tts.EXTRA_TRAIN_VOICES
                for s in _speakers(voices / f"{v}.onnx") for _ in range(80)
            ]
    lines, labels = [], []
    for voice, speaker in speakers:
        for label, texts in ((1, PHRASE_FORMS), (0, NEAR_MISSES if rng.random() < 0.75 else SENTENCES)):
            text = texts[rng.integers(len(texts))]
            lines.append(tts.Line(
                voice, speaker, text, float(rng.uniform(0.75, 1.4)), float(rng.uniform(0.4, 0.9))
            ))
            labels.append(label)
    return lines, np.array(labels)


def _speakers(voice: Path) -> list[int | None]:
    n = tts.speaker_count(voice)
    return [None] if n == 1 else list(range(n))


def synthesize(data: Path, split: str) -> None:
    out = phrase_folder(data, "speech") / f"{split}.npz"
    if out.exists():
        return
    needed = tts.TEST_VOICES if split == "test" else [tts.MAIN_VOICE]
    needed = needed + (tts.EXTRA_TRAIN_VOICES if split == "train" else [])
    for voice in needed:
        tts.fetch_voice(data / "voices", voice)
    rng = np.random.default_rng({"train": 1, "val": 2, "test": 3}[split])
    lines, labels = script(split, data / "voices", rng)
    print(f"speaking {len(lines)} {split} clips", flush=True)
    clips = tts.speak_all(data / "voices", lines)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out, audio=np.concatenate(clips), ends=np.cumsum([len(c) for c in clips]),
        labels=labels, texts=np.array([x.text for x in lines]),
        voices=np.array([x.voice for x in lines]),
    )


def load_clips(data: Path, split: str):
    saved = np.load(phrase_folder(data, "speech") / f"{split}.npz")
    clips = np.split(saved["audio"].astype(np.float32), saved["ends"][:-1])
    return clips, saved["labels"], saved["voices"], saved["texts"]


def speech_files(data: Path, split: str) -> list[Path]:
    return sorted(p for name in SPEECH[split] for p in (data / "audio" / name).rglob("*.flac"))


def place(clip: np.ndarray, end: int, total: int, talk, rng) -> np.ndarray:
    """Puts a clip in silence so that it ends at `end`, sometimes with talk around it."""
    out = np.zeros(total, np.float32)
    clip = clip[-end:]
    start = end - len(clip)
    out[start:end] = clip
    level = rms(clip)
    before = start - int(rng.uniform(0.05, 0.5) * SAMPLE_RATE)
    if before > 0 and rng.random() < 0.4:
        out[:before] = _at_level(talk(before), level)
    after = end + int(rng.uniform(0.0, 0.4) * SAMPLE_RATE)
    if after < total and rng.random() < 0.5:
        out[after:] = _at_level(talk(total - after), level)
    return out


def _at_level(audio: np.ndarray, level: float) -> np.ndarray:
    return audio * (level / max(rms(audio), 1e-3))


class Maker:
    """Turns clean clips and recordings into augmented features."""

    def __init__(self, data: Path, split: str):
        self.room = Room(data / "audio" / "rirs_noises" / "RIRS_NOISES", split)
        self.files = speech_files(data, split)

    def talk(self, rng):
        def cut(n: int) -> np.ndarray:
            audio, _ = sf.read(self.files[rng.integers(len(self.files))], dtype="float32")
            start = rng.integers(max(1, len(audio) - n))
            piece = audio[start : start + n]
            return np.pad(piece, (0, n - len(piece)))

        return cut

    def clip(self, clip: np.ndarray, seed) -> np.ndarray:
        rng = np.random.default_rng(seed)
        audio = place(clip, WINDOW_SAMPLES, CLIP_SAMPLES, self.talk(rng), rng)
        audio = augment(audio, self.room, rng, speech_level=rms(clip))
        return log_mel(audio).astype(np.float16)

    def half(self, clip: np.ndarray, seed) -> np.ndarray:
        """Only the start or only the end of the phrase: must not trigger."""
        rng = np.random.default_rng(seed)
        middle = int(len(clip) * rng.uniform(0.4, 0.6))
        return self.clip(clip[:middle] if rng.random() < 0.6 else clip[middle:], seed)

    def recording(self, path: Path, seed) -> np.ndarray:
        rng = np.random.default_rng(seed)
        audio, _ = sf.read(path, dtype="float32")
        if rng.random() < 0.7:
            audio = augment(audio, self.room, rng)
        return log_mel(audio).astype(np.float16)


_maker: Maker


def _start(data: Path, split: str) -> None:
    global _maker
    _maker = Maker(data, split)


def _run(job) -> np.ndarray:
    kind, item, seed = job
    return getattr(_maker, kind)(item, seed)


def make_features(data: Path, split: str) -> None:
    """Writes phrase and other (clips), and talk (one long stream, any phrase)."""
    folder = phrase_folder(data, "features")
    folder.mkdir(parents=True, exist_ok=True)
    paths = {
        "phrase": folder / f"{split}-phrase.npy",
        "other": folder / f"{split}-other.npy",
        "talk": data / "features" / f"{split}-talk.npy",
    }
    clips, labels, _, _ = load_clips(data, split)
    phrase = [c for c, y in zip(clips, labels) if y == 1 and len(c) <= WINDOW_SAMPLES]
    other = [c for c, y in zip(clips, labels) if y == 0]
    copies = COPIES if split == "train" else 1
    jobs = {
        "phrase": [("clip", c, (k, i, 0)) for k in range(copies) for i, c in enumerate(phrase)],
        "other": [("clip", c, (k, i, 1)) for k in range(copies) for i, c in enumerate(other)]
        + [("half", c, (k, i, 2)) for k in range(copies // 2 or 1) for i, c in enumerate(phrase)],
        "talk": [("recording", p, (i, 3)) for i, p in enumerate(speech_files(data, split))],
    }
    jobs = {name: todo for name, todo in jobs.items() if not paths[name].exists()}
    if not jobs:
        return
    with mp.get_context("spawn").Pool(os.cpu_count(), _start, (data, split)) as pool:
        for name, todo in jobs.items():
            print(f"features: {split} {name} ({len(todo)})", flush=True)
            parts = pool.map(_run, todo, chunksize=32)
            array = np.concatenate(parts) if name == "talk" else np.stack(parts)
            np.save(paths[name], array)


def build(data: Path) -> None:
    for name in SOURCES:
        download(data, name)
    for split in ("val", "test", "train"):
        synthesize(data, split)
    for split in ("val", "train"):
        make_features(data, split)
