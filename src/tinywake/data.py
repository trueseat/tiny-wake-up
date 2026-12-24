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
from .config import (
    CONTAINS_PHRASE, HOP, NEAR_MISSES, PHRASE, PHRASE_FORMS, SAMPLE_RATE, SENTENCES,
    WINDOW_FRAMES, WINDOW_SAMPLES,
)
from .features import log_mel

OPENSLR = "https://www.openslr.org/resources"
FLEURS = "https://huggingface.co/datasets/google/fleurs/resolve/main/data/pl_pl/audio"
SOURCES = {  # name: (archive name, address)
    "dev-clean": ("dev-clean.tar.gz", f"{OPENSLR}/12/dev-clean.tar.gz"),
    "test-clean": ("test-clean.tar.gz", f"{OPENSLR}/12/test-clean.tar.gz"),
    "test-other": ("test-other.tar.gz", f"{OPENSLR}/12/test-other.tar.gz"),
    "train-clean-100": ("train-clean-100.tar.gz", f"{OPENSLR}/12/train-clean-100.tar.gz"),
    "fleurs-pl-train": ("fleurs-pl-train.tar.gz", f"{FLEURS}/train.tar.gz"),
    "fleurs-pl-dev": ("fleurs-pl-dev.tar.gz", f"{FLEURS}/dev.tar.gz"),
    "fleurs-pl-test": ("fleurs-pl-test.tar.gz", f"{FLEURS}/test.tar.gz"),
    "mls-pl": ("mls-pl.tar.gz", "https://dl.fbaipublicfiles.com/mls/mls_polish_opus.tar.gz"),
    "rirs_noises": ("rirs_noises.zip", f"{OPENSLR}/28/rirs_noises.zip"),
}
# Folders of real speech. MLS comes with its own split by speaker.
SPEECH = {
    ("train", "en"): ["train-clean-100"],
    ("val", "en"): ["dev-clean"],
    ("test", "en"): ["test-clean", "test-other"],
    ("train", "pl"): ["fleurs-pl-train", "mls-pl/mls_polish_opus/train"],
    ("val", "pl"): ["fleurs-pl-dev", "mls-pl/mls_polish_opus/dev"],
    ("test", "pl"): ["fleurs-pl-test", "mls-pl/mls_polish_opus/test"],
}
LANGUAGES = ("pl", "en")
MOST_FILES = 10_000  # from MLS, to keep the arrays in memory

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
    archive_name, address = SOURCES[name]
    archive = raw / archive_name
    if not archive.exists():
        print("downloading", archive.name, flush=True)
        part = archive.with_name(archive.name + ".part")
        urllib.request.urlretrieve(address, part)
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


def speakers(split: str, voices: Path) -> list[tuple[str, int | None]]:
    """One entry per clip of the phrase."""
    out = []
    for voice, clips in tts.TEST_VOICES if split == "test" else tts.TRAIN_VOICES:
        kept = tts.VALIDATION_SPEAKERS.get(voice, 0)
        if split == "val" and not kept:
            continue
        n = tts.speaker_count(tts.fetch_voice(voices, voice))
        ids = list(range(n)) if n > 1 else [None]
        if split != "test":
            ids = ids[n - kept :] if split == "val" else ids[: n - kept]
        out += [(voice, s) for s in ids for _ in range(clips)]
    return out


def script(split: str, voices: Path, rng) -> tuple[list[tts.Line], list[int], list[str]]:
    """What each voice says. Labels: 1 the phrase, 0 other, 2 starts with the phrase."""
    sounds = tts.sounds(voices, PHRASE_FORMS + NEAR_MISSES + SENTENCES + CONTAINS_PHRASE)
    lines, labels, texts = [], [], []
    for i, (voice, speaker) in enumerate(speakers(split, voices)):
        groups = [(1, PHRASE_FORMS), (0, NEAR_MISSES if rng.random() < 0.75 else SENTENCES)]
        if split == "test" and i % 4 == 0:
            groups.append((2, CONTAINS_PHRASE))
        for label, choices in groups:
            choice = choices[rng.integers(len(choices))]
            said = sounds[choice]
            # Most English voices never learned the Polish "ch", so they say "h".
            if voice.startswith("en") or rng.random() < 0.2:
                said = said.replace("x", "h")
            lines.append(tts.Line(
                voice, speaker, said, float(rng.uniform(0.75, 1.3)), float(rng.uniform(0.4, 0.9))
            ))
            labels.append(label)
            texts.append(f"{choice[1]} ({choice[0]})")
    return lines, labels, texts


def synthesize(data: Path, split: str) -> None:
    out = phrase_folder(data, "speech") / f"{split}.npz"
    if out.exists():
        return
    rng = np.random.default_rng({"train": 1, "val": 2, "test": 3}[split])
    lines, labels, texts = script(split, data / "voices", rng)
    print(f"speaking {len(lines)} {split} clips", flush=True)
    clips = tts.speak_all(data / "voices", lines)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out, audio=np.concatenate(clips), ends=np.cumsum([len(c) for c in clips]),
        labels=np.array(labels), texts=np.array(texts),
        voices=np.array([x.voice for x in lines]),
    )


def load_clips(data: Path, split: str):
    saved = np.load(phrase_folder(data, "speech") / f"{split}.npz")
    clips = np.split(saved["audio"].astype(np.float32), saved["ends"][:-1])
    return clips, saved["labels"], saved["voices"], saved["texts"]


def speech_files(data: Path, split: str, language: str) -> list[Path]:
    out = []
    for name in SPEECH[split, language]:
        files = sorted(
            p for p in (data / "audio" / name).rglob("*") if p.suffix in {".flac", ".wav", ".opus"}
        )
        if name.startswith("mls") and len(files) > MOST_FILES:
            pick = np.random.default_rng(0).permutation(len(files))[:MOST_FILES]
            files = [files[i] for i in sorted(pick)]
        out += files
    return out


def read_speech(path: Path) -> np.ndarray:
    audio, rate = sf.read(path, dtype="float32")
    if rate != SAMPLE_RATE:
        from scipy.signal import resample_poly

        audio = resample_poly(audio, SAMPLE_RATE, rate).astype(np.float32)
    return audio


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
        self.files = {k: speech_files(data, split, k) for k in LANGUAGES}

    def talk(self, rng):
        def cut(n: int) -> np.ndarray:
            files = self.files[LANGUAGES[rng.integers(len(LANGUAGES))]]
            audio = read_speech(files[rng.integers(len(files))])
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
        audio = read_speech(path)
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
        **{f"talk-{k}": data / "features" / f"{split}-talk-{k}.npy" for k in LANGUAGES},
    }
    clips, labels, _, _ = load_clips(data, split)
    phrase = [c for c, y in zip(clips, labels) if y == 1 and len(c) <= WINDOW_SAMPLES]
    other = [c for c, y in zip(clips, labels) if y == 0]
    copies = COPIES if split == "train" else 1
    jobs = {
        "phrase": [("clip", c, (k, i, 0)) for k in range(copies) for i, c in enumerate(phrase)],
        "other": [("clip", c, (k, i, 1)) for k in range(copies) for i, c in enumerate(other)]
        + [("half", c, (k, i, 2)) for k in range(copies // 2 or 1) for i, c in enumerate(phrase)],
        **{
            f"talk-{k}": [
                ("recording", p, (i, 3)) for i, p in enumerate(speech_files(data, split, k))
            ] for k in LANGUAGES
        },
    }
    jobs = {name: todo for name, todo in jobs.items() if not paths[name].exists()}
    if not jobs:
        return
    with mp.get_context("spawn").Pool(os.cpu_count(), _start, (data, split)) as pool:
        for name, todo in jobs.items():
            print(f"features: {split} {name} ({len(todo)})", flush=True)
            parts = pool.map(_run, todo, chunksize=32)
            array = np.concatenate(parts) if name.startswith("talk") else np.stack(parts)
            np.save(paths[name], array)


def build(data: Path) -> None:
    for name in SOURCES:
        download(data, name)
    for split in ("val", "test", "train"):
        synthesize(data, split)
    for split in ("val", "train"):
        make_features(data, split)
