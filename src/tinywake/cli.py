"""tinywake enroll | listen      any phrase, from a few takes, no training
tinywake data | train | evaluate | listen --model | record | test      one fixed phrase"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .config import PHRASE, SAMPLE_RATE, STRIDE_FRAMES, HOP
from .detector import Detector

DEFAULT_MODEL = Path("models/tiny-int8.onnx")
CHUNK = STRIDE_FRAMES * HOP


def _data(args):
    from .data import build

    build(args.data)


def _train(args):
    from .train import train

    print(json.dumps(train(args.data, args.out, args.width, args.steps), indent=2))


def _evaluate(args):
    from .evaluate import evaluate

    print(json.dumps(evaluate(args.model, args.data), indent=2))


def _record_takes(count: int) -> list[np.ndarray]:
    import sounddevice as sd

    takes = []
    for i in range(count):
        input(f"{i + 1}/{count}: press Enter, then say your phrase ")
        audio = sd.rec(3 * SAMPLE_RATE, SAMPLE_RATE, 1, dtype="float32")
        sd.wait()
        takes.append(audio[:, 0])
    return takes


def _enroll(args):
    from .evaluate import read_audio
    from .tiny import enroll

    takes = [read_audio(p) for p in args.files] or _record_takes(args.count)
    try:
        phrase = enroll(takes, args.sensitivity)
    except ValueError as problem:
        sys.exit(str(problem))
    if phrase.seconds < 0.6:
        print(f"This phrase is only {phrase.seconds:.1f} s long. A longer one is more reliable.")
    if len(takes) < 3:
        print("Three takes or more work better.")
    phrase.save(args.out)
    print(f"saved {args.out}")


def _listen(args):
    if args.model:
        detector = Detector(args.model, args.threshold)
        phrase = f'"{PHRASE}"'
    else:
        from .tiny import Listener, Phrase

        if not args.phrase.exists():
            sys.exit(f"{args.phrase} not found. Run `tinywake enroll` first.")
        detector = Listener(Phrase.load(args.phrase))
        if args.threshold is not None:
            detector.phrase.threshold = args.threshold
        phrase = "your phrase"
    if args.wav:
        from .evaluate import read_audio

        audio = read_audio(args.wav)
        for start in range(0, len(audio), CHUNK):
            for t in detector(audio[start : start + CHUNK]):
                print(f"{t:8.2f} s  wake")
        return
    import sounddevice as sd

    print(f"Say {phrase}. Ctrl-C stops.")
    with sd.InputStream(SAMPLE_RATE, CHUNK, channels=1, dtype="float32") as microphone:
        while True:
            chunk, _ = microphone.read(CHUNK)
            for t in detector(chunk[:, 0]):
                print(f"{t:8.2f} s  wake", flush=True)


def _record(args):
    """Saves takes of the phrase, for `tinywake test`."""
    import sounddevice as sd
    import soundfile as sf

    args.folder.mkdir(parents=True, exist_ok=True)
    first = len(list(args.folder.glob("*.wav")))
    for i in range(first, first + args.count):
        input(f'{i - first + 1}/{args.count}: press Enter, then say "{PHRASE}" ')
        audio = sd.rec(4 * SAMPLE_RATE, SAMPLE_RATE, 1, dtype="float32")
        sd.wait()
        sf.write(args.folder / f"take-{i:03d}.wav", audio, SAMPLE_RATE)


def _test(args):
    """Every file should contain the phrase once. Lists those that do not trigger."""
    from .evaluate import read_audio

    files = sorted(p for p in args.folder.iterdir() if p.suffix.lower() in {".wav", ".flac", ".ogg"})
    if not files:
        sys.exit(f"no audio files in {args.folder}")
    detector = Detector(args.model, args.threshold)
    missed = []
    for path in files:
        detector.reset()
        # Silence on both sides lets tightly cut files fill the window.
        if not detector(np.pad(read_audio(path), SAMPLE_RATE * 3 // 2)):
            missed.append(path.name)
    print(f"caught {len(files) - len(missed)} of {len(files)}")
    for name in missed:
        print("missed", name)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="tinywake")
    commands = parser.add_subparsers(required=True)

    def add(name, run, help):
        p = commands.add_parser(name, help=help)
        p.set_defaults(run=run)
        return p

    p = add("enroll", _enroll, "learn a phrase from a few takes")
    p.add_argument("files", type=Path, nargs="*", help="one take each; without files it records")
    p.add_argument("--count", type=int, default=3, help="takes to record")
    p.add_argument("--out", type=Path, default=Path("phrase.npz"))
    p.add_argument("--sensitivity", type=float, default=0.0, help="0.02 fires more often, -0.02 less")
    p = add("data", _data, "download and generate training data (about 25 GB)")
    p.add_argument("--data", type=Path, default=Path("data"))
    p = add("train", _train, "train and export a model")
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("models/tiny"))
    p.add_argument("--width", type=int, default=64, help="channels; smaller is tinier")
    p.add_argument("--steps", type=int, default=6000)
    p = add("evaluate", _evaluate, "score a model on the held-out test set")
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p = add("listen", _listen, "print when the phrase is heard")
    p.add_argument("phrase", type=Path, nargs="?", default=Path("phrase.npz"))
    p.add_argument("--model", type=Path, help="use a trained fixed-phrase model instead")
    p.add_argument("--threshold", type=float, help="replaces the stored one")
    p.add_argument("--wav", type=Path, help="read this file instead of the microphone")
    p = add("record", _record, "record yourself saying the phrase")
    p.add_argument("folder", type=Path)
    p.add_argument("--count", type=int, default=30)
    p = add("test", _test, "score a folder of recordings of the phrase")
    p.add_argument("folder", type=Path)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--threshold", type=float)

    args = parser.parse_args(argv)
    try:
        args.run(args)
    except KeyboardInterrupt:
        print()


if __name__ == "__main__":
    main()
