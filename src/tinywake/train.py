"""Trains the network, picks a threshold, and exports it."""

import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .config import HOP, SAMPLE_RATE, STRIDE_FRAMES, WINDOW_FRAMES
from .data import LANGUAGES, SLACK_FRAMES, phrase_folder
from .detector import count_triggers
from .model import WakeNet, parameter_count

TARGET_FALSE_PER_HOUR = 0.2  # on validation speech; stricter than the 0.5 goal


class Features:
    def __init__(self, data: Path, split: str):
        folder = phrase_folder(data, "features")
        self.phrase = np.load(folder / f"{split}-phrase.npy")
        self.other = np.load(folder / f"{split}-other.npy")
        self.talk = {k: np.load(data / "features" / f"{split}-talk-{k}.npy") for k in LANGUAGES}
        # Starts of the talk windows that look most like the phrase to the network.
        self.hard = {k: np.zeros(0, np.int64) for k in LANGUAGES}

    def batch(self, rng, phrase=192, other=256, talk=576):
        def crop(array, n):
            rows = rng.integers(len(array), size=n)
            starts = rng.integers(SLACK_FRAMES + 1, size=n)
            return array[rows[:, None], starts[:, None] + np.arange(WINDOW_FRAMES)]

        def stream(language, n):
            array, hard = self.talk[language], self.hard[language]
            starts = rng.integers(len(array) - WINDOW_FRAMES, size=n)
            if len(hard):
                starts[: n // 2] = rng.choice(hard, n // 2) + rng.integers(-4, 5, n // 2)
                starts = starts.clip(0, len(array) - WINDOW_FRAMES)
            return array[starts[:, None] + np.arange(WINDOW_FRAMES)]

        x = np.concatenate([
            crop(self.phrase, phrase), crop(self.other, other),
            *[stream(k, talk // len(LANGUAGES)) for k in LANGUAGES],
        ]).astype(np.float32)
        y = np.zeros(len(x), np.float32)
        y[:phrase] = 1
        _mask(x, rng)
        return torch.from_numpy(x), torch.from_numpy(y)


def _mask(x: np.ndarray, rng) -> None:
    """Hides a random band and a random moment, so no single cue is enough."""
    for i in np.flatnonzero(rng.random(len(x)) < 0.5):
        mean = x[i].mean()
        band, width = rng.integers(36), rng.integers(1, 7)
        x[i, :, band : band + width] = mean
        moment, length = rng.integers(WINDOW_FRAMES - 12), rng.integers(1, 12)
        x[i, moment : moment + length] = mean


@torch.no_grad()
def window_scores(model, mel: np.ndarray, batch: int = 2048) -> np.ndarray:
    """Scores a long stream exactly as the listener would: one every STRIDE_FRAMES."""
    model.eval()
    starts = np.arange(0, len(mel) - WINDOW_FRAMES + 1, STRIDE_FRAMES)
    out = [np.zeros(0, np.float32)]
    for i in range(0, len(starts), batch):
        rows = starts[i : i + batch, None] + np.arange(WINDOW_FRAMES)
        out.append(torch.sigmoid(model(torch.from_numpy(mel[rows].astype(np.float32)))).numpy())
    return np.concatenate(out)


def clip_scores(model, clips: np.ndarray) -> np.ndarray:
    """(clips, scores) for each clip's sliding windows."""
    starts = range(0, clips.shape[1] - WINDOW_FRAMES + 1, STRIDE_FRAMES)
    with torch.no_grad():
        model.eval()
        return np.stack([
            torch.sigmoid(model(torch.from_numpy(
                clips[:, s : s + WINDOW_FRAMES].astype(np.float32)))).numpy()
            for s in starts
        ], axis=1)


def hours(frames: int) -> float:
    return frames * HOP / SAMPLE_RATE / 3600


def validate(model, val: Features) -> dict:
    """Lowest threshold that meets the false-trigger target, and what it catches."""
    phrase, other = clip_scores(model, val.phrase), clip_scores(model, val.other)
    talk = {k: window_scores(model, v) for k, v in val.talk.items()}
    total = sum(hours(len(v)) for v in val.talk.values())
    for threshold in np.arange(0.3, 0.991, 0.01):
        false = {k: count_triggers(v, threshold) for k, v in talk.items()}
        false_per_hour = sum(false.values()) / total
        if false_per_hour <= TARGET_FALSE_PER_HOUR:
            break
    return {
        "threshold": round(float(threshold), 2),
        "false_per_hour": round(false_per_hour, 2),
        "false_triggers": false,
        "missed": round(float(np.mean([count_triggers(s, threshold) == 0 for s in phrase])), 4),
        "near_miss_fires": round(float(np.mean([count_triggers(s, threshold) > 0 for s in other])), 4),
    }


def train(data: Path, out: Path, width: int = 64, steps: int = 6000, seed: int = 0) -> dict:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    features = Features(data, "train")
    val = Features(data, "val")
    model = WakeNet(width)
    print(f"width {width}: {parameter_count(model)} parameters", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 6e-3, total_steps=steps)
    loss_of = nn.BCEWithLogitsLoss()
    started, best, best_state = time.time(), None, None
    for step in range(1, steps + 1):
        model.train()
        x, y = features.batch(rng)
        loss = loss_of(model(x), y * 0.98 + 0.01)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        if step % (steps // 6) == 0:
            result = validate(model, val)
            print(step, f"{time.time() - started:.0f}s loss {loss.item():.4f}", result, flush=True)
            key = (result["false_per_hour"] > TARGET_FALSE_PER_HOUR, result["missed"])
            if step > steps // 2 and (best is None or key <= best[0]):
                best = (key, result)
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            if step < steps:
                # A different third each time: scoring everything is slow.
                for language, talk in features.talk.items():
                    third = len(talk) // 3
                    offset = (step // (steps // 6) % 3) * third
                    scores = window_scores(model, talk[offset : offset + third])
                    features.hard[language] = offset + np.argsort(scores)[-5_000:] * STRIDE_FRAMES
    model.load_state_dict(best_state)
    result = {"width": width, "parameters": parameter_count(model), "validation": best[1]}
    export(model, out, best[1]["threshold"], features, result)
    return result


def export(model, out: Path, threshold: float, features: Features, result: dict) -> None:
    """Writes OUT.onnx (32-bit) and OUT-int8.onnx, each carrying its threshold."""
    import onnx
    from onnxruntime.quantization import CalibrationDataReader, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    out.parent.mkdir(parents=True, exist_ok=True)
    full, small = out.with_suffix(".onnx"), out.with_name(f"{out.stem}-int8.onnx")
    model.eval()
    scored = nn.Sequential(model, nn.Sigmoid()).eval()
    torch.onnx.export(
        scored, (torch.zeros(1, WINDOW_FRAMES, 40),), full, dynamo=False, opset_version=17,
        input_names=["mel"], output_names=["score"],
        dynamic_axes={"mel": {0: "batch"}, "score": {0: "batch"}},
    )

    class Reader(CalibrationDataReader):
        def __init__(self):
            x, _ = features.batch(np.random.default_rng(1), 64, 64, 128)
            self.rows = iter([{"mel": x[i : i + 1].numpy()} for i in range(len(x))])

        def get_next(self):
            return next(self.rows, None)

    prepared = full.with_name(full.stem + "-prepared.onnx")
    quant_pre_process(str(full), str(prepared))
    quantize_static(str(prepared), str(small), Reader(), per_channel=True,
                    weight_type=QuantType.QInt8, activation_type=QuantType.QUInt8)
    prepared.unlink()
    for path in (full, small):
        proto = onnx.load(path)
        onnx.helper.set_model_props(proto, {"threshold": str(threshold)})
        onnx.save(proto, path)
        result[f"{path.stem}_bytes"] = path.stat().st_size
    out.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
