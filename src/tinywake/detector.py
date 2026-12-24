"""Turns audio into wake events. The evaluation uses the same trigger rule."""

from collections import deque
from pathlib import Path

import numpy as np

from .config import (
    FRAME, HOP, N_MELS, QUIET_SCORES, SAMPLE_RATE, SMOOTH, STRIDE_FRAMES, WINDOW_FRAMES,
)
from .features import StreamingLogMel


class Trigger:
    """Fires when the mean of the last SMOOTH scores reaches the threshold."""

    def __init__(self, threshold: float):
        self.threshold = threshold
        self._recent = deque(maxlen=SMOOTH)
        self._quiet = 0

    def __call__(self, score: float) -> bool:
        self._recent.append(score)
        if self._quiet:
            self._quiet -= 1
            return False
        if len(self._recent) < SMOOTH or sum(self._recent) / SMOOTH < self.threshold:
            return False
        self._quiet = QUIET_SCORES
        return True


def count_triggers(scores, threshold: float) -> int:
    trigger = Trigger(threshold)
    return sum(trigger(float(s)) for s in scores)


class Detector:
    def __init__(self, model_path: str | Path, threshold: float | None = None):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(model_path), options, providers=["CPUExecutionProvider"]
        )
        if threshold is None:
            threshold = float(self._session.get_modelmeta().custom_metadata_map["threshold"])
        self.threshold = threshold
        self.reset()

    def reset(self) -> None:
        self._mel = StreamingLogMel()
        self._trigger = Trigger(self.threshold)
        self._frames = np.zeros((0, N_MELS), np.float32)
        self._start = 0  # index of the first buffered frame

    def scores(self, chunk: np.ndarray) -> list[tuple[float, float]]:
        """(time in seconds, score) for every window completed by this chunk."""
        self._frames = np.concatenate([self._frames, self._mel(chunk)])
        out = []
        while len(self._frames) >= WINDOW_FRAMES:
            window = self._frames[None, :WINDOW_FRAMES]
            score = float(self._session.run(None, {"mel": window})[0][0])
            end = (self._start + WINDOW_FRAMES - 1) * HOP + FRAME
            out.append((end / SAMPLE_RATE, score))
            self._frames = self._frames[STRIDE_FRAMES:]
            self._start += STRIDE_FRAMES
        return out

    def __call__(self, chunk: np.ndarray) -> list[float]:
        """Times, in seconds, at which the phrase was detected."""
        return [t for t, score in self.scores(chunk) if self._trigger(score)]
