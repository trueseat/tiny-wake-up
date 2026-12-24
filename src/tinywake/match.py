"""Compares live sound with a few recorded takes. No training involved."""

import numpy as np


def unit(vectors: np.ndarray) -> np.ndarray:
    return vectors / (np.linalg.norm(vectors, axis=-1, keepdims=True) + 1e-6)


def distances(take: np.ndarray, stream: np.ndarray) -> np.ndarray:
    """How far each moment of the stream is from being the end of the take.

    Both are (steps, size) unit vectors. The stream may run up to twice as fast or
    slow as the take. 0 is identical; unrelated sound is near 1.
    """
    cost = 1 - take @ stream.T
    n, far = cost.shape[1], 1e3

    def shift(row, k):
        return np.concatenate([np.full(min(k, n), far), row[: max(n - k, 0)]])

    before, last = np.full(n, far), cost[0]
    for i in range(1, len(cost)):
        same = shift(last, 1) + cost[i]
        slower = shift(last, 2) + cost[i]
        faster = shift(before, 1) + cost[i - 1] + cost[i] if i > 1 else np.full(n, far)
        before, last = last, np.minimum(np.minimum(same, slower), faster)
    return last / len(cost)


def nearest(takes: list[np.ndarray], stream: np.ndarray) -> np.ndarray:
    return np.min([distances(t, stream) for t in takes], axis=0)
