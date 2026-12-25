"""A wake phrase from a few recorded takes. Numpy only, no training.

sound -> log-mel -> tiny network -> one vector every 40 ms -> time warping against the takes.
The network's weights are in tiny.npz. bank.npz holds vectors of ordinary Polish and
English speech, used only while enrolling, to decide how close is close enough.
"""

from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

from .match import distances, unit

RATE = 16_000
STEP = 160  # samples per frame, 10 ms
FFT = 512
SEE, HOP = 40, 4  # the network sees 0.4 s and gives a vector every 40 ms
MFCC = 0.2  # share of plain cepstra in the comparison
LEAD = 150  # frames of quiet put before a take
QUIET = 1.5  # seconds without a second trigger
MIN_FRAMES = 30
AROUND = 5  # frames kept on both sides of a trimmed take
HERE = Path(__file__).parent


# --- sound to log-mel ---


def _filters() -> np.ndarray:
    """32 bands from 60 to 3800 Hz on the Slaney mel scale, each with equal area."""
    k = 27 / np.log(6.4)
    low, high = 60 * 3 / 200, 15 + np.log(3.8) * k
    m = np.linspace(low, high, 34)
    e = np.where(m >= 15, 1000 * np.exp((m - 15) / k), m * 200 / 3)
    f = np.arange(FFT // 2 + 1)[:, None] * RATE / FFT
    a, b, c = e[:-2], e[1:-1], e[2:]
    return (np.maximum(0, np.minimum((f - a) / (b - a), (c - f) / (c - b))) * 2 / (c - a)).astype("f4")


_FILTERS = _filters()
_WINDOW = np.pad(0.5 - 0.5 * np.cos(2 * np.pi * np.arange(400) / 400), 56).astype("f4")
_DCT = (np.cos(np.pi * (np.arange(32)[:, None] + 0.5) * np.arange(1, 14) / 32) / 4).astype("f4")


def mel(audio: np.ndarray) -> np.ndarray:
    """Audio in [-1, 1] at 16 kHz to (frames, 32)."""
    if len(audio) < FFT:
        return np.zeros((0, 32), "f4")
    frames = np.lib.stride_tricks.sliding_window_view(audio.astype("f4"), FFT)[::STEP]
    out = []
    for i in range(0, len(frames), 20_000):  # in parts, so hours of audio fit in memory
        power = np.abs(np.fft.rfft(frames[i : i + 20_000] * (_WINDOW * 32767))) ** 2
        out.append(np.log10(np.maximum(power.astype("f4") @ _FILTERS, 1e-10)) + 2)
    return np.concatenate(out).astype("f4")


# --- log-mel to vectors ---


@cache
def _model() -> dict:
    """Weights are 8-bit with one scale per output channel."""
    z = np.load(HERE / "tiny.npz")
    out = {k: z[k] for k in z.files}
    for k in [k for k in out if k.endswith("_scale")]:
        w = out[k[:-6]].astype("f4")
        out[k[:-6]] = w * out[k].reshape(-1, *[1] * (w.ndim - 1))
    centres = np.linspace(0, 31, 12)
    out["bands"] = np.maximum(0, 1 - abs(np.arange(32)[:, None] - centres) / (31 / 11)).astype("f4")
    return out


def _each(x, w, stride=1):
    """Every channel filtered over time on its own. x is (steps, channels)."""
    views = np.lib.stride_tricks.sliding_window_view(x, w.shape[1], axis=0)[::stride]
    return np.einsum("tck,ck->tc", views, w)


def _network(x: np.ndarray) -> np.ndarray:
    m = _model()
    x = x[: len(x) // 2 * 2]
    power = 10 ** (x - 2)
    x = np.log10(np.maximum((power[::2] + power[1::2]) / 2 @ m["bands"], 1e-10)) + 2
    x = np.concatenate([x[:-1], x[1:]], 1)  # two neighbouring steps, 24 numbers
    x = np.maximum(0, x @ m["in"].T + m["in_bias"])
    for name, stride in (("a", 1), ("b", 2), ("c", 1)):
        w = m[name + "_time"]
        y = np.maximum(0, _each(x, w, stride) @ m[name + "_mix"].T + m[name + "_bias"])
        side = w.shape[1] // 2
        x = y + x[side : side + len(y)] if stride == 1 else y
    return _each(x, m["out_time"]) @ m["out_mix"].T + m["out_bias"]


def embed(x: np.ndarray) -> np.ndarray:
    """(frames, 32) log-mel to unit vectors, one for every HOP frames once SEE are there."""
    m = _model()
    steps = (len(x) - SEE) // HOP + 1
    if steps < 1:
        return np.zeros((0, len(m["mean"])), "f4")
    x = x[: (steps - 1) * HOP + SEE]
    net = np.concatenate(
        [_network(x[i * HOP : (min(i + 5000, steps) - 1) * HOP + SEE]) for i in range(0, steps, 5000)]
    )
    # Cepstra of two short stretches near the end of the view.
    c = (x @ _DCT)[SEE - 12 :]
    c = np.lib.stride_tricks.sliding_window_view(c, 8, axis=0)[::HOP][:steps]
    c = np.concatenate([c[..., :4].mean(-1), c[..., 4:].mean(-1)], 1)
    n = net.shape[1]
    net = unit((net - m["mean"][:n]) / m["std"][:n])
    c = unit((c - m["mean"][n:]) / m["std"][n:])
    return np.concatenate([(1 - MFCC) ** 0.5 * net, MFCC**0.5 * c], 1).astype("f4")


# --- enrolling ---


@dataclass
class Phrase:
    template: np.ndarray
    threshold: float
    seconds: float = 0.0

    def save(self, path) -> None:
        with open(path, "wb") as f:
            np.savez(f, template=self.template, threshold=self.threshold, seconds=self.seconds)

    @classmethod
    def load(cls, path) -> "Phrase":
        z = np.load(path)
        return cls(z["template"], float(z["threshold"]), float(z["seconds"]))


def trim(audio: np.ndarray) -> np.ndarray:
    """Keeps the phrase: from the first to the last stretch that stands out from the room's noise.

    Clicks and faint sounds before or after are left out. Room noise left around a take would be learned
    as part of the phrase, and then nearly any sound would wake it.
    """
    n = len(audio) // STEP
    if n == 0:
        return audio[:0]
    power = (audio[: n * STEP].reshape(n, STEP).astype("f8") ** 2).mean(1)
    padded = np.pad(power, 2)
    level = np.sqrt(sum(padded[k : k + n] for k in range(5)) / 5)
    top = level.max()
    # A microphone may start with pure zeros; they say nothing about the room.
    some = np.sort(level[power > 1e-10])
    noise = some[: max(len(some) // 10, 1)].mean() if len(some) else 0
    if (some < noise * 2).sum() < 40:
        noise = 0  # less than 0.4 s of it: a tightly cut take, and this is quiet speech
    floor = max(top * 10**-1.5, min(noise * 2, top / 4), 1e-5)
    loud = np.flatnonzero(level > floor)
    if len(loud) == 0:
        return audio[:0]
    parts = np.split(loud, np.flatnonzero(np.diff(loud) > 30) + 1)
    sums = [power[part].sum() for part in parts]
    words = [p for p, s in zip(parts, sums) if s == max(sums) or (len(p) >= 10 and s > max(sums) / 10)]
    return audio[words[0][0] * STEP : (words[-1][-1] + 1) * STEP]


def _rms(x):
    return float(np.sqrt(np.mean(np.square(x, dtype="f8")) + 1e-12))


def _noisy(audio, level, snr, rng):
    """The same take in an invented room with invented noise."""
    n = len(audio)
    t = np.arange(RATE // 2) / RATE
    room = rng.normal(size=len(t)) * np.exp(-6.9 * t / rng.uniform(0.15, 0.6))
    room *= rng.uniform(0.1, 0.6) / np.sqrt((room**2).sum())
    room[0] = 1
    size = 2 ** int(np.ceil(np.log2(n + len(t))))
    wet = np.fft.irfft(np.fft.rfft(audio, size) * np.fft.rfft(room, size), size)[:n]
    wet *= _rms(audio) / _rms(wet)
    f = np.maximum(np.fft.rfftfreq(n, 1 / RATE), 50)
    noise = np.fft.irfft(np.fft.rfft(rng.normal(size=n)) * f ** -rng.uniform(0.5, 1.5), n)
    swell = np.exp(rng.normal(0, 0.8, n // 1600 + 2))  # real noise comes and goes
    noise *= np.interp(np.arange(n) / 1600, np.arange(len(swell)), swell)
    noise *= level / _rms(noise) * 10 ** (-snr / 20)
    sound = wet + noise
    sound[1:] += rng.uniform(-0.4, 0.4) * sound[:-1]  # microphones differ in tone
    gain = 10 ** (rng.uniform(-40, -14) / 20) / max(level, 1e-4)
    return np.clip(sound * gain + rng.normal(0, 3e-4, n), -1, 1).astype("f4")


def _align(r, q):
    """Pairs (step of r, step of q) on the cheapest warp of whole against whole, and its cost."""
    c = 1 - r @ q.T
    rows, cols = c.shape
    for moves in ([(1, 1), (1, 2), (2, 1)], [(1, 1), (1, 2), (2, 1), (1, 0), (0, 1)]):
        d = np.full((rows, cols), np.inf)
        d[0, 0] = c[0, 0]
        came = {}
        for i in range(rows):
            for j in range(cols):
                for a, b in moves:
                    if i >= a and j >= b:
                        v = d[i - a, j - b] + c[i, j] + (c[i - 1, j] if a == 2 else 0)
                        if v < d[i, j]:
                            d[i, j], came[i, j] = v, (a, b)
        if np.isfinite(d[-1, -1]):  # otherwise lengths differ more than twofold
            break
    i, j, pairs = rows - 1, cols - 1, []
    while True:
        pairs.append((i, j))
        if (i, j) == (0, 0):
            return pairs, d[-1, -1] / rows
        a, b = came[i, j]
        if a == 2:
            pairs.append((i - 1, j))
        i, j = i - a, j - b


def _merge(groups):
    """groups: per take, the vectors of the take and of its noisy copies. One mean template."""
    first = [g[0] for g in groups]
    routes = [[_align(r, q) for q in first] for r in first]
    best = int(np.argmin([sum(cost for _, cost in row) for row in routes]))
    out = []
    for (pairs, _), group in zip(routes[best], groups):
        for v in group:
            s = np.zeros_like(first[best])
            for a, b in pairs:
                s[a] += v[b]
            out.append(v if group is groups[best] else unit(s))
    return unit(np.mean(out, 0)).astype("f4")


def make_template(takes, seed=0) -> tuple[np.ndarray, float]:
    """(template, mean length in seconds) from audio of single takes."""
    rng = np.random.default_rng(seed)
    groups, lengths = [], []
    for take in takes:
        a = trim(np.asarray(take, "f4"))
        n = len(a) // STEP
        if n < MIN_FRAMES:
            raise ValueError(f"take is too short: {n / 100:.2f} s of sound, needs {MIN_FRAMES / 100} s")
        level = _rms(a)
        n += 2 * AROUND
        a = np.pad(a, ((LEAD + AROUND) * STEP, (50 + AROUND) * STEP))
        quiet = (a + rng.normal(0, 1e-4, len(a))).astype("f4")
        start = -(-(LEAD + 13 - SEE) // HOP)
        end = (LEAD + n + 5 - SEE) // HOP + 1
        versions = [quiet, *(_noisy(a, level, snr, rng) for snr in (20, 10))]
        groups.append([embed(mel(v))[start:end] for v in versions])
        lengths.append(n / 100 - 2 * AROUND / 100)
    return _merge(groups), float(np.mean(lengths))


def closest_speech(template: np.ndarray) -> float:
    """How near ordinary speech comes: mean of the 6 closest moments of the bank."""
    d = distances(template, _bank())
    n = int(QUIET * RATE / STEP / HOP)
    return float(np.sort(d[: len(d) // n * n].reshape(-1, n).min(1))[:6].mean())


@cache
def _bank():
    z = np.load(HERE / "bank.npz")["vectors"]
    return unit(z.astype("f4"))


def enroll(takes, sensitivity: float = 0.0) -> Phrase:
    """takes: recordings holding the phrase once each. Sensitivity 0.02 fires more, -0.02 less."""
    template, seconds = make_template(takes)
    return Phrase(template, closest_speech(template) - float(_model()["margin"]) + sensitivity, seconds)


# --- listening ---


class Listener:
    """Feed it audio in chunks of any size; it gives the times at which it heard the phrase."""

    def __init__(self, phrase: Phrase):
        self.phrase = phrase
        self.reset()

    def reset(self) -> None:
        n = len(self.phrase.template)
        self._audio = np.zeros(0, "f4")
        self._frames = np.zeros((0, 32), "f4")
        self._step = 0
        self._last = self._before = np.full(n, 1e3)  # path costs one and two steps ago
        self._quiet_until = 0.0

    def distances(self, chunk: np.ndarray) -> list[tuple[float, float]]:
        """(time in seconds, distance to the phrase) for every step this chunk completes."""
        self._audio = np.concatenate([self._audio, chunk.astype("f4")])
        new = mel(self._audio)
        self._audio = self._audio[len(new) * STEP :]
        self._frames = np.concatenate([self._frames, new])
        vectors = embed(self._frames)
        self._frames = self._frames[len(vectors) * HOP :]
        out = []
        for v in vectors:
            cost = 1 - self.phrase.template @ v
            now = cost.copy()
            now[1:] += np.minimum(self._last[:-1], self._before[:-1])
            now[2:] = np.minimum(now[2:], self._last[:-2] + cost[1:-1] + cost[2:])
            self._before, self._last = self._last, now
            end = ((self._step * HOP + SEE - 1) * STEP + FFT) / RATE
            out.append((end, float(now[-1] / len(now))))
            self._step += 1
        return out

    def __call__(self, chunk: np.ndarray) -> list[float]:
        heard = []
        for t, d in self.distances(chunk):
            if d < self.phrase.threshold and t >= self._quiet_until:
                heard.append(t)
                self._quiet_until = t + QUIET
        return heard
