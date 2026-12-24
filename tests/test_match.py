import numpy as np

from tinywake.match import distances, unit

RNG = np.random.default_rng(0)
TAKE = unit(RNG.normal(size=(10, 32)))
NOISE = unit(RNG.normal(size=(200, 32)))


def stream_with(phrase):
    return np.concatenate([NOISE[:100], phrase, NOISE[100:]])


def test_finds_the_end_of_an_exact_copy():
    d = distances(TAKE, stream_with(TAKE))
    assert d.argmin() == 109 and d.min() < 1e-6


def test_finds_slower_and_faster_versions():
    slow, fast = np.repeat(TAKE, 2, axis=0), TAKE[::2]
    assert distances(TAKE, stream_with(slow)).min() < 0.05
    assert distances(TAKE, stream_with(fast)).min() < 0.6
    assert distances(TAKE, NOISE).min() > 0.6


def test_reversed_phrase_is_far():
    assert distances(TAKE, stream_with(TAKE[::-1])).min() > 0.5


def test_stream_shorter_than_take():
    assert distances(TAKE, TAKE[:3]).min() > 1
