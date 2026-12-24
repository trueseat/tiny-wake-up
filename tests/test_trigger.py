from tinywake.config import QUIET_SCORES
from tinywake.detector import Trigger, count_triggers


def test_one_high_score_is_not_enough():
    assert count_triggers([0, 0, 1, 0, 0], 0.5) == 0


def test_long_run_fires_once():
    assert count_triggers([0, 1, 1, 1, 1, 1, 0], 0.5) == 1


def test_fires_on_the_score_that_reaches_the_mean():
    trigger = Trigger(0.6)
    assert [trigger(s) for s in [0, 0, 1, 1]] == [False, False, False, True]


def test_phrase_said_twice_fires_twice():
    gap = [0] * (QUIET_SCORES + 2)
    assert count_triggers([1, 1, 1, *gap, 1, 1, 1], 0.5) == 2


def test_no_scores():
    assert count_triggers([], 0.5) == 0
