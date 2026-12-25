import numpy as np
import pytest

from tinywake.tiny import SEE, HOP, Listener, Phrase, embed, enroll, mel, trim

RATE = 16_000


def babble(seed, seconds):
    """Made-up speech: a buzzing voice whose tone changes every 80 ms."""
    r = np.random.default_rng(seed)
    n = int(seconds * RATE)
    parts = []
    for _ in range(n // 1280 + 1):
        t = np.arange(1280) / RATE
        parts.append(sum(np.sin(2 * np.pi * f * t) for f in r.uniform(150, 3500, 4)))
    return 0.05 * np.concatenate(parts)[:n].astype(np.float32)


PHRASE = babble(1, 0.9)


def take(seed, gain=1.0):
    hiss = np.random.default_rng(seed).normal(0, 3e-4, 2 * RATE)
    hiss[8000 : 8000 + len(PHRASE)] += gain * PHRASE
    return hiss.astype(np.float32)


@pytest.fixture(scope="module")
def phrase():
    return enroll([take(0), take(1, 0.6), take(2, 1.4)])


def test_one_vector_every_four_frames():
    x = mel(babble(3, 2))
    assert len(embed(x)) == (len(x) - SEE) // HOP + 1
    assert np.allclose(np.linalg.norm(embed(x), axis=1), 1, atol=1e-3)
    assert len(embed(x[: SEE - 1])) == 0


def test_a_vector_depends_only_on_its_own_view():
    x = mel(babble(3, 2))
    y = x.copy()
    y[:4] += 1
    y[4 + SEE :] -= 1
    same = np.abs(embed(x) - embed(y)).max(1) < 1e-5
    assert same[1] and not same[0] and not same[2]


def test_trim_keeps_the_phrase():
    assert abs(len(trim(take(0))) - len(PHRASE)) < 800


def test_hears_the_phrase_and_not_other_sound(phrase):
    audio = np.concatenate([babble(5, 4), take(7, 0.8), babble(6, 4)])
    times = Listener(phrase)(audio)
    assert len(times) == 1
    assert 5.0 < times[0] < 6.2  # the phrase ends at 5.4 s


def test_chunk_size_does_not_matter(phrase):
    audio = np.concatenate([babble(5, 1), take(7), babble(6, 1)])
    whole, parts = Listener(phrase), Listener(phrase)
    a = whole.distances(audio)
    b = [d for i in range(0, len(audio), 777) for d in parts.distances(audio[i : i + 777])]
    assert np.allclose(a, b, atol=1e-4)


def test_stream_matches_the_plain_matcher(phrase):
    from tinywake.match import distances

    audio = np.concatenate([babble(5, 1), take(7), babble(6, 1)])
    live = np.array([d for _, d in Listener(phrase).distances(audio)])
    n = len(phrase.template)
    assert np.allclose(live[n:], distances(phrase.template, embed(mel(audio)))[n:], atol=1e-4)


def test_save_and_load(phrase, tmp_path):
    phrase.save(tmp_path / "p.npz")
    again = Phrase.load(tmp_path / "p.npz")
    assert np.allclose(again.template, phrase.template) and again.threshold == phrase.threshold


def test_silent_or_short_takes_are_refused():
    with pytest.raises(ValueError, match="too short"):
        enroll([np.zeros(RATE, np.float32)])
    with pytest.raises(ValueError, match="too short"):
        enroll([take(0)[8000:9600]])


def test_enroll_and_listen_commands(tmp_path, capsys):
    import soundfile as sf

    from tinywake.cli import main

    files = [tmp_path / f"{i}.wav" for i in range(3)]
    for i, f in enumerate(files):
        sf.write(f, take(i), RATE)
    sf.write(tmp_path / "talk.wav", np.concatenate([babble(5, 2), take(8), babble(6, 1)]), RATE)
    out = tmp_path / "p.npz"
    main(["enroll", *map(str, files), "--out", str(out)])
    main(["listen", str(out), "--wav", str(tmp_path / "talk.wav")])
    assert capsys.readouterr().out.count("wake") == 1
