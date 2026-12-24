import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tinywake.config import SAMPLE_RATE, WINDOW_FRAMES
from tinywake.data import SLACK_FRAMES, phrase_folder
from tinywake.detector import Detector
from tinywake.features import log_mel
from tinywake.model import WakeNet, parameter_count
from tinywake.train import Features, export, window_scores


def test_size_goal():
    assert parameter_count(WakeNet(64)) < 50_000


def test_loudness_does_not_change_the_score():
    model = WakeNet(16).eval()
    mel = torch.randn(2, WINDOW_FRAMES, 40)
    torch.testing.assert_close(model(mel), model(mel - 5), atol=1e-4, rtol=1e-4)


@pytest.fixture
def exported(tmp_path):
    rng = np.random.default_rng(0)
    folder = phrase_folder(tmp_path, "features")
    folder.mkdir(parents=True)
    for name in ("phrase", "other"):
        np.save(folder / f"train-{name}.npy", rng.normal(size=(8, WINDOW_FRAMES + SLACK_FRAMES, 40)))
    for language in ("pl", "en"):
        np.save(tmp_path / "features" / f"train-talk-{language}.npy", rng.normal(size=(2000, 40)))
    model = WakeNet(16).eval()
    export(model, tmp_path / "m", 0.4, Features(tmp_path, "train"), {})
    return model, tmp_path


@pytest.mark.parametrize("chunk", [333, 1280, 48_000])
def test_listener_scores_match_training_scores(exported, chunk):
    model, folder = exported
    audio = np.random.default_rng(1).normal(0, 0.1, 3 * SAMPLE_RATE).astype(np.float32)
    detector = Detector(folder / "m.onnx")
    assert detector.threshold == 0.4
    live = [s for i in range(0, len(audio), chunk) for _, s in detector.scores(audio[i : i + chunk])]
    np.testing.assert_allclose(live, window_scores(model, log_mel(audio)), atol=1e-3)


def test_int8_runs_and_short_audio_gives_nothing(exported):
    _, folder = exported
    detector = Detector(folder / "m-int8.onnx")
    assert detector(np.zeros(1000, np.float32)) == []
    assert len(detector.scores(np.zeros(2 * SAMPLE_RATE, np.float32))) > 0
