"""Checks for the train.py command-line input. No dataset or TensorFlow needed."""

import argparse
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from plant_disease import train  # noqa: E402


@pytest.mark.parametrize("value", ["0", "-1", "2.5", "ten", ""])
def test_epochs_rejects_bad_values(value):
    with pytest.raises(argparse.ArgumentTypeError):
        train.positive_int(value)


def test_epochs_accepts_whole_numbers():
    assert train.positive_int("1") == 1
    assert train.positive_int("10") == 10


@pytest.mark.parametrize("value", ["0", "-0.001", "abc", "nan"])
def test_lr_rejects_bad_values(value):
    with pytest.raises(argparse.ArgumentTypeError):
        train.positive_float(value)


def test_lr_accepts_positive_numbers():
    assert train.positive_float("1e-4") == pytest.approx(1e-4)
    assert train.positive_float("0.01") == pytest.approx(0.01)


@pytest.mark.parametrize("flags", [["--epochs", "0"], ["--lr", "-1"]])
def test_cli_exits_before_loading_data(flags, monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("data should not load when the arguments are invalid")

    monkeypatch.setattr(train, "load_train_and_valid", fail)
    with pytest.raises(SystemExit) as exc:
        train.main(flags)
    assert exc.value.code == 2


class FakeDataset:
    class_names = ["Apple___healthy", "Grape___healthy"]


class FakeHistory:
    history = {"accuracy": [0.5, 0.75], "val_accuracy": [0.4, 0.5],
               "loss": [1.0, 0.5], "val_loss": [1.2, 0.9]}


class FakeModel:
    def __init__(self):
        self.fit_args = None
        self.saved_to = None

    def summary(self):
        pass

    def fit(self, train_set, validation_data=None, epochs=None):
        self.fit_args = (train_set, validation_data, epochs)
        return FakeHistory()

    def evaluate(self, dataset):
        return 0.1, 0.9

    def save(self, path):
        self.saved_to = path


@pytest.fixture
def fake_training(monkeypatch):
    train_set, valid_set, model = FakeDataset(), FakeDataset(), FakeModel()
    built = {}

    def build(num_classes, learning_rate):
        built.update(num_classes=num_classes, learning_rate=learning_rate)
        return model

    monkeypatch.setattr(train, "load_train_and_valid", lambda t, v: (train_set, valid_set))
    monkeypatch.setattr(train, "build_model", build)
    return model, built, train_set, valid_set


def test_main_trains_and_writes_history(fake_training, tmp_path):
    import json

    model, built, train_set, valid_set = fake_training
    history_out = tmp_path / "hist.json"
    model_out = tmp_path / "model.keras"

    train.main(["--epochs", "2", "--lr", "0.001",
                "--model-out", str(model_out), "--history-out", str(history_out)])

    assert built == {"num_classes": 2, "learning_rate": 0.001}
    assert model.fit_args == (train_set, valid_set, 2)
    assert model.saved_to == model_out
    assert json.loads(history_out.read_text()) == FakeHistory.history


def test_main_saves_plot_only_when_asked(fake_training, tmp_path):
    pytest.importorskip("matplotlib")
    plot_out = tmp_path / "curve.png"
    common = ["--model-out", str(tmp_path / "m.keras"),
              "--history-out", str(tmp_path / "h.json")]

    train.main(common)
    assert not plot_out.exists()

    train.main(common + ["--plot-out", str(plot_out)])
    assert plot_out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
