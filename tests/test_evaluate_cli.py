"""Checks for the evaluate.py command using a fake model and a fake dataset.

No validation images, trained model or TensorFlow are needed.
"""

import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("sklearn")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from plant_disease import evaluate  # noqa: E402

CLASSES = ["Apple___healthy", "Grape___healthy", "Tomato___healthy"]


class FakeTensor:
    def __init__(self, array):
        self._array = np.asarray(array)

    def numpy(self):
        return self._array


class FakeDataset(list):
    """A list of (images, labels) batches with the class_names Keras adds."""

    class_names = CLASSES


class EchoModel:
    def predict(self, images, verbose=0):
        return np.asarray(images, dtype=float)


def one_hot(indices):
    return np.eye(len(CLASSES))[indices]


@pytest.fixture
def fakes(monkeypatch):
    # True labels 0, 1, 2, 2 and predictions 0, 1, 2, 0: three of four right.
    dataset = FakeDataset([
        (one_hot([0, 1]), FakeTensor(one_hot([0, 1]))),
        (one_hot([2, 0]), FakeTensor(one_hot([2, 2]))),
    ])
    seen = {}

    def load_model(path):
        seen["model"] = path
        return EchoModel()

    def load_folder(path, shuffle=True):
        seen["valid_dir"] = path
        seen["shuffle"] = shuffle
        return dataset

    monkeypatch.setattr(evaluate, "load_trained_model", load_model)
    monkeypatch.setattr(evaluate, "load_image_folder", load_folder)
    return seen


def test_prints_accuracy_and_per_class_report(fakes, capsys):
    evaluate.main([])
    out = capsys.readouterr().out

    assert "Validation accuracy: 0.7500" in out
    for name in CLASSES:
        assert name in out
    assert "Saved confusion matrix" not in out


def test_reads_the_validation_set_unshuffled(fakes, tmp_path):
    evaluate.main(["--valid-dir", str(tmp_path), "--model", str(tmp_path / "m.keras")])

    assert fakes["valid_dir"] == tmp_path
    assert fakes["model"] == tmp_path / "m.keras"
    assert fakes["shuffle"] is False


def test_cm_out_saves_a_png(fakes, tmp_path, capsys):
    pytest.importorskip("seaborn")
    out_path = tmp_path / "cm.png"

    evaluate.main(["--cm-out", str(out_path)])

    assert out_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert f"Saved confusion matrix to {out_path}" in capsys.readouterr().out
