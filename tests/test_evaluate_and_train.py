"""Checks for the evaluation, training and prediction helpers using small fakes.

None of these need the dataset, a trained model or TensorFlow.
"""

import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from plant_disease import config  # noqa: E402


class FakeTensor:
    """Stands in for a tf.Tensor: only .numpy() is used by predict_dataset."""

    def __init__(self, array):
        self._array = np.asarray(array)

    def numpy(self):
        return self._array


class FakeModel:
    """Returns the batch itself as the 'probabilities', so the argmax is known."""

    def __init__(self):
        self.calls = 0

    def predict(self, images, verbose=0):
        self.calls += 1
        return np.asarray(images, dtype=float)


def one_hot(indices, depth=4):
    return np.eye(depth)[indices]


def test_predict_dataset_joins_batches_in_order():
    from plant_disease.evaluate import predict_dataset

    batches = [
        (one_hot([0, 2]), FakeTensor(one_hot([0, 1]))),
        (one_hot([3]), FakeTensor(one_hot([3]))),
    ]
    model = FakeModel()
    y_true, y_pred = predict_dataset(model, batches)

    assert y_true.tolist() == [0, 1, 3]
    assert y_pred.tolist() == [0, 2, 3]
    assert model.calls == 2


def test_predict_dataset_returns_equal_length_arrays():
    from plant_disease.evaluate import predict_dataset

    batches = [(one_hot([1, 1, 2]), FakeTensor(one_hot([1, 0, 2])))]
    y_true, y_pred = predict_dataset(FakeModel(), batches)
    assert y_true.shape == y_pred.shape == (3,)


def test_predict_image_uses_top_k_on_first_row(monkeypatch):
    from plant_disease import predict

    probs = np.zeros((1, config.NUM_CLASSES))
    probs[0, 7], probs[0, 30] = 0.25, 0.75
    monkeypatch.setattr(predict, "load_image", lambda path: probs)

    guesses = predict.predict_image(FakeModel(), "leaf.jpg", k=2)
    assert [name for name, _ in guesses] == [config.CLASS_NAMES[30], config.CLASS_NAMES[7]]
    assert guesses[0][1] == pytest.approx(0.75)


def test_plot_history_writes_png(tmp_path):
    pytest.importorskip("matplotlib")
    from plant_disease.train import plot_history

    out = tmp_path / "accuracy.png"
    plot_history({"accuracy": [0.5, 0.7, 0.8], "val_accuracy": [0.4, 0.6, 0.75]}, out)
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_pretty_label_without_condition_returns_crop():
    assert config.pretty_label("Blueberry") == "Blueberry"


def test_pretty_label_has_no_underscores_for_any_class():
    for name in config.CLASS_NAMES:
        label = config.pretty_label(name)
        assert "_" not in label
        assert ": " in label
