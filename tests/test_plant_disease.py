"""Quick checks that need no dataset or trained model."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from plant_disease import config  # noqa: E402
from plant_disease.data import list_images  # noqa: E402
from plant_disease.predict import top_k  # noqa: E402


def test_38_unique_classes_in_sorted_order():
    assert config.NUM_CLASSES == 38
    assert len(set(config.CLASS_NAMES)) == 38
    assert config.CLASS_NAMES == sorted(config.CLASS_NAMES)


def test_pretty_label():
    assert config.pretty_label("Tomato___Early_blight") == "Tomato: Early blight"
    assert config.pretty_label("Pepper,_bell___healthy") == "Pepper bell: healthy"


def test_top_k_orders_by_probability():
    probs = [0.0] * 38
    probs[5], probs[20], probs[37] = 0.2, 0.7, 0.1
    names = [name for name, _ in top_k(probs, k=3)]
    assert names == [config.CLASS_NAMES[20], config.CLASS_NAMES[5], config.CLASS_NAMES[37]]


def test_bundled_test_images_are_found():
    images = list_images(ROOT / "test" / "test")
    assert len(images) == 33


def test_model_shape():
    tf = pytest.importorskip("tensorflow")
    from plant_disease.model import build_model

    model = build_model()
    assert model.input_shape == (None, 128, 128, 3)
    assert model.output_shape == (None, 38)
    assert 7_500_000 < model.count_params() < 8_200_000
