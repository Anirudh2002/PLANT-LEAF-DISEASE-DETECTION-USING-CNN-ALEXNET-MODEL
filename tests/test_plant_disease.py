"""Quick checks that need no dataset or trained model."""

import argparse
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


def test_top_k_rejects_k_below_one():
    with pytest.raises(ValueError):
        top_k([0.5, 0.5], k=0)


def test_top_k_caps_at_number_of_classes():
    probs = [1 / 38] * 38
    assert len(top_k(probs, k=50)) == 38


@pytest.mark.parametrize("value", ["0", "-2", "39", "three"])
def test_top_flag_rejects_bad_values(value):
    from plant_disease.predict import positive_top

    with pytest.raises(argparse.ArgumentTypeError):
        positive_top(value)


def test_top_flag_accepts_valid_values():
    from plant_disease.predict import positive_top

    assert positive_top("1") == 1
    assert positive_top("38") == 38


def test_list_images_missing_path_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        list_images(tmp_path / "nope")


def test_list_images_skips_non_images(tmp_path):
    (tmp_path / "leaf.JPG").write_bytes(b"")
    (tmp_path / "notes.txt").write_text("x")
    assert [p.name for p in list_images(tmp_path)] == ["leaf.JPG"]


def test_predict_cli_errors_on_empty_folder(tmp_path):
    from plant_disease.predict import main

    with pytest.raises(SystemExit):
        main([str(tmp_path)])
