"""Checks for what the predict.py command prints, using a fake model.

No trained model or TensorFlow is needed: the model loader and the per image
prediction are replaced, so only the command's own logic is tested.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from plant_disease import config, predict  # noqa: E402

GUESSES = [
    ("Tomato___Early_blight", 0.8),
    ("Tomato___Late_blight", 0.15),
    ("Tomato___healthy", 0.05),
]


@pytest.fixture
def fake_model(monkeypatch):
    calls = {"model_path": None, "images": [], "k": []}

    def load(path):
        calls["model_path"] = path
        return "model"

    def guess(model, path, k=3):
        calls["images"].append(Path(path).name)
        calls["k"].append(k)
        return GUESSES[:k]

    monkeypatch.setattr(predict, "load_trained_model", load)
    monkeypatch.setattr(predict, "predict_image", guess)
    return calls


def test_single_image_prints_best_guess(tmp_path, fake_model, capsys):
    leaf = tmp_path / "leaf.jpg"
    leaf.write_bytes(b"")

    predict.main([str(leaf)])
    lines = capsys.readouterr().out.splitlines()

    assert len(lines) == 1
    assert lines[0].startswith("leaf.jpg")
    assert lines[0].endswith("Tomato: Early blight (80.0%)")
    assert fake_model["k"] == [1]
    assert fake_model["model_path"] == config.MODEL_PATH


def test_top_three_adds_also_lines(tmp_path, fake_model, capsys):
    leaf = tmp_path / "leaf.png"
    leaf.write_bytes(b"")

    predict.main([str(leaf), "--top", "3"])
    lines = capsys.readouterr().out.splitlines()

    assert len(lines) == 3
    assert "also: Tomato: Late blight (15.0%)" in lines[1]
    assert "also: Tomato: healthy (5.0%)" in lines[2]


def test_folder_predicts_every_image_in_sorted_order(tmp_path, fake_model, capsys):
    for name in ["b.jpg", "a.JPEG", "notes.txt"]:
        (tmp_path / name).write_bytes(b"")

    predict.main([str(tmp_path)])
    out = capsys.readouterr().out

    assert fake_model["images"] == ["a.JPEG", "b.jpg"]
    assert "notes.txt" not in out


def test_model_flag_is_passed_to_the_loader(tmp_path, fake_model):
    leaf = tmp_path / "leaf.jpg"
    leaf.write_bytes(b"")
    model_file = tmp_path / "my_model.keras"

    predict.main([str(leaf), "--model", str(model_file)])
    assert fake_model["model_path"] == model_file


def test_empty_folder_does_not_load_the_model(tmp_path, fake_model):
    with pytest.raises(SystemExit):
        predict.main([str(tmp_path)])
    assert fake_model["model_path"] is None
