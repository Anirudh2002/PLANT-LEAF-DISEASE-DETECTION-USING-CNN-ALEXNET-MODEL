"""Checks for the dataset helpers in data.py and the shared settings in config.py."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from plant_disease import config  # noqa: E402
from plant_disease.data import (  # noqa: E402
    IMAGE_SUFFIXES,
    list_images,
    load_image,
    load_image_folder,
)


def test_input_shape_is_image_size_with_three_channels():
    assert config.INPUT_SHAPE == (*config.IMAGE_SIZE, 3)
    assert config.IMAGE_SIZE == (128, 128)


def test_every_class_has_crop_and_condition():
    for name in config.CLASS_NAMES:
        crop, sep, condition = name.partition("___")
        assert sep == "___", name
        assert crop and condition, name


def test_classes_cover_fourteen_crops():
    crops = {name.partition("___")[0] for name in config.CLASS_NAMES}
    assert len(crops) == 14


def test_list_images_returns_single_file_as_is(tmp_path):
    leaf = tmp_path / "leaf.png"
    leaf.write_bytes(b"")
    assert list_images(leaf) == [leaf]


def test_list_images_accepts_every_suffix_and_sorts(tmp_path):
    names = [f"img_{i}{suffix.upper() if i % 2 else suffix}"
             for i, suffix in enumerate(sorted(IMAGE_SUFFIXES))]
    for name in reversed(names):
        (tmp_path / name).write_bytes(b"")
    assert [p.name for p in list_images(tmp_path)] == sorted(names)


def test_list_images_ignores_subfolders(tmp_path):
    (tmp_path / "nested.jpg").mkdir()
    (tmp_path / "leaf.jpg").write_bytes(b"")
    assert [p.name for p in list_images(tmp_path)] == ["leaf.jpg"]


def test_load_image_folder_missing_dir_mentions_kaggle(tmp_path):
    pytest.importorskip("tensorflow")
    with pytest.raises(FileNotFoundError, match="Kaggle"):
        load_image_folder(tmp_path / "train")


def test_load_image_returns_one_batch_at_model_size():
    pytest.importorskip("tensorflow")
    image = list_images(ROOT / "test" / "test")[0]
    array = load_image(image)
    assert array.shape == (1, *config.INPUT_SHAPE)
