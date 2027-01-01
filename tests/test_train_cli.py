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
