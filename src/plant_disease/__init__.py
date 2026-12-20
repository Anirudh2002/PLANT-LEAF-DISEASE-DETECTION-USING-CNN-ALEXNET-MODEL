"""Plant leaf disease detection: the notebook pipeline as a reusable Python package."""

from .config import CLASS_NAMES, IMAGE_SIZE, NUM_CLASSES, pretty_label

__all__ = ["CLASS_NAMES", "IMAGE_SIZE", "NUM_CLASSES", "pretty_label"]
__version__ = "1.0.0"
