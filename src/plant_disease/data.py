"""Dataset loading for the New Plant Diseases Dataset folder layout."""

from pathlib import Path

from . import config


def load_image_folder(directory, batch_size=config.BATCH_SIZE, shuffle=True):
    """Load a folder of class subfolders as a batched, one-hot labelled tf.data.Dataset."""
    import tensorflow as tf

    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(
            f"'{directory}' not found. Download the dataset from Kaggle and place the "
            "'train' and 'valid' folders in the project root."
        )
    return tf.keras.utils.image_dataset_from_directory(
        directory,
        labels="inferred",
        label_mode="categorical",
        color_mode="rgb",
        batch_size=batch_size,
        image_size=config.IMAGE_SIZE,
        shuffle=shuffle,
        interpolation="bilinear",
    )


def load_train_and_valid(train_dir=config.TRAIN_DIR, valid_dir=config.VALID_DIR):
    """Return the training and validation datasets used in the training notebook."""
    return load_image_folder(train_dir), load_image_folder(valid_dir)


def load_image(path):
    """Read one image file as a (1, 128, 128, 3) float array ready for model.predict."""
    import numpy as np
    import tensorflow as tf

    image = tf.keras.preprocessing.image.load_img(path, target_size=config.IMAGE_SIZE)
    array = tf.keras.preprocessing.image.img_to_array(image)
    return np.expand_dims(array, axis=0)


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def list_images(path):
    """Return a sorted list of image files for a single file or a folder of images."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"'{path}' does not exist")
    if path.is_file():
        return [path]
    return sorted(
        p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    )
