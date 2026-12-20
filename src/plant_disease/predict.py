"""Predict the disease for one leaf image or a whole folder of images.

    python -m plant_disease.predict test/test --top 3
"""

import argparse
from pathlib import Path

from . import config
from .data import list_images, load_image
from .model import load_trained_model


def top_k(probs, k=3, class_names=config.CLASS_NAMES):
    """Return the k most likely (class_name, probability) pairs, best first."""
    ranked = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)[:k]
    return [(class_names[i], float(probs[i])) for i in ranked]


def predict_image(model, path, k=3):
    probs = model.predict(load_image(path), verbose=0)[0]
    return top_k(probs, k)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Predict plant leaf diseases.")
    parser.add_argument("path", type=Path, help="an image file or a folder of images")
    parser.add_argument("--model", type=Path, default=config.MODEL_PATH)
    parser.add_argument("--top", type=int, default=1, help="how many guesses to show")
    args = parser.parse_args(argv)

    model = load_trained_model(args.model)
    for image_path in list_images(args.path):
        guesses = predict_image(model, image_path, args.top)
        best, confidence = guesses[0]
        print(f"{image_path.name:<28} {config.pretty_label(best)} ({confidence:.1%})")
        for name, p in guesses[1:]:
            print(f"{'':<28}   also: {config.pretty_label(name)} ({p:.1%})")


if __name__ == "__main__":
    main()
