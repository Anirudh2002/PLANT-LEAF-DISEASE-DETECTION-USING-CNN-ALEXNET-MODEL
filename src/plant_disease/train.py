"""Train the CNN from the command line.

    python -m plant_disease.train --epochs 10

Saves the model to trained_plant_disease_model.keras and the per-epoch
accuracy and loss to training_hist.json, the same files the notebook writes.
"""

import argparse
import json
from pathlib import Path

from . import config
from .data import load_train_and_valid
from .model import build_model


def positive_int(value):
    """argparse type for --epochs: a whole number of at least 1."""
    try:
        n = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a whole number, got '{value}'")
    if n < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {n}")
    return n


def positive_float(value):
    """argparse type for --lr: a number greater than 0."""
    try:
        x = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a number, got '{value}'")
    if not x > 0:
        raise argparse.ArgumentTypeError(f"must be greater than 0, got {value}")
    return x


def plot_history(history, out_path):
    """Save the training and validation accuracy curve as a PNG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = range(1, len(history["accuracy"]) + 1)
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["accuracy"], color="red", label="Training Accuracy")
    plt.plot(epochs, history["val_accuracy"], color="blue", label="Validation Accuracy")
    plt.xlabel("No. of Epochs")
    plt.title("Visualization of Accuracy Result")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train the plant disease CNN.")
    parser.add_argument("--train-dir", type=Path, default=config.TRAIN_DIR)
    parser.add_argument("--valid-dir", type=Path, default=config.VALID_DIR)
    parser.add_argument("--epochs", type=positive_int, default=config.EPOCHS,
                        help=f"training epochs, at least 1 (default {config.EPOCHS})")
    parser.add_argument("--lr", type=positive_float, default=config.LEARNING_RATE,
                        help=f"Adam learning rate, above 0 (default {config.LEARNING_RATE})")
    parser.add_argument("--model-out", type=Path, default=config.MODEL_PATH)
    parser.add_argument("--history-out", type=Path, default=config.HISTORY_PATH)
    parser.add_argument("--plot-out", type=Path, default=None,
                        help="optional PNG path for the accuracy curve")
    args = parser.parse_args(argv)

    train_set, valid_set = load_train_and_valid(args.train_dir, args.valid_dir)
    model = build_model(num_classes=len(train_set.class_names), learning_rate=args.lr)
    model.summary()

    history = model.fit(train_set, validation_data=valid_set, epochs=args.epochs)

    _, train_acc = model.evaluate(train_set)
    _, val_acc = model.evaluate(valid_set)
    print(f"Training accuracy:   {train_acc:.4f}")
    print(f"Validation accuracy: {val_acc:.4f}")

    model.save(args.model_out)
    with open(args.history_out, "w") as f:
        json.dump({k: [float(v) for v in vals] for k, vals in history.history.items()}, f)
    if args.plot_out:
        plot_history(history.history, args.plot_out)
    print(f"Saved model to {args.model_out} and history to {args.history_out}")


if __name__ == "__main__":
    main()
