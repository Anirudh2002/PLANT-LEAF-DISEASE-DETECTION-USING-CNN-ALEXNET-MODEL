"""Evaluate a trained model on the validation set.

    python -m plant_disease.evaluate --cm-out confusion_matrix.png

Prints accuracy and a per class classification report, and can save the
confusion matrix as a heatmap, as in the training notebook.
"""

import argparse
from pathlib import Path

from . import config
from .data import load_image_folder
from .model import load_trained_model


def predict_dataset(model, dataset):
    """Return (true_indices, predicted_indices) for every image in the dataset."""
    import numpy as np

    y_true, y_pred = [], []
    for images, labels in dataset:
        probs = model.predict(images, verbose=0)
        y_pred.append(np.argmax(probs, axis=1))
        y_true.append(np.argmax(labels.numpy(), axis=1))
    return np.concatenate(y_true), np.concatenate(y_pred)


def save_confusion_matrix(cm, out_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    plt.figure(figsize=(40, 40))
    sns.heatmap(cm, annot=True, annot_kws={"size": 10})
    plt.xlabel("Predicted Class", fontsize=20)
    plt.ylabel("Actual Class", fontsize=20)
    plt.title("Plant Disease Prediction Confusion Matrix", fontsize=25)
    plt.savefig(out_path, dpi=80, bbox_inches="tight")
    plt.close()


def main(argv=None):
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

    parser = argparse.ArgumentParser(description="Evaluate the plant disease CNN.")
    parser.add_argument("--valid-dir", type=Path, default=config.VALID_DIR)
    parser.add_argument("--model", type=Path, default=config.MODEL_PATH)
    parser.add_argument("--cm-out", type=Path, default=None,
                        help="optional PNG path for the confusion matrix")
    args = parser.parse_args(argv)

    model = load_trained_model(args.model)
    dataset = load_image_folder(args.valid_dir, shuffle=False)
    y_true, y_pred = predict_dataset(model, dataset)

    print(f"Validation accuracy: {accuracy_score(y_true, y_pred):.4f}")
    print(classification_report(y_true, y_pred, target_names=dataset.class_names))
    if args.cm_out:
        save_confusion_matrix(confusion_matrix(y_true, y_pred), args.cm_out)
        print(f"Saved confusion matrix to {args.cm_out}")


if __name__ == "__main__":
    main()
