"""Classification metrics and headless benchmark plots."""

from pathlib import Path

import matplotlib
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from . import LABELS


def classification_metrics(targets: list[int], predictions: list[int]) -> dict:
    indices = list(range(len(LABELS)))
    report = classification_report(
        targets, predictions, labels=indices, target_names=LABELS, output_dict=True, zero_division=0
    )
    return {
        "accuracy": accuracy_score(targets, predictions),
        "macro_f1": report["macro avg"]["f1-score"],
        "weighted_f1": report["weighted avg"]["f1-score"],
        "balanced_accuracy": report["macro avg"]["recall"],
        "per_class": {label: report[label] for label in LABELS},
        "confusion_matrix": confusion_matrix(targets, predictions, labels=indices).tolist(),
    }


def save_plots(
    output: Path, history: list[dict], best_epoch: int, test: dict
) -> None:
    epochs = [row["epoch"] for row in history]
    fig, (loss, f1) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    loss.plot(epochs, [row["train_loss"] for row in history], label="Training")
    loss.plot(epochs, [row["validation_loss"] for row in history], label="Validation")
    loss.set(xlabel="Epoch", ylabel="Cross-entropy", title="Training and validation loss")
    loss.legend()
    f1.plot(epochs, [row["validation_macro_f1"] for row in history], color="tab:green")
    f1.axvline(best_epoch, linestyle="--", color="0.35", label=f"Selected epoch {best_epoch}")
    f1.set(xlabel="Epoch", ylabel="Macro F1", title="Validation macro F1", ylim=(0, 1))
    f1.legend(loc="lower right")
    fig.savefig(output / "learning_curves.png", dpi=150)
    plt.close(fig)

    matrix = test["confusion_matrix"]
    fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
    image = ax.imshow(matrix, cmap="Blues", vmin=0)
    fig.colorbar(image, ax=ax, label="Tweets")
    ax.set(
        xticks=range(len(LABELS)), xticklabels=LABELS, yticks=range(len(LABELS)),
        yticklabels=LABELS, xlabel="Predicted label", ylabel="True label",
        title="Held-out test confusion matrix",
    )
    midpoint = max(max(row) for row in matrix) / 2
    for row_index, row in enumerate(matrix):
        for column_index, count in enumerate(row):
            ax.text(column_index, row_index, str(count), ha="center", va="center",
                    color="white" if count > midpoint else "black")
    fig.savefig(output / "confusion_matrix.png", dpi=150)
    plt.close(fig)
