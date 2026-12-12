import math

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.figure import Figure


def confusion_matrix(
    preds: torch.Tensor | np.ndarray, 
    labels: torch.Tensor | np.ndarray, 
    num_classes: int = 10
) -> np.ndarray:
    """
    preds: (N,) predicted class numbers.
    labels: (N,) correct class numbers.
    num_classes: number of classes.
    returns (num_classes, num_clases) int array, where [i, j] is the number
        of images with true class i that were predicted as class j.
    """
    preds, labels = np.asarray(preds), np.asarray(labels)
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for true, pred in zip(labels, preds):
        cm[true, pred] += 1

    return cm


def per_class_accuracy(cm: np.ndarray) -> np.ndarray:
    """
    cm: (num_classes, num_classes) confusion matrix.
    returns: (num_classes,) array, the fraction of each true class predicted
        correctly (diagonal / row sum).
    """
    return cm.diagonal() / cm.sum(axis=1)


def plot_confusion_matrix(cm: np.ndarray, class_names: list[str], title: str | None = None) -> Figure:
    """
    cm: (num_classes, num_classes) confusion matrix.
    class_names: name of each class, in class-number order.
    title: optional title for the plot.
    returns: matplotlib figure of matrix as a heatmap with counts in the cells.
    """
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax)

    ticks = range(len(class_names))
    ax.set_xticks(ticks, class_names, rotation=45, ha="right", rotation_mode="anchor")
    ax.set_yticks(ticks, class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    if title:
        ax.set_title(title)

    for i in ticks:
        for j in ticks:
            color = "white" if cm[i, j] > cm.max() / 2 else "black"
            ax.text(j, i, cm[i, j], ha="center", va="center", color=color, fontsize=8)
    
    fig.tight_layout()
    return fig


def get_misclassified(
    preds: torch.Tensor | np.ndarray, 
    labels: torch.Tensor | np.ndarray
) -> np.ndarray:
    """
    preds: (N,) predicted class numbers.
    labels: (N,) correct class numbers.
    returns: (M,) array of indices where the prediction was wrong.
    """
    return np.flatnonzero(np.asarray(preds) != np.asarray(labels))


def plot_misclassified(
    images: np.ndarray,
    preds: torch.Tensor | np.ndarray,
    labels: torch.Tensor | np.ndarray,
    indices: np.ndarray,
    class_names: list[str],
    n: int = 16,
    cols: int = 4,
    title: str | None = None
) -> Figure:
    """
    images: (N, 32, 32, 3) uint8 images, e.g. X_test.
    preds: (N,) predicted class numbers.
    labels: (N,) correct class numbers.
    indices: indices of the images to show, e.g. from get_misclassified.
    class_names: name of each class, in class-number order.
    n: max number of images to show (the first n of indices).
    cols: numbers of columns in the grid.
    title: optional title shown above the whole grid.
    returns: matplotlib figure of a grid of images, each titled with its
        true (T) and predicted (P) class.
    """
    preds, labels = np.asarray(preds), np.asarray(labels)
    n = min(n, len(indices))
    rows = math.ceil(n / cols)

    fig, axes = plt.subplots(rows, cols, figsize=(2 * cols, 2.4 * rows), squeeze=False)
    axes = axes.ravel()
    for ax in axes:
        ax.axis("off")  # also hides unused cells
    
    for ax, idx in zip(axes, indices[:n]):
        ax.imshow(images[idx])
        ax.set_title(f"T: {class_names[labels[idx]]} | P: {class_names[preds[idx]]}", 
            fontsize=8)
    
    if title:
        fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))  # leave room for the suptitle
    return fig


def error_overlap(
    preds_a: torch.Tensor | np.ndarray,
    preds_b: torch.Tensor | np.ndarray,
    labels: torch.Tensor | np.ndarray
) -> float:
    """
    preds_a: (N,) predicted class numbers from model A.
    preds_b: (N,) predicted class numbers from model B.
    labels: (N,) correct class numbers.
    returns: fraction of model A's errors that model B also gets wrong
        (not symmetric: swapping A and B gives a different number).
    """
    labels = np.asarray(labels)
    wrong_a = np.asarray(preds_a) != labels
    wrong_b = np.asarray(preds_b) != labels

    if wrong_a.sum() == 0:
        return 0.0
    
    return (wrong_a & wrong_b).sum() / wrong_a.sum()


# mock test of error_analysis.py
# run from root directory with 'python -m src.evaluation.error_analysis'
if __name__ == "__main__":
    labels = np.array([0, 0, 1, 1, 2, 2])
    preds = np.array([0, 1, 1, 1, 0, 2])

    cm = confusion_matrix(preds, labels, num_classes=3)
    print(cm)                                  # [[1 1 0] [0 2 0] [1 0 1]]
    print(per_class_accuracy(cm))              # [0.5 1.  0.5]
    print(get_misclassified(preds, labels))    # [1 4]

    # 0.5 since preds is wrong at 2 indices (1 and 4) 
    # and 2nd pred array is wrong at 1 index (4)
    print(error_overlap(preds, np.array([0, 1, 1, 1, 2, 2]), labels))

    # plots
    names = ["a", "b", "c"]
    fig = plot_confusion_matrix(cm, names)

    images = np.random.randint(0, 256, (6, 32, 32, 3), dtype=np.uint8)
    fig2 = plot_misclassified(images, preds, labels, get_misclassified(preds, labels), names)

    plt.show()