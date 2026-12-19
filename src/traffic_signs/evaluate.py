"""Metrics and figures for sign classifiers."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


def summary(y_true, y_pred) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def top_confusions(y_true, y_pred, names, n=10):
    """Most frequent mistakes as (true class, predicted class, count)."""
    cm = confusion_matrix(y_true, y_pred, labels=range(len(names)))
    np.fill_diagonal(cm, 0)
    order = np.argsort(-cm, axis=None)[:n]
    pairs = zip(*np.unravel_index(order, cm.shape))
    return [(names[t], names[p], int(cm[t, p])) for t, p in pairs if cm[t, p]]


def plot_confusion(y_true, y_pred, names, path, title):
    """Save a confusion matrix where each row sums to 100%."""
    cm = confusion_matrix(y_true, y_pred, labels=range(len(names)))
    cm = 100 * cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(13, 12), layout="constrained")
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(range(len(names)), names, rotation=90, fontsize=7)
    ax.set_yticks(range(len(names)), names, fontsize=7)
    ax.set(xlabel="Predicted sign", ylabel="True sign", title=title)
    fig.colorbar(im, ax=ax, shrink=0.7, label="% of the true sign's crops")
    fig.savefig(path, dpi=150)
    plt.close(fig)
