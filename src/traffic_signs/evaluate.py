"""Metrics and figures for sign classifiers."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score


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


def write_test_report(y_true, y_pred, names, paths, stem, model_label, info):
    """Save <stem>_test.json and <stem>_confusion.png, and print the main results.

    `info` (which must include "split") goes at the top of the JSON report.
    """
    scores = summary(y_true, y_pred)
    report = {
        **info,
        "test_crops": len(y_true),
        **scores,
        "top_confusions": top_confusions(y_true, y_pred, names),
        "per_class": classification_report(
            y_true, y_pred, labels=range(len(names)), target_names=names, output_dict=True, zero_division=0
        ),
    }
    (paths["reports"] / f"{stem}_test.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    plot_confusion(
        y_true, y_pred, names, paths["figures"] / f"{stem}_confusion.png",
        f"{model_label}, {info['split']} split: accuracy {scores['accuracy']:.1%}, macro F1 {scores['macro_f1']:.3f}",
    )

    print(f"{info['split']} test ({len(y_true)} crops): accuracy {scores['accuracy']:.4f}, macro F1 {scores['macro_f1']:.4f}")
    print("Most common mistakes (true -> predicted):")
    for true, pred, count in report["top_confusions"]:
        print(f"  {count:4d}  {true} -> {pred}")
    f1 = {n: report["per_class"][n]["f1-score"] for n in names}
    print("Weakest classes:", ", ".join(f"{n} {f1[n]:.2f}" for n in sorted(f1, key=f1.get)[:8]))
    return report
