"""Step 4c: train the MLP on HOG + colour features, keeping the epoch with the best validation macro F1.

Usage:  python scripts/train_mlp.py [--split scene|official] [--epochs 50]

The test set is not touched here; see evaluate_mlp.py.
"""
import argparse
import csv
import json

import matplotlib

matplotlib.use("Agg")
import keras
import matplotlib.pyplot as plt
import numpy as np

from traffic_signs.cnn import ValidationScores
from traffic_signs.config import ROOT, load_class_names, load_config
from traffic_signs.data import read_table
from traffic_signs.features import extract_features
from traffic_signs.mlp import build_mlp


def plot_history(history, path, title):
    epochs = range(1, len(history["loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    ax1.plot(epochs, history["loss"])
    ax1.set(xlabel="Epoch", ylabel="Training loss")
    ax2.plot(epochs, history["val_accuracy"], label="accuracy")
    ax2.plot(epochs, history["val_macro_f1"], label="macro F1")
    ax2.set(xlabel="Epoch", ylabel="Validation score")
    ax2.legend()
    fig.suptitle(title)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=ROOT / "configs" / "mlp.yaml")
    ap.add_argument("--split", choices=["scene", "official"], default="scene")
    ap.add_argument("--epochs", type=int, help="default: from the config")
    args = ap.parse_args()

    cfg = load_config(args.config)
    paths, tcfg = cfg["paths"], cfg["train"]
    keras.utils.set_random_seed(cfg["seed"])

    crops = np.load(paths["processed"] / "crops.npy", mmap_mode="r")
    table = read_table(paths["processed"] / "splits.csv")
    y = table["label"].astype(int)
    train, val = (np.flatnonzero(table[f"{args.split}_split"] == s) for s in ("train", "val"))
    names = load_class_names(paths["raw"])
    print(f"{args.split} split: {len(train)} train, {len(val)} val crops", flush=True)

    x_train = extract_features(crops[train], cfg["feature_set"], cfg)
    x_val = extract_features(crops[val], cfg["feature_set"], cfg)

    model = build_mlp(x_train.shape[1], len(names), **cfg["model"])
    model.get_layer("normalize").adapt(x_train)  # training data only
    model.compile(optimizer=keras.optimizers.Adam(tcfg["lr"]), loss="sparse_categorical_crossentropy")

    paths["models"].mkdir(exist_ok=True)
    stem = f"mlp_{args.split}"
    out = paths["models"] / f"{stem}.keras"
    history = model.fit(
        x_train,
        y[train],
        epochs=args.epochs or tcfg["epochs"],
        batch_size=tcfg["batch_size"],
        verbose=2,
        callbacks=[
            ValidationScores(x_val, y[val]),  # must come first: the others read its scores
            keras.callbacks.ModelCheckpoint(out, monitor="val_macro_f1", mode="max", save_best_only=True),
            keras.callbacks.EarlyStopping(monitor="val_macro_f1", mode="max", patience=tcfg["patience"]),
        ],
    ).history

    f1 = history["val_macro_f1"]
    best_epoch = int(np.argmax(f1)) + 1
    info = {
        "names": names,
        "epoch": best_epoch,
        "val_accuracy": history["val_accuracy"][best_epoch - 1],
        "val_macro_f1": f1[best_epoch - 1],
        "feature_set": cfg["feature_set"],
        "config": {k: cfg[k] for k in ("hog", "color", "model", "train", "seed")},
    }
    (paths["models"] / f"{stem}.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    with (paths["reports"] / f"{stem}_validation.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "val_accuracy", "val_macro_f1"])
        for i, row in enumerate(zip(history["loss"], history["val_accuracy"], f1), start=1):
            writer.writerow([i, *(round(v, 4) for v in row)])
    plot_history(history, paths["figures"] / f"{stem}_training.png", f"MLP training, {args.split} split")
    print(f"Best: epoch {best_epoch}, val macro F1 {f1[best_epoch - 1]:.4f} -> {out}")


if __name__ == "__main__":
    main()
