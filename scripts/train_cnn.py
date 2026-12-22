"""Step 4b: train the CNN, keeping the epoch with the best validation macro F1.

Usage:  python scripts/train_cnn.py [--split scene|official] [--epochs 30]

The test set is not touched here; see evaluate_cnn.py.
"""
import argparse
import csv
import json

import matplotlib

matplotlib.use("Agg")
import keras
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from traffic_signs.cnn import ValidationScores, build_model
from traffic_signs.config import ROOT, load_class_names, load_config
from traffic_signs.data import read_table

CNN_CONFIG = ROOT / "configs" / "cnn.yaml"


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
    ap.add_argument("--config", default=CNN_CONFIG)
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
    gpus = tf.config.list_physical_devices("GPU")
    print(f"{args.split} split: {len(train)} train, {len(val)} val crops, {'GPU' if gpus else 'CPU only'}")

    x_train, x_val = np.asarray(crops[train]), np.asarray(crops[val])  # uint8: 4x smaller than float
    model = build_model(len(names), crops.shape[1], cfg["model"]["channels"], cfg["model"]["dropout"], cfg["augment"])
    model.get_layer("normalize").adapt(
        tf.data.Dataset.from_tensor_slices(x_train).batch(1024).map(lambda x: tf.cast(x, tf.float32))
    )

    epochs = args.epochs or tcfg["epochs"]
    steps = epochs * -(-len(train) // tcfg["batch_size"])
    model.compile(
        optimizer=keras.optimizers.AdamW(
            keras.optimizers.schedules.CosineDecay(tcfg["lr"], steps), weight_decay=tcfg["weight_decay"]
        ),
        loss="sparse_categorical_crossentropy",
    )
    data = (
        tf.data.Dataset.from_tensor_slices((x_train, y[train]))
        .shuffle(len(train), seed=cfg["seed"], reshuffle_each_iteration=True)
        .batch(tcfg["batch_size"])
        .map(lambda x, label: (tf.cast(x, tf.float32), label), num_parallel_calls=tf.data.AUTOTUNE)
        .prefetch(tf.data.AUTOTUNE)
    )

    paths["models"].mkdir(exist_ok=True)
    stem = f"cnn_{args.split}"
    out = paths["models"] / f"{stem}.keras"
    history = model.fit(
        data,
        epochs=epochs,
        shuffle=False,  # the dataset is already reshuffled every epoch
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
        "config": {k: cfg[k] for k in ("model", "train", "augment", "seed")},
    }
    (paths["models"] / f"{stem}.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    with (paths["reports"] / f"{stem}_validation.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "val_accuracy", "val_macro_f1"])
        for i, row in enumerate(zip(history["loss"], history["val_accuracy"], f1), start=1):
            writer.writerow([i, *(round(v, 4) for v in row)])
    plot_history(history, paths["figures"] / f"{stem}_training.png", f"CNN training, {args.split} split")
    print(f"Best: epoch {best_epoch}, val macro F1 {f1[best_epoch - 1]:.4f} -> {out}")


if __name__ == "__main__":
    main()
