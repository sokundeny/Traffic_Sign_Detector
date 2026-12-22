"""Step 5b: score the trained CNN on the test set. Run once, after all tuning is done.

Usage:  python scripts/evaluate_cnn.py [--split scene|official]
"""
import argparse
import json

import keras
import numpy as np

from traffic_signs.cnn import predict
from traffic_signs.config import ROOT, load_config
from traffic_signs.data import read_table
from traffic_signs.evaluate import write_test_report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=ROOT / "configs" / "cnn.yaml")
    ap.add_argument("--split", choices=["scene", "official"], default="scene")
    args = ap.parse_args()

    paths = load_config(args.config)["paths"]
    stem = f"cnn_{args.split}"
    # The model file includes its normalisation, so it takes the same raw crops as in training.
    model = keras.models.load_model(paths["models"] / f"{stem}.keras")
    info = json.loads((paths["models"] / f"{stem}.json").read_text(encoding="utf-8"))

    crops = np.load(paths["processed"] / "crops.npy", mmap_mode="r")
    table = read_table(paths["processed"] / "splits.csv")
    test = np.flatnonzero(table[f"{args.split}_split"] == "test")
    y_true = table["label"].astype(int)[test]
    y_pred = predict(model, crops[test])

    write_test_report(y_true, y_pred, info["names"], paths, stem, "CNN", {"split": args.split, "epoch": info["epoch"]})


if __name__ == "__main__":
    main()
