"""Step 5: score the trained model on the test set. Run once, after all tuning is done.

Usage:  python scripts/evaluate_hog_svm.py [--split scene|official]
"""
import argparse

import joblib
import numpy as np

from traffic_signs.config import DEFAULT_CONFIG, load_config
from traffic_signs.data import read_table
from traffic_signs.evaluate import write_test_report
from traffic_signs.features import extract_features


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--split", choices=["scene", "official"], default="scene")
    args = ap.parse_args()

    paths = load_config(args.config)["paths"]
    bundle = joblib.load(paths["models"] / f"hog_svm_{args.split}.joblib")
    names = bundle["names"]

    crops = np.load(paths["processed"] / "crops.npy", mmap_mode="r")
    table = read_table(paths["processed"] / "splits.csv")
    test = np.flatnonzero(table[f"{args.split}_split"] == "test")
    y_true = table["label"].astype(int)[test]
    # The bundle's own settings, so features always match the ones used in training.
    y_pred = bundle["model"].predict(extract_features(crops[test], bundle["feature_set"], bundle["config"]))

    write_test_report(
        y_true, y_pred, names, paths, f"hog_svm_{args.split}", "HOG + SVM",
        {"split": args.split, "features": bundle["feature_set"], "C": bundle["C"]},
    )


if __name__ == "__main__":
    main()
