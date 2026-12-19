"""Step 4: train HOG + linear SVM, choosing features and C on the validation set.

Usage:  python scripts/train_hog_svm.py [--split scene|official] [--features hog_color] [--C 0.1]

By default every feature set and C in the config is tried; --features and --C narrow the search.

The test set is not touched here; see evaluate_hog_svm.py.
"""
import argparse
import csv
import time

import joblib
import numpy as np
from sklearn.svm import LinearSVC

from traffic_signs.config import DEFAULT_CONFIG, load_class_names, load_config
from traffic_signs.data import read_table
from traffic_signs.evaluate import summary
from traffic_signs.features import FEATURE_SETS, extract_features


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--split", choices=["scene", "official"], default="scene")
    ap.add_argument("--features", nargs="+", choices=FEATURE_SETS, help="default: from the config")
    ap.add_argument("--C", nargs="+", type=float, help="default: from the config")
    args = ap.parse_args()

    cfg = load_config(args.config)
    paths = cfg["paths"]
    crops = np.load(paths["processed"] / "crops.npy", mmap_mode="r")
    table = read_table(paths["processed"] / "splits.csv")
    y = table["label"].astype(int)
    train, val = (np.flatnonzero(table[f"{args.split}_split"] == s) for s in ("train", "val"))
    print(f"{args.split} split: {len(train)} train, {len(val)} val crops")

    best, results = None, []
    for feature_set in args.features or cfg["train"]["feature_sets"]:
        x_train = extract_features(crops[train], feature_set, cfg)
        x_val = extract_features(crops[val], feature_set, cfg)
        for c in args.C or cfg["train"]["C"]:
            start = time.time()
            model = LinearSVC(C=c, random_state=cfg["seed"]).fit(x_train, y[train])
            row = {"features": feature_set, "C": c, **summary(y[val], model.predict(x_val))}
            row["train_seconds"] = round(time.time() - start, 1)
            results.append(row)
            print(
                f"  {feature_set:<9} C={c:<5} accuracy {row['accuracy']:.4f}  "
                f"macro F1 {row['macro_f1']:.4f}  ({row['train_seconds']:.0f} s)",
                flush=True,
            )
            if best is None or row["macro_f1"] > best[0]["macro_f1"]:
                best = (row, model)

    row, model = best
    paths["models"].mkdir(exist_ok=True)
    out = paths["models"] / f"hog_svm_{args.split}.joblib"
    bundle = {
        "model": model,
        "feature_set": row["features"],
        "C": row["C"],
        "val_macro_f1": row["macro_f1"],
        "names": load_class_names(paths["raw"]),
        "config": {k: cfg[k] for k in ("crop", "hog", "color", "seed")},
    }
    joblib.dump(bundle, out)

    with (paths["reports"] / f"hog_svm_{args.split}_validation.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    print(f"Best: {row['features']}, C={row['C']}, val macro F1 {row['macro_f1']:.4f} -> {out}")


if __name__ == "__main__":
    main()
