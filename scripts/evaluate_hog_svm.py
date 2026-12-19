"""Step 5: score the trained model on the test set. Run once, after all tuning is done.

Usage:  python scripts/evaluate_hog_svm.py [--split scene|official]
"""
import argparse
import json

import joblib
import numpy as np
from sklearn.metrics import classification_report

from traffic_signs.config import DEFAULT_CONFIG, load_config
from traffic_signs.data import read_table
from traffic_signs.evaluate import plot_confusion, summary, top_confusions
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

    scores = summary(y_true, y_pred)
    report = {
        "split": args.split,
        "features": bundle["feature_set"],
        "C": bundle["C"],
        "test_crops": len(test),
        **scores,
        "top_confusions": top_confusions(y_true, y_pred, names),
        "per_class": classification_report(
            y_true, y_pred, labels=range(len(names)), target_names=names, output_dict=True, zero_division=0
        ),
    }
    stem = f"hog_svm_{args.split}"
    (paths["reports"] / f"{stem}_test.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    plot_confusion(
        y_true, y_pred, names, paths["figures"] / f"{stem}_confusion.png",
        f"HOG + SVM, {args.split} split: accuracy {scores['accuracy']:.1%}, macro F1 {scores['macro_f1']:.3f}",
    )

    print(f"{args.split} test ({len(test)} crops): accuracy {scores['accuracy']:.4f}, macro F1 {scores['macro_f1']:.4f}")
    print("Most common mistakes (true -> predicted):")
    for true, pred, count in report["top_confusions"]:
        print(f"  {count:4d}  {true} -> {pred}")
    f1 = {n: report["per_class"][n]["f1-score"] for n in names}
    print("Weakest classes:", ", ".join(f"{n} {f1[n]:.2f}" for n in sorted(f1, key=f1.get)[:8]))


if __name__ == "__main__":
    main()
