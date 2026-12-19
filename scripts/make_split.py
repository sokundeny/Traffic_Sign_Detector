"""Step 3: build the leakage-aware split and report how much leakage it removes.

Usage:  python scripts/make_split.py [--config configs/hog_svm.yaml]
"""
import argparse
import csv

import numpy as np

from traffic_signs.config import DEFAULT_CONFIG, load_config
from traffic_signs.data import read_table
from traffic_signs.split import DROPPED, block_split, drop_near_duplicates, nearest_similarity, parse_names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    args = ap.parse_args()

    cfg = load_config(args.config)
    processed, opts = cfg["paths"]["processed"], cfg["split"]
    table = read_table(processed / "crops.csv")
    thumbs = np.load(processed / "thumbs.npy")
    recordings, frames = parse_names(table["image"])

    scene = block_split(
        recordings, frames, opts["block_size"], opts["val_fraction"], opts["test_fraction"], cfg["seed"]
    )
    scene = drop_near_duplicates(thumbs, recordings, scene, opts["duplicate_threshold"])

    with (processed / "splits.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "label", "official_split", "scene_split"])
        writer.writerows(zip(table["image"], table["label"], table["official_split"], scene))

    for name, splits in (("official", table["official_split"]), ("scene", scene)):
        sim = nearest_similarity(thumbs, recordings, splits, ["val", "test"], ["train"])
        leaked = (sim[~np.isnan(sim)] >= opts["duplicate_threshold"]).mean()
        sizes = ", ".join(f"{s} {(splits == s).sum()}" for s in ("train", "val", "test", DROPPED))
        print(f"{name:>8}: {sizes} | val/test images with a near-duplicate in train: {leaked:.1%}")


if __name__ == "__main__":
    main()
