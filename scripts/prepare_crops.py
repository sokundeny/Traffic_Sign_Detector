"""Step 2: crop every labelled sign into data/processed/.

Usage:  python scripts/prepare_crops.py [--config configs/hog_svm.yaml]
"""
import argparse

from traffic_signs.config import DEFAULT_CONFIG, load_config
from traffic_signs.data import build_crops


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    args = ap.parse_args()

    cfg = load_config(args.config)
    n = build_crops(cfg["paths"]["raw"], cfg["paths"]["processed"], **cfg["crop"])
    print(f"Saved {n} crops to {cfg['paths']['processed']}")


if __name__ == "__main__":
    main()
