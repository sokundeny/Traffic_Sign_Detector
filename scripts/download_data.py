"""Download the Cambodia Traffic Sign benchmark (~3 GB) into data/raw/.

Usage:  python scripts/download_data.py [--force]
"""
import argparse
from pathlib import Path

import kagglehub

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw" / "cambodia_traffic_signs"  # kagglehub needs an empty dir
HANDLE = "chrensophearith/cambodia-traffic-sign-detection-and-classification"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="re-download even if present")
    args = ap.parse_args()

    print(f"Downloading {HANDLE} -> {DATA_RAW} (~3 GB) ...")
    path = kagglehub.dataset_download(HANDLE, output_dir=str(DATA_RAW), force_download=args.force)
    print(f"Done: {path}")


if __name__ == "__main__":
    main()
