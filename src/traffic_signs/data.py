"""Turn YOLO-labelled images into fixed-size sign crops."""
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

OFFICIAL_SPLITS = ("train", "val", "test")
THUMB_SIZE = 32  # whole-image grayscale thumbnail, used to group similar scenes


def read_labels(path) -> list[tuple[int, float, float, float, float]]:
    """Read a YOLO label file: one (class, x, y, w, h) per sign, normalised to 0-1."""
    rows = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            cls, *box = line.split()
            rows.append((int(cls), *map(float, box)))
    return rows


def crop_sign(image, box, size, padding=0.0):
    """Cut one sign out of an image and resize it to size x size."""
    h, w = image.shape[:2]
    x, y, bw, bh = box
    half_w, half_h = bw * (0.5 + padding), bh * (0.5 + padding)
    x0, x1 = max(0, round((x - half_w) * w)), min(w, round((x + half_w) * w))
    y0, y1 = max(0, round((y - half_h) * h)), min(h, round((y + half_h) * h))
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"empty box {box} in a {w}x{h} image")
    crop = image[y0:y1, x0:x1]
    shrinking = min(crop.shape[:2]) > size
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR)


def _process_image(task):
    image_path, boxes, size, padding = task
    image = cv2.imread(str(image_path))
    if image is None:
        raise OSError(f"cannot read {image_path}")
    thumb = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (THUMB_SIZE, THUMB_SIZE), interpolation=cv2.INTER_AREA)
    return [crop_sign(image, box, size, padding) for _, *box in boxes], thumb


def build_crops(raw_dir, out_dir, size, padding, workers=4):
    """Crop every labelled sign and save crops.npy, thumbs.npy and crops.csv.

    Row i of each file describes the same sign. Images without a sign are skipped.
    """
    raw_dir, out_dir = Path(raw_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks, rows = [], []
    for split in OFFICIAL_SPLITS:
        for image_path in sorted((raw_dir / split / "images").glob("*.jpg")):
            boxes = read_labels(raw_dir / split / "labels" / f"{image_path.stem}.txt")
            if boxes:
                tasks.append((image_path, boxes, size, padding))
                rows += [(image_path.stem, split, cls) for cls, *_ in boxes]

    # Memory-mapped so the full set never has to fit in RAM.
    crops = np.lib.format.open_memmap(out_dir / "crops.npy", "w+", np.uint8, (len(rows), size, size, 3))
    thumbs = np.lib.format.open_memmap(out_dir / "thumbs.npy", "w+", np.uint8, (len(rows), THUMB_SIZE, THUMB_SIZE))
    i = 0
    with ThreadPoolExecutor(workers) as pool:
        for start in range(0, len(tasks), 500):  # bounded batches keep memory flat
            for image_crops, thumb in pool.map(_process_image, tasks[start : start + 500]):
                crops[i : i + len(image_crops)] = image_crops
                thumbs[i : i + len(image_crops)] = thumb
                i += len(image_crops)
            print(f"  {min(start + 500, len(tasks))}/{len(tasks)} images", flush=True)
    crops.flush()
    thumbs.flush()

    with (out_dir / "crops.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "official_split", "label"])
        writer.writerows(rows)
    return len(rows)


def read_table(path) -> dict[str, np.ndarray]:
    """Read a CSV file into one array per column."""
    with Path(path).open(newline="") as f:
        rows = list(csv.DictReader(f))
    return {name: np.array([r[name] for r in rows]) for name in rows[0]}
