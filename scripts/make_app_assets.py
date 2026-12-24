"""Build the web app's sign pictures and sample photos in app/assets/.

Usage:  python scripts/make_app_assets.py

The results are committed, so the app runs without the 3 GB dataset. Run this again only to
change them. Needs data/raw/ and data/processed/splits.csv (steps 1-3 of the workflow).
"""
import json
import shutil

import cv2
import numpy as np

from traffic_signs.catalog import SIGNS
from traffic_signs.config import ROOT, load_config
from traffic_signs.data import crop_sign, read_labels, read_table

OUT = ROOT / "app" / "assets"
SIGN_SIZE = 192

# The dataset has no drawing for these classes, so use a clear training photo of the sign.
PHOTO_INSTEAD = {
    6: "cls_6_0006_0748", 14: "cls_14_0014_0400", 17: "cls_17_0017_0231",
    18: "cls_18_0018_0496", 25: "cls_25_0025_0340", 39: "cls_39_0039_0396",
}
ROUND_ON_WHITE = {11, 20}  # drawings without transparency: cut out the circle

# Photos from the scene split's test set, which no model was trained on.
SAMPLES = {
    "Clear day": "cls_38_0038_0419",
    "Night": "cls_4_0004_0231",
    "Blurred": "cls_30_0030_0100",
    "Leaves": "cls_25_0025_0289",
    "Tilted": "cls_41_0041_0622",
    "Far away": "cls_10_0010_0297",
}


def sign_picture(raw, sign, photo_path):
    """A square BGRA picture of a sign."""
    if sign.label in PHOTO_INSTEAD:
        path = photo_path(PHOTO_INSTEAD[sign.label])
        _, *box = read_labels(path.parent.parent / "labels" / f"{path.stem}.txt")[0]
        return cv2.cvtColor(crop_sign(cv2.imread(str(path)), box, SIGN_SIZE), cv2.COLOR_BGR2BGRA)

    source = next((raw / "Meta").glob(f"{sign.label}.*"))
    image = cv2.imread(str(source), cv2.IMREAD_UNCHANGED)
    if image.shape[2] == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
    if sign.label in ROUND_ON_WHITE:
        ink = np.argwhere(image[..., 2].astype(int) - image[..., 0] > 80)  # the red ring
        (y0, x0), (y1, x1) = ink.min(axis=0), ink.max(axis=0)
        mask = np.zeros(image.shape[:2], np.uint8)
        cv2.circle(mask, (int(x0 + x1) // 2, int(y0 + y1) // 2), int(max(x1 - x0, y1 - y0)) // 2, 255, -1)
        image[..., 3] = mask
        image = image[y0 : y1 + 1, x0 : x1 + 1]

    h, w = image.shape[:2]  # pad to a square, then resize
    side = max(h, w)
    square = np.zeros((side, side, 4), np.uint8)
    square[(side - h) // 2 : (side - h) // 2 + h, (side - w) // 2 : (side - w) // 2 + w] = image
    return cv2.resize(square, (SIGN_SIZE, SIGN_SIZE), interpolation=cv2.INTER_AREA)


def main():
    paths = load_config()["paths"]
    raw = paths["raw"]
    table = read_table(paths["processed"] / "splits.csv")
    official = dict(zip(table["image"], table["official_split"]))
    scene = dict(zip(table["image"], table["scene_split"]))

    def photo_path(image):
        return raw / official[image] / "images" / f"{image}.jpg"

    (OUT / "signs").mkdir(parents=True, exist_ok=True)
    for sign in SIGNS:
        cv2.imwrite(str(OUT / "signs" / f"{sign.label}.png"), sign_picture(raw, sign, photo_path))

    (OUT / "samples").mkdir(parents=True, exist_ok=True)
    samples = []
    for title, image in SAMPLES.items():
        if scene[image] != "test":
            raise ValueError(f"{image} is not a test photo")
        path = photo_path(image)
        shutil.copyfile(path, OUT / "samples" / path.name)
        label, *box = read_labels(path.parent.parent / "labels" / f"{image}.txt")[0]
        samples.append({"title": title, "file": path.name, "sign": SIGNS[label].key, "box": box})
    (OUT / "samples.json").write_text(json.dumps(samples, indent=2) + "\n", encoding="utf-8")
    print(f"{len(SIGNS)} sign pictures and {len(samples)} sample photos -> {OUT}")


if __name__ == "__main__":
    main()
