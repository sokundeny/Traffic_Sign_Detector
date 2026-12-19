"""Draw the project diagrams into docs/diagrams/ (PNG for slides, SVG for zooming).

Usage:  python scripts/make_diagrams.py

Run after step 5: the numbers and pictures come from the real data, model and test report.
"""
import json

import cv2
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Rectangle
from matplotlib.transforms import Bbox
from skimage.feature import hog

from traffic_signs.config import ROOT, load_config
from traffic_signs.data import read_labels, read_table
from traffic_signs.features import color_features, extract_features, hog_features
from traffic_signs.split import DROPPED, parse_names

OUT = ROOT / "docs" / "diagrams"
INK, MUTED, LINE, PANEL, BLUE = "#191919", "#666666", "#c2c2c2", "#f9f9f9", "#257de0"
SPLIT_COLORS = {"train": BLUE, "val": "#f47230", "test": "#00b894", DROPPED: "#c2c2c2"}
plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "text.color": INK, "svg.fonttype": "path"})


def canvas(width, height, title, subtitle):
    """A blank figure whose coordinates are inches, with a title at the top left."""
    fig = plt.figure(figsize=(width, height), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, width), ylim=(0, height))
    ax.axis("off")
    ax.text(0.4, height - 0.5, title, fontsize=18, weight="bold", va="center")
    ax.text(0.4, height - 0.88, subtitle, fontsize=11, color=MUTED, va="center")
    return fig, ax


def box(ax, x, y, w, h, face=PANEL, edge=LINE, dashed=False):
    ax.add_patch(
        FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.08", fc=face, ec=edge, lw=1.2,
                       ls="--" if dashed else "-")
    )


def arrow(ax, start, end, dashed=False):
    ax.add_patch(
        FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=13, color=MUTED, lw=1.4, shrinkA=0, shrinkB=0,
                        ls="--" if dashed else "-")
    )


def picture(fig, image, x, y, w, h, edge=LINE, lw=1.2, **kwargs):
    """Place an image (BGR or single-channel) at a position in inches."""
    fw, fh = fig.get_size_inches()
    ax = fig.add_axes([x / fw, y / fh, w / fw, h / fh])
    ax.imshow(image[..., ::-1] if image.ndim == 3 else image, aspect="auto", **kwargs)
    ax.set(xticks=[], yticks=[])
    for spine in ax.spines.values():
        spine.set(color=edge, linewidth=lw)
    return ax


def save(fig, name, trim_bottom=0.0):
    width, height = fig.get_size_inches()
    area = Bbox([[0, trim_bottom], [width, height]])
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=160, bbox_inches=area)
    plt.close(fig)
    print(f"Saved {OUT / name}.png and .svg")


def draw_workflow(table, report):
    count = {s: int((table["scene_split"] == s).sum()) for s in SPLIT_COLORS}
    steps = [
        ("Download", "download_data.py", "Get the dataset\nfrom Kaggle", "data/raw/", "31,667 photos\n42 sign classes"),
        ("Crop", "prepare_crops.py", "Cut out each sign,\nresize to 64×64", "data/processed/\ncrops.npy",
         f"{len(table['image']):,} sign crops"),
        ("Split", "make_split.py", "Keep neighbouring\nframes together", "data/processed/\nsplits.csv",
         f"{count['train']:,} train\n{count['val']:,} val\n{count['test']:,} test"),
        ("Train", "train_hog_svm.py", "HOG + colour → SVM,\ntuned on validation", "models/\nhog_svm_scene.joblib",
         f"best: HOG + colour\nC = {report['C']}"),
        ("Evaluate", "evaluate_hog_svm.py", "Score once on the\ntest set", "reports/",
         f"{report['accuracy']:.1%} accuracy\n{report['macro_f1']:.3f} macro F1"),
    ]
    fig, ax = canvas(14, 6.5, "Project workflow", "Each step is one script in scripts/ and reads files saved by earlier steps")
    w, gap, left = 2.3, 0.425, 0.4
    for i, (name, script, what, path, result) in enumerate(steps):
        x, mid = left + i * (w + gap), left + i * (w + gap) + w / 2
        box(ax, x, 3.3, w, 1.85, face="#ffffff", edge=BLUE)
        ax.text(x + 0.15, 4.85, f"{i + 1}. {name}", fontsize=13, weight="bold", va="center")
        ax.text(x + 0.15, 4.5, script, fontsize=9.5, color=MUTED, va="center", family=["Consolas", "DejaVu Sans Mono"])
        ax.text(x + 0.15, 3.87, what, fontsize=11, va="center")
        arrow(ax, (mid, 3.3), (mid, 2.83))
        box(ax, x, 1.13, w, 1.7)
        ax.text(x + 0.15, 2.46, path, fontsize=9.5, color=MUTED, va="center", family=["Consolas", "DejaVu Sans Mono"])
        ax.text(x + 0.15, 1.67, result, fontsize=11, va="center")
        if i < len(steps) - 1:
            arrow(ax, (x + w, 4.22), (x + w + gap, 4.22))
    box(ax, left, 0.3, 13.2, 0.5, face="white", dashed=True)
    ax.text(7, 0.55, "Not built yet: sign detection in full photos (for example YOLO), using the same split",
            fontsize=11, color=MUTED, ha="center", va="center")
    save(fig, "1_workflow")


def pick_example(crops, table, bundle, label):
    """The sharpest correctly classified test crop of one class."""
    idx = np.flatnonzero((table["scene_split"] == "test") & (table["label"].astype(int) == label))
    correct = bundle["model"].predict(extract_features(crops[idx], bundle["feature_set"], bundle["config"])) == label
    sharpness = [cv2.Laplacian(cv2.cvtColor(crops[i], cv2.COLOR_BGR2GRAY), cv2.CV_64F).var() for i in idx[correct]]
    return idx[correct][np.argmax(sharpness)]


def draw_pipeline(crops, table, bundle, raw_dir, label=15):
    i, cfg, names = pick_example(crops, table, bundle, label), bundle["config"], bundle["names"]
    crop, stem = np.array(crops[i]), table["image"][i]
    folder = raw_dir / table["official_split"][i]
    photo = cv2.imread(str(folder / "images" / f"{stem}.jpg"))
    h, w = photo.shape[:2]
    _, bx, by, bw, bh = next(r for r in read_labels(folder / "labels" / f"{stem}.txt") if r[0] == label)

    shape, color = hog_features(crop, **cfg["hog"]), color_features(crop, **cfg["color"])
    scores = bundle["model"].decision_function(np.concatenate([shape, color])[None])[0]
    top = np.argsort(-scores)[:5]
    gray, p, c = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cfg["hog"]["pixels_per_cell"], cfg["hog"]["cells_per_block"]
    _, hog_image = hog(gray, cfg["hog"]["orientations"], (p, p), (c, c), transform_sqrt=True, visualize=True)

    fig, ax = canvas(14, 6.6, "How HOG + SVM recognises one sign", "A real test image, followed from photo to prediction")

    def caption(x, y, head, text):
        ax.text(x, y, head, fontsize=12, weight="bold", va="top")
        ax.text(x, y - 0.27, text, fontsize=10, color=MUTED, va="top", linespacing=1.35)

    ph = min(2.4, 2.3 * h / w)
    pw = ph * w / h
    photo_ax = picture(fig, photo, 0.4, 3.1 - ph / 2, pw, ph)
    photo_ax.add_patch(Rectangle(((bx - bw / 2) * w, (by - bh / 2) * h), bw * w, bh * h, fill=False, ec="#f2a600", lw=2.5))
    caption(0.4, 3.1 - ph / 2 - 0.15, "1. Photo", "The sign's position comes\nfrom the dataset's label")

    picture(fig, crop, 3.4, 2.4, 1.4, 1.4)
    caption(3.4, 2.25, "2. Crop", "Cut out and resized\nto 64×64 pixels")
    arrow(ax, (0.4 + pw + 0.08, 3.1), (3.32, 3.1))

    picture(fig, hog_image, 6.0, 3.85, 1.4, 1.4, cmap="gray", vmax=np.percentile(hog_image, 99.5))
    caption(7.55, 5.15, "3a. HOG: shape", f"Edge directions in\n{p}×{p} pixel cells\n{len(shape):,} numbers")
    hist_ax = fig.add_axes([6.0 / 14, 1.25 / 6.6, 1.4 / 14, 1.2 / 6.6])
    bins = cfg["color"]["bins"]
    hue = (color.reshape(bins) ** 2).sum(axis=(1, 2))
    hues = np.uint8([[[(k + 0.5) * 180 / bins[0], 200, 220] for k in range(bins[0])]])
    hist_ax.bar(range(bins[0]), hue, width=0.85, color=cv2.cvtColor(hues, cv2.COLOR_HSV2RGB)[0] / 255)
    hist_ax.set(xticks=[], yticks=[])
    hist_ax.set_xlabel("hue", fontsize=9, color=MUTED)
    hist_ax.spines[["top", "right", "left"]].set_visible(False)
    hist_ax.spines["bottom"].set_color(LINE)
    caption(7.55, 2.45, "3b. Colour", f"How much of each\nHSV colour it has\n{len(color)} numbers")
    arrow(ax, (4.9, 3.3), (5.9, 4.5))
    arrow(ax, (4.9, 2.9), (5.9, 1.9))

    box(ax, 10.0, 2.45, 1.2, 1.3, face="white", edge=BLUE)
    ax.text(10.6, 3.35, "4. SVM", fontsize=12, weight="bold", ha="center", va="center")
    ax.text(10.6, 2.88, f"{len(shape) + len(color):,} numbers\n→ {len(names)} scores", fontsize=9.5, color=MUTED, ha="center", va="center")
    arrow(ax, (9.2, 4.5), (9.95, 3.45))
    arrow(ax, (9.2, 1.9), (9.95, 2.75))
    arrow(ax, (11.25, 3.1), (11.6, 3.1))

    ax.text(11.7, 4.75, "5. Highest score wins", fontsize=12, weight="bold", va="center")
    for k, cls in enumerate(top):
        y = 4.35 - k * 0.55
        if k == 0:
            box(ax, 11.65, y - 0.22, 2.1, 0.44, face="#e5f0fd", edge=BLUE)
        ax.text(11.75, y, f"{names[cls][:20]}", fontsize=8.8, va="center", weight="bold" if k == 0 else "normal")
        ax.text(13.67, y, f"{scores[cls]:+.2f}", fontsize=9, va="center", ha="right", color=INK if k == 0 else MUTED)
    ax.text(11.7, 1.65, f"Top 5 of {len(names)} shown", fontsize=9, color=MUTED, va="center")
    save(fig, "2_hog_svm_pipeline", trim_bottom=0.75)


def draw_split(table, raw_dir, label=22, first=100, n=10):
    recordings, frames = parse_names(table["image"])
    prefix = f"cls_{label}_{label:04d}"
    rec = recordings == prefix
    fig, ax = canvas(14, 7.6, "Why the project makes its own split",
                     "The photos are video frames, so neighbours look almost the same (recording of the Stop sign)")

    ax.text(0.4, 6.3, f"Frames {first}–{first + n - 1} in the official split: near-identical photos land in different sets",
            fontsize=12, weight="bold", va="center")
    size = (13.2 - 0.12 * (n - 1)) / n
    for k in range(n):
        name, x = f"{prefix}_{first + k:04d}", 0.4 + k * (size + 0.12)
        split = next(s for s in ("train", "val", "test") if (raw_dir / s / "images" / f"{name}.jpg").exists())
        photo = cv2.resize(cv2.imread(str(raw_dir / split / "images" / f"{name}.jpg")), (320, 320), interpolation=cv2.INTER_AREA)
        picture(fig, photo, x, 4.75, size, size, edge=SPLIT_COLORS[split], lw=4)
        ax.text(x + size / 2, 4.55, split, fontsize=10.5, ha="center", va="center")

    last = frames[rec].max() + 1
    for y, column, head, text in (
        (2.95, "official_split", "Official split", "neighbouring frames scattered over all sets"),
        (1.5, "scene_split", "This project's scene split", "blocks of about 50 frames stay together, near-copies are dropped"),
    ):
        ax.text(0.4, y + 0.82, head, fontsize=12, weight="bold", va="center")
        ax.text(13.6, y + 0.82, text, fontsize=10.5, color=MUTED, va="center", ha="right")
        for frame, split in zip(frames[rec], table[column][rec]):
            ax.add_patch(Rectangle((0.4 + 13.2 * frame / last, y), 13.2 / last, 0.6, fc=SPLIT_COLORS[split], lw=0))
    ax.text(0.4, 1.3, "frame 0", fontsize=9.5, color=MUTED, va="center")
    ax.text(13.6, 1.3, f"frame {last - 1}", fontsize=9.5, color=MUTED, va="center", ha="right")
    ax.legend(handles=[Patch(color=c, label=s) for s, c in SPLIT_COLORS.items()], loc="lower left",
              bbox_to_anchor=(0.4 / 14 - 0.005, 0.04), ncols=4, frameon=False, fontsize=11)
    ax.text(13.6, 0.5, "White gaps: frames with no labelled sign", fontsize=10.5, color=MUTED, va="center", ha="right")
    save(fig, "3_data_split")


def main():
    paths = load_config()["paths"]
    OUT.mkdir(parents=True, exist_ok=True)
    table = read_table(paths["processed"] / "splits.csv")
    crops = np.load(paths["processed"] / "crops.npy", mmap_mode="r")
    bundle = joblib.load(paths["models"] / "hog_svm_scene.joblib")
    report = json.loads((paths["reports"] / "hog_svm_scene_test.json").read_text(encoding="utf-8"))

    draw_workflow(table, report)
    draw_pipeline(crops, table, bundle, paths["raw"])
    draw_split(table, paths["raw"])


if __name__ == "__main__":
    main()
