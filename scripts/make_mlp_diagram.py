"""Draw the MLP diagram into docs/diagrams/ (PNG for slides, SVG for zooming).

Usage:  python scripts/make_mlp_diagram.py

Run after train_mlp.py: the sign, features and probabilities come from the real data and model.
"""
import json

import cv2
import keras
import numpy as np
from make_diagrams import BLUE, INK, LINE, MUTED, OUT, arrow, box, canvas, picture, save
from matplotlib.patches import Circle
from skimage.feature import hog

from traffic_signs.config import ROOT, load_config
from traffic_signs.data import read_table
from traffic_signs.features import color_features, extract_features, hog_features

LABEL = 15  # TurnRightAhead, the same sign as in the HOG + SVM diagram
MID = 3.05  # height of the centre line, in inches


def layer_nodes(x, n, spacing):
    """Centres of n neurons in one column, leaving a gap in the middle for the '...' dots."""
    offsets = (np.arange(n) - (n - 1) / 2) * spacing
    return [(x, MID - o - np.sign(o) * 0.12) for o in offsets]


def draw_network(ax, columns):
    for left, right in zip(columns, columns[1:]):
        for a in left:
            for b in right:
                ax.plot(*zip(a, b), color=LINE, lw=0.5, zorder=1)
    for k, column in enumerate(columns):
        for i, centre in enumerate(column):
            winner = k == len(columns) - 1 and i == 0
            face = BLUE if winner else "white"
            ax.add_patch(Circle(centre, 0.1, fc=face, ec=BLUE if k else MUTED, lw=1.3, zorder=2))
        if k < len(columns) - 1:
            for dy in (-0.09, 0, 0.09):
                ax.add_patch(Circle((column[0][0], MID + dy), 0.022, fc=MUTED, lw=0, zorder=3))


def main():
    paths = load_config(ROOT / "configs" / "mlp.yaml")["paths"]
    OUT.mkdir(parents=True, exist_ok=True)
    table = read_table(paths["processed"] / "splits.csv")
    crops = np.load(paths["processed"] / "crops.npy", mmap_mode="r")
    model = keras.models.load_model(paths["models"] / "mlp_scene.keras")
    info = json.loads((paths["models"] / "mlp_scene.json").read_text(encoding="utf-8"))
    cfg, names = info["config"], info["names"]
    hidden, dropout = cfg["model"]["hidden"], cfg["model"]["dropout"]

    # The sharpest correctly classified test crop of the class.
    idx = np.flatnonzero((table["scene_split"] == "test") & (table["label"].astype(int) == LABEL))
    probs = model.predict(extract_features(crops[idx], info["feature_set"], cfg), verbose=0)
    sharpness = [cv2.Laplacian(cv2.cvtColor(crops[i], cv2.COLOR_BGR2GRAY), cv2.CV_64F).var() for i in idx]
    best = np.argmax(np.where(probs.argmax(axis=1) == LABEL, sharpness, -1))
    crop, probs = np.array(crops[idx[best]]), probs[best]
    top = np.argsort(-probs)[:5]

    shape, color = hog_features(crop, **cfg["hog"]), color_features(crop, **cfg["color"])
    p, c = cfg["hog"]["pixels_per_cell"], cfg["hog"]["cells_per_block"]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    _, hog_image = hog(gray, cfg["hog"]["orientations"], (p, p), (c, c), transform_sqrt=True, visualize=True)

    fig, ax = canvas(14, 6.6, "How the MLP recognises one sign",
                     "A real test image: the same HOG + colour features as the SVM, then a neural network")

    def caption(x, y, head, text):
        ax.text(x, y, head, fontsize=12, weight="bold", va="top")
        ax.text(x, y - 0.27, text, fontsize=10, color=MUTED, va="top", linespacing=1.35)

    picture(fig, crop, 0.4, MID - 0.75, 1.5, 1.5)
    caption(0.4, MID - 0.9, "1. Sign crop", "Resized to\n64×64 pixels")

    picture(fig, hog_image, 2.85, 3.75, 1.3, 1.3, cmap="gray", vmax=np.percentile(hog_image, 99.5))
    caption(4.3, 4.95, "2a. HOG: shape", f"Edge directions\n{len(shape):,} numbers")
    hist_ax = fig.add_axes([2.85 / 14, 1.2 / 6.6, 1.3 / 14, 1.1 / 6.6])
    bins = cfg["color"]["bins"]
    hue = (color.reshape(bins) ** 2).sum(axis=(1, 2))
    hues = np.uint8([[[(k + 0.5) * 180 / bins[0], 200, 220] for k in range(bins[0])]])
    hist_ax.bar(range(bins[0]), hue, width=0.85, color=cv2.cvtColor(hues, cv2.COLOR_HSV2RGB)[0] / 255)
    hist_ax.set(xticks=[], yticks=[])
    hist_ax.set_xlabel("hue", fontsize=9, color=MUTED)
    hist_ax.spines[["top", "right", "left"]].set_visible(False)
    hist_ax.spines["bottom"].set_color(LINE)
    caption(4.3, 2.25, "2b. Colour", f"HSV histogram\n{len(color)} numbers")
    arrow(ax, (2.0, MID + 0.2), (2.75, 4.2))
    arrow(ax, (2.0, MID - 0.2), (2.75, 1.95))

    xs = (6.65, 8.15, 9.65, 11.05)
    rows = [MID + 1.1 - 0.55 * k for k in range(len(top))]
    columns = [layer_nodes(xs[0], 8, 0.4), layer_nodes(xs[1], 6, 0.4), layer_nodes(xs[2], 4, 0.4),
               [(xs[3], y) for y in rows]]
    draw_network(ax, columns)
    arrow(ax, (5.75, 4.3), (6.4, 3.75))
    arrow(ax, (5.75, 1.8), (6.4, 2.35))

    ax.text(xs[0] - 0.35, 5.22, "3. Neural network", fontsize=12, weight="bold", va="center")
    heads = [("Input", f"{len(shape) + len(color):,}\nnormalised"),
             ("Hidden 1", f"{hidden[0]} neurons\nReLU"),
             ("Hidden 2", f"{hidden[1]} neurons\nReLU"),
             ("Output", f"{len(names)} classes\nsoftmax")]
    for x, (head, text) in zip(xs, heads):
        ax.text(x, 1.2, head, fontsize=10.5, weight="bold", ha="center", va="top")
        ax.text(x, 0.96, text, fontsize=9.5, color=MUTED, ha="center", va="top", linespacing=1.3)
    ax.text((xs[1] + xs[2]) / 2, 0.33, f"{dropout:.0%} dropout after each hidden layer (training only)",
            fontsize=9.5, color=MUTED, ha="center", va="center")

    ax.text(11.3, 5.22, "4. Highest probability wins", fontsize=12, weight="bold", va="center")
    for k, (cls, y) in enumerate(zip(top, rows)):
        if k == 0:
            box(ax, 11.25, y - 0.22, 2.5, 0.44, face="#e5f0fd", edge=BLUE)
        prob = "<0.1%" if probs[cls] < 0.001 else f"{probs[cls]:.1%}"
        ax.text(11.35, y, names[cls][:22], fontsize=8.8, va="center", weight="bold" if k == 0 else "normal")
        ax.text(13.67, y, prob, fontsize=9, va="center", ha="right", color=INK if k == 0 else MUTED)
    ax.text(11.35, rows[-1] - 0.45, f"Top 5 of {len(names)} shown", fontsize=9, color=MUTED, va="center")
    save(fig, "4_mlp_pipeline")


if __name__ == "__main__":
    main()
