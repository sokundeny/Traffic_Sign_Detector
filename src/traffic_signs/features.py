"""HOG and colour features for sign crops."""
import cv2
import numpy as np
from skimage.feature import hog

FEATURE_SETS = ("hog", "hog_color")


def hog_features(crop, orientations, pixels_per_cell, cells_per_block):
    """Histogram of Oriented Gradients of the grayscale crop: the sign's shape."""
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return hog(
        gray,
        orientations=orientations,
        pixels_per_cell=(pixels_per_cell, pixels_per_cell),
        cells_per_block=(cells_per_block, cells_per_block),
        block_norm="L2-Hys",
        transform_sqrt=True,  # gamma correction: helps with dark and night images
    ).astype(np.float32)


def color_features(crop, bins, weight=1.0):
    """HSV histogram of the crop, square-rooted so its L2 norm equals `weight`."""
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, bins, [0, 180, 0, 256, 0, 256]).ravel()
    return (weight * np.sqrt(hist / hist.sum())).astype(np.float32)


def extract_features(crops, feature_set, cfg):
    """Feature matrix with one row per crop."""
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"unknown feature set {feature_set!r}, expected one of {FEATURE_SETS}")

    def one(crop):
        shape = hog_features(crop, **cfg["hog"])
        if feature_set == "hog":
            return shape
        return np.concatenate([shape, color_features(crop, **cfg["color"])])

    first = one(crops[0])
    out = np.empty((len(crops), len(first)), np.float32)
    for i in range(len(crops)):
        out[i] = one(crops[i])
    return out
