"""Leakage-aware train/val/test split.

The dataset consists of video frames, and its official split scatters neighbouring
frames over train, val and test. Near-identical pictures on both sides inflate the
scores. Here each recording is cut into blocks of consecutive frames, every block
goes to a single split, and leftover near-duplicates are dropped.
"""
import numpy as np

DROPPED = "dropped"


def parse_names(image_names):
    """Recording id and frame number: 'cls_22_0022_0103' -> ('cls_22_0022', 103)."""
    parts = [name.rsplit("_", 1) for name in image_names]
    return np.array([p[0] for p in parts]), np.array([int(p[1]) for p in parts])


def describe(thumbs):
    """Zero-mean, unit-norm thumbnails, so a dot product is their correlation."""
    x = thumbs.reshape(len(thumbs), -1).astype(np.float32)
    x -= x.mean(axis=1, keepdims=True)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)


def block_split(recordings, frames, block_size, val_fraction, test_fraction, seed):
    """Assign blocks of consecutive frames to train, val or test, per recording."""
    rng = np.random.default_rng(seed)
    splits = np.empty(len(frames), dtype="<U8")
    for rec in np.unique(recordings):
        idx = np.flatnonzero(recordings == rec)
        blocks = np.array_split(np.unique(frames[idx]), max(3, round(len(idx) / block_size)))
        n_val, n_test = (max(1, round(f * len(blocks))) for f in (val_fraction, test_fraction))
        names = ["val"] * n_val + ["test"] * n_test + ["train"] * (len(blocks) - n_val - n_test)
        for block, name in zip(blocks, rng.permutation(names)):
            splits[idx[np.isin(frames[idx], block)]] = name
    return splits


def nearest_similarity(thumbs, recordings, splits, query, reference):
    """Similarity of each `query` image to its closest `reference` image in the same recording.

    Values near 1 mean a near-duplicate. Images outside the query splits get NaN.
    """
    x = describe(thumbs)
    out = np.full(len(x), np.nan)
    for rec in np.unique(recordings):
        q = np.flatnonzero((recordings == rec) & np.isin(splits, query))
        r = np.flatnonzero((recordings == rec) & np.isin(splits, reference))
        if len(q) and len(r):
            out[q] = (x[q] @ x[r].T).max(axis=1)
    return out


def drop_near_duplicates(thumbs, recordings, splits, threshold):
    """Drop train images too similar to val/test, and val images too similar to test."""
    splits = splits.astype("<U8")  # a copy, wide enough for DROPPED
    for query, reference in ((["val"], ["test"]), (["train"], ["val", "test"])):
        similarity = nearest_similarity(thumbs, recordings, splits, query, reference)
        splits[np.nan_to_num(similarity, nan=-1) >= threshold] = DROPPED
    return splits
