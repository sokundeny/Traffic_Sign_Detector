import numpy as np

from traffic_signs.split import DROPPED, block_split, drop_near_duplicates, nearest_similarity, parse_names

A, B = np.random.default_rng(0).integers(0, 200, (2, 32, 32), dtype=np.uint8)


def test_parse_names():
    recordings, frames = parse_names(["cls_22_0022_0103", "cls_0_0000_0001"])
    assert list(recordings) == ["cls_22_0022", "cls_0_0000"]
    assert list(frames) == [103, 1]


def test_block_split_keeps_frames_together_and_covers_every_split():
    recordings = np.repeat(["r1", "r2"], 1000)
    frames = np.tile(np.arange(1000), 2)
    splits = block_split(recordings, frames, 50, 0.15, 0.15, seed=0)
    for rec in ("r1", "r2"):
        s = splits[recordings == rec]
        assert (s == "train").mean() == 0.7 and (s == "val").mean() == 0.15
        assert (s[1:] != s[:-1]).sum() <= 12  # 6 held-out blocks, 2 borders each


def test_signs_from_one_image_stay_together():
    frames = np.repeat(np.arange(300), 2)
    splits = block_split(np.repeat("r", 600), frames, 50, 0.15, 0.15, seed=1)
    assert (splits[::2] == splits[1::2]).all()


def test_near_duplicates_of_held_out_images_are_dropped():
    thumbs = np.array([A, A + 3, B])  # image 1 is image 0 made brighter
    recordings, splits = np.repeat("r", 3), np.array(["test", "train", "train"])
    assert nearest_similarity(thumbs, recordings, splits, ["train"], ["test"])[1] > 0.99
    assert list(drop_near_duplicates(thumbs, recordings, splits, 0.9)) == ["test", DROPPED, "train"]
