import numpy as np
import pytest

from traffic_signs.data import crop_sign, read_labels


def test_read_labels_skips_blank_lines(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text("3 0.5 0.5 0.2 0.1\n\n7 0.1 0.2 0.1 0.1\n")
    assert read_labels(path) == [(3, 0.5, 0.5, 0.2, 0.1), (7, 0.1, 0.2, 0.1, 0.1)]


def test_crop_sign_cuts_the_labelled_region():
    image = np.zeros((100, 200, 3), np.uint8)
    image[40:60, 80:120] = 255
    crop = crop_sign(image, (0.5, 0.5, 0.2, 0.2), size=64)
    assert crop.shape == (64, 64, 3)
    assert crop.min() == 255


def test_crop_sign_is_clipped_at_the_image_border():
    image = np.zeros((100, 100, 3), np.uint8)
    assert crop_sign(image, (0.02, 0.02, 0.1, 0.1), size=32, padding=0.5).shape == (32, 32, 3)


def test_crop_sign_rejects_empty_boxes():
    with pytest.raises(ValueError):
        crop_sign(np.zeros((100, 100, 3), np.uint8), (0.5, 0.5, 0.0, 0.0), size=32)
