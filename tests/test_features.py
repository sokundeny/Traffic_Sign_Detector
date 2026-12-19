import numpy as np
import pytest

from traffic_signs.config import load_config
from traffic_signs.features import color_features, extract_features

CFG = load_config()
CROPS = np.random.default_rng(0).integers(0, 256, (3, 64, 64, 3), dtype=np.uint8)


def test_hog_length_matches_the_formula():
    # 8x8 cells -> 7x7 block positions, 2x2 cells per block, 9 orientations
    assert extract_features(CROPS, "hog", CFG).shape == (3, 7 * 7 * 2 * 2 * 9)


def test_color_is_appended_after_hog():
    shape = extract_features(CROPS, "hog", CFG)
    both = extract_features(CROPS, "hog_color", CFG)
    assert both.shape[1] == shape.shape[1] + 12 * 4 * 4
    np.testing.assert_array_equal(both[:, : shape.shape[1]], shape)


def test_color_norm_equals_weight():
    assert np.linalg.norm(color_features(CROPS[0], [12, 4, 4], weight=0.5)) == pytest.approx(0.5, abs=1e-4)


def test_unknown_feature_set_is_rejected():
    with pytest.raises(ValueError):
        extract_features(CROPS, "sift", CFG)
