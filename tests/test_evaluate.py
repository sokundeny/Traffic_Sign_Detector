import pytest

from traffic_signs.evaluate import summary, top_confusions


def test_summary():
    assert summary([0, 0, 1, 1], [0, 0, 1, 0]) == pytest.approx({"accuracy": 0.75, "macro_f1": (0.8 + 2 / 3) / 2})


def test_top_confusions_ignores_correct_predictions():
    assert top_confusions([0, 0, 1, 1, 1], [0, 1, 0, 0, 1], ["a", "b"]) == [("b", "a", 2), ("a", "b", 1)]
