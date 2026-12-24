import json

import joblib
import numpy as np
import pytest
from sklearn.svm import LinearSVC

from traffic_signs.catalog import GROUPS, SIGNS
from traffic_signs.cnn import build_model, predict
from traffic_signs.config import load_config
from traffic_signs.features import extract_features
from traffic_signs.predictor import MODELS, Classifier, crop_for_model, load_classifier


def test_catalog_covers_every_class_once():
    assert [s.label for s in SIGNS] == list(range(42))
    assert len({s.key for s in SIGNS}) == len({s.name for s in SIGNS}) == 42
    assert {s.group for s in SIGNS} == set(GROUPS)


def test_rank_returns_best_classes_first():
    scores = np.array([[0.1, 0.6, 0.0, 0.3]])
    classifier = Classifier(MODELS["cnn"], list("abcd"), lambda crops: scores)
    assert classifier.rank(np.zeros((64, 64, 3), np.uint8), n=3) == [(1, 0.6), (3, 0.3), (0, 0.1)]


def test_crop_for_model_cuts_the_box():
    image = np.zeros((200, 100, 3), np.uint8)
    image[50:150, 25:75] = 255
    crop = crop_for_model(image, (0.5, 0.5, 0.4, 0.4))
    assert crop.shape == (64, 64, 3)
    assert crop.min() == 255


def test_is_trained_needs_every_file(tmp_path):
    mlp = MODELS["mlp"]
    (tmp_path / "mlp_scene.keras").touch()
    assert not mlp.is_trained(tmp_path)
    (tmp_path / "mlp_scene.json").write_text(json.dumps({}))
    assert mlp.is_trained(tmp_path)


CROPS = np.random.default_rng(0).integers(0, 256, (12, 64, 64, 3), np.uint8)


def test_load_svm(tmp_path):
    cfg = load_config()
    x = extract_features(CROPS, "hog_color", cfg)
    svm = LinearSVC().fit(x, np.arange(12) % 3)
    bundle = {"model": svm, "names": list("abc"), "feature_set": "hog_color", "config": cfg}
    joblib.dump(bundle, tmp_path / "hog_svm_scene.joblib")
    ranked = load_classifier("hog_svm", tmp_path).rank(CROPS[1], n=3)
    assert ranked[0][0] == svm.predict(x[1:2])[0]


def test_load_cnn(tmp_path):
    model = build_model(3, channels=(4, 8))
    model.save(tmp_path / "cnn_scene.keras")
    (tmp_path / "cnn_scene.json").write_text(json.dumps({"names": list("abc")}))
    classifier = load_classifier("cnn", tmp_path)
    assert classifier.score(CROPS).argmax(axis=1).tolist() == predict(model, CROPS).tolist()
    assert sum(p for _, p in classifier.rank(CROPS[0], n=3)) == pytest.approx(1)
