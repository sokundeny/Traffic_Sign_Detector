import numpy as np
import pytest

pytest.importorskip("tensorflow")
import keras

from traffic_signs.cnn import predict
from traffic_signs.config import ROOT, load_config
from traffic_signs.mlp import build_mlp

X = np.random.default_rng(0).normal(5, 3, (60, 20)).astype(np.float32)


def test_mlp_outputs_one_probability_per_class():
    out = build_mlp(20, 42)(X, training=False).numpy()
    assert out.shape == (60, 42)
    np.testing.assert_allclose(out.sum(axis=1), 1, rtol=1e-5)


def test_mlp_can_learn_a_non_linear_rule():
    keras.utils.set_random_seed(0)
    x = np.array([[0, 0], [0, 1], [1, 0], [1, 1]] * 50, np.float32)
    y = np.array([0, 1, 1, 0] * 50)  # XOR: no linear classifier gets this right
    model = build_mlp(2, 2, hidden=[16], dropout=0)
    model.get_layer("normalize").adapt(x)
    model.compile(optimizer=keras.optimizers.Adam(0.05), loss="sparse_categorical_crossentropy")
    model.fit(x, y, epochs=20, verbose=0)
    assert (predict(model, x) == y).all()


def test_saved_mlp_predicts_the_same(tmp_path):
    model = build_mlp(20, 7, hidden=[16])
    model.get_layer("normalize").adapt(X)
    model.save(tmp_path / "m.keras")
    loaded = keras.models.load_model(tmp_path / "m.keras")
    np.testing.assert_array_equal(predict(loaded, X), predict(model, X))


def test_mlp_uses_the_same_features_as_the_svm():
    mlp, svm = load_config(ROOT / "configs" / "mlp.yaml"), load_config()
    assert mlp["hog"] == svm["hog"] and mlp["color"] == svm["color"]
