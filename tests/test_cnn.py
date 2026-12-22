import numpy as np
import pytest

pytest.importorskip("tensorflow")
import keras

from traffic_signs.cnn import build_model, predict

AUGMENT = {"rotate_degrees": 10, "scale": [0.9, 1.1], "translate": 0.1, "brightness": 0.3, "contrast": 0.3}
CROPS = np.random.default_rng(0).integers(0, 256, (5, 64, 64, 3), dtype=np.uint8)


def test_model_outputs_one_probability_per_class():
    model = build_model(42, augment=AUGMENT)
    out = model(CROPS.astype(np.float32), training=False).numpy()
    assert out.shape == (5, 42)
    np.testing.assert_allclose(out.sum(axis=1), 1, rtol=1e-5)


def test_augmentation_only_acts_during_training():
    model = build_model(3, channels=[8], augment=AUGMENT)
    x = CROPS.astype(np.float32)
    np.testing.assert_allclose(model(x, training=False), model(x, training=False))
    augmented = model.layers[0](x, training=True)  # first augmentation layer
    assert not np.allclose(augmented, x)


def test_saved_model_predicts_the_same(tmp_path):
    model = build_model(7, channels=[8, 16], augment=AUGMENT)
    model.get_layer("normalize").adapt(CROPS.astype(np.float32))
    model.save(tmp_path / "m.keras")
    loaded = keras.models.load_model(tmp_path / "m.keras")
    np.testing.assert_array_equal(predict(loaded, CROPS), predict(model, CROPS))
