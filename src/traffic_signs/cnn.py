"""A small convolutional neural network for sign crops, written with TensorFlow / Keras."""
import keras
import numpy as np
from keras import layers

from traffic_signs.evaluate import summary


def build_model(n_classes, size=64, channels=(32, 64, 128), dropout=0.3, augment=None):
    """Augmentation, normalisation, conv blocks, then global pooling and a softmax classifier.

    Takes raw 0-255 crops. Augmentation layers only act during training (model.fit), so the
    saved model can be used on plain crops. Call model.get_layer("normalize").adapt(train_crops)
    before training.
    """
    model = keras.Sequential([keras.Input((size, size, 3))], name="sign_cnn")
    if augment:
        # No horizontal flips: they would turn "turn left" signs into "turn right" ones.
        model.add(layers.RandomRotation(augment["rotate_degrees"] / 360, fill_mode="nearest"))
        zoom = (1 - augment["scale"][1], 1 - augment["scale"][0])  # zoom in (<0) or out (>0)
        model.add(layers.RandomZoom(zoom, fill_mode="nearest"))
        model.add(layers.RandomTranslation(augment["translate"], augment["translate"], fill_mode="nearest"))
        model.add(layers.RandomBrightness(augment["brightness"], value_range=(0, 255)))
        model.add(layers.RandomContrast(augment["contrast"]))
    model.add(layers.Normalization(name="normalize"))  # per-channel mean and std, learnt by adapt()

    for c in channels:  # each block halves the image size
        for _ in range(2):
            model.add(layers.Conv2D(c, 3, padding="same", use_bias=False))
            model.add(layers.BatchNormalization())
            model.add(layers.ReLU())
        model.add(layers.MaxPooling2D())
    model.add(layers.GlobalAveragePooling2D())
    model.add(layers.Dropout(dropout))
    model.add(layers.Dense(n_classes, activation="softmax"))
    return model


def predict(model, crops, batch_size=512):
    """Class ids for (N, H, W, 3) uint8 crops."""
    return model.predict(np.asarray(crops, np.float32), batch_size=batch_size, verbose=0).argmax(axis=1)


class ValidationScores(keras.callbacks.Callback):
    """Adds val_accuracy and val_macro_f1 to the logs after every epoch.

    Keras has no built-in macro F1, which the HOG + SVM model is also selected on.
    """

    def __init__(self, crops, labels):
        super().__init__()
        self.crops, self.labels = crops, labels

    def on_epoch_end(self, epoch, logs=None):
        scores = summary(self.labels, predict(self.model, self.crops))
        logs["val_accuracy"], logs["val_macro_f1"] = scores["accuracy"], scores["macro_f1"]
