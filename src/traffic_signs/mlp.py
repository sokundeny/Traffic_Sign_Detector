"""A multi-layer perceptron for HOG + colour features, written with TensorFlow / Keras."""
import keras
from keras import layers


def build_mlp(n_features, n_classes, hidden=(256, 128), dropout=0.4):
    """Normalisation, fully connected hidden layers with ReLU and dropout, then a softmax classifier.

    Call model.get_layer("normalize").adapt(train_features) before training.
    """
    model = keras.Sequential([keras.Input((n_features,))], name="sign_mlp")
    model.add(layers.Normalization(name="normalize"))  # per-feature mean and std, learnt by adapt()
    for units in hidden:
        model.add(layers.Dense(units, activation="relu"))
        model.add(layers.Dropout(dropout))
    model.add(layers.Dense(n_classes, activation="softmax"))
    return model
