"""Load a trained classifier and use it on a sign cut out of a photo."""
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from traffic_signs.config import ROOT, load_config
from traffic_signs.data import crop_sign
from traffic_signs.features import extract_features

MODELS_DIR = ROOT / "models"


@dataclass(frozen=True)
class ModelInfo:
    key: str
    label: str
    files: tuple[str, ...]  # everything needed in models/
    train_command: str
    gives_probabilities: bool

    def is_trained(self, models_dir=MODELS_DIR) -> bool:
        return all((Path(models_dir) / name).is_file() for name in self.files)


# Best test score first, so the first trained model is a sensible default.
MODELS = {
    m.key: m
    for m in (
        ModelInfo("cnn", "CNN", ("cnn_scene.keras", "cnn_scene.json"), "python scripts/train_cnn.py", True),
        ModelInfo("hog_svm", "HOG + SVM", ("hog_svm_scene.joblib",), "python scripts/train_hog_svm.py", False),
        ModelInfo("mlp", "HOG + MLP", ("mlp_scene.keras", "mlp_scene.json"), "python scripts/train_mlp.py", True),
    )
}


@dataclass(frozen=True)
class Classifier:
    info: ModelInfo
    names: list[str]
    score: Callable[[np.ndarray], np.ndarray]  # (N, H, W, 3) BGR crops -> (N, classes)

    def rank(self, crop, n=4) -> list[tuple[int, float]]:
        """The n best classes for one crop as (label, score), best first.

        Scores are probabilities only if info.gives_probabilities is true.
        """
        scores = self.score(crop[None])[0]
        return [(int(i), float(scores[i])) for i in np.argsort(-scores)[:n]]


def load_classifier(key, models_dir=MODELS_DIR) -> Classifier:
    """Load a trained model with the feature settings it was trained with."""
    info, models_dir = MODELS[key], Path(models_dir)
    if key == "hog_svm":
        import joblib

        bundle = joblib.load(models_dir / info.files[0])
        svm = bundle["model"]
        return Classifier(
            info, bundle["names"],
            lambda crops: svm.decision_function(extract_features(crops, bundle["feature_set"], bundle["config"])),
        )

    import keras  # slow to import, so only when a Keras model is used

    model = keras.models.load_model(models_dir / info.files[0])
    meta = json.loads((models_dir / info.files[1]).read_text(encoding="utf-8"))

    def score(crops):
        if key == "cnn":
            inputs = np.asarray(crops, np.float32)
        else:
            inputs = extract_features(crops, meta["feature_set"], meta["config"])
        return np.asarray(model(inputs, training=False))

    return Classifier(info, meta["names"], score)


def crop_for_model(image, box) -> np.ndarray:
    """Cut a (centre x, centre y, width, height) box out of a BGR photo, exactly as for training."""
    return crop_sign(image, box, **load_config()["crop"])
