"""The web app, run without a browser and with a stand-in model."""
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from traffic_signs.catalog import BY_KEY, SIGNS  # noqa: E402
from traffic_signs.predictor import MODELS, Classifier  # noqa: E402

APP = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP))


def fake_model(sign_key, confidence, key="cnn"):
    scores = np.full((1, 42), (1 - confidence) / 41)
    scores[0, BY_KEY[sign_key].label] = confidence
    return Classifier(MODELS[key], [s.key for s in SIGNS], lambda crops: scores)


def run(page=None, model=None, trained=True):
    with (
        patch("ui.data.get_classifier", return_value=model or fake_model("CrossRoad", 0.97)),
        patch("traffic_signs.predictor.ModelInfo.is_trained", return_value=trained),
    ):
        app = AppTest.from_file(str(APP / "streamlit_app.py"), default_timeout=30).run()
        if page:
            app.switch_page(f"app_pages/{page}.py").run()
    assert not app.exception
    return app


def texts(app):
    return " ".join(e.value for kind in ("header", "markdown", "caption", "warning") for e in app.get(kind))


def test_recognises_the_sample():
    app = run()
    assert app.header[0].value == "Crossroads"
    assert "Confidence: **97.0%**" in texts(app)
    assert "Matches the photo's label" in texts(app)


def test_says_when_the_model_is_wrong_and_unsure():
    app = run(model=fake_model("Stop", 0.4))
    assert "label in the dataset is **Crossroads**" in texts(app)
    assert "Not sure" in " ".join(str(b.proto) for b in app.main)


def test_svm_scores_are_not_shown_as_percentages():
    app = run(model=fake_model("CrossRoad", 0.9, key="hog_svm"))
    assert "Confidence" not in texts(app)
    assert "not probabilities" in texts(app)


def test_explains_how_to_train_when_there_is_no_model():
    app = run(trained=False)
    assert app.warning
    assert "scripts/train_mlp.py" in app.code[0].value


def test_results_page_shows_the_reports():
    app = run("results")
    assert set(app.dataframe[0].value["Model"]) == {"CNN", "HOG + SVM", "HOG + MLP"}


def test_signs_page_searches():
    app = run("signs")
    assert len(app.caption) == 42
    app.text_input(key="query").set_value("speed limit").run()
    assert "Speed limit 30 km/h" in texts(app)
    assert "No horn" not in texts(app)
