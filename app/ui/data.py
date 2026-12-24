"""Cached loading of photos, models and test reports for the app."""
import base64
import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

from traffic_signs.catalog import BY_KEY, SIGNS
from traffic_signs.config import ROOT
from traffic_signs.predictor import MODELS, load_classifier

ASSETS = Path(__file__).resolve().parents[1] / "assets"
REPORTS = ROOT / "reports"
MAX_SIDE = 1600  # larger photos are shrunk: plenty for a 64 x 64 crop


@dataclass(frozen=True)
class Photo:
    id: str
    image: np.ndarray  # BGR
    src: str  # data URL for the browser


def sign_picture(sign) -> str:
    return str(ASSETS / "signs" / f"{sign.label}.png")


def _data_url(raw, mime) -> str:
    return f"data:{mime};base64,{base64.b64encode(raw).decode()}"


@st.cache_data
def sign_thumbnails() -> dict[str, str]:
    """Class name -> small picture as a data URL, for tables."""
    thumbnails = {}
    for sign in SIGNS:
        buffer = io.BytesIO()
        Image.open(sign_picture(sign)).resize((72, 72), Image.Resampling.LANCZOS).save(buffer, "PNG")
        thumbnails[sign.key] = _data_url(buffer.getvalue(), "image/png")
    return thumbnails


@st.cache_data
def load_samples() -> list[dict]:
    return json.loads((ASSETS / "samples.json").read_text(encoding="utf-8"))


@st.cache_data(max_entries=20, show_spinner=False)
def read_photo(raw: bytes) -> Photo | None:
    """Decode an image file the right way up, or return None if it is not a readable image."""
    try:
        with Image.open(io.BytesIO(raw)) as file:
            image = ImageOps.exif_transpose(file).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        return None
    image.thumbnail((MAX_SIDE, MAX_SIDE))
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=88)
    return Photo(
        id=hashlib.sha256(raw).hexdigest()[:16],
        image=cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR),
        src=_data_url(buffer.getvalue(), "image/jpeg"),
    )


@st.cache_resource(show_spinner="Loading the model")
def get_classifier(key):
    return load_classifier(key)


@st.cache_data
def load_reports() -> dict[str, dict]:
    """Model key -> its test report on the scene split, for the models that have one."""
    paths = {key: REPORTS / f"{key}_scene_test.json" for key in MODELS}
    return {key: json.loads(p.read_text(encoding="utf-8")) for key, p in paths.items() if p.is_file()}


@st.cache_data
def validation_accuracy() -> dict[str, float]:
    """Model key -> validation accuracy of the version that was kept (best macro F1)."""
    scores = {}
    for key in MODELS:
        path = REPORTS / f"{key}_scene_validation.csv"
        if path.is_file():
            table = pd.read_csv(path)
            scores[key] = float(table.loc[table["macro_f1" if key == "hog_svm" else "val_macro_f1"].idxmax()]
                                ["accuracy" if key == "hog_svm" else "val_accuracy"])
    return scores


def f1_by_sign(reports) -> pd.DataFrame:
    """One row per sign, one column of F1 scores per model."""
    table = pd.DataFrame(
        {MODELS[key].label: {name: report["per_class"][name]["f1-score"] for name in BY_KEY}
         for key, report in reports.items()}
    )
    table.insert(0, "Sign", [BY_KEY[name].name for name in table.index])
    return table
