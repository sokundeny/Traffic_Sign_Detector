"""Project paths and configuration loading."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "hog_svm.yaml"


def load_config(path=DEFAULT_CONFIG) -> dict:
    """Read a YAML config and turn its paths into absolute ones."""
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    cfg["paths"] = {name: ROOT / p for name, p in cfg["paths"].items()}
    return cfg


def load_class_names(raw_dir) -> list[str]:
    """Class names in label-id order, from the dataset's data.yaml."""
    data = yaml.safe_load((Path(raw_dir) / "data.yaml").read_text(encoding="utf-8"))
    return data["names"]
