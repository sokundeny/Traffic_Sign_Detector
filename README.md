# Cambodia Traffic Sign Detection & Classification

Intro to ML — Final Project.

**Dataset:** [Cambodia Traffic Sign Detection & Classification](https://www.kaggle.com/datasets/chrensophearith/cambodia-traffic-sign-detection-and-classification)
by chrensophearith (CC BY-SA 4.0, ~3 GB, 42 classes, YOLO-format labels, train/val/test splits).

## Status

- [x] Sign **classification** baseline: HOG + colour histogram + linear SVM
- [ ] Sign **detection** (finding signs in a full photo)

## Results

Classifying signs cropped with the ground-truth boxes, with HOG + colour and C = 0.1:

| Split | Test crops | Accuracy | Macro F1 |
|---|---|---|---|
| **Scene split (main result)** | 4,228 | **96.3%** | **0.963** |
| Official split | 3,204 | 98.0% | 0.980 |

Features and C were chosen on the scene split's validation set (accuracy):

| Features | C = 0.01 | C = 0.1 | C = 1 |
|---|---|---|---|
| HOG | 94.7% | 94.9% | 94.0% |
| HOG + colour | 95.7% | **96.1%** | 95.5% |

### Why not just use the official split?

The images are consecutive video frames, and the official split scatters neighbouring frames
over train, val and test. 29.7% of its val/test images have a near-duplicate in train
(thumbnail correlation of at least 0.9), so its scores are too optimistic.

The scene split keeps blocks of 50 consecutive frames together and drops train images that
nearly match a val/test image. Limitation: the same physical sign can still appear in different
blocks, for example when it was filmed twice, so some optimism may remain.

## Setup

Needs Python 3.11 or newer.

```bash
python -m venv .venv
.venv\Scripts\activate        # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Workflow

![Project workflow](docs/diagrams/1_workflow.png)

Each step is explained in [docs/WORKFLOW.md](docs/WORKFLOW.md).

```bash
python scripts/download_data.py      # 1. dataset            -> data/raw/
python scripts/prepare_crops.py      # 2. 64x64 sign crops   -> data/processed/
python scripts/make_split.py         # 3. leakage-aware split -> data/processed/splits.csv
python scripts/train_hog_svm.py      # 4. tune on validation -> models/
python scripts/evaluate_hog_svm.py   # 5. final test score   -> reports/
```

Settings are in `configs/hog_svm.yaml`. To reproduce the official-split row:

```bash
python scripts/train_hog_svm.py --split official --features hog_color --C 0.1
python scripts/evaluate_hog_svm.py --split official
```

Run the tests with `pytest`.

## Project structure

```
configs/             settings for the pipeline
data/raw/            original dataset (git-ignored)
data/processed/      crops and splits (git-ignored)
docs/                workflow guide and diagrams
models/              trained models (git-ignored)
reports/             metrics and figures
scripts/             one script per workflow step
src/traffic_signs/   reusable code: data, split, features, evaluate
tests/               unit tests
```
