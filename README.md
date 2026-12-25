# Cambodia Traffic Sign Detection & Classification

Intro to ML, final project. The project classifies Cambodian traffic signs into 42 classes and compares
three models: HOG + colour features with a linear SVM, the same features with an MLP, and a small CNN.

**Scope:** the models classify a sign that has already been cropped from a photo. Finding signs in a full
photo (detection) is not implemented yet.

## Contents

- [Dataset](#dataset)
- [Setup](#setup)
- [How to run](#how-to-run)
- [Notebook](#notebook)
- [Web app](#web-app)
- [Results](#results)
- [Project structure](#project-structure)

## Dataset

[Cambodia Traffic Sign Detection & Classification](https://www.kaggle.com/datasets/chrensophearith/cambodia-traffic-sign-detection-and-classification)
by chrensophearith (CC BY-SA 4.0, about 3 GB, 42 classes, YOLO-format labels, train/val/test splits).

The dataset is not stored in this repository. Download it with:

```bash
python scripts/download_data.py      # -> data/raw/cambodia_traffic_signs/
```

If Kaggle asks you to sign in, create an API token in your Kaggle account settings and follow the
[kagglehub authentication guide](https://github.com/Kaggle/kagglehub#authenticate).

## Setup

You need Git and Python 3.11 to 3.14.

```bash
git clone https://github.com/sokundeny/Traffic_Sign_Detector.git
cd Traffic_Sign_Detector
```

Create and activate a virtual environment:

```bash
# Windows
py -3.14 -m venv .venv
.venv\Scripts\activate

# Linux / macOS
python3.14 -m venv .venv
source .venv/bin/activate
```

Use your installed version in place of 3.14 if it is different. Then install the dependencies:

```bash
pip install -r requirements.txt
```

## How to run

Run the steps in order from the project folder. Times are rough, on an 8 GB laptop CPU.

```bash
python scripts/download_data.py      # 1. download the dataset
python scripts/prepare_crops.py      # 2. cut out 64x64 sign crops   (about 20 min)
python scripts/make_split.py         # 3. build the train/val/test split
```

Then train and evaluate any of the three models:

| Model | Train | Evaluate on the test set | Training time |
|---|---|---|---|
| HOG + colour + SVM | `python scripts/train_hog_svm.py` | `python scripts/evaluate_hog_svm.py` | about 25 min |
| HOG + colour + MLP | `python scripts/train_mlp.py` | `python scripts/evaluate_mlp.py` | about 2 min |
| CNN | `python scripts/train_cnn.py --epochs 15` | `python scripts/evaluate_cnn.py` | about 50 min |

- Trained models are saved to `models/`. They are not included in the repository, so train them first.
- Metrics and figures are saved to `reports/` and replace the ones already there.
- Settings are in `configs/`.
- `--epochs 15` reproduces the CNN setting reported below. The default in `configs/cnn.yaml` is 30.

To reproduce the official-split result of the SVM:

```bash
python scripts/train_hog_svm.py --split official --features hog_color --C 0.1
python scripts/evaluate_hog_svm.py --split official
```

Run the tests with `pytest`.

Each step is explained in [docs/WORKFLOW.md](docs/WORKFLOW.md).

![Project workflow](docs/diagrams/1_workflow.png)

## Notebook

[`notebooks/traffic_sign_classification.ipynb`](notebooks/traffic_sign_classification.ipynb) walks through the
data, the split, the features, the results and example predictions.

```bash
pip install notebook
jupyter notebook notebooks/traffic_sign_classification.ipynb
```

Run steps 1 to 3 first to see the data sections. The example predictions also need at least one trained model.
Cells whose files are missing print a message instead of failing.

## Web app

```bash
streamlit run app/streamlit_app.py   # opens http://localhost:8501
```

- **Recognise a sign:** pick a sample, upload a photo or use the camera, then fit the box around one sign.
- **Test results:** the three models' scores, hardest signs and most common mistakes, read from `reports/`.
- **The 42 signs:** every class with its picture and meaning.

The first page needs at least one trained model in `models/` (the MLP is the quickest to train).
The pictures in `app/assets/` come from the dataset; `python scripts/make_app_assets.py` rebuilds them.

## Results

All three models on the same 4,228 test crops of the scene split:

| Model | Val accuracy | Test accuracy | Test macro F1 |
|---|---|---|---|
| **HOG + colour + SVM** | 96.1% | **96.3%** | **0.963** |
| HOG + colour + MLP | 96.3% | 95.6% | 0.956 |
| CNN (15 epochs) | 96.4% | 95.6% | 0.955 |

The gaps are small and each result above comes from one training run, so they do not show that one model is
clearly better.

The SVM scores 98.0% accuracy (0.980 macro F1) on the official split's 3,204 test crops. We treat the scene
split as the main result, for the reason below.

### Why not use only the official split?

The images are consecutive video frames, and the official split scatters neighbouring frames over train, val
and test. 29.7% of its val/test images have a near-duplicate in train (thumbnail correlation of at least 0.9),
so its scores are too optimistic.

The scene split keeps blocks of about 50 consecutive frames together and drops train images that nearly match
a val/test image. Limitation: the same physical sign can still appear in different blocks, for example when it
was filmed twice, so some optimism may remain.

### Choosing the SVM settings

Features and C were chosen on the scene split's validation set (accuracy):

| Features | C = 0.01 | C = 0.1 | C = 1 |
|---|---|---|---|
| HOG | 94.7% | 94.9% | 94.0% |
| HOG + colour | 95.7% | **96.1%** | 95.5% |

## Project structure

```
app/                 web app (Streamlit)
configs/             settings for the pipeline
data/raw/            original dataset (not in the repository)
data/processed/      crops and splits (not in the repository)
docs/                workflow guide and diagrams
models/              trained models (not in the repository)
notebooks/           walkthrough notebook
reports/             metrics and figures
scripts/             one script per workflow step
src/traffic_signs/   reusable code: data, split, features, models, evaluation
tests/               unit tests
```
