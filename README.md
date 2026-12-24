# Cambodia Traffic Sign Detection & Classification

Intro to ML — Final Project.

**Dataset:** [Cambodia Traffic Sign Detection & Classification](https://www.kaggle.com/datasets/chrensophearith/cambodia-traffic-sign-detection-and-classification)
by chrensophearith (CC BY-SA 4.0, ~3 GB, 42 classes, YOLO-format labels, train/val/test splits).

## Status

- [x] Sign **classification** baseline: HOG + colour histogram + linear SVM
- [x] Sign **classification** with a small CNN (TensorFlow / Keras)
- [x] Sign **classification** with an MLP on the same HOG + colour features
- [x] **Web app** to try the models on a photo (Streamlit)
- [ ] Sign **detection** (finding signs in a full photo)

## Results

Classifying signs cropped with the ground-truth boxes, with HOG + colour and C = 0.1:

| Split | Test crops | Accuracy | Macro F1 |
|---|---|---|---|
| **Scene split (main result)** | 4,228 | **96.3%** | **0.963** |
| Official split | 3,204 | 98.0% | 0.980 |

**All three models** on the same scene-split test crops:

| Model | Val accuracy | Test accuracy | Test macro F1 | Training (CPU) |
|---|---|---|---|---|
| HOG + colour + SVM | 96.1% | 96.3% | 0.963 | about 25 min |
| HOG + colour + MLP | 96.3% | 95.6% | 0.956 | about 2 min (best epoch 14 of 22) |
| CNN (15-epoch run) | 96.4% | 95.6% | 0.955 | about 50 min (best epoch 14 of 15) |

The CNN was retrained with `--epochs 15` to save time (the cosine schedule is shortened to match), so it is
slightly below the SVM here. An earlier 30-epoch run reached 97.1% test accuracy (0.970 macro F1).
The weakest classes of the 15-epoch CNN are the speed limits (SpeedLimit90 F1 0.67, SpeedLimit30 0.79,
SpeedLimit40 0.84) and NoUTurn (0.86).

The MLP uses exactly the SVM's features, so it tests whether a non-linear classifier helps. It does not:
over 5 random seeds its test accuracy is 95.6% to 96.3% (mean 95.8%), no better than the linear SVM. The gaps between
all three models are small, and the SVM and CNN were each trained once.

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

Needs Python 3.11 to 3.14 (TensorFlow has no Python 3.15 build yet).

```bash
py -3.14 -m venv .venv          # Linux/macOS: python3.14 -m venv .venv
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

### CNN

The CNN uses the same crops and splits (steps 1-3), with settings in `configs/cnn.yaml`.
It trains with random rotation, scaling, shifts and lighting changes, but no mirroring, which
would turn left-turn signs into right-turn ones. The epoch with the best validation macro F1 is kept.

```bash
python scripts/train_cnn.py          # 4b. train            -> models/cnn_scene.keras, training curves
python scripts/evaluate_cnn.py       # 5b. final test score -> reports/cnn_scene_test.json
```

### MLP

The MLP uses the SVM's HOG + colour features (1,956 numbers per crop), with settings in `configs/mlp.yaml`:
two hidden layers of 256 and 128 neurons with ReLU and dropout, then a softmax over the 42 classes.

```bash
python scripts/train_mlp.py          # 4c. train            -> models/mlp_scene.keras, training curves
python scripts/evaluate_mlp.py       # 5c. final test score -> reports/mlp_scene_test.json
```

The CNN and MLP scripts all take `--split official`. The CNN's augmentation and normalisation are layers inside the Keras model,
so its saved `.keras` file takes raw crops. TensorFlow uses an NVIDIA GPU only on Linux or WSL2;
on native Windows it trains on the CPU, which is slower but works.

Settings are in `configs/hog_svm.yaml`. To reproduce the official-split row:

```bash
python scripts/train_hog_svm.py --split official --features hog_color --C 0.1
python scripts/evaluate_hog_svm.py --split official
```

Run the tests with `pytest`.

## Web app

```bash
streamlit run app/streamlit_app.py   # opens http://localhost:8501
```

- **Recognise a sign:** pick a sample, upload a photo or use the camera, then fit the box around one sign.
- **Test results:** the three models' scores, their hardest signs and most common mistakes, read from `reports/`.
- **The 42 signs:** every class with its picture and meaning.

The first page needs at least one trained model in `models/` (the MLP trains in about 2 minutes). If there are
several, you can switch between them. The box is drawn by hand because the project does not detect signs yet.

Colours and fonts are set in `.streamlit/config.toml`. The pictures in `app/assets/` come from the dataset;
`python scripts/make_app_assets.py` rebuilds them.

## Project structure

```
app/                 web app (Streamlit)
configs/             settings for the pipeline
data/raw/            original dataset (git-ignored)
data/processed/      crops and splits (git-ignored)
docs/                workflow guide and diagrams
models/              trained models (git-ignored)
reports/             metrics and figures
scripts/             one script per workflow step
src/traffic_signs/   reusable code: data, split, features, cnn, mlp, evaluate, predictor
tests/               unit tests
```
