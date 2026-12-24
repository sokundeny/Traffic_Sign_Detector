# Workflow

How the project goes from raw photos to a tested sign classifier.

![Project workflow](diagrams/1_workflow.png)

## Steps

| # | Command | Reads | Writes | Time* |
|---|---|---|---|---|
| 1 | `python scripts/download_data.py` | Kaggle | `data/raw/` | depends on your internet |
| 2 | `python scripts/prepare_crops.py` | `data/raw/` | `crops.npy`, `thumbs.npy`, `crops.csv` | about 20 min |
| 3 | `python scripts/make_split.py` | `thumbs.npy`, `crops.csv` | `splits.csv` | under 1 min |
| 4 | `python scripts/train_hog_svm.py` | `crops.npy`, `splits.csv` | `models/`, validation scores in `reports/` | about 25 min |
| 5 | `python scripts/evaluate_hog_svm.py` | model, `crops.npy`, `splits.csv` | test scores and confusion matrix in `reports/` | under 1 min |
| 4b | `python scripts/train_cnn.py` | `crops.npy`, `splits.csv` | `models/cnn_*.keras`, validation scores and training curves in `reports/` | depends on CPU/GPU |
| 5b | `python scripts/evaluate_cnn.py` | model, `crops.npy`, `splits.csv` | test scores and confusion matrix in `reports/` | under 1 min |
| 4c | `python scripts/train_mlp.py` | `crops.npy`, `splits.csv` | `models/mlp_*.keras`, validation scores and training curves in `reports/` | about 2 min |
| 5c | `python scripts/evaluate_mlp.py` | model, `crops.npy`, `splits.csv` | test scores and confusion matrix in `reports/` | under 1 min |

*Rough times on an 8 GB laptop. Files without a folder are in `data/processed/`.

Steps 4b and 5b are the CNN, an alternative to steps 4 and 5; its settings are in `configs/cnn.yaml`.
Steps 4c and 5c are the MLP, with settings in `configs/mlp.yaml`.

**When to rerun:** after changing `configs/hog_svm.yaml`, start again from the step that uses the setting:
`crop` from step 2, `split` from step 3, and `hog`, `color` or `train` from step 4.

**Test set rule:** make every choice on the validation set (step 4). Step 5 is only for the final score.
Tuning on the test score would make the result too optimistic.

## How one sign is recognised

![HOG + SVM pipeline](diagrams/2_hog_svm_pipeline.png)

1. **Photo:** the label gives the sign's position.
2. **Crop:** the sign is cut out with 5% extra space on each side and resized to 64×64.
3. **Features:**
   - **HOG** (1,764 numbers) describes shape. The crop has 8×8 cells of 8×8 pixels, and each cell records
     how strong its edges are in 9 directions. Cells are normalised in overlapping 2×2 blocks, which makes
     HOG less sensitive to lighting: 7 × 7 blocks × 4 cells × 9 directions = 1,764.
   - **Colour** (192 numbers) is a histogram of 12 hues × 4 saturations × 4 brightness levels.
4. **SVM:** a linear SVM gives each of the 42 classes a score.
5. **Prediction:** the class with the highest score wins. Scores are not probabilities.

## How the CNN recognises a sign

The CNN starts from the same 64×64 crop but learns its own features instead of using HOG and colour:

1. **Augmentation (training only):** random rotation (±10°), zoom (±10%), shifts (±10%), brightness and
   contrast, so the network sees more varied signs. No mirroring: it would swap left and right turn signs.
2. **Normalisation:** each colour channel is shifted and scaled using the training crops' mean and std.
3. **Three conv blocks** (32, 64, 128 filters): two 3×3 convolutions with batch norm and ReLU, then 2×2 max
   pooling, which halves the size: 64 → 32 → 16 → 8.
4. **Global average pooling and dropout**, then a dense layer with a softmax over the 42 classes.

It trains with AdamW and a cosine learning-rate decay. After each epoch it is scored on the validation set,
and the epoch with the best macro F1 is kept (the same measure used to pick the SVM's settings).

## How the MLP recognises a sign

The MLP starts from the same 1,956 HOG and colour numbers as the SVM, and replaces only the classifier:

1. **Normalisation:** each feature is shifted and scaled using the training crops' mean and std.
2. **Two hidden layers** (256 and 128 neurons) with ReLU, which allow non-linear class boundaries. Dropout
   (40%) switches off random neurons during training to reduce overfitting.
3. **Output layer:** a softmax over the 42 classes.

It trains with Adam on the cross-entropy loss, and stops when validation macro F1 has not improved for 8 epochs.
The best epoch is kept.

## How the data is split

![Data split](diagrams/3_data_split.png)

The official split puts near-identical video frames in both train and test, so a model can score well by
remembering scenes. The scene split keeps blocks of about 50 neighbouring frames in one set and drops images
that nearly match one in a held-out set. See the README for the effect on the results.

## Which code does what

| Module in `src/traffic_signs/` | Job | Used by |
|---|---|---|
| `config.py` | Load settings and paths | steps 2–5 |
| `data.py` | Read labels, crop signs, read tables | steps 2–5 |
| `split.py` | Build the scene split, find near-duplicates | step 3 |
| `features.py` | HOG and colour features | steps 4, 5, 4c and 5c |
| `cnn.py` | CNN model (Keras) and its validation scores | steps 4b and 5b (scores also 4c and 5c) |
| `mlp.py` | MLP model (Keras) | step 4c |
| `predictor.py` | Load a trained model and use it on one sign | web app |
| `catalog.py` | Readable sign names, groups and meanings | web app |
| `evaluate.py` | Scores, confusion matrix and test report | all training and test steps |

## Updating the diagrams

```bash
python scripts/make_diagrams.py
```

The diagrams use the real data and results, so run this after step 5. Each one is saved as PNG and SVG.
