
# FER2013 Training and Evaluation Results

## Project Overview

This project implements facial expression recognition using PyTorch,
Python, VS Code, and the FER2013 dataset.

All results documented below are from the new local Windows/VS Code
training run conducted in December 2026.

The earlier November 2026 Google Colab experiment is archived
separately in Google Drive and is not part of this project's results.

## Dataset

- Training images: 25,838
- Validation images: 2,871
- Test images: 7,178
- Image format: 48x48 grayscale
- Number of expression classes: 7
- Training epochs: 10 per experiment

The original test dataset was kept separate during training
and model selection.

## Model Comparison

The validation results below correspond to each model's saved
best checkpoint, selected using the lowest validation loss.

| Model | Best Epoch | Validation Accuracy |
|---|---:|---:|
| Baseline CNN | 9 | 55.28% |
| Augmentation CNN | 9 | 54.55% |
| Dropout CNN | 10 | 53.95% |
| BatchNorm CNN | 9 | 53.64% |
| Learning Rate CNN | 9 | 49.53% |

The Baseline CNN was selected as the final model because it
achieved the highest validation accuracy among the saved
best checkpoints.

Comparison file: `results/model_comparison.csv`

## Final Test Evaluation

Selected model: Baseline CNN

- Best validation accuracy: 55.28%
- Test images: 7,178
- Final test accuracy: 55.89%
- Macro precision: 55.33%
- Macro recall: 52.13%

Evaluation files:

- `evaluate_model.py`
- `results/local_final_test/metrics.json`
- `results/local_final_test/classification_report.txt`
- `results/local_final_test/confusion_matrix.png`

## Training History

The training histories are stored in:

- `results/baseline_history.csv`
- `results/dropout_history.csv`
- `results/augmentation_history.csv`
- `results/batchnorm_history.csv`
- `results/learning_rate_history.csv`

The baseline history CSV was reconstructed from the saved
terminal training output. The other histories were generated
by the experiment script.

## Real-Time Webcam Application

The application is located in `webcam/`.

The webcam application was tested successfully using the new
locally trained Baseline CNN checkpoint.

Run the application from the project root:

    py webcam/webcam_app.py

Press Q to close the webcam window.

## Reproducibility

Install dependencies:

    py -m pip install -r requirements.txt

The dataset is excluded from GitHub.

Expected dataset paths:

- `data/train/train/<class>/`
- `data/test/test/<class>/`

Local training checkpoints are excluded from GitHub.
Their backup is stored separately in Google Drive.

The selected trained model used by the webcam application
is included in `webcam/selected_best_model.pt`.

## Archived Previous Experiment

The November 2026 Google Colab experiment is preserved
separately as `FER2013_Old_Colab_Backup.zip` in Google Drive.

Its results must not be mixed with the December 2026
local training and evaluation results.
