
# FER2013 Facial Expression Recognition

## PUSL3123 - Assessment 2

This project implements facial expression recognition using
Convolutional Neural Networks (CNNs), PyTorch, and OpenCV.

The application classifies seven visible facial expression
categories and supports real-time webcam predictions.

## Technologies

- Python
- PyTorch and Torchvision
- NumPy
- Matplotlib
- Scikit-learn
- OpenCV
- Visual Studio Code
- Git and GitHub

## Dataset

FER2013 contains 48x48 grayscale facial images.

Classes:
- Angry
- Disgust
- Fear
- Happy
- Neutral
- Sad
- Surprise

### Dataset Split

| Dataset | Images |
|---|---:|
| Training | 25,838 |
| Validation | 2,871 |
| Testing | 7,178 |

The original test dataset remained separate from training
and model selection.

The dataset is not included in this repository.

Expected local dataset structure:

    data/train/train/<class>/
    data/test/test/<class>/

## CNN Experiments

Five model configurations were trained for 10 epochs each:

1. Baseline CNN
2. Dropout CNN
3. Data Augmentation CNN
4. Batch Normalization CNN
5. Learning Rate Experiment

## Model Comparison

| Model | Saved Epoch | Validation Accuracy |
|---|---:|---:|
| Baseline CNN | 9 | 55.28% |
| Augmentation CNN | 9 | 54.55% |
| Dropout CNN | 10 | 53.95% |
| BatchNorm CNN | 9 | 53.64% |
| Learning Rate CNN | 9 | 49.53% |

Checkpoints were saved using the lowest validation loss.

The Baseline CNN achieved the highest validation accuracy
among the saved checkpoints and was selected as the final model.

## Final Test Results

Selected Model: Baseline CNN

| Metric | Result |
|---|---:|
| Validation Accuracy | 55.28% |
| Test Accuracy | 55.89% |
| Macro Precision | 55.33% |
| Macro Recall | 52.13% |
| Test Images | 7,178 |

Final evaluation files are available in:

    results/local_final_test/

## Installation

From the project root on Windows:

    py -m pip install -r requirements.txt

## Training and Experiments

Train the baseline model:

    py src/training.py --epochs 10

Run improvement experiments:

    py run_experiments.py --experiment dropout --epochs 10
    py run_experiments.py --experiment augmentation --epochs 10
    py run_experiments.py --experiment batchnorm --epochs 10
    py run_experiments.py --experiment learning_rate --epochs 10

Compare models:

    py compare_models.py

Evaluate the final model:

    py evaluate_model.py

Training and evaluation require the FER2013 dataset
in the expected local folders.

## Training Graphs

The training and validation comparison graphs are stored in:

    results/local_training_plots/

The graphs compare all five configurations across 10 epochs.

## Real-Time Webcam Application

The webcam application uses the locally trained
Baseline CNN model.

Run from the project root:

    py webcam/webcam_app.py

Press Q to close the webcam window.

The application displays a detected face, predicted
facial expression, and confidence score.

The webcam application was tested successfully.

Predictions describe visible facial expressions and
do not establish a person's actual emotional state.

## Project Structure

    src/
        dataset.py
        models.py
        training.py

    results/
        baseline_history.csv
        dropout_history.csv
        augmentation_history.csv
        batchnorm_history.csv
        learning_rate_history.csv
        model_comparison.csv
        local_final_test/
        local_training_plots/

    webcam/
        webcam_app.py
        selected_best_model.pt
        model_config.json
        README.md
        README.txt

    docs/
        RUNS_AND_RESULTS.md
        SUBMISSION_AND_DEMO.md

    run_experiments.py
    compare_models.py
    evaluate_model.py
    plot_results.py
    requirements.txt
    README.md

## Reproducibility and Backups

The dataset and local training checkpoints are
excluded from GitHub.

The selected webcam model is included in the
webcam folder.

Training checkpoints are backed up separately
in Google Drive.

The baseline training history was reconstructed
from recorded terminal output.

The previous November 2026 Google Colab experiment
is archived separately and is not included in the
current evaluation results.

## Project Status

- Dataset preprocessing: Completed
- Baseline CNN training: Completed
- Four improvement experiments: Completed
- Model comparison: Completed
- Final test evaluation: Completed
- Training graphs: Completed
- Real-time webcam application: Tested successfully
- Source code: Version-controlled with GitHub

The implementation was developed and tested locally
using Windows, Visual Studio Code, and PyTorch.
