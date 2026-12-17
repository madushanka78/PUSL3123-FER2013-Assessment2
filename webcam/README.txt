
FER2013 Facial Expression Recognition
Assessment 2 - Real-Time Webcam Application

PROJECT INFORMATION
Training Environment: Windows / VS Code / PyTorch
Dataset: FER2013
Selected Model: Baseline CNN
Best Checkpoint: Epoch 9

PROJECT FILES
webcam_app.py
selected_best_model.pt
model_config.json

REQUIREMENTS
Windows computer
Python
Working webcam

INSTALLATION
Open a terminal in the main project folder.

Install dependencies:
py -m pip install -r requirements.txt

START APPLICATION
From the main project folder, run:
py webcam/webcam_app.py

Press Q to close the webcam window.

MODEL INFORMATION
Architecture: Baseline CNN
Input: 48x48 grayscale image
Classes: Angry, Disgust, Fear, Happy,
Neutral, Sad, Surprise

VALIDATION AND TEST RESULTS
Validation Accuracy: 55.28%
Final Test Accuracy: 55.89%
Macro Precision: 55.33%
Macro Recall: 52.13%
Test Images: 7,178

APPLICATION DETAILS
The application detects faces using OpenCV
and predicts facial expressions using PyTorch.

The webcam application has been tested successfully
using the locally trained Baseline CNN model.

IMPORTANT NOTES
The predictions represent visible facial expressions,
not a definitive measurement of emotional state.

The previous November 2026 Google Colab experiment
is archived separately in Google Drive.
