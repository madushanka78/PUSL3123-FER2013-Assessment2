
FER2013 Facial Expression Recognition
Assessment 2 - Webcam Application

PROJECT FILES
webcam_app.py
selected_best_model.pt
model_config.json
requirements.txt

REQUIREMENTS
Windows computer
Python
Working webcam

INSTALLATION
Open a terminal in the project folder.

Run:
py -m pip install -r requirements.txt

START APPLICATION
Run:
py webcam_app.py

Press Q to close the webcam window.

MODEL INFORMATION
Architecture: Baseline CNN
Input: 48x48 grayscale image
Classes: Angry, Disgust, Fear, Happy,
Neutral, Sad, Surprise

Validation Accuracy: 55.31%

The application detects faces using OpenCV
and predicts facial expressions using PyTorch.

Predictions are estimates and may be incorrect.
