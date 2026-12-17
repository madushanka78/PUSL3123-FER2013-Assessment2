
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn


class BaselineCNN(nn.Module):
    def __init__(self, num_classes=7):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.AdaptiveAvgPool2d((6, 6))
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 6 * 6, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "selected_best_model.pt"
CONFIG_PATH = BASE_DIR / "model_config.json"

with open(CONFIG_PATH, "r", encoding="utf-8") as file:
    config = json.load(file)

class_names = config["classes"]
image_height, image_width = config["image_size"]

mean = config["normalization_mean"][0]
std = config["normalization_std"][0]

device = torch.device("cpu")

model = BaselineCNN(
    num_classes=len(class_names)
).to(device)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=True
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

print("CNN Model Loaded Successfully!")
print("Classes:", class_names)

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

if face_cascade.empty():
    raise RuntimeError("Face detector could not be loaded.")

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    raise RuntimeError("Webcam could not be opened.")

print("Webcam Started Successfully!")
print("Press Q to quit.")

try:
    while True:
        success, frame = camera.read()

        if not success:
            print("Failed to read camera frame.")
            break

        frame = cv2.flip(frame, 1)

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(40, 40)
        )

        for (x, y, w, h) in faces:
            face = gray[y:y+h, x:x+w]

            face = cv2.resize(
                face,
                (image_width, image_height)
            )

            face = face.astype(np.float32) / 255.0
            face = (face - mean) / std

            face_tensor = torch.from_numpy(
                face
            ).unsqueeze(0).unsqueeze(0)

            with torch.no_grad():
                output = model(face_tensor)

                probabilities = torch.softmax(
                    output, dim=1
                )

                confidence, predicted = torch.max(
                    probabilities, dim=1
                )

            expression = class_names[predicted.item()]
            confidence_value = confidence.item() * 100

            label = f"{expression}: {confidence_value:.1f}%"

            cv2.rectangle(
                frame,
                (x, y),
                (x+w, y+h),
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                label,
                (x, max(y-10, 25)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

        cv2.imshow(
            "FER2013 Facial Expression Recognition",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    camera.release()
    cv2.destroyAllWindows()
