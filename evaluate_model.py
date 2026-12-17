
import json
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
)

from src.dataset import get_data_loaders
from src.models import BaselineCNN


PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "checkpoints" / "selected_best_model.pt"
OUTPUT_DIR = PROJECT_DIR / "results" / "local_final_test"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

_, _, test_loader, class_names = get_data_loaders(
    data_root=PROJECT_DIR / "data",
    batch_size=64,
)

checkpoint = torch.load(
    MODEL_PATH,
    map_location="cpu",
    weights_only=True,
)

model = BaselineCNN(num_classes=len(class_names))
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

true_labels = []
predicted_labels = []

with torch.no_grad():
    for images, labels in test_loader:
        outputs = model(images)
        predictions = outputs.argmax(dim=1)

        true_labels.extend(labels.tolist())
        predicted_labels.extend(predictions.tolist())

accuracy = accuracy_score(true_labels, predicted_labels)
precision = precision_score(
    true_labels, predicted_labels,
    average="macro", zero_division=0
)
recall = recall_score(
    true_labels, predicted_labels,
    average="macro", zero_division=0
)

metrics = {
    "model": "baseline",
    "test_images": len(true_labels),
    "test_accuracy": accuracy,
    "macro_precision": precision,
    "macro_recall": recall,
}

with open(OUTPUT_DIR / "metrics.json", "w") as file:
    json.dump(metrics, file, indent=4)

report = classification_report(
    true_labels,
    predicted_labels,
    target_names=class_names,
    digits=4,
    zero_division=0,
)

(OUTPUT_DIR / "classification_report.txt").write_text(
    report, encoding="utf-8"
)

cm = confusion_matrix(true_labels, predicted_labels)

fig, ax = plt.subplots(figsize=(9, 7))
ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names,
).plot(ax=ax, cmap="Blues", xticks_rotation=45)

fig.tight_layout()
fig.savefig(
    OUTPUT_DIR / "confusion_matrix.png",
    dpi=150,
)
plt.close(fig)

print("FINAL TEST COMPLETED")
print(f"Test Images: {len(true_labels)}")
print(f"Test Accuracy: {accuracy * 100:.2f}%")
print(f"Macro Precision: {precision * 100:.2f}%")
print(f"Macro Recall: {recall * 100:.2f}%")
print("Results saved in:", OUTPUT_DIR)
