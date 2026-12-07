
import csv
import shutil
from pathlib import Path

import torch


PROJECT_DIR = Path(__file__).resolve().parent
CHECKPOINT_DIR = PROJECT_DIR / "checkpoints"
RESULTS_DIR = PROJECT_DIR / "results"

MODEL_NAMES = [
    "baseline",
    "dropout",
    "augmentation",
    "batchnorm",
    "learning_rate"
]

results = []

for name in MODEL_NAMES:
    model_path = (
        CHECKPOINT_DIR / name / f"{name}_best.pt"
    )

    if not model_path.is_file():
        raise FileNotFoundError(model_path)

    checkpoint = torch.load(
        model_path,
        map_location="cpu",
        weights_only=True
    )

    results.append({
        "model": name,
        "best_epoch": checkpoint["epoch"],
        "val_accuracy": checkpoint["val_accuracy"],
        "val_loss": checkpoint["val_loss"]
    })

results.sort(
    key=lambda row: row["val_accuracy"],
    reverse=True
)

print("\nMODEL COMPARISON")
print("-" * 65)

for row in results:
    print(
        f"{row['model']:15s} | "
        f"Epoch {row['best_epoch']:2d} | "
        f"Accuracy {row['val_accuracy']:.2f}% | "
        f"Loss {row['val_loss']:.4f}"
    )

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

csv_path = RESULTS_DIR / "model_comparison.csv"

with open(
    csv_path, "w", newline="", encoding="utf-8"
) as file:
    writer = csv.DictWriter(
        file,
        fieldnames=[
            "model",
            "best_epoch",
            "val_accuracy",
            "val_loss"
        ]
    )
    writer.writeheader()
    writer.writerows(results)

best = results[0]

source_path = (
    CHECKPOINT_DIR /
    best["model"] /
    f"{best['model']}_best.pt"
)

final_model_path = (
    CHECKPOINT_DIR / "selected_best_model.pt"
)

shutil.copy2(source_path, final_model_path)

print("\nSelected Model:", best["model"])
print("Validation Accuracy:", round(best["val_accuracy"], 2))
print("Comparison CSV:", csv_path)
print("Final Model:", final_model_path)

