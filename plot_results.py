
import csv
from pathlib import Path

import matplotlib.pyplot as plt


PROJECT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_DIR / "results"
OUTPUT_DIR = RESULTS_DIR / "local_training_plots"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAMES = [
    "baseline",
    "dropout",
    "augmentation",
    "batchnorm",
    "learning_rate",
]

METRICS = [
    ("train_accuracy", "Training Accuracy", "Accuracy (%)"),
    ("val_accuracy", "Validation Accuracy", "Accuracy (%)"),
    ("train_loss", "Training Loss", "Loss"),
    ("val_loss", "Validation Loss", "Loss"),
]

REQUIRED_COLUMNS = [
    "epoch",
    "train_loss",
    "train_accuracy",
    "val_loss",
    "val_accuracy",
]

histories = {}

# Load training histories from the local experiment CSV files.
for model_name in MODEL_NAMES:
    csv_path = RESULTS_DIR / f"{model_name}_history.csv"

    if not csv_path.is_file():
        raise FileNotFoundError(
            f"Training history not found: {csv_path}"
        )

    # utf-8-sig handles CSV files containing a UTF-8 BOM.
    with open(
        csv_path,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:
        reader = csv.DictReader(line for line in file if line.strip())

        if reader.fieldnames is None:
            raise ValueError(
                f"CSV header is missing: {csv_path}"
            )

        # Remove unwanted spaces from column names.
        reader.fieldnames = [
            name.strip().lstrip("\ufeff").strip()
            for name in reader.fieldnames
        ]

        missing_columns = [
            name
            for name in REQUIRED_COLUMNS
            if name not in reader.fieldnames
        ]

        if missing_columns:
            raise ValueError(
                f"Missing columns in {csv_path.name}: "
                f"{missing_columns}. "
                f"Found: {reader.fieldnames}"
            )

        rows = list(reader)

    if not rows:
        raise ValueError(
            f"No training history found: {csv_path}"
        )

    histories[model_name] = rows
    print(f"Loaded: {model_name} ({len(rows)} epochs)")

# Create one comparison graph for each metric.
for metric, title, ylabel in METRICS:
    fig, ax = plt.subplots(figsize=(10, 6))

    for model_name in MODEL_NAMES:
        rows = histories[model_name]

        epochs = [
            int(row["epoch"])
            for row in rows
        ]

        values = [
            float(row[metric])
            for row in rows
        ]

        label = model_name.replace("_", " ").title()

        ax.plot(
            epochs,
            values,
            marker="o",
            linewidth=2,
            label=label,
        )

    ax.set_title(f"FER2013 - {title}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.set_xticks(range(1, 11))
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()

    output_path = (
        OUTPUT_DIR / f"{metric}_comparison.png"
    )

    fig.savefig(output_path, dpi=150)
    plt.close(fig)

    print(f"Saved: {output_path}")

print("\nAll four training comparison graphs created!")
