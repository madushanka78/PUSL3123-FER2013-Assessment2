import csv
from pathlib import Path
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "ablation_analysis"

MODELS = [
    "baseline",
    "dropout",
    "augmentation",
    "batchnorm",
    "learning_rate"
]


def read_csv_file(path):
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def main():
    comparison = read_csv_file(RESULTS / "model_comparison.csv")
    comparison_by_name = {
        row["model"]: row for row in comparison
    }

    baseline_accuracy = float(
        comparison_by_name["baseline"]["val_accuracy"]
    )

    summary = []

    for model_name in MODELS:
        chosen = comparison_by_name[model_name]
        epoch = int(chosen["best_epoch"])

        history = read_csv_file(
            RESULTS / f"{model_name}_history.csv"
        )

        row = next(
            item for item in history
            if int(item["epoch"]) == epoch
        )

        train_accuracy = float(row["train_accuracy"])
        val_accuracy = float(chosen["val_accuracy"])
        val_loss = float(chosen["val_loss"])

        if abs(float(row["val_accuracy"]) - val_accuracy) > 0.05:
            raise ValueError(
                f"Validation accuracy mismatch: {model_name}"
            )

        gap = train_accuracy - val_accuracy
        difference = val_accuracy - baseline_accuracy

        summary.append({
            "model": model_name,
            "saved_epoch": epoch,
            "train_accuracy_pct": round(train_accuracy, 2),
            "val_accuracy_pct": round(val_accuracy, 2),
            "val_loss": round(val_loss, 4),
            "generalisation_gap_pp": round(gap, 2),
            "accuracy_difference_pp": round(difference, 2)
        })

    OUTPUT.mkdir(parents=True, exist_ok=True)

    # Save CSV summary
    with (OUTPUT / "experiment_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=list(summary[0].keys())
        )
        writer.writeheader()
        writer.writerows(summary)

    names = [
        row["model"].replace("_", " ").title()
        for row in summary
    ]

    accuracies = [
        row["val_accuracy_pct"] for row in summary
    ]

    gaps = [
        row["generalisation_gap_pp"] for row in summary
    ]

    colors = [
        "#16a34a" if row["model"] == "baseline"
        else "#3b82f6"
        for row in summary
    ]

    # Graph 1 - Validation Accuracy
    fig, ax = plt.subplots(figsize=(10, 6))

    bars = ax.bar(
        names, accuracies,
        color=colors, edgecolor="black"
    )

    ax.bar_label(bars, fmt="%.2f%%", padding=3)
    ax.set_ylim(0, max(accuracies) + 10)
    ax.set_ylabel("Validation Accuracy (%)")
    ax.set_title("FER2013: Best Checkpoint Validation Accuracy")
    ax.set_axisbelow(True)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.tick_params(axis="x", labelrotation=15)

    fig.tight_layout()
    fig.savefig(
        OUTPUT / "best_validation_accuracy.png",
        dpi=300
    )
    plt.close(fig)

    # Graph 2 - Generalisation Gap
    fig, ax = plt.subplots(figsize=(10, 6))

    bars = ax.bar(
        names, gaps,
        color=colors, edgecolor="black"
    )

    ax.bar_label(bars, fmt="%.2f", padding=3)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.margins(y=0.2)
    ax.set_ylabel("Generalisation Gap (percentage points)")
    ax.set_title("FER2013: Training vs Validation Accuracy Gap")
    ax.set_axisbelow(True)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.tick_params(axis="x", labelrotation=15)

    fig.tight_layout()
    fig.savefig(
        OUTPUT / "generalisation_gap.png",
        dpi=300
    )
    plt.close(fig)

    # Display results
    print("\nFER2013 Ablation Study Results")
    print("-" * 60)

    for row in summary:
        print(
            f"{row['model']:15s} "
            f"Epoch: {row['saved_epoch']} "
            f"Val: {row['val_accuracy_pct']:.2f}% "
            f"Gap: {row['generalisation_gap_pp']:+.2f} pp "
            f"Difference: {row['accuracy_difference_pp']:+.2f} pp"
        )

    print(f"\nSaved 3 files to: {OUTPUT}")
    print("Analysis completed successfully!")
    print("Compare dropout and augmentation gaps cautiously.")


if __name__ == "__main__":
    main()