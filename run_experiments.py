
import argparse
import csv
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms

from src.dataset import get_data_loaders
from src.models import BaselineCNN, DropoutCNN, BatchNormCNN


PROJECT_DIR = Path(__file__).resolve().parent
CHECKPOINT_DIR = PROJECT_DIR / "checkpoints"
RESULTS_DIR = PROJECT_DIR / "results"


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for batch_number, (images, labels) in enumerate(loader, 1):
        images = images.to(device)
        labels = labels.to(device)

        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(training):
            outputs = model(images)
            loss = criterion(outputs, labels)

            if training:
                loss.backward()
                optimizer.step()

        predictions = outputs.argmax(dim=1)

        total_loss += loss.item() * images.size(0)
        total_correct += (predictions == labels).sum().item()
        total_samples += labels.size(0)

        if training and batch_number % 100 == 0:
            print(
                f"  Training batch {batch_number}/{len(loader)}",
                flush=True
            )

    return (
        total_loss / total_samples,
        100 * total_correct / total_samples
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--experiment",
        required=True,
        choices=[
            "dropout",
            "augmentation",
            "batchnorm",
            "learning_rate"
        ]
    )

    parser.add_argument("--epochs", type=int, default=10)

    args = parser.parse_args()

    if args.epochs < 1:
        raise ValueError("Epochs must be at least 1.")

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    name = args.experiment

    train_loader, val_loader, _, class_names = get_data_loaders(
        data_root=PROJECT_DIR / "data",
        batch_size=64
    )

    if name == "augmentation":
        train_loader.dataset.dataset.transform = transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(10),
            transforms.Resize((48, 48)),
            transforms.Grayscale(num_output_channels=1),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])

    if name == "dropout":
        model = DropoutCNN(
            num_classes=len(class_names),
            dropout_rate=0.5
        )
    elif name == "batchnorm":
        model = BatchNormCNN(num_classes=len(class_names))
    else:
        model = BaselineCNN(num_classes=len(class_names))

    learning_rate = (
        0.0003 if name == "learning_rate" else 0.001
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate
    )

    save_dir = CHECKPOINT_DIR / name
    save_dir.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Experiment:", name)
    print("Device:", device)
    print("Learning Rate:", learning_rate)
    print("Training images:", len(train_loader.dataset))
    print("Validation images:", len(val_loader.dataset))

    best_val_loss = float("inf")
    history = []

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(
            model, train_loader, criterion, device, optimizer
        )

        val_loss, val_acc = run_epoch(
            model, val_loader, criterion, device
        )

        print(
            f"Epoch {epoch}/{args.epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.2f}% | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.2f}%",
            flush=True
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "val_loss": val_loss,
            "val_accuracy": val_acc
        })

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "class_names": class_names,
            "val_loss": val_loss,
            "val_accuracy": val_acc
        }

        if val_loss < best_val_loss:
            best_val_loss = val_loss

            torch.save(
                checkpoint,
                save_dir / f"{name}_best.pt"
            )

            print("  Best model saved!", flush=True)

        checkpoint["optimizer_state_dict"] = (
            optimizer.state_dict()
        )

        torch.save(
            checkpoint,
            save_dir / f"{name}_latest.pt"
        )

        with open(
            RESULTS_DIR / f"{name}_history.csv",
            "w",
            newline="",
            encoding="utf-8"
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=[
                    "epoch",
                    "train_loss",
                    "train_accuracy",
                    "val_loss",
                    "val_accuracy"
                ]
            )

            writer.writeheader()
            writer.writerows(history)

    print("Experiment completed!")
    print("Checkpoints:", save_dir)
    print("Results:", RESULTS_DIR / f"{name}_history.csv")


if __name__ == "__main__":
    main()
