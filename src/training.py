
import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from dataset import get_data_loaders
from models import BaselineCNN


PROJECT_DIR = Path(__file__).resolve().parent.parent
SAVE_DIR = PROJECT_DIR / "checkpoints" / "baseline"


def run_epoch(model, loader, criterion, device, optimizer=None):
    is_training = optimizer is not None
    model.train(is_training)

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for batch_number, (images, labels) in enumerate(loader, 1):
        images = images.to(device)
        labels = labels.to(device)

        if is_training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(is_training):
            outputs = model(images)
            loss = criterion(outputs, labels)

            if is_training:
                loss.backward()
                optimizer.step()

        predictions = outputs.argmax(dim=1)

        total_loss += loss.item() * images.size(0)
        total_correct += (predictions == labels).sum().item()
        total_samples += labels.size(0)

        if is_training and batch_number % 100 == 0:
            print(f"  Training batch {batch_number}/{len(loader)}", flush=True)

    average_loss = total_loss / total_samples
    accuracy = 100 * total_correct / total_samples

    return average_loss, accuracy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()

    if args.epochs < 1:
        raise ValueError("Epochs must be at least 1.")

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    train_loader, val_loader, _, class_names = get_data_loaders(
        data_root=PROJECT_DIR / "data",
        batch_size=64
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)
    print("Training images:", len(train_loader.dataset))
    print("Validation images:", len(val_loader.dataset))

    model = BaselineCNN(
        num_classes=len(class_names)
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    SAVE_DIR.mkdir(parents=True, exist_ok=True)

    best_val_loss = float("inf")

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
                SAVE_DIR / "baseline_best.pt"
            )

            print("  Best model saved!", flush=True)

        checkpoint["optimizer_state_dict"] = optimizer.state_dict()

        torch.save(
            checkpoint,
            SAVE_DIR / "baseline_latest.pt"
        )

    print("Training completed!")
    print("Models saved in:", SAVE_DIR)


if __name__ == "__main__":
    main()
