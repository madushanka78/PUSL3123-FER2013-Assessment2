
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


def get_transform():
    return transforms.Compose([
        transforms.Resize((48, 48)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])


def get_data_loaders(data_root="data", batch_size=64):
    data_root = Path(data_root)

    train_dir = data_root / "train" / "train"
    test_dir = data_root / "test" / "test"

    if not train_dir.is_dir() or not test_dir.is_dir():
        raise FileNotFoundError(
            "Dataset folders not found. "
            "Expected data/train/train and data/test/test."
        )

    transform = get_transform()

    train_dataset = datasets.ImageFolder(
        root=str(train_dir),
        transform=transform
    )

    val_dataset = datasets.ImageFolder(
        root=str(train_dir),
        transform=transform
    )

    test_dataset = datasets.ImageFolder(
        root=str(test_dir),
        transform=transform
    )

    if train_dataset.classes != test_dataset.classes:
        raise ValueError("Train and test classes do not match.")

    indices = np.arange(len(train_dataset))

    train_indices, val_indices = train_test_split(
        indices,
        test_size=0.10,
        random_state=42,
        stratify=train_dataset.targets
    )

    train_loader = DataLoader(
        Subset(train_dataset, train_indices),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        Subset(val_dataset, val_indices),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    return (
        train_loader,
        val_loader,
        test_loader,
        train_dataset.classes
    )


if __name__ == "__main__":
    train_loader, val_loader, test_loader, classes = (
        get_data_loaders()
    )

    print("Classes:", classes)
    print("Training images:", len(train_loader.dataset))
    print("Validation images:", len(val_loader.dataset))
    print("Testing images:", len(test_loader.dataset))

    images, labels = next(iter(train_loader))

    print("Image batch shape:", images.shape)
    print("Label batch shape:", labels.shape)
