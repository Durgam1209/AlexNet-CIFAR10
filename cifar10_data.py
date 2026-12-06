from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
OUTPUT_DIR = PROJECT_DIR / "outputs" / "benchmark"
CLASS_NAMES = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


def _transforms():
    normalize = transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD)
    train_transform = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize,
        ]
    )
    evaluation_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            normalize,
        ]
    )
    return train_transform, evaluation_transform


def get_data_loaders(
    data_dir: str | Path = DATA_DIR,
    batch_size: int = 64,
    seed: int = 42,
    val_size: int = 5_000,
    num_workers: int = 0,
    download: bool = True,
    train_limit: int | None = None,
    test_limit: int | None = None,
):
    if batch_size <= 0:
        raise ValueError("Batch size must be positive.")
    if val_size <= 0:
        raise ValueError("Validation size must be positive.")
    if num_workers < 0:
        raise ValueError("Worker count cannot be negative.")

    train_transform, evaluation_transform = _transforms()
    train_augmented = datasets.CIFAR10(
        root=str(data_dir),
        train=True,
        download=download,
        transform=train_transform,
    )
    train_evaluation = datasets.CIFAR10(
        root=str(data_dir),
        train=True,
        download=download,
        transform=evaluation_transform,
    )
    test_set = datasets.CIFAR10(
        root=str(data_dir),
        train=False,
        download=download,
        transform=evaluation_transform,
    )

    train_size = len(train_augmented) - val_size
    if train_size <= 0:
        raise ValueError(
            "Validation size must be smaller than the training dataset "
            f"({len(train_augmented)} examples)."
        )
    split = torch.utils.data.random_split(
        range(len(train_augmented)),
        [train_size, val_size],
        generator=torch.Generator().manual_seed(seed),
    )
    train_set = Subset(train_augmented, split[0].indices)
    val_set = Subset(train_evaluation, split[1].indices)
    if train_limit is not None:
        if train_limit <= 0 or train_limit > len(train_set):
            raise ValueError(
                f"Training limit must be between 1 and {len(train_set)}."
            )
        train_indices = torch.randperm(
            len(train_set),
            generator=torch.Generator().manual_seed(seed + 1),
        )[:train_limit].tolist()
        train_set = Subset(train_set, train_indices)
    if test_limit is not None:
        if test_limit <= 0 or test_limit > len(test_set):
            raise ValueError(
                f"Test limit must be between 1 and {len(test_set)}."
            )
        test_indices = torch.randperm(
            len(test_set),
            generator=torch.Generator().manual_seed(seed + 2),
        )[:test_limit].tolist()
        test_set = Subset(test_set, test_indices)
    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        generator=torch.Generator().manual_seed(seed),
    )
    val_loader = DataLoader(
        val_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    return {
        "train_dataset": train_set,
        "val_dataset": val_set,
        "test_dataset": test_set,
        "train_loader": train_loader,
        "val_loader": val_loader,
        "test_loader": test_loader,
    }
