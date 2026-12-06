import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils.data import Dataset

from alexNet import AlexNet, SmallCNN
from cifar10_data import get_data_loaders
from evaluate import evaluate_checkpoint
from train import run_experiment


class FakeCIFAR10(Dataset):
    classes = [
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
    ]

    def __init__(self, root, train, download, transform):
        self.size = 20 if train else 8
        self.images = torch.randn(self.size, 3, 32, 32)
        self.labels = torch.arange(self.size) % 10
        self.transform = transform

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        return self.images[index], self.labels[index]


class AlexNetProjectTests(unittest.TestCase):
    def test_models_accept_cifar_images_and_emit_ten_logits(self):
        images = torch.randn(2, 3, 32, 32)
        for model in (AlexNet(), SmallCNN()):
            with self.subTest(model=type(model).__name__):
                self.assertEqual(tuple(model(images).shape), (2, 10))

    @patch(
        "cifar10_data.datasets.CIFAR10",
        side_effect=lambda root, train, download, transform: FakeCIFAR10(
            root, train, download, transform
        ),
    )
    def test_data_split_and_shuffle_are_seeded(self, _cifar10):
        first = get_data_loaders(
            data_dir="unused",
            batch_size=4,
            seed=13,
            val_size=5,
            train_limit=10,
            test_limit=4,
            download=False,
        )
        second = get_data_loaders(
            data_dir="unused",
            batch_size=4,
            seed=13,
            val_size=5,
            train_limit=10,
            test_limit=4,
            download=False,
        )
        self.assertEqual(first["train_dataset"].indices, second["train_dataset"].indices)
        self.assertEqual(first["val_dataset"].indices, second["val_dataset"].indices)
        self.assertEqual(len(first["train_dataset"]), 10)
        self.assertEqual(len(first["test_dataset"]), 4)
        first_labels = torch.cat([labels for _, labels in first["train_loader"]])
        second_labels = torch.cat([labels for _, labels in second["train_loader"]])
        self.assertTrue(torch.equal(first_labels, second_labels))

    def test_experiment_writes_results_and_portable_checkpoints(self):
        train_data = torch.utils.data.TensorDataset(
            torch.randn(8, 3, 32, 32),
            torch.arange(8) % 10,
        )
        val_data = torch.utils.data.TensorDataset(
            torch.randn(4, 3, 32, 32),
            torch.arange(4) % 10,
        )
        test_data = torch.utils.data.TensorDataset(
            torch.randn(5, 3, 32, 32),
            torch.arange(5) % 10,
        )
        data = {
            "train_dataset": train_data,
            "val_dataset": val_data,
            "test_dataset": test_data,
            "train_loader": torch.utils.data.DataLoader(train_data, batch_size=4),
            "val_loader": torch.utils.data.DataLoader(val_data, batch_size=4),
            "test_loader": torch.utils.data.DataLoader(test_data, batch_size=5),
        }

        with tempfile.TemporaryDirectory() as directory:
            with patch("train.get_data_loaders", return_value=data):
                report = run_experiment(
                    data_dir="unused",
                    output_dir=directory,
                    epochs=1,
                    batch_size=4,
                    seed=9,
                    train_limit=None,
                    test_limit=None,
                )
            root = Path(directory)
            for name in (
                "metrics.json",
                "history.csv",
                "learning_curves.png",
                "confusion_matrices.png",
                "misclassified_alexnet.png",
                "misclassified_small_cnn.png",
            ):
                self.assertTrue((root / name).is_file(), name)
            for model_name in ("alexnet", "small_cnn"):
                checkpoint = torch.load(
                    root / "checkpoints" / f"{model_name}.pth",
                    map_location="cpu",
                    weights_only=True,
                )
                self.assertTrue(
                    all(
                        tensor.device.type == "cpu"
                        for tensor in checkpoint["model_state_dict"].values()
                    )
                )

        self.assertEqual(set(report["models"]), {"AlexNet", "Small CNN"})
        self.assertEqual(report["seed"], 9)

    def test_evaluate_checkpoint_writes_a_test_report(self):
        test_data = torch.utils.data.TensorDataset(
            torch.randn(5, 3, 32, 32),
            torch.arange(5) % 10,
        )
        data = {
            "test_dataset": test_data,
            "test_loader": torch.utils.data.DataLoader(test_data, batch_size=5),
        }

        with tempfile.TemporaryDirectory() as directory:
            checkpoint_path = Path(directory) / "small_cnn.pth"
            torch.save(
                {
                    "model_name": "Small CNN",
                    "model_state_dict": SmallCNN().state_dict(),
                },
                checkpoint_path,
            )
            with (
                patch("evaluate.get_data_loaders", return_value=data),
                patch("evaluate.OUTPUT_DIR", Path(directory)),
            ):
                report = evaluate_checkpoint(checkpoint_path)

            self.assertEqual(report["model"], "Small CNN")
            self.assertEqual(report["test_examples"], 5)
            self.assertTrue((Path(directory) / "evaluation_small_cnn.json").is_file())
            self.assertTrue(
                (Path(directory) / "evaluation_small_cnn_confusion.png").is_file()
            )


if __name__ == "__main__":
    unittest.main()
