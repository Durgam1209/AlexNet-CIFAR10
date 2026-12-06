import argparse
import csv
import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch import nn

from alexNet import AlexNet, SmallCNN
from cifar10_data import (
    CIFAR10_MEAN,
    CIFAR10_STD,
    CLASS_NAMES,
    DATA_DIR,
    OUTPUT_DIR,
    get_data_loaders,
)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    loss_sum = 0.0
    correct = 0
    total = 0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        count = labels.size(0)
        loss_sum += loss.item() * count
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += count
    if total == 0:
        raise ValueError("Cannot train on an empty data loader.")
    return loss_sum / total, correct / total


@torch.no_grad()
def evaluate_model(model, loader, criterion, device, max_errors: int = 12):
    model.eval()
    loss_sum = 0.0
    correct = 0
    total = 0
    labels_all = []
    predictions_all = []
    errors = []
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        logits = model(images)
        loss = criterion(logits, labels)
        predictions = logits.argmax(dim=1)
        count = labels.size(0)

        loss_sum += loss.item() * count
        correct += (predictions == labels).sum().item()
        total += count
        labels_all.extend(labels.cpu().tolist())
        predictions_all.extend(predictions.cpu().tolist())
        for index in (predictions != labels).nonzero(as_tuple=True)[0].tolist():
            if len(errors) >= max_errors:
                break
            errors.append(
                {
                    "image": images[index].detach().cpu().numpy(),
                    "actual": int(labels[index].item()),
                    "predicted": int(predictions[index].item()),
                }
            )
    if total == 0:
        raise ValueError("Cannot evaluate on an empty data loader.")
    return {
        "loss": loss_sum / total,
        "accuracy": correct / total,
        "labels": labels_all,
        "predictions": predictions_all,
        "errors": errors,
    }


def _save_plots(histories, results, output_dir: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(12, 4))
    for model_name, history in histories.items():
        epochs = range(1, len(history["train_loss"]) + 1)
        axes[0].plot(epochs, history["train_loss"], label=f"{model_name} train")
        axes[0].plot(
            epochs,
            history["val_loss"],
            linestyle="--",
            label=f"{model_name} validation",
        )
        axes[1].plot(
            epochs,
            history["train_accuracy"],
            label=f"{model_name} train",
        )
        axes[1].plot(
            epochs,
            history["val_accuracy"],
            linestyle="--",
            label=f"{model_name} validation",
        )
    axes[0].set(title="Cross-entropy loss", xlabel="Epoch", ylabel="Loss")
    axes[1].set(title="Accuracy", xlabel="Epoch", ylabel="Accuracy")
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend()
    figure.tight_layout()
    figure.savefig(output_dir / "learning_curves.png", dpi=160)
    plt.close(figure)

    figure, axes = plt.subplots(1, len(results), figsize=(6 * len(results), 5))
    axes = np.atleast_1d(axes)
    for axis, (model_name, result) in zip(axes, results.items()):
        matrix = confusion_matrix(
            result["labels"],
            result["predictions"],
            labels=range(len(CLASS_NAMES)),
        )
        image = axis.imshow(matrix, cmap="Blues")
        axis.set(title=model_name, xlabel="Predicted", ylabel="Actual")
        axis.set_xticks(range(len(CLASS_NAMES)), CLASS_NAMES, rotation=45, ha="right")
        axis.set_yticks(range(len(CLASS_NAMES)), CLASS_NAMES)
        figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    figure.savefig(output_dir / "confusion_matrices.png", dpi=160)
    plt.close(figure)

    for model_name, result in results.items():
        _save_error_plot(
            result["errors"],
            output_dir / f"misclassified_{model_name.lower().replace(' ', '_')}.png",
            model_name,
        )


def _save_error_plot(errors, output_path: Path, model_name: str) -> None:
    columns = 4
    rows = max(1, (len(errors) + columns - 1) // columns)
    figure, axes = plt.subplots(rows, columns, figsize=(columns * 2.4, rows * 2.5))
    axes = np.asarray(axes).reshape(-1)
    for axis in axes:
        axis.axis("off")
    mean = np.asarray(CIFAR10_MEAN).reshape(3, 1, 1)
    std = np.asarray(CIFAR10_STD).reshape(3, 1, 1)
    for axis, item in zip(axes, errors):
        image = np.clip(item["image"] * std + mean, 0.0, 1.0)
        axis.imshow(np.transpose(image, (1, 2, 0)))
        axis.set_title(
            f"true: {CLASS_NAMES[item['actual']]}\npred: {CLASS_NAMES[item['predicted']]}"
        )
    figure.suptitle(f"{model_name}: sample test errors")
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def run_experiment(
    data_dir: str | Path = DATA_DIR,
    output_dir: str | Path = OUTPUT_DIR,
    epochs: int = 5,
    batch_size: int = 64,
    learning_rate: float = 0.001,
    seed: int = 42,
    train_limit: int | None = 5_000,
    test_limit: int | None = 1_000,
):
    if epochs <= 0:
        raise ValueError("Epoch count must be positive.")
    if learning_rate <= 0:
        raise ValueError("Learning rate must be positive.")

    output_dir = Path(output_dir)
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(seed)
    data = get_data_loaders(
        data_dir=data_dir,
        batch_size=batch_size,
        seed=seed,
        train_limit=train_limit,
        test_limit=test_limit,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_factories = {"AlexNet": AlexNet, "Small CNN": SmallCNN}
    histories = {}
    test_results = {}
    report = {
        "dataset": "CIFAR-10",
        "train_examples": len(data["train_dataset"]),
        "validation_examples": len(data["val_dataset"]),
        "test_examples": len(data["test_dataset"]),
        "class_names": CLASS_NAMES,
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "train_limit": train_limit,
        "test_limit": test_limit,
        "optimizer": "Adam",
        "learning_rate": learning_rate,
        "device": str(device),
        "models": {},
    }

    for model_name, model_factory in model_factories.items():
        seed_everything(seed)
        data["train_loader"].generator = torch.Generator().manual_seed(seed)
        model = model_factory().to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        history = {
            "train_loss": [],
            "val_loss": [],
            "train_accuracy": [],
            "val_accuracy": [],
        }
        best_val_loss = float("inf")
        best_epoch = 0
        best_state = None

        for epoch in range(1, epochs + 1):
            train_loss, train_accuracy = train_one_epoch(
                model,
                data["train_loader"],
                criterion,
                optimizer,
                device,
            )
            validation = evaluate_model(
                model,
                data["val_loader"],
                criterion,
                device,
                max_errors=0,
            )
            history["train_loss"].append(train_loss)
            history["val_loss"].append(validation["loss"])
            history["train_accuracy"].append(train_accuracy)
            history["val_accuracy"].append(validation["accuracy"])
            print(
                f"{model_name} | Epoch {epoch}/{epochs} | "
                f"train loss {train_loss:.4f} | val loss {validation['loss']:.4f} | "
                f"train acc {train_accuracy:.2%} | "
                f"val acc {validation['accuracy']:.2%}"
            )

            if validation["loss"] < best_val_loss:
                best_val_loss = validation["loss"]
                best_epoch = epoch
                best_state = {
                    name: tensor.detach().cpu().clone()
                    for name, tensor in model.state_dict().items()
                }

        if best_state is None:
            raise RuntimeError(f"No best checkpoint was selected for {model_name}.")
        model.load_state_dict(best_state)
        checkpoint_name = model_name.lower().replace(" ", "_")
        checkpoint_path = checkpoint_dir / f"{checkpoint_name}.pth"
        torch.save(
            {
                "model_name": model_name,
                "model_state_dict": best_state,
                "seed": seed,
                "best_epoch": best_epoch,
                "best_validation_loss": best_val_loss,
            },
            checkpoint_path,
        )

        test_result = evaluate_model(
            model,
            data["test_loader"],
            criterion,
            device,
        )
        test_results[model_name] = test_result
        report["models"][model_name] = {
            "parameters": sum(parameter.numel() for parameter in model.parameters()),
            "best_epoch": best_epoch,
            "best_validation_loss": best_val_loss,
            "test_loss": test_result["loss"],
            "test_accuracy": test_result["accuracy"],
            "classification_report": classification_report(
                test_result["labels"],
                test_result["predictions"],
                labels=list(range(len(CLASS_NAMES))),
                target_names=CLASS_NAMES,
                output_dict=True,
                zero_division=0,
            ),
            "checkpoint": str(checkpoint_path),
        }
        histories[model_name] = history
        print(
            f"{model_name}: {test_result['accuracy']:.2%} test accuracy "
            f"(best validation epoch {best_epoch})"
        )

    _save_plots(histories, test_results, output_dir)
    with (output_dir / "history.csv").open("w", newline="", encoding="utf-8") as file:
        fieldnames = (
            "model",
            "epoch",
            "train_loss",
            "train_accuracy",
            "val_loss",
            "val_accuracy",
        )
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for model_name, history in histories.items():
            for index in range(epochs):
                writer.writerow(
                    {
                        "model": model_name,
                        "epoch": index + 1,
                        "train_loss": history["train_loss"][index],
                        "train_accuracy": history["train_accuracy"][index],
                        "val_loss": history["val_loss"][index],
                        "val_accuracy": history["val_accuracy"][index],
                    }
                )
    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Metrics and plots saved to: {output_dir}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and compare a CIFAR-10 AlexNet adaptation with a small CNN."
    )
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--train-limit",
        type=int,
        default=5_000,
        help="Optional number of training examples for a quicker CPU run.",
    )
    parser.add_argument(
        "--test-limit",
        type=int,
        default=1_000,
        help="Optional number of test examples for a quicker CPU run.",
    )
    args = parser.parse_args()
    run_experiment(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
        train_limit=args.train_limit,
        test_limit=args.test_limit,
    )


if __name__ == "__main__":
    main()
