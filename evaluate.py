import matplotlib.pyplot as plt
import torch
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch import nn

from alexNet import AlexNet, SmallCNN
from cifar10_data import CLASS_NAMES, DATA_DIR, OUTPUT_DIR, get_data_loaders
from train import evaluate_model


MODEL_FACTORIES = {"AlexNet": AlexNet, "Small CNN": SmallCNN}


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    data_dir: str | Path = DATA_DIR,
    batch_size: int = 64,
):
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model_name = checkpoint["model_name"]
    if model_name not in MODEL_FACTORIES:
        raise ValueError(f"Unsupported checkpoint model: {model_name}")

    data = get_data_loaders(data_dir=data_dir, batch_size=batch_size)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MODEL_FACTORIES[model_name]().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    result = evaluate_model(model, data["test_loader"], nn.CrossEntropyLoss(), device)

    report = {
        "dataset": "CIFAR-10",
        "model": model_name,
        "test_examples": len(data["test_dataset"]),
        "test_loss": result["loss"],
        "test_accuracy": result["accuracy"],
        "classification_report": classification_report(
            result["labels"],
            result["predictions"],
            labels=list(range(len(CLASS_NAMES))),
            target_names=CLASS_NAMES,
            output_dict=True,
            zero_division=0,
        ),
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_name = model_name.lower().replace(" ", "_")
    (OUTPUT_DIR / f"evaluation_{output_name}.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    matrix = confusion_matrix(
        result["labels"],
        result["predictions"],
        labels=range(len(CLASS_NAMES)),
    )
    figure, axis = plt.subplots(figsize=(9, 8))
    image = axis.imshow(matrix, cmap="Blues")
    axis.set(title=f"{model_name} on CIFAR-10", xlabel="Predicted", ylabel="Actual")
    axis.set_xticks(range(len(CLASS_NAMES)), CLASS_NAMES, rotation=45, ha="right")
    axis.set_yticks(range(len(CLASS_NAMES)), CLASS_NAMES)
    figure.colorbar(image, ax=axis)
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / f"evaluation_{output_name}_confusion.png", dpi=160)
    plt.close(figure)
    print(f"Test loss: {result['loss']:.4f}")
    print(f"Test accuracy: {result['accuracy']:.2%}")
    print(f"Saved evaluation to {OUTPUT_DIR}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a saved CIFAR-10 checkpoint.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=OUTPUT_DIR / "checkpoints" / "alexnet.pth",
    )
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    evaluate_checkpoint(args.checkpoint, args.data_dir, args.batch_size)


if __name__ == "__main__":
    main()
