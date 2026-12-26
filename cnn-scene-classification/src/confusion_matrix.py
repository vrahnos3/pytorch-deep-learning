"""Evaluate a local ConvNet checkpoint on the six test class folders."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

import models
from data import create_transform

ROOT = Path(__file__).resolve().parents[1]


@torch.inference_mode()
def evaluate_checkpoint(checkpoint, test_dir, output):
    if checkpoint.stem not in {f"ConvNet{i}" for i in range(6)}:
        raise ValueError("Use the original checkpoint name, ConvNet0.pth through ConvNet5.pth")
    model = getattr(models, checkpoint.stem)()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.eval()
    dataset = ImageFolder(test_dir, transform=create_transform())
    if len(dataset.classes) != 6:
        raise ValueError("Expected one directory for each of the six scene classes")

    counts = torch.zeros(6, 6, dtype=torch.int64)
    for inputs, labels in DataLoader(dataset, batch_size=16):
        predictions = model(inputs).argmax(dim=1)
        counts += torch.bincount(6 * labels + predictions, minlength=36).reshape(6, 6)

    accuracy = counts.diag().sum().item() / len(dataset)
    fig, ax = plt.subplots(figsize=(8, 7), layout="constrained")
    ax.imshow(counts.numpy(), cmap="Blues", vmin=0)
    ax.set_xticks(range(6), dataset.classes, rotation=35, ha="right")
    ax.set_yticks(range(6), dataset.classes)
    ax.set(xlabel="Predicted class", ylabel="True class",
           title=f"{checkpoint.stem} | {accuracy:.2%} test accuracy")
    for row in range(6):
        for col in range(6):
            n = counts[row, col].item()
            color = "white" if n > 0.55 * counts.max().item() else "#102239"
            ax.text(col, row, str(n), ha="center", va="center", color=color)
    output.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)
    print(f"Evaluated {len(dataset)} images. Saved {output}")
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--test-dir", type=Path, default=ROOT / "data" / "seg_test")
    args = parser.parse_args()
    output = ROOT / "results" / "generated" / f"{args.checkpoint.stem}-confusion.png"
    evaluate_checkpoint(args.checkpoint, args.test_dir, output)
