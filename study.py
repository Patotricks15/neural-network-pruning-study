"""Magnitude Pruning and Sparsity: reproducible research pilot."""
from __future__ import annotations
import argparse
import copy
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from common import RESULTS, SEED, images, save_result


class FashionNet(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.fc1 = nn.Linear(784, 128)
        self.fc2 = nn.Linear(128, width)
        self.fc3 = nn.Linear(width, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc3(self.hidden(x))

    def hidden(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.fc1(x).relu()).relu()


def train_model(x: np.ndarray, y: np.ndarray, width: int, seed: int, epochs: int) -> FashionNet:
    torch.manual_seed(seed)
    model = FashionNet(width)
    loader = DataLoader(TensorDataset(torch.from_numpy(x), torch.from_numpy(y)), batch_size=128,
                        shuffle=True, generator=torch.Generator().manual_seed(seed))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.CrossEntropyLoss()
    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            optimizer.zero_grad(set_to_none=True)
            loss_fn(model(xb), yb).backward()
            optimizer.step()
    return model.eval()


def predict(model: FashionNet, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    with torch.inference_mode():
        inputs = torch.from_numpy(x)
        return model(inputs).argmax(dim=1).numpy(), model.hidden(inputs).numpy()


def pruning_masks(model: FashionNet, fraction: float, method: str, seed: int) -> list[torch.Tensor]:
    if not 0 <= fraction <= 1 or method not in {"magnitude", "random"}:
        raise ValueError("Invalid pruning condition")
    weights = [param for name, param in model.named_parameters() if name.endswith("weight")]
    flat = torch.cat([weight.detach().flatten() for weight in weights])
    n = int(round(len(flat) * fraction))
    if method == "magnitude":
        order = torch.argsort(flat.abs(), stable=True)
    else:
        order = torch.randperm(len(flat), generator=torch.Generator().manual_seed(seed))
    mask = torch.ones_like(flat)
    mask[order[:n]] = 0
    offset = 0
    masks = []
    for weight in weights:
        size = weight.numel()
        masks.append(mask[offset:offset + size].reshape_as(weight))
        offset += size
    return masks


def prune(model: FashionNet, fraction: float, method: str, seed: int) -> FashionNet:
    result = copy.deepcopy(model)
    weights = [param for name, param in result.named_parameters() if name.endswith("weight")]
    masks = pruning_masks(model, fraction, method, seed)
    with torch.no_grad():
        for weight, mask in zip(weights, masks, strict=True):
            weight.mul_(mask)
    return result


def run_pruning(model: FashionNet, x_test: np.ndarray, y_test: np.ndarray, output: Path) -> None:
    rows = []
    for fraction in (0, 0.25, 0.5, 0.75, 0.9, 0.95):
        for method in ("magnitude", "random"):
            seeds = [SEED] if method == "magnitude" else [SEED, SEED + 1, SEED + 2]
            for seed in seeds:
                predicted, _ = predict(prune(model, fraction, method, seed), x_test)
                rows.append({"fraction_pruned": fraction, "method": method, "seed": seed,
                             "accuracy": float(np.mean(predicted == y_test))})
    folder = save_result("13-sparsity", {"dataset": "Fashion-MNIST", "rows": rows,
        "notes": "One trained model, no retraining; dense tensors, not measured memory or speed."}, output)
    fig, ax = plt.subplots(figsize=(7, 4))
    for method, color in (("magnitude", "#397e91"), ("random", "#d57858")):
        subset = [row for row in rows if row["method"] == method]
        xs = sorted({row["fraction_pruned"] for row in subset})
        means = [np.mean([r["accuracy"] for r in subset if r["fraction_pruned"] == x]) for x in xs]
        low = [min(r["accuracy"] for r in subset if r["fraction_pruned"] == x) for x in xs]
        high = [max(r["accuracy"] for r in subset if r["fraction_pruned"] == x) for x in xs]
        ax.plot(xs, means, marker="o", label=method, color=color)
        if method == "random":
            ax.fill_between(xs, low, high, color=color, alpha=0.2, label="Random mask range (3 seeds)")
    ax.set(xlabel="Fraction of weights zeroed", ylabel="Test accuracy", ylim=(0, 1),
           title="Global unstructured pruning, no fine-tuning")
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(folder / "figure.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Magnitude Pruning and Sparsity")
    parser.add_argument("--output", type=Path, default=RESULTS)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=8)
    args = parser.parse_args()
    if args.threads < 1 or args.epochs < 1:
        parser.error("threads and epochs must be positive")
    folder = args.output / "13-sparsity"
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {folder}")
    torch.set_num_threads(args.threads)
    with threadpool_limits(limits=args.threads):

        train_images, labels = images("fashion-train.parquet", "image", 5000)
        test_images, y_test = images("fashion-test.parquet", "image", 3000)
        x = train_images.reshape(len(train_images), -1).astype(np.float32) / 255
        x_test = test_images.reshape(len(test_images), -1).astype(np.float32) / 255
        x_train, x_val, y_train, y_val = train_test_split(x, labels, test_size=1000, stratify=labels,
                                                         random_state=SEED)

        model = train_model(x_train, y_train, 64, SEED, args.epochs)
        run_pruning(model, x_test, y_test, args.output)


if __name__ == "__main__":
    main()
