"""Repeated global-pruning and mask-preserving fine-tuning experiment."""
from __future__ import annotations

import argparse
import copy
import json
import platform
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from common import HASHES, images
from study import FashionNet, pruning_masks, train_model

WIDTHS = (64, 128)
SEEDS = (2026, 2027, 2028)
FRACTIONS = (.5, .8, .9, .95, .98)
METHODS = ("magnitude", "random")


def masked_fine_tune(model: FashionNet, masks: list[torch.Tensor], x: np.ndarray,
                     y: np.ndarray, seed: int, epochs: int) -> FashionNet:
    if epochs < 1:
        raise ValueError("Fine-tuning epochs must be positive")
    weights = [param for name, param in model.named_parameters() if name.endswith("weight")]
    if len(weights) != len(masks) or any(w.shape != m.shape for w, m in zip(weights, masks, strict=True)):
        raise ValueError("Pruning masks do not match model weights")
    loader = DataLoader(TensorDataset(torch.from_numpy(x), torch.from_numpy(y)), batch_size=128,
                        shuffle=True, generator=torch.Generator().manual_seed(seed))
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            optimizer.zero_grad(set_to_none=True)
            nn.functional.cross_entropy(model(xb), yb).backward()
            for weight, mask in zip(weights, masks, strict=True):
                if weight.grad is None:
                    raise ValueError("Missing weight gradient")
                weight.grad.mul_(mask)
            optimizer.step()
            with torch.no_grad():
                for weight, mask in zip(weights, masks, strict=True):
                    weight.mul_(mask)
    if any(torch.count_nonzero(w.detach()[m == 0]).item() for w, m in zip(weights, masks, strict=True)):
        raise ValueError("Fine-tuning changed masked weights")
    return model.eval()


def evaluate(model: FashionNet, x: np.ndarray, y: np.ndarray) -> tuple[dict, np.ndarray]:
    model.eval()
    with torch.inference_mode():
        logits = model(torch.from_numpy(x))
        predicted = logits.argmax(dim=1).numpy()
        loss = float(nn.functional.cross_entropy(logits, torch.from_numpy(y)).item())
    correct = predicted == y
    classes = {}
    for label in range(10):
        selected = y == label
        if not selected.any():
            raise ValueError(f"No test examples for class {label}")
        classes[str(label)] = float(correct[selected].mean())
    return {"accuracy": float(correct.mean()), "cross_entropy": loss, "per_class_accuracy": classes}, correct


def paired_difference(after: np.ndarray, before: np.ndarray, seed: int) -> dict:
    if len(after) == 0 or len(after) != len(before):
        raise ValueError("Invalid paired outcomes")
    diff = after.astype(float) - before.astype(float)
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(20):
        ids = rng.integers(0, len(diff), size=(50, len(diff)))
        means.extend(diff[ids].mean(axis=1))
    return {"mean": float(diff.mean()), "test_row_bootstrap_95": np.quantile(means, [.025, .975]).tolist()}


def run_model(x: np.ndarray, y: np.ndarray, xt: np.ndarray, yt: np.ndarray,
              width: int, seed: int, epochs: int, fine_epochs: int) -> dict:
    model = train_model(x, y, width, seed, epochs)
    baseline, _ = evaluate(model, xt, yt)
    rows = []
    for fraction in FRACTIONS:
        for method in METHODS:
            masks = pruning_masks(model, fraction, method, seed + 100)
            weights = [p for name, p in model.named_parameters() if name.endswith("weight")]
            total = sum(mask.numel() for mask in masks)
            zeros = sum(int((mask == 0).sum().item()) for mask in masks)
            if zeros != round(total * fraction):
                raise ValueError("Pruning mask has an unexpected number of zeros")
            model_pruned = copy.deepcopy(model)
            pruned_weights = [p for name, p in model_pruned.named_parameters() if name.endswith("weight")]
            with torch.no_grad():
                for weight, mask in zip(pruned_weights, masks, strict=True):
                    weight.mul_(mask)
            before, before_correct = evaluate(model_pruned, xt, yt)
            tuned = masked_fine_tune(model_pruned, masks, x, y, seed + 10000, fine_epochs)
            after, after_correct = evaluate(tuned, xt, yt)
            layers = {name: float((mask == 0).float().mean().item())
                      for (name, _), mask in zip(
                          [(name, p) for name, p in model.named_parameters() if name.endswith("weight")],
                          masks, strict=True)}
            rows.append({"fraction_pruned": fraction, "method": method,
                         "mask_seed": seed + 100, "mask_zeros": zeros, "weight_count": total,
                         "layer_mask_sparsity": layers, "before": before, "after": after,
                         "paired_accuracy_gain": paired_difference(after_correct, before_correct, seed)})
            print(f"width={width} seed={seed} fraction={fraction} method={method}", flush=True)
    return {"width": width, "seed": seed, "baseline": baseline, "n_train": len(y), "n_test": len(yt),
            "dense_weight_bytes": int(sum(p.numel() * p.element_size() for p in weights)), "rows": rows}


def plot_results(runs: list[dict], output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, width in zip(axes, WIDTHS, strict=True):
        group = [r for r in runs if r["width"] == width]
        for method, color in (("magnitude", "tab:blue"), ("random", "tab:orange")):
            for phase, style in (("before", "--"), ("after", "-")):
                vals = [[next(row for row in r["rows"] if row["fraction_pruned"] == f
                              and row["method"] == method)[phase]["accuracy"] for r in group] for f in FRACTIONS]
                ax.plot(FRACTIONS, [np.mean(v) for v in vals], marker="o", color=color, linestyle=style,
                        label=f"{method}, {phase}")
                ax.fill_between(FRACTIONS, [min(v) for v in vals], [max(v) for v in vals], color=color, alpha=.08)
        ax.axhline(np.mean([r["baseline"]["accuracy"] for r in group]), color="#777", linestyle=":", label="unpruned")
        ax.set(title=f"Hidden width {width}", xlabel="Fraction of weights masked", ylabel="Test accuracy", ylim=(0, 1))
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    fig.suptitle("Global unstructured pruning: mean and range over three model seeds")
    fig.tight_layout()
    fig.savefig(output / "accuracy-and-finetuning.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, width in zip(axes, WIDTHS, strict=True):
        group = [r for r in runs if r["width"] == width]
        for method in METHODS:
            vals = [[next(row for row in r["rows"] if row["fraction_pruned"] == f
                          and row["method"] == method)["paired_accuracy_gain"]["mean"] for r in group]
                    for f in FRACTIONS]
            ax.plot(FRACTIONS, [np.mean(v) for v in vals], marker="o", label=method)
        ax.axhline(0, color="#777", linestyle="--")
        ax.set(title=f"Hidden width {width}", xlabel="Fraction of weights masked",
               ylabel="Accuracy after minus before fine-tuning")
        ax.grid(alpha=.2)
        ax.legend()
    fig.suptitle("Paired fine-tuning effect: mean across model seeds")
    fig.tight_layout()
    fig.savefig(output / "finetuning-gain.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, width in zip(axes, WIDTHS, strict=True):
        group = [r for r in runs if r["width"] == width]
        for method in METHODS:
            per_run = [next(row for row in r["rows"] if row["fraction_pruned"] == .95
                            and row["method"] == method)["after"]["per_class_accuracy"] for r in group]
            ax.plot(range(10), [np.mean([p[str(c)] for p in per_run]) for c in range(10)],
                    marker="o", label=method)
        ax.set(title=f"Hidden width {width}", xlabel="Fashion-MNIST class", ylabel="Test accuracy", ylim=(0, 1),
               xticks=range(10))
        ax.grid(alpha=.2)
        ax.legend()
    fig.suptitle("Per-class accuracy after 95% pruning and fine-tuning")
    fig.tight_layout()
    fig.savefig(output / "class-accuracy.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--fine-epochs", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if min(args.threads, args.epochs, args.fine_epochs) < 1:
        parser.error("threads and epoch counts must be positive")
    config = {"widths": WIDTHS, "seeds": SEEDS, "fractions": FRACTIONS, "methods": METHODS,
              "n_train": 25000, "n_test": 10000, "data_seed": 2026,
              "threads": args.threads, "epochs": args.epochs, "fine_epochs": args.fine_epochs,
              "dataset_sha256": HASHES, "python": platform.python_version(),
              "numpy": np.__version__, "torch": torch.__version__}
    config = json.loads(json.dumps(config))
    if args.output.exists() and any(args.output.iterdir()):
        if not args.resume:
            raise FileExistsError(f"Output directory is not empty: {args.output}")
        if json.loads((args.output / "run-config.json").read_text()) != config:
            raise ValueError("Resume configuration does not match")
    else:
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "run-config.json").write_text(json.dumps(config, indent=2) + "\n")
    torch.set_num_threads(args.threads)
    with threadpool_limits(limits=args.threads):
        train_images, y = images("fashion-train.parquet", "image", config["n_train"], seed=config["data_seed"])
        test_images, yt = images("fashion-test.parquet", "image", config["n_test"], seed=config["data_seed"])
        x = train_images.reshape(len(y), -1).astype(np.float32) / 255.
        xt = test_images.reshape(len(yt), -1).astype(np.float32) / 255.
        runs = []
        for width in WIDTHS:
            for seed in SEEDS:
                path = args.output / f"width{width}-seed{seed}.json"
                if path.exists():
                    run = json.loads(path.read_text())
                    if run["width"] != width or run["seed"] != seed or len(run["rows"]) != len(FRACTIONS) * len(METHODS):
                        raise ValueError(f"Invalid checkpoint: {path}")
                else:
                    run = run_model(x, y, xt, yt, width, seed, args.epochs, args.fine_epochs)
                    temporary = path.with_suffix(".json.tmp")
                    temporary.write_text(json.dumps(run, indent=2, allow_nan=False) + "\n")
                    temporary.replace(path)
                runs.append(run)
    plot_results(runs, args.output)


if __name__ == "__main__":
    main()
