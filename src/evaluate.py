"""Evaluate the best checkpoint on the untouched test split and write reports/.

    python -m src.evaluate
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import (ConfusionMatrixDisplay, classification_report, confusion_matrix,
                             precision_recall_fscore_support)
from torch.utils.data import DataLoader

import config
from src.dataset import AnimalDataset, load_split
from src.model import load_checkpoint
from src.preprocessing import eval_transform, view_transform
from src.utils import get_device


@torch.no_grad()
def collect_logits(model, loader, device):
    logits, targets = [], []
    for x, y in loader:
        logits.append(model(x.to(device)).cpu())
        targets.append(y)
    return torch.cat(logits), torch.cat(targets)


def plot_history():
    h = pd.read_csv(config.REPORT_DIR / "history.csv")
    n_head = (h.stage == "head").sum()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for ax, key in zip(axes, ["loss", "acc"]):
        ax.plot(h[f"train_{key}"], label="training")
        ax.plot(h[f"val_{key}"], label="validation")
        ax.axvline(n_head - 0.5, color="grey", ls="--", label="fine-tuning starts")
        ax.set_title("Loss" if key == "loss" else "Accuracy")
        ax.set_xlabel("epoch (head, then fine-tuning)")
        ax.legend()
    plt.tight_layout()
    plt.savefig(config.REPORT_DIR / "training_curves.png", dpi=120)
    plt.close()


def plot_examples(paths, y_true, y_pred, conf, classes, correct: bool, filename: str):
    pool = np.flatnonzero((y_true == y_pred) == correct)
    rng = np.random.default_rng(config.SEED)
    chosen = rng.choice(pool, min(12, len(pool)), replace=False)
    fig, axes = plt.subplots(3, 4, figsize=(13, 10))
    for ax in axes.flat:
        ax.axis("off")
    for ax, i in zip(axes.flat, chosen):
        with Image.open(paths[i]) as img:
            ax.imshow(view_transform(img.convert("RGB")))
        ax.set_title(f"true: {classes[y_true[i]]}\npred: {classes[y_pred[i]]} ({conf[i]:.0%})",
                     fontsize=9, color="green" if correct else "crimson")
    plt.tight_layout()
    plt.savefig(config.REPORT_DIR / filename, dpi=100)
    plt.close()


def main():
    device = get_device()
    model, meta = load_checkpoint(device=device)
    classes = meta["classes"]
    test, _ = load_split("test")
    dataset = AnimalDataset(test, classes, eval_transform)
    logits, targets = collect_logits(
        model, DataLoader(dataset, config.BATCH_SIZE, num_workers=config.NUM_WORKERS), device)

    probs = logits.softmax(1)
    conf, pred = (t.numpy() for t in probs.max(1))
    y = targets.numpy()
    labels = range(len(classes))
    top5 = (logits.topk(5, 1).indices == targets[:, None]).any(1).float().mean().item()
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, pred, average="macro", zero_division=0)
    metrics = dict(test_images=len(y), num_classes=len(classes), accuracy=float((pred == y).mean()),
                   top5_accuracy=top5, macro_precision=float(precision),
                   macro_recall=float(recall), macro_f1=float(f1), arch=meta["arch"])
    (config.REPORT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))

    report = classification_report(y, pred, labels=labels, target_names=classes,
                                   output_dict=True, zero_division=0)
    per_class = pd.DataFrame([dict(animal=c, **report[c]) for c in classes])
    per_class.sort_values("f1-score").to_csv(config.REPORT_DIR / "per_class.csv", index=False)

    cm = confusion_matrix(y, pred, labels=labels)
    pairs = [dict(true=classes[i], predicted_as=classes[j], count=int(cm[i, j]),
                  share_of_true=round(float(cm[i, j] / cm[i].sum()), 3))
             for i in labels for j in labels if i != j and cm[i, j] > 0]
    pairs = pd.DataFrame(pairs).sort_values(["count", "share_of_true"], ascending=False)
    pairs.head(25).to_csv(config.REPORT_DIR / "confused_pairs.csv", index=False)

    fig, ax = plt.subplots(figsize=(28, 28))
    ConfusionMatrixDisplay(cm / cm.sum(1, keepdims=True), display_labels=classes).plot(
        ax=ax, include_values=False, xticks_rotation=90, colorbar=False)
    ax.set_title("Test confusion matrix (each row sums to 1)")
    plt.tight_layout()
    plt.savefig(config.REPORT_DIR / "confusion_matrix.png", dpi=80)
    plt.close()

    plot_history()
    plot_examples(dataset.paths, y, pred, conf, classes, True, "correct_examples.png")
    plot_examples(dataset.paths, y, pred, conf, classes, False, "incorrect_examples.png")

    print(json.dumps(metrics, indent=2))
    print("\nweakest classes:\n", per_class.sort_values("f1-score").head(10).to_string(index=False))
    print("\nmost confused:\n", pairs.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
