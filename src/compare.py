"""Compare the four candidate backbones on this machine with a frozen-feature linear probe.

Uses 30 training and 10 validation images per class (the test split is never touched).

    python -m src.compare
"""
import time

import pandas as pd
import torch
from torch.utils.data import DataLoader

import config
from src.dataset import AnimalDataset, load_split
from src.model import WEIGHTS, Classifier
from src.preprocessing import eval_transform
from src.train import extract_features, train_head
from src.utils import get_device, set_seed


def main():
    set_seed(config.SEED)
    device = get_device()
    train, classes = load_split("train")
    val, _ = load_split("val")
    train = train.groupby("label").sample(30, random_state=config.SEED)
    val = val.groupby("label").sample(10, random_state=config.SEED)

    rows = []
    for arch in WEIGHTS:
        model = Classifier(arch, len(classes)).to(device).eval()
        loaders = [DataLoader(AnimalDataset(f, classes, eval_transform),
                              batch_size=config.BATCH_SIZE, num_workers=config.NUM_WORKERS)
                   for f in (train, val)]
        start = time.time()
        (xt, yt), (xv, yv) = [extract_features(model, dl, device) for dl in loaders]
        speed = (len(train) + len(val)) / (time.time() - start)
        _, history = train_head(xt, yt, xv, yv, len(classes), verbose=False)
        rows.append(dict(
            architecture=arch,
            params_millions=round(sum(p.numel() for p in model.features.parameters()) / 1e6, 1),
            images_per_second=round(speed, 1),
            probe_val_accuracy=round(max(h["val_acc"] for h in history), 4)))
        print(rows[-1], flush=True)
        del model
    config.REPORT_DIR.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(config.REPORT_DIR / "architecture_comparison.csv", index=False)


if __name__ == "__main__":
    main()
