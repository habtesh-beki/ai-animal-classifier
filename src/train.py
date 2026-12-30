"""Two-stage transfer learning.

Stage 1: backbone frozen, train only the new head (on cached features, so it is fast on CPU).
Stage 2: unfreeze the last blocks and fine-tune everything trainable with a small learning rate.

    python -m src.train               # both stages
    python -m src.train --search      # also try several head hyper-parameters first
"""
import argparse
import itertools
import json
import time

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

import config
from src.dataset import AnimalDataset, load_split
from src.model import Classifier
from src.preprocessing import eval_transform, train_transform
from src.utils import get_device, set_seed

AUGMENTED_VIEWS = 2      # extra augmented passes over the training set for stage 1


@torch.no_grad()
def extract_features(model, loader, device):
    model.eval()
    xs, ys = [], []
    for x, y in loader:
        xs.append(model.embed(x.to(device)).cpu())
        ys.append(y)
    return torch.cat(xs), torch.cat(ys)


def train_head(xt, yt, xv, yv, num_classes, lr=config.HEAD_LR, batch_size=256,
               weight_decay=config.WEIGHT_DECAY, dropout=config.DROPOUT,
               epochs=config.HEAD_EPOCHS, verbose=True):
    """Train dropout + linear layer on features. Returns (best head, history)."""
    set_seed(config.SEED)
    head = nn.Sequential(nn.Dropout(dropout), nn.Linear(xt.shape[1], num_classes))
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=config.LABEL_SMOOTHING)
    best, best_state, history = 0.0, None, []
    for epoch in range(1, epochs + 1):
        head.train()
        total = correct = 0.0
        for idx in torch.randperm(len(xt)).split(batch_size):
            logits = head(xt[idx])
            loss = loss_fn(logits, yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
            correct += (logits.argmax(1) == yt[idx]).sum().item()
        head.eval()
        with torch.no_grad():
            logits = head(xv)
        row = dict(stage="head", epoch=epoch, train_loss=total / len(xt),
                   train_acc=correct / len(xt), val_loss=loss_fn(logits, yv).item(),
                   val_acc=(logits.argmax(1) == yv).float().mean().item())
        history.append(row)
        if verbose:
            print(format_row(row), flush=True)
        if row["val_acc"] > best:
            best = row["val_acc"]
            best_state = {k: v.clone() for k, v in head.state_dict().items()}
    head.load_state_dict(best_state)
    return head, history


def format_row(r):
    return (f"{r['stage']:8s} epoch {r['epoch']:2d}  train loss {r['train_loss']:.3f} "
            f"acc {r['train_acc']:.3f} | val loss {r['val_loss']:.3f} acc {r['val_acc']:.3f}")


def run_epoch(model, loader, loss_fn, device, optimizer=None, scheduler=None):
    model.train(optimizer is not None)
    total = correct = n = 0
    start = time.time()
    for i, (x, y) in enumerate(loader, 1):
        x, y = x.to(device), y.to(device)
        with torch.set_grad_enabled(optimizer is not None):
            logits = model(x)
            loss = loss_fn(logits, y)
        if optimizer is not None:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            if i % 50 == 0:
                print(f"  batch {i}/{len(loader)}  {time.time() - start:.0f}s", flush=True)
        total += loss.item() * len(y)
        correct += (logits.argmax(1) == y).sum().item()
        n += len(y)
    return total / n, correct / n


def save(model, classes, val_acc, stage):
    config.CHECKPOINT_DIR.mkdir(exist_ok=True)
    torch.save(dict(arch=model.arch, classes=classes, state_dict=model.state_dict(),
                    val_acc=val_acc, stage=stage), config.BEST_MODEL)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", default=config.ARCH)
    parser.add_argument("--search", action="store_true")
    parser.add_argument("--epochs", type=int, default=config.FINETUNE_EPOCHS)
    args = parser.parse_args()

    set_seed(config.SEED)
    device = get_device()
    config.REPORT_DIR.mkdir(exist_ok=True)
    train, classes = load_split("train")
    val, _ = load_split("val")
    print(f"{args.arch} on {device}: {len(classes)} classes, {len(train)} train, {len(val)} val")

    def loader(frame, transform, shuffle=False):
        return DataLoader(AnimalDataset(frame, classes, transform), config.BATCH_SIZE,
                          shuffle=shuffle, num_workers=config.NUM_WORKERS)

    # ---- Stage 1: frozen backbone, train the head ----
    model = Classifier(args.arch, len(classes)).to(device)
    model.freeze_backbone()
    print("extracting features ...", flush=True)
    xt, yt = extract_features(model, loader(train, eval_transform), device)
    augmented = loader(train, train_transform)
    for _ in range(AUGMENTED_VIEWS):
        xa, ya = extract_features(model, augmented, device)
        xt, yt = torch.cat([xt, xa]), torch.cat([yt, ya])
    xv, yv = extract_features(model, loader(val, eval_transform), device)

    params = dict(lr=config.HEAD_LR, batch_size=256, weight_decay=config.WEIGHT_DECAY,
                  dropout=config.DROPOUT)
    if args.search:
        results = []
        for lr, wd, dropout, bs in itertools.product(
                [3e-4, 1e-3, 3e-3], [1e-2, 1e-1], [0.2, 0.4], [128, 256]):
            trial = dict(lr=lr, batch_size=bs, weight_decay=wd, dropout=dropout)
            _, h = train_head(xt, yt, xv, yv, len(classes), epochs=12, verbose=False, **trial)
            results.append(dict(trial, val_acc=max(r["val_acc"] for r in h)))
            print(results[-1], flush=True)
        table = pd.DataFrame(results).sort_values("val_acc", ascending=False)
        table.to_csv(config.REPORT_DIR / "hyperparameter_search.csv", index=False)
        params = {k: table.iloc[0][k].item() for k in params}
        params["batch_size"] = int(params["batch_size"])
        print("best head settings:", params)

    head, history = train_head(xt, yt, xv, yv, len(classes), **params)
    model.head.load_state_dict(head.state_dict())
    best = max(h["val_acc"] for h in history)
    save(model, classes, best, "head")
    pd.DataFrame(history).to_csv(config.REPORT_DIR / "history.csv", index=False)

    # ---- Stage 2: fine-tune the last blocks ----
    model.freeze_backbone(unfreeze_last=config.UNFREEZE_BLOCKS)
    model.head[0].p = params["dropout"]
    backbone = [p for p in model.features.parameters() if p.requires_grad]
    backbone += [p for p in model.norm.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        [{"params": backbone, "lr": config.FINETUNE_LR},
         {"params": model.head.parameters(), "lr": config.FINETUNE_HEAD_LR}],
        weight_decay=config.WEIGHT_DECAY)
    train_loader = loader(train, train_transform, shuffle=True)
    val_loader = loader(val, eval_transform)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs * len(train_loader))
    loss_fn = nn.CrossEntropyLoss(label_smoothing=config.LABEL_SMOOTHING)

    stale = 0
    for epoch in range(1, args.epochs + 1):
        tl, ta = run_epoch(model, train_loader, loss_fn, device, optimizer, scheduler)
        vl, va = run_epoch(model, val_loader, loss_fn, device)
        row = dict(stage="finetune", epoch=epoch, train_loss=tl, train_acc=ta,
                   val_loss=vl, val_acc=va)
        history.append(row)
        pd.DataFrame(history).to_csv(config.REPORT_DIR / "history.csv", index=False)
        print(format_row(row), flush=True)
        if va > best:
            best, stale = va, 0
            save(model, classes, best, f"finetune epoch {epoch}")
        else:
            stale += 1
            if stale >= config.PATIENCE:
                print("early stopping")
                break

    (config.REPORT_DIR / "training.json").write_text(json.dumps(
        dict(arch=args.arch, head_params=params, best_val_acc=best,
             train_images=len(train), val_images=len(val)), indent=2))
    print(f"best validation accuracy {best:.4f} -> {config.BEST_MODEL}")


if __name__ == "__main__":
    main()
