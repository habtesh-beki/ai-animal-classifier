"""Fit and test the rejection strategy (temperature, confidence and animal-gate thresholds).

Negatives (evaluation only, never trained on):
  * plants and fungi from iNaturalist (CC0 / CC-BY)
  * eight object/scene classes of Imagenette (the two animal classes are excluded)
  * "unknown animals": species outside the 100 classes
Thresholds are fitted on validation animals + one half of the negatives, and reported on test
animals + the other half.

    python -m src.ood
"""
import io
import json
import tarfile

import numpy as np
import pandas as pd
import requests
import torch
from PIL import Image
from torch.utils.data import DataLoader

import config
from src.dataset import HEADERS, AnimalDataset, _fetch, api_get, load_split, taxon_id
from src.evaluate import collect_logits
from src.model import load_checkpoint
from src.predict import REJECTION_FILE, animal_scores, load_gate
from src.preprocessing import eval_transform

NEG_DIR = config.DATA_DIR / "negatives"
IMAGENETTE = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz"
IMAGENETTE_ANIMALS = {"n01440764", "n02102040"}
UNKNOWN = ["Myrmecophaga tridactyla", "Ornithorhynchus anatinus", "Tapirus",
           "Tachyglossus aculeatus", "Orycteropus afer", "Procavia capensis"]


def fetch_inat(sci: str, folder: str, n: int) -> None:
    obs = api_get("observations", taxon_id=taxon_id(sci), photo_license=config.LICENSES,
                  quality_grade="research", photos="true", per_page=n, order_by="random")
    for o in obs["results"]:
        p = o["photos"][0]
        if p.get("license_code") in config.LICENSES.split(","):
            _fetch(dict(url=p["url"].replace("/square.", "/medium."),
                        path=f"negatives/{folder}/{p['id']}.jpg"))


def fetch_negatives() -> None:
    if (NEG_DIR / "done").exists():
        return
    fetch_inat("Plantae", "plants_fungi", 200)
    fetch_inat("Fungi", "plants_fungi", 100)
    for sci in UNKNOWN:
        fetch_inat(sci, "unknown_animals", 30)
    data = requests.get(IMAGENETTE, headers=HEADERS, timeout=600).content
    out = NEG_DIR / "objects"
    out.mkdir(parents=True, exist_ok=True)
    taken: dict[str, int] = {}
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        for m in tar:
            parts = m.name.split("/")
            if (m.isfile() and len(parts) == 4 and parts[1] == "val"
                    and parts[2] not in IMAGENETTE_ANIMALS and taken.get(parts[2], 0) < 40):
                taken[parts[2]] = taken.get(parts[2], 0) + 1
                Image.open(tar.extractfile(m)).convert("RGB").save(
                    out / f"{parts[2]}_{taken[parts[2]]}.jpg")
    (NEG_DIR / "done").touch()


@torch.no_grad()
def score(model, gate, paths):
    logits, gates = [], []
    for i in range(0, len(paths), config.BATCH_SIZE):
        batch = torch.stack([eval_transform(Image.open(p).convert("RGB"))
                             for p in paths[i:i + config.BATCH_SIZE]])
        logits.append(model(batch))
        gates.append(animal_scores(gate, batch))
    return torch.cat(logits), torch.cat(gates).numpy()


def fit_temperature(logits, targets) -> float:
    grid = np.exp(np.linspace(np.log(0.2), np.log(5), 200))
    losses = [torch.nn.functional.cross_entropy(logits / t, targets).item() for t in grid]
    return float(grid[int(np.argmin(losses))])


def main():
    fetch_negatives()
    model, meta = load_checkpoint()
    gate = load_gate()
    animals = {}
    for split in ("val", "test"):
        frame, _ = load_split(split)
        ds = AnimalDataset(frame, meta["classes"], eval_transform)
        logits, gates = score(model, gate, ds.paths)
        animals[split] = (logits, torch.tensor(ds.targets), gates)

    val_logits, val_targets, val_gates = animals["val"]
    temperature = fit_temperature(val_logits, val_targets)
    val_conf = (val_logits / temperature).softmax(1).max(1).values.numpy()
    # Each check may wrongly reject about 3 % of genuine validation animals.
    min_animal = float(np.quantile(val_gates, 0.03))
    min_conf = float(np.quantile(val_conf, 0.05))

    negatives = {name: sorted((NEG_DIR / name).glob("*.jpg"))
                 for name in ("plants_fungi", "objects", "unknown_animals")}
    scored = {}
    for name, paths in negatives.items():
        logits, gates = score(model, gate, paths)
        scored[name] = ((logits / temperature).softmax(1).max(1).values.numpy(), gates)
    # Raise the confidence threshold if calibration negatives call for it, keeping >= 90 % of
    # genuine validation animals accepted by both checks together.
    calib_conf = np.concatenate([c[::2] for c, _ in scored.values()])
    calib_gate = np.concatenate([g[::2] for _, g in scored.values()])
    best = None
    for c in np.linspace(min_conf, 0.9, 80):
        kept = ((val_gates >= min_animal) & (val_conf >= c)).mean()
        rejected = ((calib_gate < min_animal) | (calib_conf < c)).mean()
        if kept >= 0.90 and (best is None or kept + rejected > best[0]):
            best = (kept + rejected, float(c))
    min_conf = best[1] if best else min_conf

    settings = dict(temperature=temperature, min_confidence=min_conf, min_animal_score=min_animal)
    REJECTION_FILE.write_text(json.dumps(settings, indent=2))

    test_logits, test_targets, test_gates = animals["test"]
    conf, pred = (t.numpy() for t in (test_logits / temperature).softmax(1).max(1))
    accepted = (test_gates >= min_animal) & (conf >= min_conf)
    rows = [dict(set="test animals (should be accepted)", images=len(conf),
                 accepted=accepted.mean())]
    for name, (c, g) in scored.items():
        c, g = c[1::2], g[1::2]                      # the half not used for fitting
        ok = (g >= min_animal) & (c >= min_conf)
        rows.append(dict(set=name, images=len(c), accepted=ok.mean()))
    table = pd.DataFrame(rows).round(3)
    table.to_csv(config.REPORT_DIR / "rejection.csv", index=False)
    print(settings)
    print(table.to_string(index=False))
    print("accuracy on accepted test animals:",
          round(float((pred == test_targets.numpy())[accepted].mean()), 4))


if __name__ == "__main__":
    main()
