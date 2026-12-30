"""Inference with calibrated confidence and non-animal rejection.

    python -m src.predict photo.jpg [more.jpg ...]

A softmax classifier always spreads 100 % over its own classes, so two extra checks are used:
  1. animal gate: the original ImageNet model (1000 classes, the first 398 are animals) must put
     enough probability on animal classes;
  2. confidence threshold: our temperature-scaled top probability must be high enough.
Both thresholds are fitted by src/ood.py.
"""
import json
import sys
from pathlib import Path

import torch
from torchvision import models

import config
from src.model import WEIGHTS, load_checkpoint
from src.preprocessing import InvalidImage, eval_transform, load_upload

REJECTION_FILE = config.CHECKPOINT_DIR / "rejection.json"
IMAGENET_ANIMALS = 398
GATE_ARCH = "mobilenet_v3_large"


def load_gate():
    torch.hub.set_dir(str(config.MODEL_DIR))
    return getattr(models, GATE_ARCH)(weights=WEIGHTS[GATE_ARCH]).eval()


@torch.no_grad()
def animal_scores(gate, batch) -> torch.Tensor:
    return gate(batch).softmax(1)[:, :IMAGENET_ANIMALS].sum(1)


class Predictor:
    def __init__(self):
        self.model, self.meta = load_checkpoint()
        self.classes = self.meta["classes"]
        self.gate = load_gate()
        settings = json.loads(REJECTION_FILE.read_text()) if REJECTION_FILE.exists() else {}
        self.temperature = settings.get("temperature", 1.0)
        self.min_confidence = settings.get("min_confidence", 0.4)
        self.min_animal_score = settings.get("min_animal_score", 0.2)

    @torch.no_grad()
    def predict(self, images: list, top_k: int = 5) -> list[dict]:
        batch = torch.stack([eval_transform(im) for im in images])
        probs = (self.model(batch) / self.temperature).softmax(1)
        gate = animal_scores(self.gate, batch)
        results = []
        for p, g in zip(probs, gate.tolist()):
            values, indices = p.topk(top_k)
            top = [(self.classes[i], v) for v, i in zip(values.tolist(), indices.tolist())]
            if g < self.min_animal_score:
                status = "not_animal"
            elif top[0][1] < self.min_confidence:
                status = "uncertain"
            else:
                status = "ok"
            results.append(dict(label=top[0][0], index=indices[0].item(), confidence=top[0][1],
                                top=top, animal_score=g, status=status))
        return results


if __name__ == "__main__":
    predictor = Predictor()
    for arg in sys.argv[1:]:
        try:
            r = predictor.predict([load_upload(Path(arg).read_bytes(), arg)])[0]
        except (InvalidImage, OSError) as e:
            print(e)
            continue
        print(f"{arg}: {r['label']} {r['confidence']:.1%} [{r['status']}]")
        for name, p in r["top"]:
            print(f"    {name:22s} {p:.1%}")
