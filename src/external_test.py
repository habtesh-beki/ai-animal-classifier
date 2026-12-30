"""Phase 9: test on pictures from a different source (Wikipedia's lead photo of each animal).

These are few (one per class) and some are collages or drawings, so read the result as a
sanity check, not as a second test score.

    python -m src.external_test
"""
import time
from urllib.parse import quote

import pandas as pd
import requests

import config
from src.dataset import HEADERS, dhash
from src.predict import Predictor
from src.preprocessing import InvalidImage, load_upload

OUT = config.DATA_DIR / "external"


def fetch(label: str, sci: str):
    path = OUT / (label.lower().replace(" ", "_") + ".jpg")
    if path.exists():
        return path
    time.sleep(1)
    try:
        page = requests.get("https://en.wikipedia.org/api/rest_v1/page/summary/" + quote(sci),
                            headers=HEADERS, timeout=30)
        page.raise_for_status()
        url = page.json()["thumbnail"]["source"]
        image = requests.get(url, headers=HEADERS, timeout=60)
        image.raise_for_status()
    except (requests.RequestException, KeyError) as e:
        print(f"no picture for {label}: {e}")
        return None
    path.write_bytes(image.content)
    return path


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    predictor = Predictor()
    used = set(pd.read_csv(config.MANIFEST)["dhash"].astype(str))
    rows = []
    for label, sci, _ in config.CLASSES:
        if label not in predictor.classes or (path := fetch(label, sci)) is None:
            continue
        try:
            image = load_upload(path.read_bytes(), label)
        except InvalidImage as e:
            print(e)
            continue
        if dhash(path) in used:
            continue
        r = predictor.predict([image])[0]
        rows.append(dict(animal=label, predicted=r["label"], confidence=round(r["confidence"], 3),
                         status=r["status"], top1=r["label"] == label,
                         top5=label in [n for n, _ in r["top"]]))
    table = pd.DataFrame(rows)
    table.to_csv(config.REPORT_DIR / "external_test.csv", index=False)
    print(f"{len(table)} external images: top-1 {table.top1.mean():.1%}, top-5 {table.top5.mean():.1%}")
    print(table[~table.top1].to_string(index=False))


if __name__ == "__main__":
    main()
