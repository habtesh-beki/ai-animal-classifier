"""Build the dataset from iNaturalist, split it without leakage, and serve it to PyTorch.

    python -m src.dataset collect    # query the API for photo metadata
    python -m src.dataset download   # fetch and resize the photos
    python -m src.dataset split      # de-duplicate, split, plot distributions and samples
"""
import argparse
import hashlib
import io
import random
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests
from PIL import Image
from torch.utils.data import Dataset

import config

API = "https://api.inaturalist.org/v1"
HEADERS = {"User-Agent": "animal-classifier-edu/1.0"}
RAW_CSV = config.DATA_DIR / "raw_metadata.csv"


def api_get(path: str, **params) -> dict:
    """GET with polite pacing (about 1 request per second) and retries."""
    for attempt in range(5):
        time.sleep(1.1)
        try:
            r = requests.get(f"{API}/{path}", params=params, headers=HEADERS, timeout=60)
            if r.ok:
                return r.json()
            print(f"  HTTP {r.status_code}, retrying", flush=True)
        except requests.RequestException as e:
            print(f"  {e}, retrying", flush=True)
        time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"iNaturalist API failed for {path} {params}")


def taxon_id(name: str) -> int:
    results = api_get("taxa", q=name, per_page=30, is_active="true")["results"]
    for t in results:
        if t["name"] == name:
            return t["id"]
    raise RuntimeError(f"No exact taxon match for {name!r}")


def collect() -> None:
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    done = pd.read_csv(RAW_CSV) if RAW_CSV.exists() else pd.DataFrame(columns=["label"])
    rows = done.to_dict("records")
    finished = set(done["label"])

    for label, sci, flags in config.CLASSES:
        if label in finished:
            continue
        base = dict(taxon_id=taxon_id(sci), photo_license=config.LICENSES, photos="true",
                    per_page=200, order_by="random")
        if "d" not in flags:
            base["quality_grade"] = "research"
        if "a" in flags:
            base.update(term_id=1, term_value_id=2)          # life stage = adult
        # First prefer observations annotated "evidence = organism" (not tracks, scat, bones).
        queries = [dict(base, term_id=22, term_value_id=24)] if "a" not in flags else []
        queries += [base, base]

        seen, per_user, picked = set(), {}, []
        for q in queries:
            if len(picked) >= config.IMAGES_PER_CLASS:
                break
            for obs in api_get("observations", **q)["results"]:
                if len(picked) >= config.IMAGES_PER_CLASS:
                    break
                user = obs["user"]["id"]
                if obs["id"] in seen or per_user.get(user, 0) >= config.MAX_PER_OBSERVER:
                    continue
                photo = next((p for p in obs["photos"]
                              if p.get("license_code") in config.LICENSES.split(",")), None)
                if photo is None:
                    continue
                seen.add(obs["id"])
                per_user[user] = per_user.get(user, 0) + 1
                picked.append(dict(
                    label=label, scientific_name=sci, observation_id=obs["id"],
                    observer_id=user, photo_id=photo["id"], license=photo["license_code"],
                    attribution=photo.get("attribution", ""),
                    url=photo["url"].replace("/square.", "/medium.")))
        rows += picked
        pd.DataFrame(rows).to_csv(RAW_CSV, index=False)      # resumable
        print(f"{label:22s} {len(picked)} photos", flush=True)


def _fetch(row: dict) -> bool:
    path = config.DATA_DIR / row["path"]
    if path.exists():
        return True
    for attempt in range(3):
        try:
            r = requests.get(row["url"], headers=HEADERS, timeout=60)
            r.raise_for_status()
            img = Image.open(io.BytesIO(r.content)).convert("RGB")
            scale = config.STORE_SHORT_SIDE / min(img.size)
            if scale < 1:
                img = img.resize((round(img.width * scale), round(img.height * scale)),
                                 Image.LANCZOS)
            path.parent.mkdir(parents=True, exist_ok=True)
            img.save(path, "JPEG", quality=90)
            return True
        except Exception as e:                               # noqa: BLE001 - skip bad files
            error = e
            time.sleep(2 * (attempt + 1))
    print(f"failed {row['url']}: {error}", flush=True)
    return False


def download() -> None:
    df = pd.read_csv(RAW_CSV)
    slug = df["label"].str.lower().str.replace(r"[^a-z]+", "_", regex=True)
    df["path"] = "images/" + slug + "/" + df["photo_id"].astype(str) + ".jpg"
    with ThreadPoolExecutor(max_workers=6) as pool:
        ok = []
        for i, result in enumerate(pool.map(_fetch, df.to_dict("records")), 1):
            ok.append(result)
            if i % 1000 == 0:
                print(f"{i}/{len(df)}", flush=True)
    df[ok].to_csv(config.MANIFEST, index=False)
    print(f"downloaded {sum(ok)} of {len(df)}")


def dhash(path) -> str:
    """Perceptual hash: identical or re-encoded copies of a picture share it."""
    g = np.asarray(Image.open(path).convert("L").resize((9, 8), Image.LANCZOS), dtype=np.int16)
    return np.packbits(g[:, 1:] > g[:, :-1]).tobytes().hex()


def split() -> None:
    from sklearn.model_selection import StratifiedGroupKFold

    df = pd.read_csv(config.MANIFEST)
    before = len(df)
    df["md5"] = [hashlib.md5((config.DATA_DIR / p).read_bytes()).hexdigest() for p in df["path"]]
    df["dhash"] = [dhash(config.DATA_DIR / p) for p in df["path"]]
    df = df.drop_duplicates("md5").drop_duplicates("dhash").reset_index(drop=True)
    print(f"removed {before - len(df)} duplicates")

    counts = df["label"].value_counts()
    keep = counts[counts >= config.MIN_IMAGES_PER_CLASS].index
    print("dropped (too few images):", sorted(set(counts.index) - set(keep)))
    df = df[df["label"].isin(keep)].reset_index(drop=True)

    # 20 folds, grouped by photographer: 14 train, 3 val, 3 test (70/15/15).
    folds = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=config.SEED)
    df["split"] = "train"
    for i, (_, idx) in enumerate(folds.split(df, df["label"], groups=df["observer_id"])):
        if i < 6:
            df.loc[idx, "split"] = "test" if i < 3 else "val"
    sets = {s: set(g["observer_id"]) for s, g in df.groupby("split")}
    assert not (sets["train"] & sets["test"] or sets["train"] & sets["val"]
                or sets["val"] & sets["test"]), "observer leakage"
    df.to_csv(config.MANIFEST, index=False)

    table = df.groupby(["label", "split"]).size().unstack(fill_value=0)
    config.REPORT_DIR.mkdir(exist_ok=True)
    table.to_csv(config.REPORT_DIR / "class_distribution.csv")
    print(df["split"].value_counts().to_string())
    print(f"{df['label'].nunique()} classes, {len(df)} images")
    plot_overview(df, table)


def plot_overview(df: pd.DataFrame, table: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ax = table[["train", "val", "test"]].plot.bar(stacked=True, figsize=(24, 7), width=0.85)
    ax.set_title("Images per class and split")
    plt.tight_layout()
    plt.savefig(config.REPORT_DIR / "class_distribution.png", dpi=100)
    plt.close()

    labels = sorted(df["label"].unique())
    rng = random.Random(config.SEED)
    fig, axes = plt.subplots(len(labels), 6, figsize=(12, 2 * len(labels)))
    for row, label in zip(axes, labels):
        paths = df[(df.label == label) & (df.split == "train")]["path"].tolist()
        for ax, p in zip(row, rng.sample(paths, 6)):
            ax.imshow(Image.open(config.DATA_DIR / p))
            ax.set_xticks([])
            ax.set_yticks([])
        row[0].set_title(label, loc="left")
    plt.tight_layout()
    plt.savefig(config.REPORT_DIR / "samples.png", dpi=60)
    plt.close()


def load_split(name: str) -> tuple[pd.DataFrame, list[str]]:
    df = pd.read_csv(config.MANIFEST)
    classes = sorted(df["label"].unique())
    return df[df["split"] == name].reset_index(drop=True), classes


class AnimalDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, classes: list[str], transform):
        self.paths = [config.DATA_DIR / p for p in frame["path"]]
        index = {c: i for i, c in enumerate(classes)}
        self.targets = [index[c] for c in frame["label"]]
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as img:
            return self.transform(img.convert("RGB")), self.targets[i]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["collect", "download", "split"])
    {"collect": collect, "download": download, "split": split}[parser.parse_args().step]()
