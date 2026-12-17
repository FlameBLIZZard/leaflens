"""Map PlantDoc field photos onto PlantVillage's class names and build a manifest.

PlantDoc (Singh et al., 2020) has 27 classes of leaves photographed in real fields and
gardens. 26 of them have a matching PlantVillage class; 'Tomato two spotted spider mites
leaf' has only 2 test images, so it is kept but reported separately. The mapping is
written out explicitly so nothing is matched by guesswork; any folder missing from it
stops the script.

Splits: PlantDoc's own test folder stays the field TEST set (never trained on or used
for model selection). 20% of its train folder (stratified, seeded) becomes a field VAL
set for choosing checkpoints and the "not sure" threshold. Exact duplicate files are
removed from val/test when the same bytes also appear in train.

Writes data/plantdoc/<split>/<folder>/<file>, data/manifests/plantdoc.csv and
results/plantdoc_mapping.json.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "plantdoc"
OUT = ROOT / "data" / "plantdoc"
SEED = 1337
VAL_SHARE = 0.2
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

MAPPING = {
    "Apple Scab Leaf": "Apple___Apple_scab",
    "Apple leaf": "Apple___healthy",
    "Apple rust leaf": "Apple___Cedar_apple_rust",
    "Bell_pepper leaf": "Pepper,_bell___healthy",
    "Bell_pepper leaf spot": "Pepper,_bell___Bacterial_spot",
    "Blueberry leaf": "Blueberry___healthy",
    "Cherry leaf": "Cherry_(including_sour)___healthy",
    "Corn Gray leaf spot": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn leaf blight": "Corn_(maize)___Northern_Leaf_Blight",
    "Corn rust leaf": "Corn_(maize)___Common_rust_",
    "Peach leaf": "Peach___healthy",
    "Potato leaf early blight": "Potato___Early_blight",
    "Potato leaf late blight": "Potato___Late_blight",
    "Raspberry leaf": "Raspberry___healthy",
    "Soyabean leaf": "Soybean___healthy",
    "Squash Powdery mildew leaf": "Squash___Powdery_mildew",
    "Strawberry leaf": "Strawberry___healthy",
    "Tomato Early blight leaf": "Tomato___Early_blight",
    "Tomato Septoria leaf spot": "Tomato___Septoria_leaf_spot",
    "Tomato leaf": "Tomato___healthy",
    "Tomato leaf bacterial spot": "Tomato___Bacterial_spot",
    "Tomato leaf late blight": "Tomato___Late_blight",
    "Tomato leaf mosaic virus": "Tomato___Tomato_mosaic_virus",
    "Tomato leaf yellow virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato mold leaf": "Tomato___Leaf_Mold",
    "Tomato two spotted spider mites leaf": "Tomato___Spider_mites Two-spotted_spider_mite",
    "grape leaf": "Grape___healthy",
    "grape leaf black rot": "Grape___Black_rot",
}


def sha1(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()


def readable(path: Path) -> bool:
    try:
        with Image.open(path) as im:
            im.convert("RGB").load()
        return True
    except Exception:
        return False


def main() -> None:
    classes = set(json.loads((ROOT / "data" / "classes.json").read_text()))
    assert all(v in classes for v in MAPPING.values()), "mapping points at an unknown PlantVillage class"

    found = {s: sorted(d.name for d in (RAW / s).iterdir() if d.is_dir()) for s in ["train", "test"]}
    unknown = sorted(set(found["train"] + found["test"]) - set(MAPPING))
    if unknown:
        raise SystemExit(f"PlantDoc folders not in MAPPING: {unknown}")

    rows, dropped = [], Counter()
    for split in ["train", "test"]:
        for folder in found[split]:
            for f in sorted((RAW / split / folder).iterdir()):
                if f.suffix.lower() not in IMAGE_EXT:
                    continue
                if not readable(f):
                    dropped["unreadable"] += 1
                    continue
                rows.append({"src": f, "folder": folder, "label": MAPPING[folder],
                             "orig_split": split, "sha1": sha1(f)})

    train_hashes = {r["sha1"] for r in rows if r["orig_split"] == "train"}
    seen_eval: set[str] = set()
    kept = []
    for r in rows:
        if r["orig_split"] == "test":
            if r["sha1"] in train_hashes:
                dropped["test_duplicate_of_train"] += 1
                continue
            if r["sha1"] in seen_eval:
                dropped["test_duplicate_within_test"] += 1
                continue
            seen_eval.add(r["sha1"])
        kept.append(r)

    # Carve a field validation set out of PlantDoc train, by class, by unique image.
    rng = random.Random(SEED)
    by_label: defaultdict[str, list] = defaultdict(list)
    seen_train: set[str] = set()
    for r in kept:
        if r["orig_split"] == "train":
            if r["sha1"] in seen_train:
                dropped["train_duplicate_within_train"] += 1
                r["split"] = None
                continue
            seen_train.add(r["sha1"])
            by_label[r["label"]].append(r)
        else:
            r["split"] = "test"
    for label, items in by_label.items():
        rng.shuffle(items)
        n_val = round(len(items) * VAL_SHARE)
        for i, r in enumerate(items):
            r["split"] = "val" if i < n_val else "train"
    kept = [r for r in kept if r["split"]]

    if OUT.exists():
        shutil.rmtree(OUT)
    out_rows = []
    for r in kept:
        rel = Path(r["split"]) / r["folder"] / r["src"].name
        (OUT / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(r["src"], OUT / rel)
        out_rows.append({"path": str(rel).replace("\\", "/"), "label": r["label"], "split": r["split"]})

    (ROOT / "data" / "manifests").mkdir(parents=True, exist_ok=True)
    with open(ROOT / "data" / "manifests" / "plantdoc.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["path", "label", "split"])
        w.writeheader()
        w.writerows(out_rows)

    per_class = defaultdict(Counter)
    for r in out_rows:
        per_class[r["label"]][r["split"]] += 1
    stats = {
        "mapping": MAPPING,
        "classes_covered": len(per_class),
        "plantvillage_classes_without_field_photos": sorted(classes - set(per_class)),
        "images": dict(Counter(r["split"] for r in out_rows)),
        "dropped": dict(dropped),
        "per_class": {k: dict(v) for k, v in sorted(per_class.items())},
    }
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "plantdoc_mapping.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps({k: stats[k] for k in ["classes_covered", "images", "dropped",
                                            "plantvillage_classes_without_field_photos"]}, indent=2))


if __name__ == "__main__":
    main()
