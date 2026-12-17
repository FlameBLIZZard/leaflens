"""Extract PlantVillage (color) and build a leaf-grouped train/val/test manifest.

PlantVillage often has several photos of the SAME physical leaf. If photos of one leaf
land in both train and test, test accuracy measures memorisation of that leaf, not
generalisation. The dataset ships a leaf map (image id -> class:::leaf number); this
script checks the official split for leaf overlap and builds its own split in which
every leaf is in exactly one of train / val / test.

Writes data/plantvillage/<class>/<file>.jpg, data/manifests/plantvillage.csv and
results/plantvillage_split.json.
"""

from __future__ import annotations

import csv
import json
import random
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "plantvillage"
MANIFESTS = ROOT / "data" / "manifests"
RESULTS = ROOT / "results"
SEED = 1337
VAL_SHARE, TEST_SHARE = 0.1, 0.2


def image_key(filename: str) -> str:
    """'uuid___Mary_HL 9155.JPG' -> 'mary_hl 9155' (the leaf map's key)."""
    stem = Path(filename).stem
    tail = stem.split("___", 1)[1] if "___" in stem else stem
    tail = re.sub(r"(_final_masked)$", "", tail, flags=re.I)
    return tail.strip().lower()


def main() -> None:
    zf = zipfile.ZipFile(RAW / "plantvillage.zip")
    members = [m for m in zf.namelist() if m.startswith("raw/color/") and not m.endswith("/")]
    OUT.mkdir(parents=True, exist_ok=True)
    if not any(OUT.iterdir()):
        for m in members:
            rel = Path(m).relative_to("raw/color")
            dst = OUT / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(m) as src, open(dst, "wb") as f:
                f.write(src.read())
    print(f"images: {len(members):,}")

    leaf_map: dict[str, list[str]] = json.loads((RAW / "leaf-map.json").read_text())

    rows = []
    unmapped = 0
    for m in members:
        rel = Path(m).relative_to("raw/color")
        cls = rel.parts[0]
        key = image_key(rel.name)
        leaf = None
        for entry in leaf_map.get(key, []):
            c, _, n = entry.partition(":::")
            if c == cls:
                leaf = f"{cls}:::{n}"
                break
        if leaf is None:
            unmapped += 1
            leaf = f"{cls}:::img:{key}"  # no leaf info: treat the image as its own leaf
        rows.append({"path": str(rel).replace("\\", "/"), "label": cls, "leaf": leaf})

    # How leaky is the official split?
    official = {}
    for split in ["train", "test"]:
        for line in (RAW / f"color_{split}.txt").read_text().splitlines():
            if line.strip():
                official[line.strip().replace("raw/color/", "")] = split
    leaf_splits: defaultdict[str, set] = defaultdict(set)
    for r in rows:
        s = official.get(r["path"])
        if s:
            leaf_splits[r["leaf"]].add(s)
    test_rows = [r for r in rows if official.get(r["path"]) == "test"]
    leaked = sum(1 for r in test_rows if len(leaf_splits[r["leaf"]]) > 1)

    # Leaf-grouped split, stratified by class.
    rng = random.Random(SEED)
    by_class: defaultdict[str, list[str]] = defaultdict(list)
    for leaf in sorted({r["leaf"] for r in rows}):
        by_class[leaf.split(":::")[0]].append(leaf)
    assign: dict[str, str] = {}
    for cls, leaves in by_class.items():
        rng.shuffle(leaves)
        n_test = max(1, round(len(leaves) * TEST_SHARE))
        n_val = max(1, round(len(leaves) * VAL_SHARE))
        for i, leaf in enumerate(leaves):
            assign[leaf] = "test" if i < n_test else "val" if i < n_test + n_val else "train"
    for r in rows:
        r["split"] = assign[r["leaf"]]

    MANIFESTS.mkdir(parents=True, exist_ok=True)
    with open(MANIFESTS / "plantvillage.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["path", "label", "leaf", "split"])
        w.writeheader()
        w.writerows(rows)

    classes = sorted({r["label"] for r in rows})
    counts = Counter(r["split"] for r in rows)
    stats = {
        "images": len(rows),
        "classes": len(classes),
        "leaves": len(assign),
        "images_without_leaf_id": unmapped,
        "official_split": {
            "train": sum(1 for v in official.values() if v == "train"),
            "test": len(test_rows),
            "test_images_whose_leaf_is_also_in_train": leaked,
            "test_leak_pct": round(100 * leaked / max(1, len(test_rows)), 1),
        },
        "leaf_grouped_split": dict(counts),
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "plantvillage_split.json").write_text(json.dumps(stats, indent=2))
    (ROOT / "data" / "classes.json").write_text(json.dumps(classes, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
