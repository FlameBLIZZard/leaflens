"""Second, independent field test set: Plant Pathology 2021 (FGVC8) apple-orchard photos.

Uses only the dataset's validation split (1,864 photos, Apache-2.0, via timm on Hugging
Face), never for training or model selection. Photos are multi-label; only photos with
exactly ONE label that has a PlantVillage counterpart are kept:

  healthy            -> Apple___healthy
  scab               -> Apple___Apple_scab
  rust               -> Apple___Cedar_apple_rust
  frog_eye_leaf_spot -> Apple___Black_rot  (frog-eye leaf spot is the leaf symptom of
                                            black rot, Botryosphaeria obtusa)

'complex' and 'powdery_mildew' have no apple class in PlantVillage and are dropped.
Images are resized so the short side is 512 px (originals are ~4000 px).

Writes data/pp2021/<label>/<image_id>.jpg, data/manifests/pp2021.csv and
results/pp2021_mapping.json.
"""

from __future__ import annotations

import csv
import io
import json
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "pp2021"
OUT = ROOT / "data" / "pp2021"
NAMES = ["complex", "frog_eye_leaf_spot", "healthy", "powdery_mildew", "rust", "scab"]
MAPPING = {
    "healthy": "Apple___healthy",
    "scab": "Apple___Apple_scab",
    "rust": "Apple___Cedar_apple_rust",
    "frog_eye_leaf_spot": "Apple___Black_rot",
}


def main() -> None:
    rows, skipped = [], Counter()
    for f in sorted(RAW.glob("v*.parquet")):
        table = pq.read_table(f, columns=["image", "labels", "image_id"])
        for rec in table.to_pylist():
            labels = [NAMES[i] for i in rec["labels"]]
            if len(labels) != 1:
                skipped["multi_label"] += 1
                continue
            if labels[0] not in MAPPING:
                skipped[labels[0]] += 1
                continue
            cls = MAPPING[labels[0]]
            img = Image.open(io.BytesIO(rec["image"]["bytes"])).convert("RGB")
            scale = 512 / min(img.size)
            if scale < 1:
                img = img.resize((round(img.width * scale), round(img.height * scale)), Image.BICUBIC)
            rel = Path(cls) / f"{Path(rec['image_id']).stem}.jpg"
            (OUT / rel).parent.mkdir(parents=True, exist_ok=True)
            img.save(OUT / rel, quality=92)
            rows.append({"path": str(rel).replace("\\", "/"), "label": cls, "split": "test"})

    (ROOT / "data" / "manifests").mkdir(parents=True, exist_ok=True)
    with open(ROOT / "data" / "manifests" / "pp2021.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["path", "label", "split"])
        w.writeheader()
        w.writerows(rows)
    stats = {"mapping": MAPPING, "kept": len(rows), "per_class": dict(Counter(r["label"] for r in rows)),
             "skipped": dict(skipped)}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "pp2021_mapping.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
