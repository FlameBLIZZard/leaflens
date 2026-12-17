"""Does the model rely on PlantVillage's lab background?

PlantVillage also ships a 'segmented' copy of every photo: the same leaf with the
background blacked out. If the model used the background as a shortcut, accuracy on
the segmented copies of the lab TEST photos would fall. A second check pastes each
segmented leaf onto a random field-like background (a crop of a PlantDoc TRAIN photo,
never a test photo) to see how much a busy background alone costs.

  python scripts/background_test.py --run baseline

Writes results/background_<run>.json.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import random
import zipfile
from pathlib import Path

os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")

import numpy as np
import timm
import torch
from PIL import Image

from leaflens import rocm_fix
from leaflens.data import DATA, eval_transform, read_manifest

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--n", type=int, default=3000, help="lab test photos to use")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    rocm_fix.apply()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(ROOT / "checkpoints" / args.run / "best.pt", map_location="cpu")
    classes = ckpt["classes"]
    idx = {c: i for i, c in enumerate(classes)}
    model = timm.create_model(ckpt["arch"], pretrained=False, num_classes=len(classes))
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    tf = eval_transform()

    zf = zipfile.ZipFile(DATA / "raw" / "plantvillage.zip")
    seg_index = {}
    for name in zf.namelist():
        if name.startswith("raw/segmented/") and not name.endswith("/"):
            rel = Path(name).relative_to("raw/segmented")
            stem = rel.stem.removesuffix("_final_masked")
            seg_index[(rel.parts[0], stem)] = name

    rng = random.Random(args.seed)
    rows = [r for r in read_manifest(DATA / "manifests" / "plantvillage.csv", "test")
            if (r["label"], Path(r["path"]).stem) in seg_index]
    rng.shuffle(rows)
    rows = rows[: args.n]
    backgrounds = [DATA / "plantdoc" / r["path"] for r in read_manifest(DATA / "manifests" / "plantdoc.csv", "train")]

    def field_background(size):
        bg = Image.open(rng.choice(backgrounds)).convert("RGB")
        s = max(size[0] / bg.width, size[1] / bg.height)
        bg = bg.resize((max(size[0], round(bg.width * s)), max(size[1], round(bg.height * s))))
        x, y = rng.randint(0, bg.width - size[0]), rng.randint(0, bg.height - size[1])
        return bg.crop((x, y, x + size[0], y + size[1]))

    variants = {"original": [], "black_background": [], "field_background": []}
    labels = []
    for r in rows:
        orig = Image.open(DATA / "plantvillage" / r["path"]).convert("RGB")
        seg = Image.open(io.BytesIO(zf.read(seg_index[(r["label"], Path(r["path"]).stem)]))).convert("RGB")
        seg = seg.resize(orig.size)
        mask = Image.fromarray(((np.asarray(seg).max(axis=2) > 12) * 255).astype(np.uint8))
        pasted = Image.composite(seg, field_background(orig.size), mask)
        variants["original"].append(tf(orig))
        variants["black_background"].append(tf(seg))
        variants["field_background"].append(tf(pasted))
        labels.append(idx[r["label"]])
    y = torch.tensor(labels)

    out = {"run": args.run, "n": len(rows), "accuracy": {}}
    with torch.no_grad():
        for name, xs in variants.items():
            preds = []
            for b in range(0, len(xs), 128):
                x = torch.stack(xs[b:b + 128]).to(device)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                    preds.append(model(x).argmax(1).cpu())
            acc = (torch.cat(preds) == y).float().mean().item()
            out["accuracy"][name] = round(acc, 4)
            print(f"{name:17s} acc={acc:.4f}", flush=True)
    (ROOT / "results" / f"background_{args.run}.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
    os._exit(0)
