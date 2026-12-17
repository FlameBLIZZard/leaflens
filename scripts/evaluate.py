"""Score a checkpoint on the lab test set and on both field test sets.

  python scripts/evaluate.py --run baseline

Every set is scored as a full 38-way prediction (the model is never told which crop
it is looking at). Writes results/eval_<run>.json and, for the threshold and error
analysis, results/preds_<run>_<set>.npz (softmax probabilities and labels).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")

import numpy as np
import timm
import torch
from torch.utils.data import DataLoader

from leaflens import rocm_fix
from leaflens.data import DATA, ManifestDataset, eval_transform, read_manifest

ROOT = Path(__file__).resolve().parents[1]
SETS = {
    "lab_test": ("plantvillage.csv", "test", "plantvillage"),
    "plantdoc_val": ("plantdoc.csv", "val", "plantdoc"),
    "plantdoc_test": ("plantdoc.csv", "test", "plantdoc"),
    "pp2021_test": ("pp2021.csv", "test", "pp2021"),
}


@torch.no_grad()
def predict(model, ds, device, batch_size=128):
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4)
    probs, labels = [], []
    for x, y in dl:
        x = x.to(device).to(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            logits = model(x)
        probs.append(torch.softmax(logits.float(), 1).cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(probs), np.concatenate(labels)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--sets", nargs="*", default=list(SETS))
    args = p.parse_args()

    rocm_fix.apply()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(ROOT / "checkpoints" / args.run / "best.pt", map_location="cpu")
    classes = ckpt["classes"]
    model = timm.create_model(ckpt["arch"], pretrained=False, num_classes=len(classes))
    model.load_state_dict(ckpt["model"])
    model.to(device).to(memory_format=torch.channels_last).eval()

    out = {"run": args.run, "checkpoint_epoch": ckpt["epoch"], "sets": {}}
    for name in args.sets:
        csv_name, split, folder = SETS[name]
        ds = ManifestDataset(read_manifest(DATA / "manifests" / csv_name, split), DATA / folder, classes,
                             eval_transform())
        probs, labels = predict(model, ds, device)
        pred = probs.argmax(1)
        correct = pred == labels
        per_class = {}
        for c in np.unique(labels):
            m = labels == c
            per_class[classes[c]] = {"n": int(m.sum()), "acc": round(float(correct[m].mean()), 4)}
        # Same crop, wrong disease vs wrong crop entirely: tells "can't see the disease"
        # apart from "doesn't even recognise the plant".
        crop = lambda i: classes[i].split("___")[0]
        wrong_crop = sum(crop(a) != crop(b) for a, b in zip(pred, labels))
        out["sets"][name] = {
            "n": int(len(labels)),
            "accuracy": round(float(correct.mean()), 4),
            "macro_accuracy": round(float(np.mean([v["acc"] for v in per_class.values()])), 4),
            "wrong_crop_pct": round(100 * wrong_crop / len(labels), 1),
            "per_class": per_class,
        }
        np.savez_compressed(ROOT / "results" / f"preds_{args.run}_{name}.npz", probs=probs, labels=labels)
        print(f"{name:14s} n={len(labels):6,d} acc={correct.mean():.4f} "
              f"macro={out['sets'][name]['macro_accuracy']:.4f} wrong_crop={out['sets'][name]['wrong_crop_pct']}%",
              flush=True)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / f"eval_{args.run}.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
    os._exit(0)
