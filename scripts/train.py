"""Fine-tune a pretrained EfficientNet on PlantVillage (optionally plus PlantDoc field photos).

Examples:
  python scripts/train.py --run baseline --aug light --epochs 5
  python scripts/train.py --run field --aug field --extra plantdoc --epochs 8
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")  # MIOpen's exhaustive kernel search hangs for minutes on Windows
from pathlib import Path

import timm
import torch
import torch.nn as nn
from torch.utils.data import ConcatDataset, DataLoader

from leaflens import rocm_fix
from leaflens.data import (
    DATA, ManifestDataset, eval_transform, field_train_transform, light_train_transform,
    load_classes, read_manifest,
)

ROOT = Path(__file__).resolve().parents[1]


@torch.no_grad()
def accuracy(model, loader, device) -> float:
    model.eval()
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            logits = model(x)
        correct += (logits.argmax(1) == y).sum().item()
        total += y.numel()
    model.train()
    return correct / max(1, total)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--arch", default="efficientnet_b0")
    p.add_argument("--aug", choices=["light", "field"], default="light")
    p.add_argument("--extra", choices=["none", "plantdoc"], default="none",
                   help="also train on the PlantDoc field-photo TRAIN split (never its test split)")
    p.add_argument("--extra-repeat", type=int, default=4, help="oversample the small field set")
    p.add_argument("--init", default="", help="start from this checkpoint instead of ImageNet weights")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    rocm_fix.apply()
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    classes = load_classes()
    tf = light_train_transform() if args.aug == "light" else field_train_transform()

    pv = DATA / "manifests" / "plantvillage.csv"
    train_sets = [ManifestDataset(read_manifest(pv, "train"), DATA / "plantvillage", classes, tf)]
    if args.extra == "plantdoc":
        pd_rows = read_manifest(DATA / "manifests" / "plantdoc.csv", "train")
        train_sets += [ManifestDataset(pd_rows, DATA / "plantdoc", classes, tf)] * args.extra_repeat
    train_ds = ConcatDataset(train_sets)
    val_ds = ManifestDataset(read_manifest(pv, "val"), DATA / "plantvillage", classes, eval_transform())
    pd_csv = DATA / "manifests" / "plantdoc.csv"
    pd_val = None
    if pd_csv.exists():
        pd_val = ManifestDataset(read_manifest(pd_csv, "val"), DATA / "plantdoc", classes, eval_transform())
    elif args.extra == "plantdoc":
        raise SystemExit("run scripts/prepare_plantdoc.py first")

    kw = dict(batch_size=args.batch_size, num_workers=args.workers, pin_memory=True, persistent_workers=True)
    train_dl = DataLoader(train_ds, shuffle=True, drop_last=True, **kw)
    # Eval loaders run in the main process: on Windows, spawning a second set of worker
    # processes next to the persistent training workers deadlocked (seen with py-spy).
    ekw = dict(batch_size=128, num_workers=0)
    val_dl = DataLoader(val_ds, shuffle=False, **ekw)
    pd_val_dl = DataLoader(pd_val, shuffle=False, **ekw) if pd_val else None

    model = timm.create_model(args.arch, pretrained=not args.init, num_classes=len(classes))
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location="cpu")["model"])
    model.to(device).to(memory_format=torch.channels_last)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps = args.epochs * len(train_dl)
    warm = min(500, steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm)))
    )
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)

    out = ROOT / "checkpoints" / args.run
    out.mkdir(parents=True, exist_ok=True)
    log = []
    best_key = -1.0
    t0 = time.time()
    print(f"train images={len(train_ds):,} val={len(val_ds):,} plantdoc_val={len(pd_val) if pd_val else 0:,} steps={steps:,}", flush=True)
    for epoch in range(args.epochs):
        for i, (x, y) in enumerate(train_dl):
            x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            y = y.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                loss = loss_fn(model(x), y)
            if not torch.isfinite(loss):
                bad_in = not torch.isfinite(x).all().item()
                raise SystemExit(f"non-finite loss at epoch {epoch} step {i} (lr {sched.get_last_lr()[0]:.2e}, "
                                 f"non-finite input: {bad_in})")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if rocm_fix.NEEDS_SYNC:
                torch.cuda.synchronize()  # see rocm_fix: without it AdamW reads unfinished gradients
            opt.step()
            sched.step()
            if i % 100 == 0 or (epoch == 0 and i < 100 and i % 10 == 0):
                print(f"epoch {epoch} step {i}/{len(train_dl)} loss {loss.item():.4f} {time.time() - t0:.0f}s", flush=True)
        lab = accuracy(model, val_dl, device)
        field = accuracy(model, pd_val_dl, device) if pd_val_dl else float("nan")
        rec = {"epoch": epoch, "lab_val_acc": round(lab, 4), "field_val_acc": round(field, 4) if field == field else None,
               "elapsed_s": round(time.time() - t0)}
        log.append(rec)
        print(rec, flush=True)
        # Model selection: baseline picks on lab val (what you'd do without field data);
        # field runs pick on the PlantDoc VAL split (never on test).
        key = field if args.extra == "plantdoc" else lab
        if key > best_key:
            best_key = key
            torch.save({"model": model.state_dict(), "arch": args.arch, "classes": classes, "epoch": epoch},
                       out / "best.pt")
    (out / "train_log.json").write_text(json.dumps({"args": vars(args), "log": log,
                                                    "minutes": round((time.time() - t0) / 60, 1)}, indent=2))


if __name__ == "__main__":
    main()
    # ROCm on Windows can hang during interpreter shutdown; everything is saved by now.
    os._exit(0)
