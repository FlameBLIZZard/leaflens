"""Grad-CAM: where in the photo does the model look?

  python scripts/gradcam.py --run baseline --set plantdoc_test --n 16

Saves a grid (photo | heat map, true and predicted class) to results/gradcam_<run>_<set>.png.
Mistakes are shown first, then correct predictions. The CAM is computed for the
predicted class at the last convolutional block (conv_head for EfficientNet).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import timm
import torch
import torch.nn.functional as F

from leaflens import rocm_fix
from leaflens.data import DATA, ManifestDataset, denormalize, eval_transform, read_manifest

ROOT = Path(__file__).resolve().parents[1]
SETS = {
    "lab_test": ("plantvillage.csv", "test", "plantvillage"),
    "plantdoc_test": ("plantdoc.csv", "test", "plantdoc"),
    "pp2021_test": ("pp2021.csv", "test", "pp2021"),
}


class GradCAM:
    def __init__(self, model, layer):
        self.model = model
        self.acts = self.grads = None
        layer.register_forward_hook(lambda m, i, o: setattr(self, "acts", o))
        layer.register_full_backward_hook(lambda m, gi, go: setattr(self, "grads", go[0]))

    def __call__(self, x: torch.Tensor):
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x)
        pred = logits.argmax(1)
        logits.gather(1, pred[:, None]).sum().backward()
        weights = self.grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.acts).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
        cam = cam / cam.flatten(1).amax(1).clamp_min(1e-8)[:, None, None]
        return cam.detach(), pred.detach(), torch.softmax(logits, 1).max(1).values.detach()


def short(name: str) -> str:
    crop, _, disease = name.partition("___")
    return f"{crop.split('_')[0].split(',')[0]}: {disease.replace('_', ' ').strip()}"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--set", default="plantdoc_test", choices=list(SETS))
    p.add_argument("--n", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    rocm_fix.apply()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(ROOT / "checkpoints" / args.run / "best.pt", map_location="cpu")
    classes = ckpt["classes"]
    model = timm.create_model(ckpt["arch"], pretrained=False, num_classes=len(classes))
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    cam = GradCAM(model, model.conv_head)

    csv_name, split, folder = SETS[args.set]
    rows = read_manifest(DATA / "manifests" / csv_name, split)
    rng = np.random.default_rng(args.seed)
    idx = rng.permutation(len(rows))[: args.n * 4]
    ds = ManifestDataset([rows[i] for i in idx], DATA / folder, classes, eval_transform())
    xs = torch.stack([ds[i][0] for i in range(len(ds))]).to(device)
    ys = torch.tensor([ds[i][1] for i in range(len(ds))])

    cams, preds, confs = [], [], []
    for b in range(0, len(xs), 16):
        c, pr, cf = cam(xs[b:b + 16])
        cams.append(c.cpu()); preds.append(pr.cpu()); confs.append(cf.cpu())
    cams, preds, confs = torch.cat(cams), torch.cat(preds), torch.cat(confs)
    wrong = (preds != ys).nonzero().flatten().tolist()
    right = (preds == ys).nonzero().flatten().tolist()
    order = (wrong + right)[: args.n]

    cols = 4
    rows_n = (len(order) + cols - 1) // cols
    fig, axes = plt.subplots(rows_n, cols * 2, figsize=(cols * 2 * 2.1, rows_n * 2.5))
    for k, i in enumerate(order):
        img = denormalize(xs[i].cpu()).permute(1, 2, 0).numpy()
        r, c = divmod(k, cols)
        a1, a2 = axes[r, c * 2], axes[r, c * 2 + 1]
        a1.imshow(img)
        a2.imshow(img)
        a2.imshow(cams[i].numpy(), cmap="jet", alpha=0.45)
        ok = preds[i] == ys[i]
        a1.set_title(f"true: {short(classes[ys[i]])}", fontsize=6.5)
        a2.set_title(f"pred: {short(classes[preds[i]])} ({confs[i]:.0%})", fontsize=6.5,
                     color="#1b5e20" if ok else "#b71c1c")
        for a in (a1, a2):
            a.axis("off")
    for k in range(len(order), rows_n * cols):
        r, c = divmod(k, cols)
        axes[r, c * 2].axis("off"); axes[r, c * 2 + 1].axis("off")
    fig.suptitle(f"Grad-CAM, {args.run} model on {args.set} (mistakes first)", fontsize=10)
    fig.tight_layout()
    out = ROOT / "results" / f"gradcam_{args.run}_{args.set}.png"
    fig.savefig(out, dpi=130)
    print(f"wrote {out}: {len(wrong)} mistakes among {len(xs)} sampled", flush=True)


if __name__ == "__main__":
    main()
    os._exit(0)
