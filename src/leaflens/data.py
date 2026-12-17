"""Datasets and transforms driven by CSV manifests (path, label, split)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def load_classes() -> list[str]:
    return json.loads((DATA / "classes.json").read_text())


def read_manifest(path: Path, split: str | None = None) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [r for r in rows if split is None or r["split"] == split]


class ManifestDataset(Dataset):
    def __init__(self, rows: list[dict], image_root: Path, classes: list[str], transform):
        self.rows = rows
        self.root = Path(image_root)
        self.idx = {c: i for i, c in enumerate(classes)}
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        r = self.rows[i]
        img = Image.open(self.root / r["path"]).convert("RGB")
        return self.transform(img), self.idx[r["label"]]


def eval_transform(size: int = 224):
    return T.Compose([T.Resize(int(size * 256 / 224)), T.CenterCrop(size), T.ToTensor(), T.Normalize(MEAN, STD)])


def light_train_transform(size: int = 224):
    """The usual recipe: random crop and flip. This is the baseline."""
    return T.Compose([
        T.RandomResizedCrop(size, scale=(0.6, 1.0)),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])


def field_train_transform(size: int = 224):
    """Augmentation aimed at the lab-to-field gap: framing, light, blur, colour, occlusion."""
    return T.Compose([
        T.RandomResizedCrop(size, scale=(0.25, 1.0), ratio=(0.6, 1.6)),
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),
        T.RandomRotation(30),
        T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.05),
        T.RandomApply([T.GaussianBlur(9, sigma=(0.1, 3.0))], p=0.3),
        T.RandomGrayscale(p=0.05),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
        T.RandomErasing(p=0.25, scale=(0.02, 0.15)),
    ])


def denormalize(x: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(MEAN, device=x.device).view(-1, 1, 1)
    std = torch.tensor(STD, device=x.device).view(-1, 1, 1)
    return (x * std + mean).clamp(0, 1)
