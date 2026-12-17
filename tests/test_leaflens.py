import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from leaflens.data import (  # noqa: E402
    ManifestDataset, denormalize, eval_transform, field_train_transform, light_train_transform,
)

PLANTVILLAGE_CLASSES = json.loads((ROOT / "tests" / "classes.json").read_text())


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_plantdoc_mapping_targets_real_classes_and_is_one_to_one():
    mapping = load_script("prepare_plantdoc").MAPPING
    assert len(mapping) == 28
    assert set(mapping.values()) <= set(PLANTVILLAGE_CLASSES)
    assert len(set(mapping.values())) == len(mapping), "two PlantDoc folders map to one class"


def test_pp2021_mapping_targets_apple_classes():
    mapping = load_script("prepare_pp2021").MAPPING
    assert set(mapping.values()) <= set(PLANTVILLAGE_CLASSES)
    assert all(v.startswith("Apple___") for v in mapping.values())


def test_leaf_key_matches_leaf_map_format():
    key = load_script("prepare_plantvillage").image_key
    assert key("a37f34f7-022d-461a-8a3d-95f5cd774e35___Mary_HL 9155.JPG") == "mary_hl 9155"
    assert key("0a5e9323___RS_HL 5413_final_masked.jpg") == "rs_hl 5413"


def test_transforms_give_normalized_224_tensors():
    img = Image.fromarray((np.random.rand(300, 260, 3) * 255).astype(np.uint8))
    for tf in (eval_transform(), light_train_transform(), field_train_transform()):
        x = tf(img)
        assert x.shape == (3, 224, 224)
        assert x.dtype == torch.float32
    back = denormalize(eval_transform()(img))
    assert back.min() >= 0 and back.max() <= 1


def test_manifest_dataset_reads_images_and_labels(tmp_path):
    (tmp_path / "a").mkdir()
    Image.new("RGB", (64, 64), (0, 128, 0)).save(tmp_path / "a" / "x.jpg")
    ds = ManifestDataset([{"path": "a/x.jpg", "label": "B"}], tmp_path, ["A", "B"], eval_transform())
    x, y = ds[0]
    assert x.shape == (3, 224, 224) and y == 1


def test_abstain_threshold_math():
    at_threshold = load_script("abstain").at_threshold
    conf = np.array([0.9, 0.8, 0.4, 0.3])
    ok = np.array([True, True, False, True])
    assert at_threshold(conf, ok, 0.5) == (0.5, 1.0)
    cov, acc = at_threshold(conf, ok, 0.0)
    assert cov == 1.0 and acc == 0.75
