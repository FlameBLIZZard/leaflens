# LeafLens

[![ci](https://github.com/FlameBLIZZard/leaflens/actions/workflows/ci.yml/badge.svg)](https://github.com/FlameBLIZZard/leaflens/actions/workflows/ci.yml) ![Python 3.12](https://img.shields.io/badge/python-3.12-blue) ![License: MIT](https://img.shields.io/badge/license-MIT-green)

**Live demo:** https://flameblizzard.github.io/leaflens/ (the model runs in your browser; nothing is uploaded).

Crop-disease detection that is tested on **real field photos**, not only on lab photos.

Models trained on PlantVillage routinely report 99%+ accuracy. PlantVillage photos are
single leaves on a plain grey background, so that number says little about a photo taken
in a field. LeafLens measures the gap, finds out where it comes from, and closes part of it.

## Results

Every number below is produced by a script in `scripts/` and saved in `results/`.
All three models are EfficientNet-B0 (ImageNet weights from `timm`), 38 classes, trained
on one AMD RX 7900 XTX (ROCm 7.2.1 on Windows).

| Test set | Photos | Baseline | + field augmentation | + field fine-tuning |
|---|---:|---:|---:|---:|
| PlantVillage lab test (split by leaf) | 10,873 | **99.6%** | 99.5% | **99.5%** |
| PlantDoc field test | 225 | **25.8%** | 32.4% | **70.2%** |
| Plant Pathology 2021 orchard photos (never trained on) | 1,450 | **21.7%** | 31.5% | **52.6%** |
| Field mistakes that name the wrong crop (PlantDoc test) | | 54.7% | 38.7% | 16.0% |
| Training time | | 10.3 min | 10.5 min | 14.3 min |

- **Baseline:** PlantVillage only, light augmentation (random crop, flip), 5 epochs,
  checkpoint chosen on PlantVillage validation.
- **+ field augmentation:** same data, augmentation aimed at field conditions (tight and
  loose framing, rotation, colour and light jitter, blur, random erasing). No field photos.
- **+ field fine-tuning:** the augmentation plus the 1,869 PlantDoc *training* photos
  (oversampled 4x), 6 epochs, checkpoint chosen on the PlantDoc *validation* split.
  The PlantDoc test split and the orchard photos are never used for training or selection.

The orchard set is the most honest number: it comes from a different dataset and
different photographers, and the model saw none of it.

### Where does the field drop come from?

`scripts/background_test.py` uses PlantVillage's segmented copies (same leaf, background
removed) on 3,000 lab **test** leaves:

| Same lab test leaves | Baseline | Final model |
|---|---:|---:|
| As photographed (grey lab background) | 99.5% | 99.6% |
| Background blacked out | 79.4% | 87.9% |
| Pasted onto a field background | 73.0% | 78.3% |

The baseline loses 27 points when only the background changes, so it partly learned the
lab background. That explains part of the field drop, not all of it: field photos also
have several leaves, hands, shadows, other framing and earlier or later disease stages.
Grad-CAM grids (`results/gradcam_*.png`) show both kinds of failure.

![Grad-CAM, baseline on PlantDoc test](results/gradcam_baseline_plantdoc_test.png)

### "Not sure" option

`scripts/abstain.py` picks a confidence threshold on PlantDoc **validation** so that
answered photos are 90% correct (threshold 0.75), then applies it unchanged:

| Set | Answered | Accuracy on answered | Accuracy on all |
|---|---:|---:|---:|
| PlantDoc validation (where it was chosen) | 49.8% | 90.1% | 72.3% |
| PlantDoc test | 52.9% | 89.9% | 70.2% |
| Orchard photos | 29.4% | 70.0% | 52.6% |

It holds on PlantDoc test. It does **not** transfer to the orchard photos: the model is
over-confident on a dataset it has never seen, so a deployment would need a threshold
re-checked on its own photos.

### Deployment model (ONNX)

`scripts/export_onnx.py`, CPU latency = median of 200 single-image runs, ONNX Runtime,
AMD Ryzen 9 9900X:

| Model | Size | CPU latency | PlantDoc test | Orchard |
|---|---:|---:|---:|---:|
| FP32 | 16.2 MB | 3.4 ms | 70.7% | 51.9% |
| INT8 (static, QDQ, per-channel, percentile calibration) | 4.9 MB | 3.4 ms | 64.9% | 46.8% |

INT8 makes the model 3.3x smaller but not faster on this desktop CPU, and costs about
6 points. MinMax and entropy calibration cost 24 points (46.2%); keeping the depthwise
convolutions in FP32 broke the graph. The demo uses FP32.

## Data

| Set | Use | Notes |
|---|---|---|
| [PlantVillage](https://huggingface.co/datasets/mohanty/PlantVillage) (CC BY-SA 3.0) | train / val / lab test | 54,305 colour photos, 38 classes. Split 70/10/20 **by physical leaf** using the dataset's leaf map, so photos of one leaf never land in both train and test (21,324 leaves). |
| [PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset) (CC BY 4.0) | field train / val / test | 27 folders mapped by hand to 28 PlantVillage classes (`scripts/prepare_plantdoc.py`). The official test folder stays the test set; 20% of train becomes validation. 11 test photos that were byte-identical copies of training photos were removed. |
| [Plant Pathology 2021](https://huggingface.co/datasets/timm/plant-pathology-2021) (Apache 2.0) | second field test only | Validation split, single-label photos of 4 classes with a PlantVillage match: healthy, scab, rust, frog-eye leaf spot (= apple black rot). 1,450 photos. |

10 PlantVillage classes have no field photos in either set, so field accuracy covers 28 of
38 classes; the model still chooses among all 38.

## Reproduce

```bash
python -m venv .venv && .venv/Scripts/activate      # Python 3.12
# PyTorch: AMD ROCm wheels on Windows (repo.radeon.com/rocm/windows), or CUDA/CPU wheels elsewhere
pip install torch torchvision
pip install -e ".[dev,demo]"

# raw data into data/raw/ (~4 GB):
#   PlantVillage: data.zip, splits/color_*.txt, leaf_grouping/leaf-map.json from
#                 huggingface.co/datasets/mohanty/PlantVillage
#   PlantDoc:     git clone https://github.com/pratikkayal/PlantDoc-Dataset data/raw/plantdoc
#                 (on Windows a few file names contain '?'; extract the blobs with safe names)
#   PP2021:       data/validation-*.parquet from huggingface.co/datasets/timm/plant-pathology-2021
python scripts/prepare_plantvillage.py
python scripts/prepare_plantdoc.py
python scripts/prepare_pp2021.py

python scripts/train.py --run baseline --aug light --epochs 5
python scripts/train.py --run aug --aug field --epochs 5
python scripts/train.py --run field --aug field --extra plantdoc --epochs 6
python scripts/evaluate.py --run baseline        # likewise aug, field
python scripts/background_test.py --run baseline
python scripts/gradcam.py --run baseline --set plantdoc_test
python scripts/abstain.py --run field --target 0.90
python scripts/export_onnx.py --run field
python app.py                                    # Gradio demo
pytest
```

### ROCm on Windows notes

Training on an RX 7900 XTX with ROCm 7.2.1 for Windows needed three work-arounds
(`src/leaflens/rocm_fix.py`, `scripts/train.py`):

1. MIOpen's batch-norm kernel fails to compile, so batch norm runs through PyTorch's own kernel.
2. Without a device sync between `loss.backward()` and `optimizer.step()` the loss became NaN
   by step 2; with the sync, the same batches train cleanly.
3. MIOpen's default exhaustive kernel search hung for minutes; `MIOPEN_FIND_MODE=FAST` avoids it.

Spawning evaluation data-loader workers next to the persistent training workers also
deadlocked on Windows, so evaluation loads images in the main process.

## License

Code: MIT. Datasets keep their own licenses (above).
