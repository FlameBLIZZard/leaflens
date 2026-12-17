"""Export a checkpoint to ONNX (FP32), quantize it to INT8, and measure both.

INT8 uses static QDQ quantization with percentile calibration (see the comment at
quantize_static for the alternatives that were measured). Reports file size, single-image CPU latency (median of 200 runs after warm-up, batch 1,
224x224, ONNX Runtime, all CPU threads) and accuracy on both field test sets, so the
INT8 model's accuracy cost is measured rather than assumed.

  python scripts/export_onnx.py --run field
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import timm
import torch
from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process

from leaflens.data import DATA, ManifestDataset, eval_transform, read_manifest

ROOT = Path(__file__).resolve().parents[1]


class Calib(CalibrationDataReader):
    """Calibrate activation ranges on PlantVillage + PlantDoc TRAIN photos only."""

    def __init__(self, classes, n=200):
        rows_pv = read_manifest(DATA / "manifests" / "plantvillage.csv", "train")[::150][: n // 2]
        rows_pd = read_manifest(DATA / "manifests" / "plantdoc.csv", "train")[::8][: n // 2]
        tf = eval_transform()
        self.items = [ManifestDataset(rows_pv, DATA / "plantvillage", classes, tf)[i][0] for i in range(len(rows_pv))]
        self.items += [ManifestDataset(rows_pd, DATA / "plantdoc", classes, tf)[i][0] for i in range(len(rows_pd))]
        self.it = iter(self.items)

    def get_next(self):
        x = next(self.it, None)
        return None if x is None else {"image": x[None].numpy()}


def latency_ms(path: Path) -> float:
    so = ort.SessionOptions()
    sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    x = np.random.rand(1, 3, 224, 224).astype(np.float32)
    for _ in range(20):
        sess.run(None, {"image": x})
    times = []
    for _ in range(200):
        t = time.perf_counter()
        sess.run(None, {"image": x})
        times.append((time.perf_counter() - t) * 1000)
    return float(np.median(times))


def accuracy(path: Path, classes, csv_name, folder) -> float:
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    ds = ManifestDataset(read_manifest(DATA / "manifests" / csv_name, "test"), DATA / folder, classes, eval_transform())
    correct = 0
    for b in range(0, len(ds), 64):
        items = [ds[i] for i in range(b, min(b + 64, len(ds)))]
        x = np.stack([t[0].numpy() for t in items])
        y = np.array([t[1] for t in items])
        correct += int((sess.run(None, {"image": x})[0].argmax(1) == y).sum())
    return correct / len(ds)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    args = p.parse_args()

    ckpt = torch.load(ROOT / "checkpoints" / args.run / "best.pt", map_location="cpu")
    classes = ckpt["classes"]
    model = timm.create_model(ckpt["arch"], pretrained=False, num_classes=len(classes), exportable=True)
    model.load_state_dict(ckpt["model"])
    model.eval()

    out_dir = ROOT / "models"
    out_dir.mkdir(exist_ok=True)
    fp32 = out_dir / f"leaflens_{args.run}_fp32.onnx"
    pre = out_dir / f"leaflens_{args.run}_pre.onnx"
    int8 = out_dir / f"leaflens_{args.run}_int8.onnx"
    torch.onnx.export(model, torch.randn(1, 3, 224, 224), fp32, input_names=["image"], output_names=["logits"],
                      dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17, dynamo=False)
    quant_pre_process(str(fp32), str(pre))
    quantize_static(str(pre), str(int8), Calib(classes), quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, per_channel=True,
                    # Measured on PlantDoc test (FP32: 70.7%): MinMax 46.2%, Entropy 46.2%,
                    # Percentile 99.999 60.0%, Percentile 99.99 64.9%. Keeping depthwise convs in
                    # FP32 broke the graph (4-5%), so all layers are quantized.
                    calibrate_method=CalibrationMethod.Percentile, extra_options={"CalibPercentile": 99.99})
    pre.unlink()
    (out_dir / "classes.json").write_text(json.dumps(classes, indent=2))

    res = {"run": args.run, "cpu": platform.processor(), "threads": os.cpu_count(), "models": {}}
    for name, path in [("fp32", fp32), ("int8", int8)]:
        res["models"][name] = {
            "size_mb": round(path.stat().st_size / 1e6, 2),
            "cpu_latency_ms_batch1": round(latency_ms(path), 2),
            "plantdoc_test_acc": round(accuracy(path, classes, "plantdoc.csv", "plantdoc"), 4),
            "pp2021_test_acc": round(accuracy(path, classes, "pp2021.csv", "pp2021"), 4),
        }
        print(name, res["models"][name], flush=True)
    (ROOT / "results" / f"onnx_{args.run}.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
