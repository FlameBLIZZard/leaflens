"""LeafLens demo: upload a leaf photo, get the top guesses or an honest "not sure".

  pip install -e ".[demo]"   # plus onnxruntime
  python app.py

Runs the exported ONNX model on the CPU (no GPU or PyTorch needed). The "not sure"
threshold is the one chosen on the PlantDoc validation set (results/abstain_field.json):
above it, answered field photos were about 90% correct.
"""

from __future__ import annotations

import json
from pathlib import Path

import gradio as gr
import numpy as np
import onnxruntime as ort
from PIL import Image

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "models" / "leaflens_field_fp32.onnx"
CLASSES = json.loads((ROOT / "models" / "classes.json").read_text())
THRESHOLD = json.loads((ROOT / "results" / "abstain_field.json").read_text())["threshold"]
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
session = ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])


def preprocess(img: Image.Image) -> np.ndarray:
    """Same as the evaluation transform: resize short side to 256, center-crop 224."""
    img = img.convert("RGB")
    s = 256 / min(img.size)
    img = img.resize((round(img.width * s), round(img.height * s)), Image.BILINEAR)
    left, top = (img.width - 224) // 2, (img.height - 224) // 2
    img = img.crop((left, top, left + 224, top + 224))
    x = (np.asarray(img, dtype=np.float32) / 255 - MEAN) / STD
    return x.transpose(2, 0, 1)[None]


def pretty(name: str) -> str:
    crop, _, disease = name.partition("___")
    return f"{crop.replace('_', ' ')}: {disease.replace('_', ' ').strip()}"


def predict(img: Image.Image):
    if img is None:
        return {}, ""
    logits = session.run(None, {"image": preprocess(img)})[0][0]
    p = np.exp(logits - logits.max())
    p /= p.sum()
    top = np.argsort(p)[::-1][:5]
    scores = {pretty(CLASSES[i]): float(p[i]) for i in top}
    if p[top[0]] >= THRESHOLD:
        verdict = f"**{pretty(CLASSES[top[0]])}** ({p[top[0]]:.0%} confident)"
    else:
        verdict = (f"**Not sure.** Best guess: {pretty(CLASSES[top[0]])} ({p[top[0]]:.0%}), below the "
                   f"{THRESHOLD:.0%} confidence needed to answer. Try a closer, well-lit photo of one leaf.")
    return scores, verdict


with gr.Blocks(title="LeafLens") as demo:
    gr.Markdown("# LeafLens\nCrop-disease detection for 38 PlantVillage classes (14 crops), tested on real field "
                "photos. It answers only when confident enough; otherwise it says it is not sure.")
    with gr.Row():
        inp = gr.Image(type="pil", label="Leaf photo")
        with gr.Column():
            verdict = gr.Markdown()
            out = gr.Label(num_top_classes=5, label="Top 5")
    examples = sorted((ROOT / "examples").glob("*.jpg"))
    if examples:  # the Hugging Face Space ships three PlantDoc field photos (CC BY 4.0)
        gr.Examples([[str(e)] for e in examples], inp, label="Field photos from PlantDoc (not seen in training)")
    inp.change(predict, inp, [out, verdict])

if __name__ == "__main__":
    demo.launch()
