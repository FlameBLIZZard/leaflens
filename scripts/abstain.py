"""The "not sure" option: answer only when the model is confident enough.

The threshold is picked on the PlantDoc VALIDATION set (never the test set): the
lowest confidence at which answered photos reach --target accuracy. It is then applied
unchanged to both field test sets, and the coverage (share of photos answered) and
accuracy on the answered photos are reported. Needs results/preds_<run>_*.npz from
scripts/evaluate.py.

  python scripts/abstain.py --run field --target 0.90
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load(run: str, name: str):
    d = np.load(ROOT / "results" / f"preds_{run}_{name}.npz")
    return d["probs"].max(1), d["probs"].argmax(1) == d["labels"]


def at_threshold(conf, correct, t):
    keep = conf >= t
    cov = keep.mean()
    acc = correct[keep].mean() if keep.any() else float("nan")
    return float(cov), float(acc)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--target", type=float, default=0.90)
    args = p.parse_args()

    conf_v, ok_v = load(args.run, "plantdoc_val")
    threshold = None
    for t in np.unique(conf_v):  # ascending: the lowest threshold that meets the target keeps the most photos
        cov, acc = at_threshold(conf_v, ok_v, t)
        if acc >= args.target and (ok_v[conf_v >= t].size >= 30):
            threshold = float(t)
            break
    if threshold is None:
        raise SystemExit(f"no threshold reaches {args.target:.0%} on plantdoc_val with 30+ photos answered")

    out = {"run": args.run, "target": args.target, "threshold": round(threshold, 4), "sets": {}}
    fig, ax = plt.subplots(figsize=(6, 4))
    for name in ["plantdoc_val", "plantdoc_test", "pp2021_test"]:
        conf, ok = load(args.run, name)
        cov, acc = at_threshold(conf, ok, threshold)
        out["sets"][name] = {"n": int(len(ok)), "all_accuracy": round(float(ok.mean()), 4),
                             "coverage": round(cov, 4), "answered_accuracy": round(acc, 4)}
        print(f"{name:14s} answers {cov:6.1%} of photos at {acc:6.1%} accuracy (all photos: {ok.mean():.1%})")
        ts = np.linspace(0, 1, 101)
        pts = [at_threshold(conf, ok, t) for t in ts]
        ax.plot([c for c, _ in pts], [a for _, a in pts], label=name)
    ax.axhline(args.target, color="gray", lw=0.8, ls="--")
    ax.set_xlabel("share of photos answered (coverage)")
    ax.set_ylabel("accuracy on answered photos")
    ax.set_title(f"{args.run}: accuracy vs coverage (threshold {threshold:.2f} from plantdoc_val)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ROOT / "results" / f"abstain_{args.run}.png", dpi=130)
    (ROOT / "results" / f"abstain_{args.run}.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
