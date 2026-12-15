"""Error-analysis gallery: real misclassified test images for the most common mix-ups.

    python -m src.gallery --model mobilenetv2 [--source vietnam] [--pairs 6] [--per-pair 5]

Needs results/<model>/predictions.csv from src.evaluate.
Writes results/<model>/errors_<source>.png: one row per (true -> predicted) pair, most frequent first,
each image titled with the model's confidence in its wrong answer.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

from src.dataset import VN_PREFIX, is_vietnam, load_full_hf
from src.utils import load_config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="run name, as in results/<model>/")
    parser.add_argument("--source", choices=["all", "eurosat", "vietnam"], default="all")
    parser.add_argument("--pairs", type=int, default=6)
    parser.add_argument("--per-pair", type=int, default=5)
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    res_dir = os.path.join(cfg["output"]["results_dir"], args.model)
    pred = pd.read_csv(os.path.join(res_dir, "predictions.csv"))
    vn = is_vietnam(pred["image_id"])
    if args.source != "all":
        pred = pred[vn if args.source == "vietnam" else ~vn]
    wrong = pred[pred["true"] != pred["pred"]]
    if wrong.empty:
        print("No mistakes in this selection.")
        return

    hf, index = load_full_hf(cfg["data"]["hf_name"])
    names = hf.features["label"].names
    pairs = wrong.groupby(["true", "pred"]).size().sort_values(ascending=False).head(args.pairs)

    def image(image_id):
        if image_id.startswith(VN_PREFIX):
            return Image.open(os.path.join(cfg["data"]["vietnam_dir"], image_id[len(VN_PREFIX):])).convert("RGB")
        return hf[index[image_id]]["image"].convert("RGB")

    fig, axes = plt.subplots(len(pairs), args.per_pair, figsize=(2 * args.per_pair, 2.3 * len(pairs)),
                             squeeze=False)
    for r, ((t, p), count) in enumerate(pairs.items()):
        rows = wrong[(wrong["true"] == t) & (wrong["pred"] == p)].sort_values("confidence", ascending=False)
        for c in range(args.per_pair):
            ax = axes[r][c]
            ax.axis("off")
            if c < len(rows):
                row = rows.iloc[c]
                ax.imshow(image(row["image_id"]))
                ax.set_title(f"conf {row['confidence']:.2f}", fontsize=8)
        axes[r][0].text(-0.1, 0.5, f"{names[t]}\n→ {names[p]}\n({count} images)", transform=axes[r][0].transAxes,
                        ha="right", va="center", fontsize=9)
    fig.suptitle(f"{args.model}: most common mistakes on the {args.source} test set "
                 f"(true → predicted; conf = probability given to the wrong class)", fontsize=10)
    fig.tight_layout()
    out = os.path.join(res_dir, f"errors_{args.source}.png")
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
