"""Data figures for the report (chapter 3): class counts, sample tiles, colour matching.

    python scripts/report_figures.py

Writes results/figures/{class_counts,samples,color_match}.png.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from src.dataset import ColorMatch, load_full_hf
from src.utils import load_config

OUT = "results/figures"


def main():
    cfg = load_config("configs/default.yaml")
    os.makedirs(OUT, exist_ok=True)
    split = pd.read_csv(cfg["data"]["split_file"])
    vn = split["image_id"].str.startswith("vn/")
    classes = sorted(split["class_name"].unique())
    hf, index = load_full_hf(cfg["data"]["hf_name"])
    rng = np.random.default_rng(42)

    # class counts: EuroSAT and Vietnam side by side
    eu_n = split[~vn]["class_name"].value_counts().reindex(classes)
    vn_n = split[vn]["class_name"].value_counts().reindex(classes).fillna(0)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, n, title, color in [(axes[0], eu_n, "EuroSAT RGB (27.000 ảnh)", "#4C72B0"),
                                (axes[1], vn_n, f"Việt Nam tự thu thập ({int(vn_n.sum())} ảnh)", "#DD8452")]:
        ax.barh(classes, n.values, color=color)
        for y, v in enumerate(n.values):
            ax.text(v, y, f" {int(v)}", va="center", fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.invert_yaxis()
        ax.set_xlim(0, n.max() * 1.18)
    axes[1].set_yticklabels([])
    fig.tight_layout()
    fig.savefig(f"{OUT}/class_counts.png", dpi=160)
    plt.close(fig)

    # samples: 2 EuroSAT + 2 Vietnam tiles per class
    fig, axes = plt.subplots(4, 10, figsize=(13, 5.8))
    for c, cls in enumerate(classes):
        eu_ids = rng.choice(split[~vn & (split["class_name"] == cls)]["image_id"], 2, replace=False)
        vn_ids = rng.choice(split[vn & (split["class_name"] == cls)]["image_id"], 2, replace=False)
        imgs = [hf[index[i]]["image"] for i in eu_ids] + \
               [Image.open(os.path.join(cfg["data"]["vietnam_dir"], i[3:])) for i in vn_ids]
        for r, img in enumerate(imgs):
            axes[r][c].imshow(img)
            axes[r][c].set_xticks([])
            axes[r][c].set_yticks([])
        axes[0][c].set_title(cls, fontsize=8)
    for r, label in enumerate(["EuroSAT", "EuroSAT", "Việt Nam", "Việt Nam"]):
        axes[r][0].set_ylabel(label, fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{OUT}/samples.png", dpi=160)
    plt.close(fig)

    # colour matching: Vietnam tile before / after, next to EuroSAT tiles of the same class
    with open(cfg["data"]["color_stats"]) as f:
        cm = ColorMatch(json.load(f))
    show = ["Forest", "AnnualCrop", "Residential", "River"]
    fig, axes = plt.subplots(3, len(show), figsize=(8, 6.4))
    for c, cls in enumerate(show):
        vn_id = rng.choice(split[vn & (split["class_name"] == cls)]["image_id"])
        eu_id = rng.choice(split[~vn & (split["class_name"] == cls)]["image_id"])
        raw = Image.open(os.path.join(cfg["data"]["vietnam_dir"], vn_id[3:])).convert("RGB")
        for r, img in enumerate([raw, cm(raw), hf[index[eu_id]]["image"]]):
            axes[r][c].imshow(img)
            axes[r][c].set_xticks([])
            axes[r][c].set_yticks([])
        axes[0][c].set_title(cls, fontsize=9)
    for r, label in enumerate(["Việt Nam (gốc)", "Việt Nam (sau khớp màu)", "EuroSAT"]):
        axes[r][0].set_ylabel(label, fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{OUT}/color_match.png", dpi=160)
    plt.close(fig)
    print(f"Saved figures to {OUT}/")


if __name__ == "__main__":
    main()
