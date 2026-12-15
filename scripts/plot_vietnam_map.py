"""Map of the self-collected Vietnam tiles, coloured by class (figure for report section 3).

    python scripts/plot_vietnam_map.py

Reads data/vietnam/metadata.csv, writes results/vietnam_map.png.
Border: geoBoundaries VNM ADM0 (CC BY 4.0), downloaded once to data/vietnam/vietnam_border.geojson.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import requests

BORDER = "data/vietnam/vietnam_border.geojson"
BORDER_URL = ("https://github.com/wmgeolab/geoBoundaries/raw/main/releaseData/gbOpen/VNM/ADM0/"
              "geoBoundaries-VNM-ADM0_simplified.geojson")


def polygons(geojson):
    for feat in geojson["features"]:
        geom = feat["geometry"]
        polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
        for poly in polys:
            yield poly[0]  # outer ring


def main():
    if not os.path.exists(BORDER):
        r = requests.get(BORDER_URL, timeout=60)
        r.raise_for_status()
        with open(BORDER, "w") as f:
            f.write(r.text)
    with open(BORDER) as f:
        border = json.load(f)
    meta = pd.read_csv("data/vietnam/metadata.csv")

    fig, ax = plt.subplots(figsize=(7, 10))
    for ring in polygons(border):
        xs, ys = zip(*ring)
        ax.fill(xs, ys, color="#eeeeee", edgecolor="#888888", linewidth=0.6, zorder=0)
    cmap = plt.get_cmap("tab10")
    for i, (cls, part) in enumerate(meta.groupby("label")):
        ax.scatter(part["lon"], part["lat"], s=14, color=cmap(i), label=f"{cls} ({len(part)})",
                   edgecolor="white", linewidth=0.3, zorder=2)
    ax.set_aspect("equal")
    ax.set_xlim(102, 110)
    ax.set_ylim(8.3, 23.6)
    ax.set_xlabel("longitude")
    ax.set_ylabel("latitude")
    ax.set_title(f"Self-collected Sentinel-2 tiles of Vietnam ({len(meta)} tiles, 640 x 640 m each)")
    ax.legend(loc="upper right", fontsize=8, frameon=True)
    fig.tight_layout()
    os.makedirs("results", exist_ok=True)
    fig.savefig("results/vietnam_map.png", dpi=150)
    print("Saved results/vietnam_map.png")


if __name__ == "__main__":
    main()
