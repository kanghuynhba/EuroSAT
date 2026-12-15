"""Step 1 + Step 2 (Person A).

Loads all 27,000 EuroSAT RGB images, prints the number of images per class,
then makes a stratified 70/15/15 split with seed 42 and saves it to data/split.csv.

Run once:
    python -m src.make_split

After data/split.csv is committed, nobody should run this again.
"""
import argparse
import os

import pandas as pd
from datasets import concatenate_datasets, load_dataset
from sklearn.model_selection import train_test_split

from src.utils import load_config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--force", action="store_true", help="overwrite an existing split file")
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_cfg = cfg["data"]
    seed = cfg["seed"]
    out_path = data_cfg["split_file"]

    if os.path.exists(out_path) and not args.force:
        print(f"{out_path} already exists. The split is locked; use --force only if the group agreed.")
        return

    # The HF copy comes with its own 60/20/20 split. We merge it back into
    # the full 27,000 images and make our own 70/15/15 split.
    ds = load_dataset(data_cfg["hf_name"])
    full = concatenate_datasets([ds["train"], ds["validation"], ds["test"]])
    class_names = full.features["label"].names

    df = pd.DataFrame({"image_id": full["image_id"], "label": full["label"]})
    df["class_name"] = [class_names[i] for i in df["label"]]
    assert df["image_id"].is_unique, "image_id should be unique"

    print(f"Total images: {len(df)}")
    print(df["class_name"].value_counts().sort_index().to_string())

    train_ratio = data_cfg["train_ratio"]
    val_ratio = data_cfg["val_ratio"]
    test_ratio = data_cfg["test_ratio"]
    # train is whatever val + test leave, so the three ratios in the config must add up to 1
    assert abs(train_ratio + val_ratio + test_ratio - 1) < 1e-9, (
        f"train/val/test ratios {train_ratio}/{val_ratio}/{test_ratio} must sum to 1")

    # first cut: train vs (val + test)
    train_df, temp_df = train_test_split(
        df, test_size=val_ratio + test_ratio, stratify=df["label"], random_state=seed
    )
    # second cut: val vs test
    val_df, test_df = train_test_split(
        temp_df,
        test_size=test_ratio / (val_ratio + test_ratio),
        stratify=temp_df["label"],
        random_state=seed,
    )

    train_df = train_df.assign(split="train")
    val_df = val_df.assign(split="val")
    test_df = test_df.assign(split="test")
    out = pd.concat([train_df, val_df, test_df]).sort_values("image_id")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    out.to_csv(out_path, index=False)

    print(f"\nSaved {out_path}")
    print(pd.crosstab(out["class_name"], out["split"]).to_string())


def add_vietnam(cfg, force=False):
    """Append the self-collected Vietnam tiles (data/vietnam/metadata.csv) to the split.

    EuroSAT rows are left exactly as they are. Vietnam: stratified 45/15/40 (train/val/test),
    seed 42; 40% test so the Europe -> Vietnam result rests on ~200 images.
    Also writes data/color_stats.json (per-channel mean/std of EuroSAT train and Vietnam train)
    for the colour matching in src/dataset.py. Only train images are used for the statistics.
    """
    import json

    import numpy as np
    from PIL import Image

    from src.dataset import VN_PREFIX, is_vietnam, load_full_hf

    data_cfg = cfg["data"]
    split = pd.read_csv(data_cfg["split_file"])
    if is_vietnam(split["image_id"]).any():
        if not force:
            print("Vietnam tiles are already in the split; use --force to redo them.")
            return
        split = split[~is_vietnam(split["image_id"])]

    meta = pd.read_csv(os.path.join(data_cfg["vietnam_dir"], "metadata.csv"))
    names = sorted(split.drop_duplicates("label").set_index("label")["class_name"].items())
    to_label = {name: label for label, name in names}
    vn = pd.DataFrame({"image_id": VN_PREFIX + meta["image"], "label": meta["label"].map(to_label),
                       "class_name": meta["label"]})
    assert vn["label"].notna().all(), "unknown class name in metadata.csv"
    train, rest = train_test_split(vn, test_size=0.55, stratify=vn["label"], random_state=cfg["seed"])
    val, test = train_test_split(rest, test_size=40 / 55, stratify=rest["label"], random_state=cfg["seed"])
    vn = pd.concat([train.assign(split="train"), val.assign(split="val"), test.assign(split="test")])
    pd.concat([split, vn]).to_csv(data_cfg["split_file"], index=False)
    print(pd.crosstab(vn["class_name"], vn["split"]).to_string())

    def stats(images):
        px = np.concatenate([np.asarray(im.convert("RGB"), dtype=np.float64).reshape(-1, 3) for im in images])
        return {"mean": px.mean(0).round(3).tolist(), "std": px.std(0).round(3).tolist()}

    hf, index = load_full_hf(data_cfg["hf_name"])
    eu_train = split[split["split"] == "train"]["image_id"]
    eu = stats(hf[index[i]]["image"] for i in eu_train)
    vt = stats(Image.open(os.path.join(data_cfg["vietnam_dir"], i[len(VN_PREFIX):])) for i in train["image_id"])
    with open(data_cfg["color_stats"], "w") as f:
        json.dump({"eurosat": eu, "vietnam": vt}, f, indent=2)
    print(f"colour stats (0-255, train only): EuroSAT {eu} | Vietnam {vt}")


if __name__ == "__main__":
    import sys

    if "--add-vietnam" in sys.argv:
        add_vietnam(load_config(), force="--force" in sys.argv)
    else:
        main()
