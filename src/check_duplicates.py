"""Data quality check (Person A): find identical images, especially across splits.

An image that is in both train and test inflates the test score.

    python -m src.check_duplicates
"""
import hashlib
from collections import defaultdict

import numpy as np
import pandas as pd

from src.dataset import load_full_hf
from src.utils import load_config


def main():
    cfg = load_config()
    split_df = pd.read_csv(cfg["data"]["split_file"]).set_index("image_id")
    full, _ = load_full_hf(cfg["data"]["hf_name"])

    groups = defaultdict(list)  # pixel hash -> image_ids
    for item in full:
        pixels = np.asarray(item["image"].convert("RGB")).tobytes()
        groups[hashlib.md5(pixels).hexdigest()].append(item["image_id"])

    dups = [ids for ids in groups.values() if len(ids) > 1]
    cross = [ids for ids in dups if split_df.loc[ids, "split"].nunique() > 1]
    print(f"Images: {len(full)} | unique: {len(groups)}")
    print(f"Groups of identical images: {len(dups)} | spanning more than one split: {len(cross)}")
    for ids in dups[:20]:
        print("  ", [(i, split_df.loc[i, "split"]) for i in ids])


if __name__ == "__main__":
    main()
