"""Step 3 (Person A): Dataset, DataLoader and transforms.

Everyone gets data the same way:
    from src.dataset import get_dataloaders
    train_loader, val_loader, test_loader, class_names = get_dataloaders(cfg)
"""
import json
import os
import random

import numpy as np
import pandas as pd
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from datasets import concatenate_datasets, load_dataset
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class RandomRotate90:
    """Rotate by 0, 90, 180 or 270 degrees. Satellite images have no 'up',
    and right angles avoid the black corners of a free rotation."""

    def __call__(self, img):
        return TF.rotate(img, random.choice([0, 90, 180, 270]))


def get_transforms(image_size, train):
    if train:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            RandomRotate90(),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    # val / test: no random augmentation
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def load_full_hf(hf_name):
    """All 27,000 images in one HF dataset + a dict image_id -> row index."""
    ds = load_dataset(hf_name)
    full = concatenate_datasets([ds["train"], ds["validation"], ds["test"]])
    index = {image_id: i for i, image_id in enumerate(full["image_id"])}
    return full, index


VN_PREFIX = "vn/"  # split.csv image_id of a self-collected Vietnam tile: "vn/<Class>/<file>.jpg"


def is_vietnam(image_ids):
    return pd.Series(image_ids).str.startswith(VN_PREFIX).to_numpy()


class ColorMatch:
    """Map a Vietnam tile's colours to EuroSAT statistics, per channel:
    x' = (x - mean_vn) / std_vn * std_eu + mean_eu.
    Global statistics (not per image), so colour differences between classes are kept.
    Why: the Vietnam tiles are atmospherically corrected Sentinel-2 L2A and darker than
    EuroSAT (built from top-of-atmosphere L1C); without this, darkness alone says "Vietnam"."""

    def __init__(self, stats):
        self.src_mean, self.src_std = np.array(stats["vietnam"]["mean"]), np.array(stats["vietnam"]["std"])
        self.dst_mean, self.dst_std = np.array(stats["eurosat"]["mean"]), np.array(stats["eurosat"]["std"])

    def __call__(self, img):
        x = np.asarray(img, dtype=np.float32)
        x = (x - self.src_mean) / self.src_std * self.dst_std + self.dst_mean
        return Image.fromarray(np.clip(x, 0, 255).astype(np.uint8))


class EuroSATDataset(Dataset):
    """EuroSAT images (from Hugging Face) and self-collected Vietnam tiles (from data/vietnam)."""

    def __init__(self, hf_data, index, split_df, transform, vietnam_dir=None, color_match=None):
        self.hf_data = hf_data
        self.image_ids = split_df["image_id"].tolist()
        self.rows = [None if i.startswith(VN_PREFIX) else index[i] for i in self.image_ids]
        self.labels = split_df["label"].tolist()
        self.transform = transform
        self.vietnam_dir = vietnam_dir
        self.color_match = color_match

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        label = self.labels[i]
        if self.rows[i] is None:  # Vietnam tile
            img = Image.open(os.path.join(self.vietnam_dir, self.image_ids[i][len(VN_PREFIX):])).convert("RGB")
            if self.color_match is not None:
                img = self.color_match(img)
        else:
            item = self.hf_data[self.rows[i]]
            img = item["image"].convert("RGB")
            assert item["label"] == label, f"label mismatch for {self.image_ids[i]}"
        return self.transform(img), label


def check_split(split_df, data_cfg):
    """Guard: the split is shared by E1/E2/E3; a changed split makes results incomparable."""
    vn = is_vietnam(split_df["image_id"])
    sizes = split_df[~vn]["split"].value_counts().to_dict()
    expected = {"train": 18900, "val": 4050, "test": 4050}
    assert sizes == expected and split_df["image_id"].is_unique, (
        f"{data_cfg['split_file']}: EuroSAT part has {sizes}, expected {expected}. "
        "The split is locked: restore it with `git checkout data/split.csv`.")
    missing = [i for i in split_df[vn]["image_id"]
               if not os.path.exists(os.path.join(data_cfg["vietnam_dir"], i[len(VN_PREFIX):]))]
    assert not missing, f"{len(missing)} Vietnam tiles in the split are missing, e.g. {missing[:3]}"


def get_datasets(cfg):
    """train/val keep only data.train_sources; test always has every source (EuroSAT + Vietnam)."""
    data_cfg = cfg["data"]
    split_df = pd.read_csv(data_cfg["split_file"])
    check_split(split_df, data_cfg)
    hf_data, index = load_full_hf(data_cfg["hf_name"])
    class_names = hf_data.features["label"].names
    size = data_cfg["image_size"]
    color_match = None
    if data_cfg.get("color_match"):
        with open(data_cfg["color_stats"]) as f:
            color_match = ColorMatch(json.load(f))
    sources = set(data_cfg.get("train_sources", ["eurosat"]))

    datasets = {}
    for split in ["train", "val", "test"]:
        part = split_df[split_df["split"] == split]
        if split != "test":
            src = np.where(is_vietnam(part["image_id"]), "vietnam", "eurosat")
            part = part[np.isin(src, list(sources))]
        datasets[split] = EuroSATDataset(
            hf_data, index, part.reset_index(drop=True), get_transforms(size, train=(split == "train")),
            data_cfg.get("vietnam_dir"), color_match)
    return datasets, class_names


def get_dataloaders(cfg, batch_size=None):
    datasets, class_names = get_datasets(cfg)
    bs = batch_size or cfg["train"]["batch_size"]
    nw = cfg["data"]["num_workers"]
    g = torch.Generator()
    g.manual_seed(cfg["seed"])

    train_loader = DataLoader(datasets["train"], batch_size=bs, shuffle=True,
                              num_workers=nw, generator=g)
    val_loader = DataLoader(datasets["val"], batch_size=bs, shuffle=False, num_workers=nw)
    test_loader = DataLoader(datasets["test"], batch_size=bs, shuffle=False, num_workers=nw)
    return train_loader, val_loader, test_loader, class_names
