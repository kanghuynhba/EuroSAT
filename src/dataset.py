"""Step 3 (Person A): Dataset, DataLoader and transforms.

Everyone gets data the same way:
    from src.dataset import get_dataloaders
    train_loader, val_loader, test_loader, class_names = get_dataloaders(cfg)
"""
import random

import pandas as pd
import torch
import torchvision.transforms.functional as TF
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


class EuroSATDataset(Dataset):
    def __init__(self, hf_data, index, split_df, transform):
        self.hf_data = hf_data
        self.rows = [index[i] for i in split_df["image_id"]]
        self.labels = split_df["label"].tolist()
        self.image_ids = split_df["image_id"].tolist()
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        item = self.hf_data[self.rows[i]]
        img = item["image"].convert("RGB")
        label = self.labels[i]
        assert item["label"] == label, f"label mismatch for {self.image_ids[i]}"
        return self.transform(img), label


def get_datasets(cfg):
    data_cfg = cfg["data"]
    split_df = pd.read_csv(data_cfg["split_file"])
    # guard: the split is shared by E1/E2/E3; a changed split makes results incomparable
    sizes = split_df["split"].value_counts().to_dict()
    expected = {"train": 18900, "val": 4050, "test": 4050}
    assert sizes == expected and split_df["image_id"].is_unique, (
        f"{data_cfg['split_file']} has {sizes}, expected {expected}. "
        "The split is locked: restore it with `git checkout data/split.csv`.")
    hf_data, index = load_full_hf(data_cfg["hf_name"])
    class_names = hf_data.features["label"].names
    size = data_cfg["image_size"]

    datasets = {}
    for split in ["train", "val", "test"]:
        part = split_df[split_df["split"] == split].reset_index(drop=True)
        datasets[split] = EuroSATDataset(
            hf_data, index, part, get_transforms(size, train=(split == "train"))
        )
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
