"""Compare compute cost of the models on the SAME machine (Person A).

    python -m src.benchmark --models resnet18 mobilenetv2

Measures: total params, trainable params, checkpoint size (MB),
inference time per batch and per image (same image size and batch size).
Writes results/benchmark.csv. Always report which device it ran on.
"""
import argparse
import os
import time

import pandas as pd
import torch

from src.models import get_model
from src.utils import get_device, load_config


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


@torch.no_grad()
def time_inference(model, device, batch_size, image_size, warmup=10, runs=50):
    model.eval()
    x = torch.randn(batch_size, 3, image_size, image_size, device=device)
    for _ in range(warmup):
        model(x)
    sync(device)
    start = time.perf_counter()
    for _ in range(runs):
        model(x)
    sync(device)
    ms_per_batch = (time.perf_counter() - start) / runs * 1000
    return ms_per_batch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["resnet18", "mobilenetv2"])
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--device", default=None, help="cpu / cuda / mps (default: auto)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = torch.device(args.device) if args.device else get_device()
    image_size = cfg["data"]["image_size"]
    batch_size = cfg["train"]["batch_size"]

    rows = []
    for name in args.models:
        model = get_model(name, cfg["num_classes"], pretrained=False).to(device)
        total = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

        ckpt_path = os.path.join(cfg["output"]["checkpoint_dir"], f"{name}_best.pt")
        ckpt_mb = os.path.getsize(ckpt_path) / 1e6 if os.path.exists(ckpt_path) else None

        ms_batch = time_inference(model, device, batch_size, image_size)
        ms_single = time_inference(model, device, 1, image_size)

        row = {"model": name, "device": str(device), "image_size": image_size,
               "params_total": total, "params_trainable": trainable,
               "checkpoint_mb": round(ckpt_mb, 2) if ckpt_mb else None,
               f"ms_per_batch_{batch_size}": round(ms_batch, 2),
               "ms_per_image_in_batch": round(ms_batch / batch_size, 3),
               "ms_single_image": round(ms_single, 2)}
        rows.append(row)
        print(row)

    os.makedirs(cfg["output"]["results_dir"], exist_ok=True)
    out = os.path.join(cfg["output"]["results_dir"], "benchmark.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
