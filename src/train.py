"""Step 4 + Step 5 (shared training script).

Same script for every experiment, only the model name changes:
    python -m src.train --model resnet18        # E1
    python -m src.train --model mobilenetv2     # E2
    python -m src.train --model mobilenetv2_se  # E3
    python -m src.train --model mobilenetv2_se --resume   # continue from <model>_last.pt
    python -m src.train --model resnet18_custom --scheduler cosine --resume   # E1b

--scheduler cosine lowers the learning rate from cfg lr to ~0 over the epochs
(CosineAnnealingLR, one step per epoch). The default (none) keeps the lr fixed,
as in E1/E2/E3.

Saves:
    checkpoints/<model>_best.pt     best epoch by validation Macro-F1
    checkpoints/<model>_last.pt     every --save_every epochs (default 2) and at the end:
                                    model + optimizer + history + RNG state, for --resume
    results/<model>/history.json    loss / acc / macro-F1 per epoch
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score

from src.dataset import get_dataloaders
from src.models import get_model
from src.utils import get_device, load_config, set_seed


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, n = 0.0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
        n += images.size(0)
    return total_loss / n


@torch.no_grad()
def predict(model, loader, device, criterion=None):
    """Returns (avg_loss or None, y_true list, y_pred list, probs tensor)."""
    model.eval()
    total_loss, n = 0.0, 0
    y_true, y_pred, all_probs = [], [], []
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        if criterion is not None:
            total_loss += criterion(outputs, labels).item() * images.size(0)
            n += images.size(0)
        probs = torch.softmax(outputs, dim=1)
        y_true += labels.cpu().tolist()
        y_pred += probs.argmax(dim=1).cpu().tolist()
        all_probs.append(probs.cpu())
    avg_loss = total_loss / n if criterion is not None else None
    return avg_loss, y_true, y_pred, torch.cat(all_probs)


def rng_state(train_loader):
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "loader": train_loader.generator.get_state()}


def set_rng_state(state, train_loader):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])
    train_loader.generator.set_state(state["loader"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--epochs", type=int, default=None, help="override for quick tests only")
    parser.add_argument("--save_every", type=int, default=2,
                        help="save checkpoints/<model>_last.pt every N epochs")
    parser.add_argument("--resume", action="store_true",
                        help="continue from checkpoints/<model>_last.pt if it exists")
    parser.add_argument("--scheduler", choices=["none", "cosine"], default="none",
                        help="learning-rate schedule; none keeps the lr fixed (E1/E2/E3)")
    parser.add_argument("--tag", default="", help="experiment name: saves to <model>_<tag> instead of <model>")
    parser.add_argument("--train-sources", nargs="+", choices=["eurosat", "vietnam"],
                        help="override data.train_sources (test always has both)")
    parser.add_argument("--color-match", choices=["on", "off"], help="override data.color_match")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.train_sources:
        cfg["data"]["train_sources"] = args.train_sources
    if args.color_match:
        cfg["data"]["color_match"] = args.color_match == "on"
    run = f"{args.model}_{args.tag}" if args.tag else args.model
    data_used = {k: cfg["data"].get(k) for k in ("train_sources", "color_match")}
    set_seed(cfg["seed"])
    device = get_device()
    print(f"Run: {run} | model: {args.model} | device: {device} | data: {data_used}")

    train_loader, val_loader, _, class_names = get_dataloaders(cfg)

    tcfg = cfg["train"]
    model = get_model(args.model, cfg["num_classes"], tcfg["pretrained"]).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
    epochs = args.epochs or tcfg["epochs"]
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
                 if args.scheduler == "cosine" else None)

    ckpt_dir = cfg["output"]["checkpoint_dir"]
    res_dir = os.path.join(cfg["output"]["results_dir"], run)
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)
    ckpt_path = os.path.join(ckpt_dir, f"{run}_best.pt")
    last_path = os.path.join(ckpt_dir, f"{run}_last.pt")

    history = []
    best_f1 = -1.0
    start_epoch = 1
    if args.resume and os.path.exists(last_path):
        state = torch.load(last_path, map_location="cpu", weights_only=False)
        assert state["model_name"] == args.model, f"{last_path} belongs to {state['model_name']}"
        model.load_state_dict(state["state_dict"])
        optimizer.load_state_dict(state["optimizer"])
        assert (state.get("scheduler") is None) == (scheduler is None), \
            f"{last_path} was trained with a different --scheduler"
        if scheduler is not None:
            scheduler.load_state_dict(state["scheduler"])
        history, best_f1 = state["history"], state["best_f1"]
        start_epoch = state["epoch"] + 1
        set_rng_state(state["rng"], train_loader)
        print(f"Resumed from {last_path}: epoch {state['epoch']} done, best val_F1 {best_f1:.4f}")
    elif args.resume:
        print(f"No {last_path} yet, training from epoch 1")

    for epoch in range(start_epoch, epochs + 1):
        start = time.time()
        lr = optimizer.param_groups[0]["lr"]
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, y_true, y_pred, _ = predict(model, val_loader, device, criterion)
        val_acc = accuracy_score(y_true, y_pred)
        val_f1 = f1_score(y_true, y_pred, average="macro")
        seconds = time.time() - start

        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                        "val_acc": val_acc, "val_macro_f1": val_f1, "seconds": seconds, "lr": lr})
        print(f"Epoch {epoch:02d} | train_loss {train_loss:.4f} | val_loss {val_loss:.4f} "
              f"| val_acc {val_acc:.4f} | val_F1 {val_f1:.4f} | {seconds:.0f}s"
              + (f" | lr {lr:.2e}" if scheduler is not None else ""))
        if scheduler is not None:
            scheduler.step()  # lr for the next epoch

        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save({"model_name": args.model, "epoch": epoch, "val_macro_f1": val_f1,
                        "class_names": class_names, "data": data_used, "state_dict": model.state_dict()}, ckpt_path)
            print(f"  -> saved best checkpoint (val_F1 {val_f1:.4f})")

        if epoch % args.save_every == 0 or epoch == epochs:
            torch.save({"model_name": args.model, "epoch": epoch, "best_f1": best_f1,
                        "history": history, "state_dict": model.state_dict(),
                        "optimizer": optimizer.state_dict(), "rng": rng_state(train_loader),
                        "scheduler": scheduler.state_dict() if scheduler is not None else None},
                       last_path)
            print(f"  -> saved {last_path} (epoch {epoch})")

        with open(os.path.join(res_dir, "history.json"), "w") as f:
            json.dump(history, f, indent=2)

    print(f"Done. Best val Macro-F1 = {best_f1:.4f}, checkpoint: {ckpt_path}")


if __name__ == "__main__":
    main()
