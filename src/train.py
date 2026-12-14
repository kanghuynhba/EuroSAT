"""Step 4 + Step 5 (shared training script).

Same script for every experiment, only the model name changes:
    python -m src.train --model resnet18        # E1
    python -m src.train --model mobilenetv2     # E2
    python -m src.train --model mobilenetv2_se  # E3

Saves:
    checkpoints/<model>_best.pt     best epoch by validation Macro-F1
    results/<model>/history.json    loss / acc / macro-F1 per epoch
"""
import argparse
import json
import os
import time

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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--epochs", type=int, default=None, help="override for quick tests only")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    device = get_device()
    print(f"Model: {args.model} | device: {device}")

    train_loader, val_loader, _, class_names = get_dataloaders(cfg)

    tcfg = cfg["train"]
    model = get_model(args.model, cfg["num_classes"], tcfg["pretrained"]).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
    epochs = args.epochs or tcfg["epochs"]

    ckpt_dir = cfg["output"]["checkpoint_dir"]
    res_dir = os.path.join(cfg["output"]["results_dir"], args.model)
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)
    ckpt_path = os.path.join(ckpt_dir, f"{args.model}_best.pt")

    history = []
    best_f1 = -1.0
    for epoch in range(1, epochs + 1):
        start = time.time()
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, y_true, y_pred, _ = predict(model, val_loader, device, criterion)
        val_acc = accuracy_score(y_true, y_pred)
        val_f1 = f1_score(y_true, y_pred, average="macro")
        seconds = time.time() - start

        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                        "val_acc": val_acc, "val_macro_f1": val_f1, "seconds": seconds})
        print(f"Epoch {epoch:02d} | train_loss {train_loss:.4f} | val_loss {val_loss:.4f} "
              f"| val_acc {val_acc:.4f} | val_F1 {val_f1:.4f} | {seconds:.0f}s")

        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save({"model_name": args.model, "epoch": epoch, "val_macro_f1": val_f1,
                        "class_names": class_names, "state_dict": model.state_dict()}, ckpt_path)
            print(f"  -> saved best checkpoint (val_F1 {val_f1:.4f})")

        with open(os.path.join(res_dir, "history.json"), "w") as f:
            json.dump(history, f, indent=2)

    print(f"Done. Best val Macro-F1 = {best_f1:.4f}, checkpoint: {ckpt_path}")


if __name__ == "__main__":
    main()
