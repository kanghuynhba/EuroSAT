"""Evaluation on the test set (Person A).

Run only after the config is final:
    python -m src.evaluate --model resnet18
    python -m src.evaluate --model mobilenetv2

Saves to results/<model>/:
    metrics.json            accuracy, macro-F1, per-class precision/recall/F1
    classification_report.txt
    confusion_matrix.png
    loss_curve.png          from history.json written by train.py
    top_confusions.csv      most common (true -> predicted) mistakes
    predictions.csv         one row per test image (for src/compare.py)
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             confusion_matrix, f1_score)

from src.dataset import get_dataloaders, is_vietnam
from src.models import get_model
from src.train import predict
from src.utils import get_device, load_config


def load_checkpoint(run_name, cfg, device):
    """Loads checkpoints/<run_name>_best.pt; the architecture comes from the checkpoint itself."""
    path = os.path.join(cfg["output"]["checkpoint_dir"], f"{run_name}_best.pt")
    ckpt = torch.load(path, map_location=device)
    model = get_model(ckpt["model_name"], cfg["num_classes"], pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device), ckpt


def plot_loss_curve(history_path, out_path, title):
    with open(history_path) as f:
        history = json.load(f)
    epochs = [h["epoch"] for h in history]
    plt.figure(figsize=(6, 4))
    plt.plot(epochs, [h["train_loss"] for h in history], label="train loss")
    plt.plot(epochs, [h["val_loss"] for h in history], label="val loss")
    plt.xlabel("epoch")
    plt.ylabel("cross-entropy loss")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = get_device()
    res_dir = os.path.join(cfg["output"]["results_dir"], args.model)
    os.makedirs(res_dir, exist_ok=True)

    model, ckpt = load_checkpoint(args.model, cfg, device)
    cfg["data"].update(ckpt.get("data") or {})  # same colour matching as in training
    _, _, test_loader, class_names = get_dataloaders(cfg)
    print(f"Loaded {args.model} from epoch {ckpt['epoch']} (val F1 {ckpt['val_macro_f1']:.4f})")

    _, y_true, y_pred, probs = predict(model, test_loader, device)

    # per-image predictions: used by src/compare.py (McNemar, bootstrap CI) and error analysis
    pd.DataFrame({"image_id": test_loader.dataset.image_ids, "true": y_true, "pred": y_pred,
                  "confidence": probs.max(dim=1).values.numpy()}).to_csv(
        os.path.join(res_dir, "predictions.csv"), index=False)

    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    report_dict = classification_report(y_true, y_pred, target_names=class_names,
                                        output_dict=True, digits=4)
    report_txt = classification_report(y_true, y_pred, target_names=class_names, digits=4)
    print(report_txt)
    print(f"Test accuracy: {acc:.4f} | Test Macro-F1: {macro_f1:.4f}")

    # EuroSAT test vs self-collected Vietnam test: does a model trained mostly on Europe transfer?
    vn = is_vietnam(test_loader.dataset.image_ids)
    yt, yp = np.array(y_true), np.array(y_pred)
    by_source = {}
    for src, mask in [("eurosat", ~vn), ("vietnam", vn)]:
        if mask.any():
            by_source[src] = {"images": int(mask.sum()), "accuracy": accuracy_score(yt[mask], yp[mask]),
                              "macro_f1": f1_score(yt[mask], yp[mask], average="macro",
                                                   labels=sorted(set(yt[mask])))}
            print(f"  {src:8s} test: {by_source[src]['images']} images | accuracy {by_source[src]['accuracy']:.4f} "
                  f"| Macro-F1 {by_source[src]['macro_f1']:.4f}")

    with open(os.path.join(res_dir, "metrics.json"), "w") as f:
        json.dump({"model": args.model, "test_accuracy": acc, "test_macro_f1": macro_f1,
                   "best_epoch": ckpt["epoch"], "data": ckpt.get("data"), "by_source": by_source,
                   "per_class": report_dict}, f, indent=2)
    with open(os.path.join(res_dir, "classification_report.txt"), "w") as f:
        f.write(report_txt)

    # confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(9, 8))
    ConfusionMatrixDisplay(cm, display_labels=class_names).plot(
        ax=ax, xticks_rotation=45, cmap="Blues", colorbar=False)
    ax.set_title(f"Confusion matrix - {args.model} (test)")
    fig.tight_layout()
    fig.savefig(os.path.join(res_dir, "confusion_matrix.png"), dpi=150)
    plt.close(fig)

    # most frequent mistakes, for the error analysis section
    mistakes = []
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            if i != j and cm[i, j] > 0:
                mistakes.append({"true": class_names[i], "predicted": class_names[j], "count": int(cm[i, j])})
    pd.DataFrame(mistakes, columns=["true", "predicted", "count"]).sort_values(
        "count", ascending=False).to_csv(os.path.join(res_dir, "top_confusions.csv"), index=False)

    history_path = os.path.join(res_dir, "history.json")
    if os.path.exists(history_path):
        plot_loss_curve(history_path, os.path.join(res_dir, "loss_curve.png"), args.model)

    print(f"Saved results to {res_dir}/")


if __name__ == "__main__":
    main()
