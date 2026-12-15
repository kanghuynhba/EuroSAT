"""Is the accuracy gap between two models real? (Person A)

Needs results/<model>/predictions.csv from src.evaluate for both models.

    python -m src.compare --models resnet18 mobilenetv2

- 95% bootstrap confidence intervals for accuracy and Macro-F1 of each model,
  and for the difference (resampling the same test images for both models).
- McNemar exact test on the images where exactly one model is right.
Writes results/comparison.json.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import f1_score

from src.utils import load_config


def ci(values):
    lo, hi = np.percentile(values, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs=2, default=["resnet18", "mobilenetv2"])
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args()

    cfg = load_config()
    res = cfg["output"]["results_dir"]
    a_name, b_name = args.models
    a = pd.read_csv(os.path.join(res, a_name, "predictions.csv"))
    b = pd.read_csv(os.path.join(res, b_name, "predictions.csv"))
    assert (a["image_id"] == b["image_id"]).all(), "models must be evaluated on the same test images"

    y = a["true"].to_numpy()
    pa, pb = a["pred"].to_numpy(), b["pred"].to_numpy()
    ok_a, ok_b = pa == y, pb == y

    rng = np.random.default_rng(cfg["seed"])
    n = len(y)
    boot = {k: [] for k in ["acc_a", "acc_b", "f1_a", "f1_b", "acc_diff", "f1_diff"]}
    for _ in range(args.n_boot):
        idx = rng.integers(0, n, n)  # same resampled images for both models (paired)
        acc_a, acc_b = ok_a[idx].mean(), ok_b[idx].mean()
        f1_a = f1_score(y[idx], pa[idx], average="macro")
        f1_b = f1_score(y[idx], pb[idx], average="macro")
        for k, v in zip(boot, [acc_a, acc_b, f1_a, f1_b, acc_b - acc_a, f1_b - f1_a]):
            boot[k].append(v)

    # McNemar: only images where the two models disagree on correctness count
    only_a = int((ok_a & ~ok_b).sum())
    only_b = int((~ok_a & ok_b).sum())
    p_value = binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0

    out = {
        "test_images": n,
        a_name: {"accuracy": round(float(ok_a.mean()), 4), "accuracy_95ci": ci(boot["acc_a"]),
                 "macro_f1": round(float(f1_score(y, pa, average="macro")), 4), "macro_f1_95ci": ci(boot["f1_a"])},
        b_name: {"accuracy": round(float(ok_b.mean()), 4), "accuracy_95ci": ci(boot["acc_b"]),
                 "macro_f1": round(float(f1_score(y, pb, average="macro")), 4), "macro_f1_95ci": ci(boot["f1_b"])},
        f"accuracy_diff_{b_name}_minus_{a_name}": round(float(ok_b.mean() - ok_a.mean()), 4),
        "accuracy_diff_95ci": ci(boot["acc_diff"]),
        "macro_f1_diff_95ci": ci(boot["f1_diff"]),
        "mcnemar": {f"only_{a_name}_correct": only_a, f"only_{b_name}_correct": only_b,
                    "both_correct": int((ok_a & ok_b).sum()), "both_wrong": int((~ok_a & ~ok_b).sum()),
                    "p_value_exact": round(float(p_value), 4)},
    }
    print(json.dumps(out, indent=2))
    with open(os.path.join(res, "comparison.json"), "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
