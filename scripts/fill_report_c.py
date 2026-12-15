"""Fill the E2 vs E3 tables in docs/report_C.md from files the pipeline writes.

    python scripts/fill_report_c.py

Reads (whatever exists; a missing value stays "—", nothing is guessed):
    results/<model>/history.json   train.py   -> best val Macro-F1, best epoch
    results/<model>/metrics.json   evaluate.py (Person A, test set) -> test Acc, Macro-F1, per-class F1
    results/benchmark*.csv         benchmark.py (Person A) -> params, checkpoint MB, ms/image
Parameter counts not in a benchmark file are counted from the model code.
Only the text between the BEGIN/END markers in the report is replaced.
"""
import csv
import glob
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

REPORT = os.path.join(ROOT, "docs", "report_C.md")
RESULTS = os.path.join(ROOT, "results")
MODELS = [("E2", "mobilenetv2", "MobileNetV2"), ("E3", "mobilenetv2_se", "MobileNetV2 + SE")]
DASH = "—"


def load_json(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_benchmarks():
    """{device: {model: row}} from every results/benchmark*.csv."""
    out = {}
    for path in sorted(glob.glob(os.path.join(RESULTS, "benchmark*.csv"))):
        with open(path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                out.setdefault(row["device"], {})[row["model"]] = row
    return out


def count_params(model_name):
    try:
        from src.models import get_model
        m = get_model(model_name, 10, pretrained=False)
        return sum(p.numel() for p in m.parameters())
    except Exception as e:  # torch missing etc.
        print(f"  (cannot count params of {model_name}: {e})")
        return None


def pct(x):
    return DASH if x is None else f"{100 * x:.2f}%"


def f4(x):
    return DASH if x is None else f"{x:.4f}"


def num(x):
    return DASH if x is None else f"{int(x):,}"


def vn(cell):
    """English number format -> Vietnamese (1,234.5 -> 1.234,5)."""
    return cell.translate(str.maketrans({",": ".", ".": ","}))


def row(cells):
    """Table row; the first cell is a label, the others are numbers."""
    return "| " + " | ".join([cells[0]] + [vn(c) for c in cells[1:]]) + " |"


def delta(a, b, fmt):
    return DASH if a is None or b is None else fmt(b - a)


def collect():
    bench = load_benchmarks()
    rows = {}
    for exp, name, label in MODELS:
        hist = load_json(os.path.join(RESULTS, name, "history.json"))
        met = load_json(os.path.join(RESULTS, name, "metrics.json"))
        r = {"exp": exp, "label": label, "name": name}
        if hist:
            best = max(hist, key=lambda h: h["val_macro_f1"])
            r.update(val_f1=best["val_macro_f1"], val_acc=best["val_acc"], best_epoch=best["epoch"],
                     epochs=len(hist), sec_epoch=sum(h["seconds"] for h in hist) / len(hist))
        if met:
            r.update(test_acc=met["test_accuracy"], test_f1=met["test_macro_f1"],
                     per_class={k: v["f1-score"] for k, v in met["per_class"].items()
                                if isinstance(v, dict) and k not in ("macro avg", "weighted avg")})
        b_any = next((d[name] for d in bench.values() if name in d), None)
        r["params"] = int(b_any["params_total"]) if b_any else count_params(name)
        r["ckpt_mb"] = float(b_any["checkpoint_mb"]) if b_any else None
        r["ms"] = {dev: float(d[name]["ms_per_image_in_batch"]) for dev, d in bench.items() if name in d}
        rows[exp] = r
    return rows, sorted(bench)


def main_table(rows, devices):
    e2, e3 = rows["E2"], rows["E3"]
    ms_cols = [f"ms/ảnh ({d.upper()}, batch 64)" for d in devices]
    head = ["Thí nghiệm", "Val Macro-F1 (tốt nhất)", "Epoch tốt nhất", "Test Accuracy",
            "Test Macro-F1", "Số tham số", "Checkpoint (MB)"] + ms_cols
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in (e2, e3):
        ep = DASH if "best_epoch" not in r else f"{r['best_epoch']}/{r['epochs']}"
        cells = [f"{r['exp']} – {r['label']}", f4(r.get("val_f1")), ep, pct(r.get("test_acc")),
                 f4(r.get("test_f1")), num(r.get("params")),
                 DASH if r.get("ckpt_mb") is None else f"{r['ckpt_mb']:.2f}"]
        cells += [DASH if d not in r["ms"] else f"{r['ms'][d]:.3f}" for d in devices]
        lines.append(row(cells))
    sign = lambda x: f"{x:+.4f}"
    sign_pct = lambda x: f"{100 * x:+.2f} điểm %"
    p2, p3 = e2.get("params"), e3.get("params")
    dp = DASH if p2 is None or p3 is None else f"+{p3 - p2:,} (+{(p3 - p2) / p2:.1%})"
    cells = ["Chênh lệch (E3 − E2)", delta(e2.get("val_f1"), e3.get("val_f1"), sign), DASH,
             delta(e2.get("test_acc"), e3.get("test_acc"), sign_pct),
             delta(e2.get("test_f1"), e3.get("test_f1"), sign), dp,
             delta(e2.get("ckpt_mb"), e3.get("ckpt_mb"), lambda x: f"{x:+.2f}")]
    cells += [delta(e2["ms"].get(d), e3["ms"].get(d), lambda x: f"{x:+.3f}") for d in devices]
    lines.append(row(cells))
    return "\n".join(lines)


def per_class_table(rows):
    e2, e3 = rows["E2"].get("per_class"), rows["E3"].get("per_class")
    names = list((e2 or e3 or {}).keys())
    if not names:
        return "_Chưa có metrics.json trên tập test cho E2/E3 (do người A chạy `src/evaluate.py`)._"
    lines = ["| Lớp | F1 E2 | F1 E3 | E3 − E2 |", "|---|---|---|---|"]
    for n in names:
        a = e2.get(n) if e2 else None
        b = e3.get(n) if e3 else None
        lines.append(row([n, f4(a), f4(b), delta(a, b, lambda x: f"{x:+.4f}")]))
    return "\n".join(lines)


def replace_block(text, key, body):
    pat = re.compile(rf"(<!-- BEGIN:{key} -->\n).*?(<!-- END:{key} -->)", re.S)
    if not pat.search(text):
        raise SystemExit(f"marker {key} not found in {REPORT}")
    return pat.sub(lambda m: m.group(1) + body + "\n" + m.group(2), text)


def main():
    rows, devices = collect()
    with open(REPORT, encoding="utf-8") as f:
        text = f.read()
    text = replace_block(text, "E2E3_TABLE", main_table(rows, devices))
    text = replace_block(text, "E2E3_PER_CLASS", per_class_table(rows))
    with open(REPORT, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    for r in rows.values():
        have = [k for k in ("val_f1", "test_f1", "params", "ckpt_mb") if r.get(k) is not None]
        print(f"{r['exp']} {r['name']}: {', '.join(have) or 'no data yet'}")
    print(f"Updated {os.path.relpath(REPORT, ROOT)}")


if __name__ == "__main__":
    main()
