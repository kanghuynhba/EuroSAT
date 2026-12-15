"""Fill the E2 vs E3 tables in docs/report_C.md from the test-set evaluation run on Colab.

    python scripts/fill_report_c.py --summary path/to/summary.json

summary.json is the JSON block printed by the evaluation cell of
notebooks/C_mobilenetv2.ipynb (between "COPY FROM HERE" and "TO HERE").
It holds, for mobilenetv2 and mobilenetv2_se: history (train/val per epoch),
test metrics, per-class precision/recall/F1, top confusions, and the benchmark
of both models measured in the same Colab session on the same GPU.

results/ of the repo is NOT used: it holds the old ImageNet-pretrained runs.
Only text between the BEGIN/END markers in the report is replaced; nothing is estimated.
"""
import argparse
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPORT = os.path.join(ROOT, "docs", "report_C.md")
MODELS = [("E2", "mobilenetv2", "MobileNetV2"), ("E3", "mobilenetv2_se", "MobileNetV2 + SE")]
DASH = "—"


def vn(cell):
    """English number format -> Vietnamese (1,234.5 -> 1.234,5)."""
    return cell.translate(str.maketrans({",": ".", ".": ","}))


def row(cells):
    """Table row; the first cell is a label, the others are numbers."""
    return "| " + " | ".join([cells[0]] + [vn(c) for c in cells[1:]]) + " |"


def f4(x):
    return DASH if x is None else f"{x:.4f}"


def pct(x):
    return DASH if x is None else f"{100 * x:.2f}%"


def collect(summary):
    bench = {b["model"]: b for b in summary.get("benchmark", [])}
    rows = {}
    for exp, name, label in MODELS:
        s = summary.get(name, {})
        hist = s.get("history", [])
        r = {"exp": exp, "label": label, "name": name, "epochs": len(hist)}
        if hist:
            best = max(hist, key=lambda h: h["val_macro_f1"])
            r.update(val_f1=best["val_macro_f1"], best_epoch=best["epoch"],
                     sec_epoch=sum(h["seconds"] for h in hist) / len(hist))
            if s.get("best_epoch") not in (None, best["epoch"]):
                raise SystemExit(f"{name}: best epoch in history ({best['epoch']}) != checkpoint ({s['best_epoch']})")
        r.update(test_acc=s.get("test_accuracy"), test_f1=s.get("test_macro_f1"),
                 per_class={k: v for k, v in s.get("per_class", {}).items()
                            if k not in ("macro avg", "weighted avg")},
                 confusions=s.get("top_confusions", []))
        b = bench.get(name, {})
        r.update(params=b.get("params_total"), ckpt_mb=b.get("checkpoint_mb"),
                 ms_img=b.get("ms_per_image_in_batch"), ms_single=b.get("ms_single_image"))
        rows[exp] = r
    return rows


def main_table(rows, gpu):
    e2, e3 = rows["E2"], rows["E3"]
    head = ["Thí nghiệm", "Val Macro-F1 (tốt nhất)", "Epoch tốt nhất", "Test Accuracy", "Test Macro-F1",
            "Số tham số", "File `_best.pt` (MB)", "ms/ảnh (batch 64)", "ms/ảnh (batch 1)", "Giây/epoch (train)"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in (e2, e3):
        lines.append(row([
            f"{r['exp']} – {r['label']}", f4(r.get("val_f1")),
            DASH if "best_epoch" not in r else f"{r['best_epoch']}/{r['epochs']}",
            pct(r["test_acc"]), f4(r["test_f1"]),
            DASH if r["params"] is None else f"{r['params']:,}",
            DASH if r["ckpt_mb"] is None else f"{r['ckpt_mb']:.2f}",
            DASH if r["ms_img"] is None else f"{r['ms_img']:.3f}",
            DASH if r["ms_single"] is None else f"{r['ms_single']:.2f}",
            DASH if "sec_epoch" not in r else f"{r['sec_epoch']:.1f}"]))

    def d(key, fmt):
        a, b = e2.get(key), e3.get(key)
        return DASH if a is None or b is None else fmt(a, b)
    rel = lambda a, b: f"{b - a:+.3f} ({(b - a) / a:+.1%})"
    lines.append(row([
        "Chênh lệch (E3 − E2)",
        d("val_f1", lambda a, b: f"{b - a:+.4f}"), DASH,
        d("test_acc", lambda a, b: f"{100 * (b - a):+.2f} điểm %"),
        d("test_f1", lambda a, b: f"{b - a:+.4f}"),
        d("params", lambda a, b: f"{b - a:+,} ({(b - a) / a:+.1%})"),
        d("ckpt_mb", lambda a, b: f"{b - a:+.2f}"),
        d("ms_img", rel), d("ms_single", lambda a, b: f"{b - a:+.2f} ({(b - a) / a:+.1%})"),
        d("sec_epoch", lambda a, b: f"{b - a:+.1f}")]))
    note = (f"\n\n_Thời gian suy luận đo bằng `src/benchmark.py` cho cả hai mô hình trong cùng một phiên Colab, "
            f"cùng GPU ({gpu}), ảnh 128 × 128; ms/ảnh (batch 64) = thời gian một batch 64 ảnh chia 64. "
            f"Giây/epoch là trung bình thời gian train + validation mỗi epoch, lấy từ `history.json`._")
    return "\n".join(lines) + note


def per_class_table(rows):
    e2, e3 = rows["E2"]["per_class"], rows["E3"]["per_class"]
    names = list(e2 or e3)
    if not names:
        return "_Chưa có số liệu._"
    lines = ["| Lớp | Precision E2 | Recall E2 | F1 E2 | Precision E3 | Recall E3 | F1 E3 | F1 E3 − E2 |",
             "|---|---|---|---|---|---|---|---|"]
    for n in names:
        a, b = e2.get(n, {}), e3.get(n, {})
        fa, fb = a.get("f1-score"), b.get("f1-score")
        lines.append(row([n, f4(a.get("precision")), f4(a.get("recall")), f4(fa),
                          f4(b.get("precision")), f4(b.get("recall")), f4(fb),
                          DASH if fa is None or fb is None else f"{fb - fa:+.4f}"]))
    return "\n".join(lines)


def confusion_table(rows, k=6):
    out = []
    for exp in ("E2", "E3"):
        r = rows[exp]
        if not r["confusions"]:
            continue
        out.append(f"**{exp} – {r['label']}** (số ảnh test bị nhầm, nhãn thật → nhãn dự đoán)\n")
        out.append("| Nhãn thật | Dự đoán | Số ảnh |\n|---|---|---|")
        out += [f"| {c['true']} | {c['predicted']} | {c['count']} |" for c in r["confusions"][:k]]
        out.append("")
    return "\n".join(out).rstrip() or "_Chưa có số liệu._"


def replace_block(text, key, body):
    pat = re.compile(rf"(<!-- BEGIN:{key} -->\n).*?(<!-- END:{key} -->)", re.S)
    if not pat.search(text):
        raise SystemExit(f"marker {key} not found in the report")
    return pat.sub(lambda m: m.group(1) + body + "\n" + m.group(2), text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", required=True, help="JSON printed by the evaluation cell on Colab")
    ap.add_argument("--report", default=REPORT)
    args = ap.parse_args()
    with open(args.summary, encoding="utf-8") as f:
        summary = json.load(f)
    rows = collect(summary)
    with open(args.report, encoding="utf-8") as f:
        text = f.read()
    text = replace_block(text, "E2E3_TABLE", main_table(rows, summary.get("gpu", "?")))
    text = replace_block(text, "E2E3_PER_CLASS", per_class_table(rows))
    if "<!-- BEGIN:E2E3_CONFUSIONS -->" in text:
        text = replace_block(text, "E2E3_CONFUSIONS", confusion_table(rows))
    with open(args.report, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    for r in rows.values():
        print(f"{r['exp']} {r['name']}: {r['epochs']} epochs, test acc {r['test_acc']}, "
              f"test Macro-F1 {r['test_f1']}, params {r['params']}")
    print(f"Updated {args.report}")


if __name__ == "__main__":
    main()
