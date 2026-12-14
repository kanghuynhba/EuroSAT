# EuroSAT

Phân loại ảnh vệ tinh EuroSAT (RGB, 10 lớp) bằng ResNet18 và MobileNetV2 — đồ án môn Học máy, nhóm 1.

## Cấu trúc

```
EuroSAT/
├── configs/default.yaml     # cấu hình chung, không ai tự sửa riêng
├── data/split.csv           # A tạo một lần (70/15/15, seed 42) rồi khóa
├── src/
│   ├── utils.py             # đọc config, seed, chọn device         (A)
│   ├── make_split.py        # thống kê dữ liệu + chia tập            (A)
│   ├── dataset.py           # Dataset, DataLoader, transform         (A)
│   ├── train.py             # script train chung, nhận --model       (A)
│   ├── evaluate.py          # đánh giá trên test                     (A)
│   ├── benchmark.py         # số tham số, checkpoint, thời gian      (A)
│   └── models/
│       ├── __init__.py      # get_model(name)
│       ├── resnet18.py      # E1                                     (B)
│       └── mobilenetv2.py   # E2 + E3 (SE)                           (C)
├── notebooks/               # notebook chạy trên Colab, mỗi người một file
├── demo/app.py              # demo Gradio/Streamlit                  (B)
└── results/                 # bảng số liệu, hình (không chứa checkpoint)
```

## Cài đặt

```bash
pip install -r requirements.txt
```

## Cách chạy (từ thư mục gốc của repo)

```bash
# 1. Tạo split (chỉ A chạy một lần, sau đó commit data/split.csv)
python -m src.make_split

# 2. Train (mỗi model một lệnh, cùng config)
python -m src.train --model resnet18
python -m src.train --model mobilenetv2

# test nhanh pipeline với 1 epoch
python -m src.train --model resnet18 --epochs 1

# 3. Đánh giá trên test (chỉ sau khi đã chốt cấu hình)
python -m src.evaluate --model resnet18
python -m src.evaluate --model mobilenetv2

# 4. So sánh chi phí tính toán (chạy trên cùng một máy)
python -m src.benchmark --models resnet18 mobilenetv2
```

## Quy tắc chung

- Không tự sửa `configs/default.yaml` cho riêng thí nghiệm của mình. Muốn đổi thì báo nhóm rồi commit.
- Không chạy lại `make_split.py` sau khi `data/split.csv` đã commit.
- Chọn checkpoint theo **validation Macro-F1**; chỉ đánh giá trên test sau khi chốt cấu hình.
- Không commit checkpoint (`checkpoints/` đã có trong `.gitignore`). Lưu checkpoint lên Google Drive.
- Thêm model mới: viết hàm `build_xxx(num_classes, pretrained)` rồi thêm vào `MODELS` trong `src/models/__init__.py`.

## Google Drive (checkpoint)

Thư mục chung của nhóm: [ML](https://drive.google.com/drive/folders/1n4WekAkocjnXYWqGJHSRT7F9syDLL0mv)

- `ML/checkpoints/` chứa model đã train: `resnet18_best.pt`, `mobilenetv2_best.pt`.
- Drive **không** chứa dữ liệu: code tự tải EuroSAT từ Hugging Face.
- Lần đầu: mở link > chuột phải `ML` > Organize > Add shortcut > My Drive.
- Trong notebook Colab, đặt `DRIVE_DIR = '/content/drive/MyDrive/ML'` (chủ thư mục dùng `/content/drive/MyDrive/LTDD+ML/ML`).

## Chạy trên Colab

Mở [notebooks/colab_template.ipynb](notebooks/colab_template.ipynb) trên Colab (Runtime > GPU), sửa `DRIVE_DIR`, rồi chạy từ trên xuống: clone repo, mount Drive, train/evaluate. Checkpoint được ghi thẳng vào `ML/checkpoints`.

## Dữ liệu

Dùng bản [timm/eurosat-rgb](https://huggingface.co/datasets/timm/eurosat-rgb) trên Hugging Face (27.000 ảnh 64×64). Bản này có sẵn split 60/20/20; nhóm gộp lại toàn bộ 27.000 ảnh và chia lại 70/15/15 theo từng lớp với seed 42.
Nguồn gốc: https://github.com/phelber/EuroSAT
