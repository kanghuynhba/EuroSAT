# Phần C – MobileNetV2 và SE Block (thí nghiệm E2, E3)

> Phạm vi: lý thuyết MobileNetV2 và Squeeze-and-Excitation (SE), cài đặt E3, thiết lập và so sánh E2 với E3.
> Mã nguồn: `src/models/mobilenetv2.py` (tự cài đặt bằng các lớp PyTorch cơ bản), kiểm thử: `tests/test_mobilenetv2.py`.
> Theo yêu cầu đề bài, mọi mô hình được **tự xây dựng và huấn luyện từ đầu**, không dùng trọng số pretrained.
> Các bảng số liệu trong mục 4 được điền tự động bằng `python scripts/fill_report_c.py --summary <file>` từ kết quả đánh giá trên Colab.

## 1. Kiến trúc MobileNetV2

MobileNetV2 [3] là mạng CNN được thiết kế cho thiết bị có tài nguyên hạn chế. Hai ý tưởng chính là **tích chập tách biệt theo chiều sâu** (depthwise separable convolution) và **khối dư nghịch đảo với nút cổ chai tuyến tính** (inverted residual with linear bottleneck).

### 1.1. Depthwise separable convolution

Xét một lớp tích chập nhận bản đồ đặc trưng kích thước $D_F \times D_F \times M$ và trả về $D_F \times D_F \times N$, kernel $k \times k$ (stride 1, giữ nguyên kích thước không gian).

**Tích chập thường** dùng $N$ bộ lọc, mỗi bộ lọc kích thước $k \times k \times M$:

$$
\text{Params}_{\text{std}} = k^2 M N, \qquad \text{MACs}_{\text{std}} = k^2 M N D_F^2 .
$$

**Depthwise separable** tách phép trên thành hai bước:

1. *Depthwise*: mỗi kênh vào có riêng một bộ lọc $k \times k$ (số nhóm bằng số kênh, `groups = M`). Bước này chỉ lọc theo không gian, không trộn các kênh với nhau: $k^2 M D_F^2$ phép nhân–cộng.
2. *Pointwise*: tích chập $1 \times 1$ trộn $M$ kênh thành $N$ kênh: $M N D_F^2$ phép nhân–cộng.

$$
\text{MACs}_{\text{dws}} = k^2 M D_F^2 + M N D_F^2 .
$$

Tỷ lệ chi phí giữa hai cách:

$$
\frac{\text{MACs}_{\text{dws}}}{\text{MACs}_{\text{std}}}
= \frac{k^2 M D_F^2 + M N D_F^2}{k^2 M N D_F^2}
= \frac{1}{N} + \frac{1}{k^2}.
$$

Với $k = 3$ và $N$ lớn (vài trăm kênh), tỷ lệ này xấp xỉ $1/9$, tức giảm khoảng 8–9 lần chi phí. Ví dụ với $M = N = 576$, $k = 3$: tỷ lệ là $1/576 + 1/9 \approx 0{,}113$. Số tham số giảm theo đúng tỷ lệ đó.

### 1.2. Inverted residual block

ResNet dùng khối bottleneck theo thứ tự *rộng → hẹp → rộng*, và kết nối tắt nối giữa hai đầu rộng. MobileNetV2 làm **ngược lại** (*hẹp → rộng → hẹp*), nên được gọi là *inverted*. Với đầu vào có $d$ kênh và hệ số mở rộng $t$, một khối gồm ba bước:

| Bước | Phép toán | Kênh | Kích hoạt |
|---|---|---|---|
| Expand | Conv $1\times1$ + BN | $d \to t d$ | ReLU6 |
| Depthwise | Conv $3\times3$ depthwise, stride $s$ + BN | $t d \to t d$ | ReLU6 |
| Project | Conv $1\times1$ + BN | $t d \to d'$ | **không có (tuyến tính)** |

Khối đầu tiên có $t = 1$ nên bỏ bước expand. Kết nối tắt nối giữa hai đầu **hẹp** (bottleneck). Nhờ vậy, tensor được lưu giữa các khối có ít kênh, tiết kiệm bộ nhớ khi suy luận. Phần tính toán phi tuyến diễn ra trong không gian rộng $t d$ ở giữa khối.

**ReLU6.** $\text{ReLU6}(x) = \min(\max(0, x), 6)$. Chặn trên ở 6 giúp giá trị kích hoạt có miền bị giới hạn, thuận lợi khi lượng tử hóa sang số nguyên 8 bit trên thiết bị di động.

**Linear bottleneck: vì sao bỏ ReLU ở lớp project.** Đầu ra của lớp project có ít kênh ($d'$ nhỏ). Nếu áp dụng ReLU trong không gian ít chiều này, mọi thành phần âm bị đưa về 0. Thông tin bị mất này không khôi phục được. Sandler và cộng sự [3] lập luận rằng ReLU chỉ bảo toàn thông tin khi “đa tạp đặc trưng” (manifold of interest) nằm trong một không gian con có số chiều thấp hơn nhiều so với không gian kích hoạt. Điều kiện đó đúng ở tầng rộng $t d$, nhưng không còn đúng ở tầng hẹp. Thí nghiệm trong [3] cho thấy bỏ phi tuyến ở bottleneck cho độ chính xác tốt hơn. Vì vậy lớp project chỉ gồm Conv $1\times1$ và BatchNorm, không có hàm kích hoạt.

**Điều kiện dùng kết nối tắt.** Khối chỉ cộng đầu vào vào đầu ra, $y = x + F(x)$, khi **stride = 1 và số kênh vào bằng số kênh ra** ($d = d'$). Khi đó hai tensor có cùng kích thước. Trong các trường hợp còn lại (khối đầu tiên của mỗi nhóm, nơi giảm kích thước không gian hoặc đổi số kênh), đầu ra chỉ là $F(x)$. Khác với ResNet, MobileNetV2 không dùng conv $1\times1$ ở nhánh tắt để khớp kích thước. Trong 17 khối của mạng có 10 khối dùng kết nối tắt; `tests/test_mobilenetv2.py` kiểm tra điều này.

### 1.3. Cấu hình mạng

Bảng cấu hình theo [3]: $t$ là hệ số mở rộng, $c$ là số kênh ra, $n$ là số lần lặp khối, $s$ là stride của khối đầu tiên trong nhóm (các khối sau có stride 1). Cột cuối cho kích thước không gian với ảnh đầu vào $128 \times 128$ như trong đồ án.

| Chỉ số trong `features` | Toán tử | $t$ | $c$ | $n$ | $s$ | Kích thước ra (ảnh 128) |
|---|---|---|---|---|---|---|
| 0 | Conv2d $3\times3$ | – | 32 | 1 | 2 | $64\times64$ |
| 1 | Bottleneck | 1 | 16 | 1 | 1 | $64\times64$ |
| 2–3 | Bottleneck | 6 | 24 | 2 | 2 | $32\times32$ |
| 4–6 | Bottleneck | 6 | 32 | 3 | 2 | $16\times16$ |
| 7–10 | Bottleneck | 6 | 64 | 4 | 2 | $8\times8$ |
| 11–13 | Bottleneck | 6 | 96 | 3 | 1 | $8\times8$ |
| 14–16 | Bottleneck | 6 | 160 | 3 | 2 | $4\times4$ |
| 17 | Bottleneck | 6 | 320 | 1 | 1 | $4\times4$ |
| 18 | Conv2d $1\times1$ | – | 1280 | 1 | 1 | $4\times4$ |
| classifier | AvgPool + Dropout(0,2) + Linear | – | 10 | – | – | 10 logits |

**Cài đặt.** Nhóm tự cài đặt MobileNetV2 trong `src/models/mobilenetv2.py`, chỉ dùng các lớp cơ bản của PyTorch (`Conv2d`, `BatchNorm2d`, `ReLU6`, `Linear`), không dùng `torchvision.models`. Mã gồm ba lớp: `ConvBNReLU6`, `InvertedResidual` (expand → depthwise → [SE] → project tuyến tính, cộng tắt khi đủ điều kiện) và `MobileNetV2` (dựng mạng từ bảng $t, c, n, s$ ở trên). Lớp cuối là `Linear(1280, 10)` cho 10 lớp EuroSAT. Số tham số đo được của E2 là **2.236.682**, so với khoảng 3,5 triệu của bản ImageNet 1000 lớp. Phần giảm đến từ lớp phân loại: $1280 \times 1000$ trọng số giảm còn $1280 \times 10$.

**Khởi tạo (train từ đầu).** Trọng số được khởi tạo ngẫu nhiên: conv theo He (Kaiming normal, chế độ `fan_out`), BatchNorm với $\gamma = 1, \beta = 0$, lớp Linear theo $\mathcal{N}(0;\,0{,}01)$, bias bằng 0, giống cách khởi tạo của bản MobileNetV2 tham chiếu trong torchvision. Không nạp bất kỳ trọng số pretrained nào; hàm dựng mô hình từ chối `pretrained=True`.

**Kiểm chứng tính đúng.** Để chắc bản tự cài đúng kiến trúc, kiểm thử so sánh với MobileNetV2 tham chiếu của torchvision. Bản tham chiếu khởi tạo ngẫu nhiên và chỉ dùng trong kiểm thử, không dùng để huấn luyện. Hai mô hình có cùng tên và kích thước của mọi tham số. Khi chép trọng số của bản tham chiếu sang bản tự cài, đầu ra trên cùng ảnh đầu vào trùng nhau (sai lệch dưới $10^{-5}$). Kiểm thử cũng xác nhận: lớp project không có kích hoạt, 10/17 khối có kết nối tắt đúng điều kiện, và tổng tham số đúng 2.236.682.

## 2. Squeeze-and-Excitation (SE) Block

SE [4] là cơ chế **chú ý theo kênh**. Khối này học một trọng số cho từng kênh đặc trưng, dựa trên thông tin toàn cục của ảnh, để tăng cường kênh hữu ích và giảm kênh ít liên quan. SE là cơ chế đã được công bố (Hu và cộng sự, 2018) và đã được dùng trong MobileNetV3. **Đồ án không đề xuất cơ chế mới, chỉ kiểm chứng tác dụng của SE khi gắn vào MobileNetV2 trên EuroSAT** (thí nghiệm E3).

### 2.1. Các bước

Cho bản đồ đặc trưng $X \in \mathbb{R}^{C \times H \times W}$:

1. **Squeeze** (nén): global average pooling theo không gian, thu được một vector mô tả mỗi kênh
$$ z_c = \frac{1}{HW} \sum_{i=1}^{H} \sum_{j=1}^{W} X_c(i, j), \qquad z \in \mathbb{R}^{C}. $$
2. **Excitation** (kích thích): hai lớp fully connected có nút cổ chai với tỷ lệ giảm $r$
$$ s = \sigma\big(W_2\, \delta(W_1 z + b_1) + b_2\big), \qquad W_1 \in \mathbb{R}^{\frac{C}{r} \times C},\; W_2 \in \mathbb{R}^{C \times \frac{C}{r}}, $$
trong đó $\delta$ là ReLU và $\sigma$ là sigmoid, nên $s_c \in (0, 1)$.
3. **Scale** (điều chỉnh): nhân từng kênh với trọng số tương ứng, $\tilde{X}_c = s_c \cdot X_c$.

Số tham số của một SE block (hai lớp FC đều có bias):

$$
P_{\text{SE}}(C, r) = \frac{2C^2}{r} + C + \frac{C}{r}.
$$

Trong mã nguồn, hai lớp FC được cài bằng Conv $1\times1$ trên tensor $C \times 1 \times 1$, tương đương phép nhân ma trận.

### 2.2. Vị trí gắn và lý do

SE được gắn trong các khối **`features.11` đến `features.17`**, tức các nhóm $c = 96, 160, 320$. Trong mỗi khối, SE nằm **sau depthwise (sau ReLU6) và trước lớp project $1\times1$**:

```
expand 1x1 → BN → ReLU6 → depthwise 3x3 → BN → ReLU6 → [SE] → project 1x1 → BN (tuyến tính) → (+ x nếu có skip)
```

Lý do chọn vị trí:

- **Sau depthwise, trước project.** Tại đây tensor đang ở không gian rộng $t d$ kênh, nơi chứa nhiều đặc trưng nhất. SE chọn lọc kênh trước khi lớp project nén chúng lại. Đây cũng là vị trí MobileNetV3 dùng. Nếu đặt sau project, SE phải làm việc trên ít kênh, và hàm scale cùng ReLU bên trong SE sẽ chen vào nhánh tuyến tính của bottleneck.
- **Chỉ các khối sâu (11–17).** Hu và cộng sự [4] ghi nhận rằng ở các tầng đầu, SE kích thích kênh gần như giống nhau giữa các lớp (đặc trưng chung như cạnh, màu). Ở các tầng sâu, trọng số SE khác nhau rõ theo lớp, tức SE có tác dụng phân biệt nhiều hơn. Các khối 11–17 chạy ở độ phân giải $8\times8$ và $4\times4$, nên phép pooling của SE rất rẻ. Gắn SE vào mọi khối sẽ thêm thao tác ở các tầng có độ phân giải cao, làm chậm suy luận mà lợi ích dự kiến thấp.

Số kênh tại vị trí gắn và số tham số SE với $r = 16$ (đếm bằng mã nguồn):

| Khối | Kênh vào $d$ | Kênh tại SE ($C = 6d$) | $C/r$ | Tham số SE |
|---|---|---|---|---|
| features.11 | 64 | 384 | 24 | 18.840 |
| features.12, 13, 14 | 96 | 576 | 36 | 3 × 42.084 = 126.252 |
| features.15, 16, 17 | 160 | 960 | 60 | 3 × 116.220 = 348.660 |
| **Tổng** | | | | **493.752** |

### 2.3. Tỷ lệ giảm $r = 16$ và lý do không dùng $r = 4$

$r = 16$ là giá trị mặc định trong bài báo SE [4]. Số tham số SE tỷ lệ gần đúng với $1/r$. Đo thực tế trên mã nguồn (10 lớp đầu ra):

| Cấu hình | Tổng tham số | Thêm so với E2 |
|---|---|---|
| E2 – MobileNetV2 | 2.236.682 | – |
| E3 – SE, $r = 16$ (đồ án dùng) | 2.730.434 | +493.752 (+22,1%) |
| SE, $r = 4$ (không dùng) | 4.196.714 | +1.960.032 (+87,6%) |

Với $r = 4$, số tham số tăng gần gấp đôi. Mô hình khi đó lớn hơn nhiều và mất ý nghĩa của một kiến trúc gọn nhẹ. So sánh E2 với E3 cũng khó tách bạch hơn: nếu E3 tốt hơn, không rõ là do cơ chế SE hay chỉ do mô hình có nhiều tham số hơn. MobileNetV3 dùng $r = 4$ nhưng đi kèm nhiều thay đổi khác (h-swish, tìm kiến trúc tự động). Đồ án giữ $r = 16$ để phần thêm vào nhỏ và thay đổi chỉ có một yếu tố.

### 2.4. Khởi tạo gần đồng nhất (near-identity)

Mục tiêu của E3 là đo tác dụng của **riêng SE**. Vì vậy đồ án thiết kế khởi tạo sao cho, tại thời điểm bắt đầu, E3 gần như chính là E2:

1. **Cùng trọng số ở mọi tầng chung.** Với cùng seed 42, mọi tầng chung của E2 và E3 nhận **đúng cùng một giá trị khởi tạo**. Mã nguồn tua lại bộ sinh số ngẫu nhiên trước khi khởi tạo các tầng chung, sau đó mới khởi tạo SE, rồi khôi phục trạng thái ngẫu nhiên. Nhờ vậy, việc thêm SE không làm thay đổi trọng số các tầng khác, cũng không làm lệch dropout hay các bước ngẫu nhiên phía sau. Kiểm thử `check_fair_init` xác nhận điều này.
2. **SE bắt đầu gần như phép đồng nhất** (mô tả dưới đây).

Nếu SE khởi tạo ngẫu nhiên, trọng số kênh $s_c$ sẽ khác nhau ngẫu nhiên trong khoảng $(0, 1)$. Khi đó E3 ngay từ đầu đã là một hàm khác hẳn E2, và chênh lệch kết quả lẫn cả tác dụng của SE lẫn ảnh hưởng của khởi tạo ngẫu nhiên.

Đồ án khởi tạo lớp FC thứ hai với $W_2 = 0$ và $b_2 = 3$. Khi đó, với mọi đầu vào:

$$
s_c = \sigma(3) = \frac{1}{1 + e^{-3}} \approx 0{,}953 \quad \forall c,
$$

nên ban đầu SE chỉ nhân **toàn bộ** các kênh với cùng một hằng số xấp xỉ 1, gần như phép đồng nhất. Tỷ lệ giữa các kênh được giữ nguyên. Hơn nữa, lớp project là tuyến tính và theo sau là BatchNorm, nên một hệ số chung cho mọi kênh gần như bị BN chuẩn hóa triệt tiêu khi huấn luyện. Kết hợp với điểm 1, tại bước đầu E3 tính gần như cùng hàm với E2. SE vẫn học được: gradient theo $W_2$ khác 0 ngay từ bước đầu. Khi $W_2$ rời khỏi 0, $W_1$ cũng bắt đầu nhận gradient.

Chọn $b_2 = 3$ thay vì $0$ ($\sigma(0) = 0{,}5$) để SE mặc định “cho qua” gần hết tín hiệu và chỉ học cách giảm những kênh không cần. Đánh đổi là $\sigma'(3) \approx 0{,}045$, nhỏ hơn $\sigma'(0) = 0{,}25$, nên SE thay đổi chậm hơn lúc đầu.

Cài đặt cụ thể: trong `InvertedResidual`, SE được nối vào cuối khối depthwise (sau ReLU6), ngay trước lớp project. Tên các tham số chung của E2 và E3 giống nhau; SE chỉ thêm tham số mới, ví dụ `features.11.conv.1.3.fc1.weight`.

## 3. Thiết lập thí nghiệm E2 và E3

Hai thí nghiệm dùng **cùng một script** (`src/train.py`) và **cùng file cấu hình** `configs/default.yaml`. Khác biệt duy nhất là tên mô hình: `mobilenetv2` (E2) và `mobilenetv2_se` (E3).

| Thành phần | Giá trị (chung cho E2 và E3) |
|---|---|
| Dữ liệu | EuroSAT RGB, 27.000 ảnh, 10 lớp (bản `timm/eurosat-rgb`, gộp lại rồi chia mới) |
| Chia tập | `data/split.csv`: phân tầng theo lớp, 70/15/15 = 18.900 / 4.050 / 4.050 ảnh, seed 42 |
| Tiền xử lý | Resize $64 \to 128$, chuẩn hóa theo mean/std của ImageNet (chỉ là hằng số chuẩn hóa, không dùng trọng số ImageNet) |
| Tăng cường (chỉ train) | Lật ngang, lật dọc, xoay ngẫu nhiên 0°/90°/180°/270° |
| Khởi tạo | **Ngẫu nhiên, train từ đầu** (He init, không pretrained). E2 và E3 cùng trọng số ở tầng chung; SE khởi tạo gần đồng nhất |
| Hàm mất mát | CrossEntropyLoss |
| Tối ưu | AdamW, learning rate $3 \times 10^{-4}$, weight decay $10^{-4}$, learning rate không đổi (không dùng scheduler) |
| Batch size, số epoch | 64, 20 epoch |
| Lưu checkpoint | `<model>_last.pt` mỗi 2 epoch (model, optimizer, lịch sử, trạng thái ngẫu nhiên) để nạp lại và train tiếp bằng `--resume`; `<model>_best.pt` lưu riêng epoch tốt nhất |
| Seed | 42 (Python, NumPy, PyTorch, thứ tự DataLoader) |
| Chọn checkpoint | Epoch có **Macro-F1 trên validation** cao nhất |
| Đánh giá test | Một lần, sau khi chốt cấu hình (`src/evaluate.py`, người A thực hiện) |

Điểm khác duy nhất là E3 có SE tại `features.11–17`. Mọi yếu tố khác (dữ liệu, chia tập, tiền xử lý, siêu tham số, số epoch, cách chọn checkpoint) giữ nguyên, nên chênh lệch kết quả có thể quy cho SE. Việc nạp lại từ checkpoint đã được kiểm tra: một lượt train bị ngắt giữa epoch 3 rồi chạy tiếp bằng `--resume` cho lịch sử loss và trọng số trùng khớp từng bit với lượt train liền mạch (trên CPU). Hạn chế còn lại: mỗi thí nghiệm chỉ chạy **một seed**. Huấn luyện trên GPU cũng không hoàn toàn tất định, vì một số kernel cuDNN không tất định.

## 4. Kết quả E2 so với E3

Bảng sau được điền bằng `python scripts/fill_report_c.py --summary <file>`, từ kết quả ô đánh giá trên tập test trong `notebooks/C_mobilenetv2.ipynb` (chạy trên Colab, lưu tại `ML/results/mobilenetv2` và `ML/results/mobilenetv2_se` trên Drive). Ô “—” là số liệu **chưa có**. Thời gian suy luận chỉ so sánh được trên cùng một thiết bị.

<!-- BEGIN:E2E3_TABLE -->
| Thí nghiệm | Val Macro-F1 (tốt nhất) | Epoch tốt nhất | Test Accuracy | Test Macro-F1 | Số tham số | File `_best.pt` (MB) | ms/ảnh (batch 64) | ms/ảnh (batch 1) | Giây/epoch (train) |
|---|---|---|---|---|---|---|---|---|---|
| E2 – MobileNetV2 | 0,9385 | 20/20 | 94,96% | 0,9481 | 2.236.682 | 9,19 | 0,300 | 5,85 | 38,7 |
| E3 – MobileNetV2 + SE | 0,9375 | 19/20 | 94,25% | 0,9409 | 2.730.434 | 11,18 | 0,315 | 9,31 | 41,0 |
| Chênh lệch (E3 − E2) | -0,0010 | — | -0,71 điểm % | -0,0072 | +493.752 (+22,1%) | +1,99 | +0,015 (+5,0%) | +3,46 (+59,1%) | +2,4 |

_Thời gian suy luận đo bằng `src/benchmark.py` cho cả hai mô hình trong cùng một phiên Colab, cùng GPU (Tesla T4), ảnh 128 × 128; ms/ảnh (batch 64) = thời gian một batch 64 ảnh chia 64. Giây/epoch là trung bình thời gian train + validation mỗi epoch, lấy từ `history.json`._
<!-- END:E2E3_TABLE -->

F1 từng lớp trên tập test:

<!-- BEGIN:E2E3_PER_CLASS -->
| Lớp | Precision E2 | Recall E2 | F1 E2 | Precision E3 | Recall E3 | F1 E3 | F1 E3 − E2 |
|---|---|---|---|---|---|---|---|
| AnnualCrop | 0,9239 | 0,9711 | 0,9469 | 0,9021 | 0,9422 | 0,9217 | -0,0252 |
| Forest | 0,9801 | 0,9844 | 0,9823 | 0,9739 | 0,9933 | 0,9835 | +0,0012 |
| HerbaceousVegetation | 0,8797 | 0,9422 | 0,9099 | 0,9406 | 0,8444 | 0,8899 | -0,0200 |
| Highway | 0,9330 | 0,9280 | 0,9305 | 0,9269 | 0,9467 | 0,9367 | +0,0062 |
| Industrial | 0,9889 | 0,9520 | 0,9701 | 0,9809 | 0,9600 | 0,9704 | +0,0003 |
| Pasture | 0,9274 | 0,9367 | 0,9320 | 0,9079 | 0,9533 | 0,9301 | -0,0019 |
| PermanentCrop | 0,9160 | 0,8720 | 0,8934 | 0,8517 | 0,8880 | 0,8695 | -0,0239 |
| Residential | 0,9933 | 0,9889 | 0,9911 | 0,9845 | 0,9867 | 0,9856 | -0,0055 |
| River | 0,9663 | 0,9173 | 0,9412 | 0,9686 | 0,9040 | 0,9352 | -0,0060 |
| SeaLake | 0,9888 | 0,9778 | 0,9832 | 0,9761 | 0,9978 | 0,9868 | +0,0036 |
<!-- END:E2E3_PER_CLASS -->

Các cặp lớp bị nhầm nhiều nhất trên tập test:

<!-- BEGIN:E2E3_CONFUSIONS -->
**E2 – MobileNetV2** (số ảnh test bị nhầm, nhãn thật → nhãn dự đoán)

| Nhãn thật | Dự đoán | Số ảnh |
|---|---|---|
| PermanentCrop | HerbaceousVegetation | 31 |
| River | AnnualCrop | 14 |
| Industrial | Highway | 13 |
| HerbaceousVegetation | PermanentCrop | 12 |
| Pasture | HerbaceousVegetation | 11 |
| Highway | PermanentCrop | 9 |

**E3 – MobileNetV2 + SE** (số ảnh test bị nhầm, nhãn thật → nhãn dự đoán)

| Nhãn thật | Dự đoán | Số ảnh |
|---|---|---|
| HerbaceousVegetation | PermanentCrop | 34 |
| PermanentCrop | AnnualCrop | 16 |
| River | Highway | 13 |
| HerbaceousVegetation | Pasture | 12 |
| HerbaceousVegetation | AnnualCrop | 11 |
| River | AnnualCrop | 11 |
<!-- END:E2E3_CONFUSIONS -->

**Cách đọc kết quả.** Tập test có 4.050 ảnh, nên mỗi ảnh tương ứng khoảng 0,025 điểm phần trăm accuracy. Sai số chuẩn của ước lượng accuracy là $\sqrt{p(1-p)/n}$. Ví dụ, ở mức accuracy $p = 95\%$ thì sai số chuẩn là $\sqrt{0{,}95 \times 0{,}05 / 4050} \approx 0{,}34\%$, khoảng tin cậy 95% rộng khoảng $\pm 0{,}67$ điểm phần trăm (khoảng 27 ảnh). Ở mức $p = 98\%$, con số này là khoảng $\pm 0{,}43$ điểm phần trăm. Chênh lệch giữa E2 và E3 nhỏ hơn mức này thì chưa đủ để kết luận mô hình nào tốt hơn, nhất là khi mỗi thí nghiệm chỉ chạy một seed. Khi phân tích, cần xét đồng thời độ chính xác, số tham số tăng thêm (+22,1%), kích thước checkpoint và thời gian suy luận.

### 4.1. Nhận xét: chi phí của SE

- **Tham số và kích thước file.** SE thêm 493.752 tham số (+22,1%), từ 2.236.682 lên 2.730.434. File `_best.pt` tăng từ 9,19 MB lên 11,18 MB (+1,99 MB).
- **Thời gian suy luận** (Tesla T4, ảnh 128 × 128, cùng phiên Colab):
  - Với batch 64, E3 chậm hơn khoảng 5%: 0,315 ms/ảnh so với 0,300 ms/ảnh.
  - Với batch 1, E3 chậm hơn rõ rệt: 9,31 ms so với 5,85 ms (+59%). Một cách giải thích có thể: khi chỉ có một ảnh, thời gian bị chi phối bởi số lần gọi phép toán trên GPU hơn là bởi khối lượng tính. Mỗi SE thêm khoảng 6 phép toán nhỏ (pooling, hai conv $1\times1$, ReLU, sigmoid, phép nhân), nhân với 7 khối là khoảng 40 phép toán.
- **Thời gian huấn luyện** trung bình mỗi epoch (gồm cả validation): E2 38,7 giây, E3 41,0 giây. Con số này gồm cả thời gian đọc dữ liệu nên chỉ mang tính tham khảo.

### 4.2. Nhận xét: độ chính xác

- **Trên tập test**, E3 thấp hơn E2:
  - Accuracy: 94,25% so với 94,96% (−0,71 điểm phần trăm). E3 phân loại sai 233 ảnh, E2 sai 204 ảnh (tính từ accuracy × 4.050).
  - Macro-F1: 0,9409 so với 0,9481 (**giảm 0,0072**).
- **Trên tập validation**, hai mô hình gần như ngang nhau: Macro-F1 tốt nhất 0,9375 (E3, epoch 19) so với 0,9385 (E2, epoch 20).
- Trong thiết lập này, **SE không cải thiện được kết quả**.

### 4.3. Nhận xét: các lớp hay bị nhầm

- **Lớp yếu nhất ở cả hai mô hình** là PermanentCrop (F1 0,8934 ở E2, 0,8695 ở E3) và HerbaceousVegetation (0,9099 và 0,8899). Các lớp tốt nhất là Residential, SeaLake và Forest, với F1 khoảng 0,98–0,99.
- **Nhóm thực vật và nông nghiệp chiếm phần lớn lỗi**: PermanentCrop, HerbaceousVegetation, AnnualCrop, Pasture.
  - Cặp nhầm lớn nhất là PermanentCrop ↔ HerbaceousVegetation. E2 nhầm theo cả hai chiều (31 và 12 ảnh), E3 cũng vậy (8 và 34 ảnh).
  - Ngoài ra còn PermanentCrop → AnnualCrop (9 ảnh ở E2, 16 ảnh ở E3) và HerbaceousVegetation ↔ Pasture.
- **Nhóm thứ hai là các vật thể dạng dải hẹp:**
  - River → AnnualCrop: 14 ảnh (E2), 11 ảnh (E3).
  - River → Highway: 6 ảnh (E2), 13 ảnh (E3).
  - Industrial → Highway: 13 ảnh (E2).
- **Lý do có thể:**
  1. *Độ phân giải thấp và chỉ có 3 kênh màu.* Ảnh 64 × 64 ở 10 m/pixel không thấy rõ các hàng cây của vườn cây lâu năm hay vườn nho (PermanentCrop). Khi đó chúng trông giống thảm cỏ. Các lớp thực vật lại có màu xanh gần nhau. Ảnh RGB không có kênh cận hồng ngoại, vốn là kênh giúp phân biệt loại thực vật (EuroSAT có bản 13 kênh).
  2. *Mùa vụ.* Cùng một loại đất trông rất khác nhau tùy thời điểm chụp. Ví dụ, ruộng vừa thu hoạch trông giống đất trống, đồng cỏ khô trông giống thảm thực vật thân thảo.
  3. *Vật thể dạng dải hẹp.* Sông nhỏ và đường lớn đều là một dải dài cắt ngang ảnh. Màu nước phụ thuộc phù sa, nên có lúc gần với màu mặt đường.
  4. *Ảnh hỗn hợp.* Mỗi ảnh chỉ có một nhãn, nhưng thường chứa nhiều loại bề mặt. Ví dụ, ảnh "River" có ruộng hai bên bờ, ảnh "Industrial" có đường và bãi đỗ xe lớn.
- **So sánh từng lớp giữa E3 và E2:**
  - E3 giảm nhiều nhất ở AnnualCrop (−0,0252), PermanentCrop (−0,0239) và HerbaceousVegetation (−0,0200).
  - E3 tăng nhẹ ở Highway (+0,0062), SeaLake (+0,0036) và Forest (+0,0012).
  - Hướng nhầm chính giữa PermanentCrop và HerbaceousVegetation đảo chiều: E2 chủ yếu nhầm PermanentCrop thành HerbaceousVegetation (31 ảnh), E3 chủ yếu nhầm ngược lại (34 ảnh). Có vẻ SE làm **dịch chuyển** ranh giới giữa hai lớp này, chứ không làm ranh giới rõ hơn.

### 4.4. Độ tin cậy của phép so sánh

- **Mỗi mô hình chỉ được train một lần** (seed 42). Huấn luyện trên GPU cũng không hoàn toàn tất định. Vì vậy chênh lệch nhỏ giữa E2 và E3 **có thể chỉ là nhiễu**.
- **Chênh lệch nằm ở ngưỡng sai số thống kê.** Với accuracy khoảng 94,6% trên 4.050 ảnh, khoảng tin cậy 95% của accuracy *một* mô hình là khoảng ±0,70 điểm phần trăm. Chênh lệch 0,71 điểm phần trăm nằm đúng ở ngưỡng này. Để kiểm định có ý nghĩa trên cùng tập test (ví dụ kiểm định McNemar), cần dự đoán của từng ảnh. Đồ án không lưu dữ liệu này.
- **Bản thân quá trình huấn luyện dao động lớn hơn mức chênh lệch.** Macro-F1 trên validation có lúc giảm 0,0296 chỉ sau một epoch (E2, epoch 16 → 17), và 0,0158 ở E3 (epoch 19 → 20). Cả hai mức này đều lớn hơn chênh lệch 0,0072 trên test. Checkpoint tốt nhất phụ thuộc vào việc epoch nào tình cờ đạt đỉnh. Ngoài ra, epoch tốt nhất của E2 là epoch cuối cùng, cho thấy mô hình có thể chưa hội tụ hẳn sau 20 epoch với learning rate cố định.
- **Kết luận thận trọng:**
  - *Không* thể khẳng định E3 kém hơn E2.
  - *Có thể* nói SE **không mang lại cải thiện đo được** trên EuroSAT trong thiết lập này, trong khi tốn thêm 22% tham số và chậm hơn khi suy luận.
  - Để kết luận chắc hơn, cần: chạy lại mỗi mô hình với 3–5 seed và báo trung bình ± độ lệch chuẩn; lưu dự đoán từng ảnh để kiểm định McNemar; thử thêm lịch giảm learning rate hoặc nhiều epoch hơn.

## 5. Câu hỏi có thể gặp khi bảo vệ (phần MobileNetV2 / SE)

**1. Vì sao gọi là “inverted” residual?**
ResNet bottleneck đi theo thứ tự rộng → hẹp → rộng, và kết nối tắt nối các đầu rộng. MobileNetV2 làm ngược lại: hẹp → rộng (expand $t = 6$) → hẹp (project), và kết nối tắt nối các đầu hẹp. Nhờ đó, tensor lưu giữa các khối nhỏ, tiết kiệm bộ nhớ.

**2. Vì sao bỏ ReLU ở lớp project (linear bottleneck)?**
Ở không gian ít kênh, ReLU đưa phần âm về 0 và làm mất thông tin không khôi phục được. ReLU chỉ an toàn khi đặc trưng nằm trong một không gian con có số chiều thấp hơn nhiều so với không gian kích hoạt. Điều này đúng ở tầng mở rộng, nhưng không đúng ở bottleneck. Bài báo gốc cho thấy bỏ phi tuyến ở đây cho độ chính xác tốt hơn.

**3. Depthwise separable tiết kiệm bao nhiêu?**
Tỷ lệ chi phí so với conv thường là $1/N + 1/k^2$. Với kernel $3 \times 3$ và nhiều kênh, chi phí còn khoảng 1/8 đến 1/9.

**4. Khi nào khối có kết nối tắt?**
Chỉ khi stride = 1 và số kênh vào bằng số kênh ra. Trong 17 khối của mạng có 10 khối như vậy. Các khối giảm kích thước hoặc đổi số kênh không có nhánh tắt, và MobileNetV2 không dùng conv $1 \times 1$ để khớp như ResNet.

**5. Vì sao dùng ReLU6 thay vì ReLU?**
Giá trị bị chặn trong $[0, 6]$ nên ổn định khi tính với độ chính xác thấp (lượng tử hóa 8 bit trên thiết bị di động). Về độ chính xác trên GPU, ReLU6 không có lợi thế đáng kể so với ReLU.

**6. SE thêm bao nhiêu tham số?**
Mỗi SE có $2C^2/r + C + C/r$ tham số. Với 7 khối (`features.11–17`) và $r = 16$, tổng thêm 493.752 tham số. Mô hình tăng từ 2.236.682 lên 2.730.434 (+22,1%). Nếu dùng $r = 4$ sẽ thêm 1.960.032 tham số (+87,6%).

**7. Vì sao chỉ gắn SE vào các khối sâu?**
Bài báo SE cho thấy ở tầng sâu, trọng số kênh khác nhau rõ giữa các lớp, nên SE có tác dụng phân biệt. Ở tầng nông, đặc trưng mang tính chung (cạnh, màu) và SE gần như giống nhau giữa các lớp. Các khối sâu cũng chạy ở độ phân giải thấp ($8 \times 8$, $4 \times 4$) nên SE rẻ về tính toán.

**8. Vì sao khởi tạo SE với bias 3 và trọng số 0?**
Để ban đầu SE nhân mọi kênh với cùng hệ số $\sigma(3) \approx 0{,}95$, gần như phép đồng nhất. Cộng thêm việc E2 và E3 có cùng trọng số khởi tạo ở mọi tầng chung, E3 bắt đầu gần như đúng là E2. Mọi khác biệt về sau đều do SE học được, không do khởi tạo ngẫu nhiên khác nhau. SE vẫn học được vì gradient theo lớp FC thứ hai khác 0 ngay từ đầu.

**9. E3 không tốt hơn E2 (Macro-F1 trên test 0,9409 so với 0,9481), giải thích thế nào?**
Kết quả thực tế: chênh lệch −0,0072 Macro-F1, nhỏ hơn mức dao động của chính quá trình huấn luyện. Macro-F1 trên validation có lúc thay đổi tới 0,0296 chỉ sau một epoch. Trên validation, hai mô hình gần như ngang nhau (0,9375 và 0,9385). Các lý do có thể: (i) Nếu E2 đã đạt độ chính xác cao trên EuroSAT thì còn ít chỗ để cải thiện. Ảnh chỉ $64 \times 64$, phóng lên 128, nên thông tin có hạn. (ii) Chênh lệch dưới khoảng ±0,36 điểm phần trăm nằm trong sai số thống kê của tập test 4.050 ảnh, và mỗi thí nghiệm chỉ chạy một seed. (iii) SE thêm 22% tham số và được học từ đầu, trong khi số epoch và learning rate giữ giống E2 để so sánh công bằng, không tinh chỉnh riêng cho E3. Đây vẫn là kết quả có giá trị: trên bộ dữ liệu này, SE không mang lại lợi ích đáng kể so với chi phí thêm. Đồ án kiểm chứng một cơ chế đã có, nên kết quả âm tính cũng là một kết luận hợp lệ.

**10. Vì sao MobileNetV2 ít tham số hơn ResNet18 (khoảng 5 lần) mà trên CPU lại chạy chậm hơn?**
Số tham số và số phép tính (FLOPs) không quyết định trực tiếp tốc độ. Depthwise conv có rất ít phép tính trên mỗi byte dữ liệu đọc vào, nên bị giới hạn bởi băng thông bộ nhớ. Thư viện tối ưu cho depthwise conv cũng kém hơn so với conv $3 \times 3$ thường. Kết quả đo của nhóm (`results/benchmark_cpu.csv`, ảnh 128, batch 64, đo trên cùng kiến trúc): ResNet18 5,39 ms/ảnh, MobileNetV2 16,06 ms/ảnh. Lợi thế của MobileNetV2 là bộ nhớ và kích thước mô hình (checkpoint 9,19 MB so với 44,81 MB), và tốc độ trên phần cứng có tối ưu cho depthwise.

**11. SE khác gì với attention trong Transformer?**
SE chỉ tính **một trọng số cho mỗi kênh** từ thống kê toàn cục (trung bình không gian), không xét quan hệ giữa các vị trí. Self-attention tính trọng số giữa từng cặp vị trí (token). SE rất rẻ (chỉ hai lớp FC trên vector $C$ chiều) và thường gọi là channel attention.

**12. Làm sao biết MobileNetV2 tự cài là đúng?**
Kiểm thử so với bản tham chiếu của torchvision (khởi tạo ngẫu nhiên, chỉ dùng trong kiểm thử): cùng tên và kích thước của mọi tham số, cùng tổng 2.236.682 tham số. Khi chép cùng trọng số sang, hai bản cho đầu ra trùng nhau trên cùng ảnh. Kiểm thử cũng xác nhận các tính chất kiến trúc: không có kích hoạt ở lớp project, kết nối tắt đúng điều kiện, SE đúng vị trí.

**13. Train từ đầu khác gì dùng pretrained, và ảnh hưởng gì đến kết quả?**
Train từ đầu nghĩa là mọi trọng số khởi tạo ngẫu nhiên và chỉ học từ 18.900 ảnh train của EuroSAT, không mượn đặc trưng học từ ImageNet. Thường cần nhiều epoch hơn để hội tụ. Thực tế, với cùng split và cấu hình, E2 train từ đầu đạt accuracy 94,96% trên test. Lần chạy trước đó của nhóm với trọng số ImageNet đạt 98,64% (số liệu cũ lưu trong `results/mobilenetv2/` của repo). Bù lại, kết quả phản ánh đúng khả năng của kiến trúc trên chính bài toán này.

## Tài liệu tham khảo

[3] M. Sandler, A. Howard, M. Zhu, A. Zhmoginov, L.-C. Chen. *MobileNetV2: Inverted Residuals and Linear Bottlenecks*. CVPR 2018. https://arxiv.org/abs/1801.04381
[4] J. Hu, L. Shen, G. Sun. *Squeeze-and-Excitation Networks*. CVPR 2018. https://arxiv.org/abs/1709.01507
