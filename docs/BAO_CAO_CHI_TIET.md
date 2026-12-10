# BÁO CÁO CHI TIẾT DỰ ÁN
## Phân loại ảnh hoa bằng AlexNet (PyTorch) và triển khai Web API

---

| Thông tin | Nội dung |
|---|---|
| **Đề tài** | Phân loại ảnh hoa thành 3 lớp: Hoa Cúc (`daisy`), Hoa Ly (`lily`), Hoa Hồng (`rose`) |
| **Mô hình** | AlexNet (CNN) — transfer learning từ ImageNet |
| **Framework** | PyTorch 2.5.1 · torchvision 0.20.1 |
| **Ứng dụng** | REST API (FastAPI) + giao diện web upload ảnh |
| **Dữ liệu** | Kaggle Flower Classification (lọc còn 3 lớp) — 3.000 train / 1.500 val / 707 test |
| **Kết quả chính** | **Accuracy 94,20% · Macro F1 94,52%** trên 707 ảnh test |
| **Báo cáo được sinh từ** | checkpoint `best_alexnet_flowers.pth`, `outputs/history.json`, log huấn luyện và tập test thật |
| **Tài liệu liên quan** | [`BAO_CAO.md`](BAO_CAO.md) (báo cáo kỹ thuật gốc) · [`../notebooks/visualize_results.ipynb`](../notebooks/visualize_results.ipynb) (notebook sinh hình) |

> **Cách đọc báo cáo:** toàn bộ hình trong tài liệu này được sinh tự động bởi
> `src/utils/report_figures.py` từ artifact thật của dự án. Chạy
> `python scripts/generate_report_figures.py` để tái tạo; hình lưu tại `docs/figures/`.

---

## Mục lục

1. [Tóm tắt điều hành](#1-tóm-tắt-điều-hành)
2. [Bối cảnh và mục tiêu](#2-bối-cảnh-và-mục-tiêu)
3. [Dữ liệu](#3-dữ-liệu)
4. [Phương pháp](#4-phương-pháp)
5. [Kết quả thực nghiệm](#5-kết-quả-thực-nghiệm)
6. [Phân tích lỗi và độ tin cậy](#6-phân-tích-lỗi-và-độ-tin-cậy)
7. [Ứng dụng thực tế](#7-ứng-dụng-thực-tế)
8. [Hạn chế](#8-hạn-chế)
9. [Hướng phát triển](#9-hướng-phát-triển)
10. [Kết luận](#10-kết-luận)
11. [Phụ lục](#11-phụ-lục)

---

## 1. Tóm tắt điều hành

Dự án xây dựng một hệ thống hoàn chỉnh để **nhận diện loài hoa từ ảnh**, gồm ba phần:
huấn luyện mô hình AlexNet, đánh giá trên tập test độc lập, và triển khai thành **REST API +
giao diện web** cho phép người dùng tải ảnh lên và nhận kết quả kèm xác suất từng lớp.

**Kết quả nổi bật:**

| Chỉ số | Giá trị | Ngưỡng nghiệm thu | Trạng thái |
|---|---|---|---|
| Accuracy trên 707 ảnh test | **94,20%** | ≥ 83% | ✅ Vượt 11,2 điểm % |
| Macro F1 | **94,52%** | ≥ 84% | ✅ Vượt 10,5 điểm % |
| Recall lớp `lily` | **96,86%** | > 79% | ✅ |
| Recall lớp khó nhất `daisy` | **89,62%** | — | ⚠️ Điểm yếu cần cải thiện |
| Số ảnh dự đoán sai | 41/707 (5,8%) | — | — |
| Thời gian huấn luyện | ~9,5 phút (15 epoch, GPU Quadro T1000) | — | — |
| Kiểm thử tự động | 71 passed / 1 skipped | — | ✅ |

**Ba phát hiện quan trọng:**

1. **Transfer learning là yếu tố quyết định.** Cùng kiến trúc AlexNet, bản nạp trọng số
   ImageNet đạt 94,20% accuracy — cao hơn bản train from scratch **+10,75 điểm %** và chỉ
   cần **1 epoch** để vượt toàn bộ 15 epoch của bản scratch.
2. **Lỗi tập trung ở một cặp lớp.** 26/41 lỗi (63%) là **Hoa Cúc → Hoa Ly**. Hai loài hoa
   trắng nhiều cánh có hình dạng rất giống nhau; đây là giới hạn của đặc trưng AlexNet
   hơn là lỗi pipeline.
3. **Mô hình rất tự tin, kể cả khi sai.** Độ tin cậy trung bình của dự đoán đúng là 97,8%,
   của dự đoán sai vẫn tới 82,4% → cần thêm **ngưỡng từ chối** nếu triển khai thực tế.

---

## 2. Bối cảnh và mục tiêu

### 2.1 Bài toán

Cho một ảnh RGB (JPEG/PNG/BMP/WEBP, kích thước bất kỳ), dự đoán ảnh thuộc một trong ba lớp:

| Mã lớp | Tên tiếng Việt | Đặc điểm thị giác |
|---|---|---|
| `daisy` | Hoa Cúc | Cánh trắng mảnh, nhị vàng, thường mọc thành cụm |
| `lily` | Hoa Ly | Cánh trắng/hồng lớn, nhị dài, hoa đơn hoặc chùm |
| `rose` | Hoa Hồng | Cánh xếp lớp, màu đa dạng, hình dáng đặc trưng |

Đầu ra của hệ thống gồm **nhãn dự đoán** và **xác suất softmax của cả 3 lớp**, giúp người
dùng đánh giá mức độ tin cậy thay vì chỉ nhận một nhãn cứng.

### 2.2 Mục tiêu

1. **Mục tiêu mô hình:** đạt accuracy ≥ 83% và macro F1 ≥ 84% trên tập test, với ràng buộc
   bắt buộc sử dụng họ kiến trúc **AlexNet**.
2. **Mục tiêu kỹ thuật:** pipeline tái lập được (seed cố định), checkpoint tự mô tả, đánh giá
   không rò rỉ dữ liệu, có bộ kiểm thử tự động.
3. **Mục tiêu sản phẩm:** REST API + web UI hoạt động end-to-end, xử lý lỗi upload rõ ràng,
   hiển thị xác suất từng lớp.

### 2.3 Phạm vi

- **Trong phạm vi:** phân loại ảnh chứa đúng một bông hoa; huấn luyện, đánh giá, đóng gói API.
- **Ngoài phạm vi:** phát hiện/định vị nhiều bông hoa trong ảnh, nhận diện loài ngoài 3 lớp,
  huấn luyện lại trực tuyến, Docker/CI-CD (đã nêu ở hướng phát triển).

---

## 3. Dữ liệu

### 3.1 Nguồn và cách chia

- Nguồn: Kaggle `utkarshsaxenadn/flower-classification-5-classes-roselilyetc` (Version 1).
- Bộ gốc có 5 lớp; dự án **lọc giữ đúng 3 lớp** `daisy`, `lily`, `rose` và **giữ nguyên cách
  chia train/validation/test của tác giả** để kết quả so sánh được với các báo cáo tham khảo.
- Logic tải và lọc nằm duy nhất trong `src/data/downloader.py`; CLI `download_data.py` chỉ
  là wrapper.

### 3.2 Phân bố dữ liệu

![Phân bố dữ liệu theo lớp và tập dữ liệu](figures/01_dataset_distribution.png)

| Lớp | Train | Validation | Test | Tỷ lệ test |
|---|---:|---:|---:|---:|
| `daisy` (Hoa Cúc) | 1.000 | 500 | 260 | 36,8% |
| `lily` (Hoa Ly) | 1.000 | 500 | 350 | 49,5% |
| `rose` (Hoa Hồng) | 1.000 | 500 | **97** | **13,7%** |
| **Tổng** | **3.000** | **1.500** | **707** | 100% |

**Nhận xét:**

1. **Train cân bằng hoàn hảo** (1.000 ảnh/lớp) nhưng **test lệch mạnh**: `rose` chỉ có 97 ảnh.
   Vì vậy accuracy toàn tập bị chi phối bởi `lily`; báo cáo dùng **macro F1** làm chỉ số chính
   khi so sánh các phiên bản.
2. Với n = 707 và p ≈ 0,94, sai số chuẩn của accuracy xấp xỉ
   √(0,94 × 0,06 / 707) ≈ **0,9 điểm %**. Chênh lệch dưới ~2 điểm % giữa hai lần chạy **không
   có ý nghĩa thống kê**.
3. 3.000 ảnh train là **rất nhỏ** so với 57 triệu tham số của AlexNet — đây là nguyên nhân gốc
   khiến bản from scratch chỉ đạt 80–85%.

### 3.3 Tiền xử lý và tăng cường dữ liệu

| Giai đoạn | Pipeline |
|---|---|
| **Train** | `RandomResizedCrop(224)` → `RandomHorizontalFlip()` → `RandomRotation(15°)` → `ColorJitter(brightness/contrast/saturation=0.2)` → `ToTensor()` → `Normalize(ImageNet)` |
| **Val / Test / Inference** | `Resize(256)` → `CenterCrop(224)` → `ToTensor()` → `Normalize(ImageNet)` |

- Chuẩn hoá theo thống kê ImageNet: `mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`.
- Không dùng augmentation ở val/test để kết quả đánh giá ổn định và tái lập được.
- Ảnh upload từ điện thoại được chỉnh hướng theo **EXIF** (`ImageOps.exif_transpose`) trước
  khi dự đoán, tránh trường hợp ảnh bị xoay 90°.

---

## 4. Phương pháp

### 4.1 Kiến trúc AlexNet

| Thành phần | Cấu hình |
|---|---|
| `features` (5 tầng conv) | `Conv(3→64, k=11, s=4, p=2)` → MaxPool → `Conv(64→192, k=5, p=2)` → MaxPool → `Conv(192→384, k=3, p=1)` → `Conv(384→256, k=3, p=1)` → `Conv(256→256, k=3, p=1)` → MaxPool |
| `avgpool` | `AdaptiveAvgPool2d((6, 6))` |
| `classifier` | `Dropout(0.5)` → `Linear(9216→4096)` → ReLU → `Dropout(0.5)` → `Linear(4096→4096)` → ReLU → `Linear(4096→3)` |
| **Tổng tham số** | **57.016.131** (~57,0M) |

Hai biến thể, **chỉ khác nhau ở điểm khởi tạo trọng số**:

1. **`AlexNetFromScratch`** — khởi tạo ngẫu nhiên, huấn luyện từ đầu.
2. **`get_alexnet_pretrained`** — nạp trọng số ImageNet (`AlexNet_Weights.DEFAULT`), sau đó
   thay lớp cuối `classifier[6] = Linear(4096, num_classes)`. Chiến lược: **fine-tune toàn bộ
   mạng** (không đóng băng `features`) với learning rate nhỏ `1e-4`.

### 4.2 Cấu hình huấn luyện

| Thành phần | Lựa chọn | Lý do |
|---|---|---|
| Kích thước ảnh | 224 × 224 | Đúng kích thước AlexNet được huấn luyện trên ImageNet |
| Batch size | 32 | Cân bằng giữa tốc độ và bộ nhớ GPU |
| Loss | `CrossEntropyLoss` | Phân loại đa lớp, nhãn rời rạc |
| Optimizer | `Adam(lr=1e-4, weight_decay=1e-4)` | Hội tụ nhanh, phù hợp fine-tune |
| Scheduler | `ReduceLROnPlateau(mode='min', factor=0.5, patience=2)` | Giảm LR khi `val_loss` chững lại |
| Early stopping | `patience = 5` epoch | Tránh overfit, tiết kiệm thời gian |
| Chọn model | Checkpoint theo **`val_acc` tốt nhất** | Không dùng test set để chọn model |
| Seed | 42 | Tái lập tương đối giữa các lần chạy |

> Thứ tự `patience` có chủ đích: scheduler (2) < early stopping (5) → scheduler có ít nhất
> 1–2 lần giảm LR rồi thử lại trước khi quyết định dừng.

### 4.3 Luồng xử lý

```text
Kaggle dataset
     │  lọc 3 lớp, giữ split gốc
     ▼
flower_data_3classes/{train,val,test}/{daisy,lily,rose}
     │  ImageFolder + transforms
     ▼
DataLoader (batch 32)
     │
     ├── Train: AlexNet(ImageNet) fine-tune toàn bộ
     │        Adam 1e-4 · ReduceLROnPlateau · early stopping 5
     │        lưu checkpoint tốt nhất theo val_acc
     ▼
best_alexnet_flowers.pth  (+ metadata: arch, classes, val_acc, ...)
     │
     ├── Evaluator  → confusion matrix, classification report
     ├── Predictor  → đọc kiến trúc & thứ tự lớp TỪ checkpoint
     └── FastAPI    → nạp model một lần khi khởi động, phục vụ /api/predict
```

### 4.4 Các quyết định kỹ thuật đáng chú ý

| Vấn đề | Cách giải quyết | Lợi ích |
|---|---|---|
| Đổi `USE_PRETRAINED` sau khi train làm load sai kiến trúc | Checkpoint lưu `arch`, `use_pretrained`, `classes`, `num_classes` | Evaluator/predictor/app tự build đúng model |
| Thứ tự lớp hard-code trong `config` gây sai nhãn | Đọc `classes` từ checkpoint, hoán vị cột xác suất nếu cần | Nhãn luôn khớp với dữ liệu |
| Checkpoint quá nặng do lưu trạng thái Adam | Bỏ `optimizer_state_dict` khỏi checkpoint và metadata | 652MB → ~218MB, app không giữ tensor thừa trong RAM |
| Train trên dữ liệu lỗi mà vẫn "thành công" | `_ensure_split_ready()` raise lỗi rõ ràng nếu thiếu split/lớp rỗng | Không âm thầm sinh ảnh random |
| Đánh giá thiếu tin cậy | Giữ nguyên split gốc, chọn model bằng val_acc, test chỉ dùng một lần | Không rò rỉ dữ liệu test |
| Kết quả khó tái lập | `set_seed(42)` cho `random`/`numpy`/`torch` | Giảm dao động giữa các lần chạy |

---

## 5. Kết quả thực nghiệm

### 5.1 Tổng quan

![Dashboard tổng quan kết quả](figures/10_summary_dashboard.png)

### 5.2 Diễn biến huấn luyện (v3 — transfer learning)

![Loss và accuracy theo epoch](figures/02_training_curves.png)

| Epoch | Train Loss | Train Acc | Val Loss | Val Acc |
|---:|---:|---:|---:|---:|
| 01 | 0,4295 | 82,83% | 0,2012 | 92,47% |
| 02 | 0,2980 | 88,27% | 0,1726 | 93,80% |
| 03 | 0,2661 | 89,67% | 0,1440 | 95,20% |
| 04 | 0,2413 | 89,90% | 0,1650 | 94,00% |
| 05 | 0,2354 | 91,57% | 0,1496 | 94,93% |
| 06 | 0,1983 | 92,43% | 0,1560 | 94,80% |
| 07 | 0,1870 | 92,23% | 0,1208 | 96,27% |
| 08 | 0,1872 | 92,47% | 0,1488 | 94,80% |
| 09 | 0,1793 | 93,23% | 0,1279 | 95,87% |
| 10 | 0,1592 | 93,70% | 0,1122 | 96,40% |
| 11 | 0,1589 | 93,53% | 0,1217 | 96,13% |
| 12 | 0,1609 | 93,37% | 0,1213 | 96,40% |
| **13** | **0,1509** | **93,97%** | **0,1102** | **96,60%** ✅ |
| 14 | 0,1438 | 94,47% | 0,1348 | 95,87% |
| 15 | 0,1531 | 93,80% | 0,1275 | 96,00% |

**Nhận xét:**

- **Val accuracy luôn cao hơn train accuracy** trong giai đoạn đầu. Đây không phải lỗi:
  train dùng augmentation mạnh (crop, flip, rotation, color jitter) còn validation dùng ảnh
  gốc đã resize/crop giữa. Khi train accuracy bắt kịp (epoch 14), khoảng cách gần như biến mất.
- **Best val accuracy = 96,60% tại epoch 13** → checkpoint được lưu tại đây.
- Early stopping (patience 5) **không kích hoạt**: chuỗi không cải thiện dài nhất chỉ 3 epoch.
- **Epoch 1 đã đạt 92,47%** — chỉ một epoch fine-tune đã vượt toàn bộ 15 epoch của bản scratch
  (85,00% val accuracy). Đây là bằng chứng rõ nhất cho giá trị của pre-trained features.

### 5.3 Chi phí huấn luyện

![Thời gian huấn luyện mỗi epoch và tích luỹ](figures/03_training_cost.png)

- Tổng thời gian: **~9,5 phút** cho 15 epoch (trung bình 38,2 giây/epoch).
- Epoch đầu nhanh hơn (29,4s) do cache dữ liệu; các epoch sau ổn định 36–44s.
- Chi phí này rất thấp so với train from scratch cùng số epoch, nhờ hội tụ nhanh hơn.

### 5.4 Chỉ số trên tập test

| Chỉ số | Giá trị |
|---|---:|
| Accuracy | **94,20%** |
| Macro F1 | **94,52%** |
| Weighted F1 | 94,18% |
| Macro Precision | 94,72% |
| Macro Recall | 94,46% |
| Số ảnh test | 707 |
| Số ảnh sai | 41 (5,80%) |
| Độ tin cậy trung bình | 96,94% |

**Chi tiết theo lớp:**

| Lớp | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| `daisy` (Hoa Cúc) | 0,9708 | **0,8962** | 0,9320 | 260 |
| `lily` (Hoa Ly) | 0,9212 | **0,9686** | 0,9442 | 350 |
| `rose` (Hoa Hồng) | 0,9495 | **0,9691** | 0,9592 | 97 |
| **Macro avg** | **0,9472** | **0,9446** | **0,9452** | 707 |

![Precision, Recall và F1 theo từng lớp](figures/05_per_class_metrics.png)

### 5.5 Confusion matrix

![Confusion matrix: số lượng và tỷ lệ theo hàng](figures/04_confusion_matrix.png)

| Thật ↓ / Dự đoán → | `daisy` | `lily` | `rose` | Tổng |
|---|---:|---:|---:|---:|
| `daisy` | **233** | 26 | 1 | 260 |
| `lily` | 7 | **339** | 4 | 350 |
| `rose` | 0 | 3 | **94** | 97 |
| **Tổng dự đoán** | 240 | 368 | 99 | 707 |

**Đọc kết quả:**

- Đường chéo chiếm **666/707 = 94,20%**.
- `daisy` bị nhầm sang `lily` tới **26 ảnh** (10% số ảnh cúc) — chiếm **63% tổng số lỗi**.
- Chiều ngược lại `lily → daisy` chỉ 7 ảnh → model **thiên về `lily`** khi gặp ảnh hoa trắng
  nhiều cánh, một phần vì `lily` chiếm 49,5% tập test.
- `rose` gần như hoàn hảo: **0 ảnh** bị đoán nhầm sang `daisy`.

### 5.6 So sánh ba phiên bản

![So sánh v1, v2 và v3](figures/06_version_comparison.png)

| Mã | Loại | `USE_PRETRAINED` | Accuracy | Macro F1 | Val Acc | Ghi chú |
|---|---|---|---:|---:|---:|---|
| v1 | Baseline (code cũ) | False | 83,45% | 83,60% | 85,40% | Checkpoint đã xoá 2026-10-24 |
| v2 | Scratch (code mới) | False | 80,34% | 80,38% | 85,00% | Train lại để kiểm chứng |
| **v3** | **Transfer learning** | **True** | **94,20%** | **94,52%** | **96,60%** | **Đang triển khai** |

**Chênh lệch v3 so với v1: +10,75 điểm % accuracy, +10,92 điểm % macro F1.**

**Kiểm chứng không hồi quy:** v2 (scratch, code mới) cho kết quả *thấp hơn* v1 (80,34% vs
83,45%). Do sai số chuẩn ~0,9–1,5 điểm % trên 707 ảnh, nghi vấn đầu tiên là lỗi code. Nhóm
đã chạy evaluator **mới** trên checkpoint **cũ** (v1) và thu được đúng `0,8345 / 0,8360`,
trùng khớp tuyệt đối với baseline ⇒ **pipeline đánh giá mới không hồi quy**; chênh lệch nằm
trong dao động ngẫu nhiên do seed. Đây là lý do v3 được chọn làm bản triển khai.

---

## 6. Phân tích lỗi và độ tin cậy

### 6.1 Cơ cấu lỗi

![Phân tích lỗi](figures/07_error_analysis.png)

| Cặp nhầm lẫn | Số ảnh | Tỷ lệ trong tổng lỗi |
|---|---:|---:|
| `daisy` → `lily` | 26 | 63,4% |
| `lily` → `daisy` | 7 | 17,1% |
| `lily` → `rose` | 4 | 9,8% |
| `rose` → `lily` | 3 | 7,3% |
| `daisy` → `rose` | 1 | 2,4% |
| **Tổng** | **41** | **100%** |

**Nguyên nhân gốc:**

1. **Tương đồng thị giác:** hoa cúc trắng và hoa ly trắng đều có nhiều cánh mảnh, nhị nổi bật,
   cùng tông màu. AlexNet (2012) có receptive field lớn nhưng đặc trưng tầng thấp chưa đủ tinh
   để phân biệt cấu trúc cánh.
2. **Mất cân bằng tập test:** `lily` nhiều gấp 3,6 lần `rose`; mô hình có xu hướng chọn `lily`
   khi không chắc chắn.
3. **Nhiễu dữ liệu:** một số ảnh test là ảnh minh hoạ/vector, ảnh chụp cận cảnh một bộ phận
   hoặc ảnh có vật thể khác (xem mục 6.3). Những ảnh này nằm ngoài phân phối huấn luyện.

### 6.2 Độ tin cậy và tiềm năng "reject option"

![Phân bố độ tin cậy và đánh đổi coverage – accuracy](figures/08_confidence_analysis.png)

- **Dự đoán đúng:** độ tin cậy trung bình **97,8%**, phần lớn nằm trong khoảng 97–100%.
- **Dự đoán sai:** độ tin cậy trung bình vẫn tới **82,4%** → model **tự tin nhưng sai**.
- Nếu thêm ngưỡng từ chối `max(softmax) < τ`:
  - τ ≈ 80–85%: loại bỏ phần lớn dự đoán sai nhưng vẫn giữ ~95% coverage.
  - τ ≈ 95%: accuracy trong phần được trả lời tăng lên đáng kể, đổi lại coverage giảm.

Đây là cơ sở để chọn ngưỡng khi triển khai thực tế: thà trả về *"không xác định"* còn hơn
trả về một nhãn sai với độ tin cậy cao.

### 6.3 Dự đoán trên ảnh thật

![Dự đoán trên ảnh test thật](figures/09_sample_predictions.png)

Hình trên chọn mỗi lớp tối đa 1 ảnh dự đoán sai (nếu có) và 2 ảnh đúng. Có thể thấy:

- Ảnh **hoa hồng đỏ** và **hoa ly trắng** điển hình được dự đoán đúng với độ tin cậy ~100%.
- Ảnh **hoa cúc vàng** (nhiều bông) vẫn đúng nhờ đặc trưng nhị vàng.
- Các ảnh gây lỗi thường là **ảnh minh hoạ/vector**, **chụp cận cảnh**, hoặc **hoa cúc trắng
  chụp mờ** — đúng như phân tích định lượng ở mục 6.1.

---

## 7. Ứng dụng thực tế

### 7.1 Kiến trúc phần mềm

```text
config.py                     cấu hình trung tâm (đường dẫn, hyperparameter, seed, giới hạn upload)
download_data.py              CLI tải & lọc dữ liệu Kaggle
src/data/                     downloader · dataset · dataloader · transforms
src/models/                   alexnet · builder (build + load checkpoint tự mô tả)
src/pipelines/                trainer · evaluator · predictor
src/utils/                    console · logger · plotting · seed · report_figures
app/                          main.py (FastAPI) · static/ · templates/
tests/                        pytest
scripts/                      make_sample_images.py · generate_report_figures.py
notebooks/                    alexnet_flower_classification.ipynb · visualize_results.ipynb
docs/                         BAO_CAO.md · BAO_CAO_CHI_TIET.md · figures/
```

**Ba nguyên tắc thiết kế:**

- **Một nguồn sự thật duy nhất:** metadata của checkpoint quyết định `arch`, `use_pretrained`,
  thứ tự lớp — evaluator, predictor và app đều đọc từ đó thay vì hard-code.
- **Library vs entry point:** module trong `src/` chỉ gọi `logging.getLogger(__name__)` và
  KHÔNG tự gắn handler; chỉ entry point gọi `setup_logging()`.
- **Không âm thầm chịu lỗi:** thiếu dữ liệu/checkpoint → ném lỗi rõ ràng kèm gợi ý lệnh cần chạy.

### 7.2 REST API

| Method | Endpoint | Chức năng |
|---|---|---|
| `GET` | `/` | Web UI: kéo & thả ảnh, hiển thị 3 xác suất, ảnh mẫu thật |
| `GET` | `/api/health` | Trạng thái + metadata model (arch, val_acc, classes, trained_at…) |
| `GET` | `/api/samples` | Danh sách ảnh mẫu hoa thật |
| `POST` | `/api/predict` | Upload ảnh → nhãn + xác suất 3 lớp |
| `GET` | `/docs` | Swagger UI |

**Kiểm soát dữ liệu vào `POST /api/predict`:**

| Trường hợp | HTTP | Thông báo (tiếng Việt) |
|---|---|---|
| Sai content-type | 400 | `File 'n.txt' không phải ảnh (content-type: text/plain).` |
| Đuôi file không hỗ trợ | 400 | `Định dạng '.gif' không được hỗ trợ. Chỉ nhận: .jpg, .jpeg, .png, .bmp, .webp.` |
| Ảnh hỏng | 400 | `Không đọc được nội dung ảnh. File có thể bị hỏng hoặc không phải là ảnh.` |
| File rỗng | 400 | `File rỗng, không có dữ liệu ảnh.` |
| Ảnh > 10MB | 413 | `Ảnh vượt quá giới hạn 10MB (kích thước thực tế: 12.4MB).` |
| Model chưa sẵn sàng | 503 | `Mô hình chưa được khởi tạo xong. Vui lòng thử lại sau vài giây.` |

- Model được nạp **một lần** khi server khởi động qua `lifespan`, giải phóng khi tắt.
- Giới hạn dung lượng do `config.MAX_UPLOAD_SIZE_MB` quyết định, truyền xuống UI để client và
  server kiểm tra cùng một con số.
- Thiếu checkpoint: server vẫn chạy, trả `model_trained: false` và UI hiện banner cảnh báo.

**Kiểm thử thủ công end-to-end (server thật + checkpoint v3):**

| Ảnh mẫu | Dự đoán | Độ tin cậy |
|---|---|---:|
| `daisy.jpg` | Hoa Cúc (Daisy) | 97,33% |
| `lily.jpg` | Hoa Ly (Lily) | 99,99% |
| `rose.jpg` | Hoa Hồng (Rose) | 100,00% |

### 7.3 Kiểm thử tự động

```bash
pytest -q        # 71 passed, 1 skipped (~11 giây)
```

| Module | Nội dung |
|---|---|
| `test_model.py` | Forward pass, số lớp đầu ra, nhánh pretrained |
| `test_transforms.py` | Shape `3×224×224`, công thức normalize, augmentation |
| `test_checkpoint.py` | Format checkpoint cũ/mới, thứ tự lớp, `use_pretrained` |
| `test_predictor.py` | Cấu trúc kết quả, tổng xác suất = 100%, nhãn tiếng Việt |
| `test_downloader.py` | Lọc đuôi file, cấu trúc Kaggle (không cần mạng) |
| `test_dataloader.py` | Rào chắn thiếu split / lớp rỗng |
| `test_api.py` | Validate upload, mã lỗi 400/413, `/api/health`, `/api/samples` |

> Test dùng `TestClient` + `FakePredictor` nên **không cần checkpoint 218MB** — chạy được trên
> máy chưa train model.

---

## 8. Hạn chế

1. **Mất cân bằng tập test:** `rose` chỉ 97 ảnh → sai số chuẩn lớn, chỉ số lớp này kém ổn định.
2. **Nhầm `daisy` ↔ `lily`:** 26/260 ảnh hoa cúc bị đoán thành hoa ly; recall `daisy` chỉ 0,90.
3. **AlexNet from scratch kém:** chỉ 80–85% vì 3.000 ảnh train quá nhỏ so với 57M tham số;
   AlexNet cũng là kiến trúc 2012, đã lạc hậu so với ResNet/EfficientNet/ViT.
4. **Chỉ nhận ảnh chứa đúng một bông hoa:** chưa có phát hiện/định vị đối tượng.
5. **Chưa có lớp từ chối:** model luôn trả về 1 trong 3 lớp, kể cả ảnh không phải hoa →
   độ tin cậy cao nhưng sai (đã định lượng ở mục 6.2).
6. **Fine-tune toàn bộ mạng:** chưa thử đóng băng có chọn lọc hoặc discriminative learning rate.
7. **Chưa đóng gói triển khai:** chưa có Docker/hosting, chưa export ONNX, chưa có CI/CD.

---

## 9. Hướng phát triển

| Ưu tiên | Việc cần làm | Kỳ vọng |
|---|---|---|
| **Cao** | Bổ sung dữ liệu `rose` (đặc biệt tập test) | Đánh giá công bằng hơn, giảm sai số chuẩn |
| **Cao** | `WeightedRandomSampler` / class weight cho `CrossEntropyLoss` | Giảm thiên lệch về `lily`, tăng recall `daisy` |
| **Cao** | Ngưỡng từ chối `max(softmax) < τ` → "không xác định" | Tránh kết quả tự tin nhưng sai khi gặp ảnh lạ |
| Trung bình | Unfreeze có chọn lọc + LR riêng cho `features` | Tăng nhẹ accuracy, giảm thời gian train |
| Trung bình | Export ONNX / `torch.compile` | Inference nhanh hơn cho web app |
| Trung bình | Thêm test cho CLI, coverage ≥ 80% | Tăng độ tin cậy khi bảo trì |
| Thấp | Docker hoá + GitHub Actions | Triển khai và kiểm thử tự động |
| Thấp | So sánh tham khảo với ResNet50/EfficientNet-B0 | Đặt kết quả vào bối cảnh kiến trúc hiện đại |

---

## 10. Kết luận

1. **Mục tiêu đạt và vượt:** AlexNet transfer learning đạt **94,20% accuracy** và
   **94,52% macro F1**, vượt ngưỡng nghiệm thu (83%/84%) lần lượt **11,2** và **10,5** điểm %.
2. **Transfer learning là quyết định đúng:** cải thiện **+10,75 điểm % accuracy** so với
   baseline scratch; chỉ 1 epoch đã vượt toàn bộ 15 epoch của bản scratch.
3. **Chất lượng sản phẩm:** pipeline tái lập được, checkpoint tự mô tả, REST API + web UI
   hoàn chỉnh, 71 test tự động pass, xử lý lỗi upload rõ ràng bằng tiếng Việt.
4. **Điểm yếu đã được định lượng rõ:** lỗi tập trung ở cặp `daisy → lily` (63% tổng lỗi);
   giải pháp ưu tiên là bổ sung dữ liệu `rose`, cân bằng lớp và thêm ngưỡng từ chối.
5. **Giá trị thực tiễn:** với ~9,5 phút huấn luyện trên GPU phổ thông, dự án chứng minh
   transfer learning cho phép xây dựng ứng dụng phân loại ảnh chất lượng cao với dữ liệu nhỏ.

---

## 11. Phụ lục

### 11.1 Artifact của dự án

| File | Nội dung |
|---|---|
| `checkpoints/best_alexnet_flowers.pth` | Model v3 đang triển khai (epoch 13, val_acc 0,966, pretrained) — ~218MB |
| `outputs/history.json` | Lịch sử loss/accuracy 15 epoch |
| `outputs/training_curves.png` | Đồ thị huấn luyện do trainer sinh |
| `outputs/confusion_matrix.png` | Confusion matrix do evaluator sinh |
| `outputs/train_run_v3_pretrained.log` | Log huấn luyện v3 (nguồn thời gian epoch) |
| `outputs/report_test_predictions.npz` | Cache dự đoán 707 ảnh test |
| `outputs/report_metrics.json` | Số liệu tổng hợp do script báo cáo sinh |
| `docs/figures/*.png` | 10 hình dùng trong báo cáo này |
| `samples/{daisy,lily,rose}.jpg` | 3 ảnh mẫu thật cho web app (~23KB) |

> `checkpoints/*.pth`, `flower_data_3classes/` và `outputs/*` bị `.gitignore`.
> `docs/figures/` và `samples/` được commit để báo cáo và web app hoạt động sau khi clone.

### 11.2 Tái tạo hình và số liệu

```bash
# Cách 1: chạy script (không cần Jupyter)
python scripts/generate_report_figures.py            # dùng cache dự đoán
python scripts/generate_report_figures.py --force    # suy luận lại 707 ảnh

# Cách 2: mở notebook, chạy tuần tự các cell
jupyter notebook notebooks/visualize_results.ipynb
```

Script sinh **10 hình** vào `docs/figures/`:

| # | File | Nội dung |
|---|---|---|
| 01 | `01_dataset_distribution.png` | Phân bố ảnh theo lớp và split |
| 02 | `02_training_curves.png` | Loss/accuracy theo epoch, đánh dấu best epoch |
| 03 | `03_training_cost.png` | Thời gian mỗi epoch và thời gian tích luỹ |
| 04 | `04_confusion_matrix.png` | Confusion matrix dạng số lượng và tỷ lệ |
| 05 | `05_per_class_metrics.png` | Precision/Recall/F1 từng lớp |
| 06 | `06_version_comparison.png` | So sánh v1/v2/v3 |
| 07 | `07_error_analysis.png` | Cặp nhầm lẫn và tỷ lệ đúng/sai |
| 08 | `08_confidence_analysis.png` | Phân bố độ tin cậy + coverage/accuracy |
| 09 | `09_sample_predictions.png` | Ảnh test thật kèm dự đoán |
| 10 | `10_summary_dashboard.png` | Dashboard tổng hợp |

### 11.3 Môi trường đã kiểm thử

| Thành phần | Phiên bản |
|---|---|
| Python | 3.12.10 |
| torch / torchvision | 2.5.1+cu121 / 0.20.1+cu121 |
| GPU | NVIDIA Quadro T1000 (CUDA) |
| fastapi / uvicorn | 0.141.1 / 0.53.0 |
| scikit-learn / matplotlib / seaborn | 1.9.1 / 3.11.2 / 0.13.2 |
| pytest / httpx | 9.1.1 / 0.28.1 |

### 11.4 Chạy nhanh toàn bộ dự án

```bash
# 1. Cài đặt
pip install -r requirements.txt && pip install -r requirements-dev.txt

# 2. Dữ liệu (cần ~/.kaggle/kaggle.json)
python download_data.py

# 3. Huấn luyện (transfer learning — cấu hình mặc định)
python -m src.pipelines.trainer

# 4. Đánh giá
python -m src.pipelines.evaluator

# 5. Ảnh mẫu + web app
python scripts/make_sample_images.py
python -m uvicorn app.main:app --reload      # http://127.0.0.1:8000

# 6. Dự đoán nhanh bằng CLI
python -m src.pipelines.predictor

# 7. Test
pytest -q

# 8. Sinh hình + số liệu cho báo cáo
python scripts/generate_report_figures.py
```

---

*Báo cáo được tổng hợp từ mã nguồn, checkpoint và kết quả đánh giá thật của dự án.
Số liệu test được tính lại trực tiếp trên `checkpoints/best_alexnet_flowers.pth` (707 ảnh,
accuracy 0,9420 · macro F1 0,9452), khớp với báo cáo kỹ thuật gốc `docs/BAO_CAO.md`.*
