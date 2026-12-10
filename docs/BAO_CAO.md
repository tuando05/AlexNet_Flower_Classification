# 📄 BÁO CÁO ĐỒ ÁN — Phân Loại Ảnh Hoa Bằng AlexNet (PyTorch)

**Đề tài:** Phân loại ảnh hoa thành 3 lớp — Hoa Hồng (Rose), Hoa Cúc (Daisy), Hoa Ly (Lily)
**Mô hình:** AlexNet (CNN, PyTorch) + ứng dụng web FastAPI
**Cập nhật:** 2026-10-29 · **Nhánh:** `refactor/fix-project`

> **Kết luận ngắn:** AlexNet **transfer learning** từ ImageNet đạt **Accuracy 94,20%** và
> **Macro F1 94,52%** trên 707 ảnh test, vượt bản *from scratch* **+13,86 pp** accuracy.
> Sản phẩm kèm REST API + giao diện web và bộ test tự động **69 passed / 1 skipped**.

---

## 1. Bài toán & tiêu chí nghiệm thu

| Nội dung | Mô tả |
|---|---|
| **Bài toán** | Phân loại ảnh (image classification), 3 lớp: `daisy`, `lily`, `rose` |
| **Đầu vào** | Ảnh RGB (JPEG/PNG/BMP/WEBP), mọi kích thước |
| **Đầu ra** | Nhãn dự đoán + xác suất softmax của cả 3 lớp |
| **Ràng buộc** | Bắt buộc dùng họ kiến trúc **AlexNet** (yêu cầu đồ án) |
| **Ứng dụng** | REST API + Web UI: upload ảnh, xem độ tin cậy từng lớp |

| Tiêu chí | Ngưỡng | Kết quả (v3) |
|---|---|---|
| Accuracy trên tập test | ≥ 0,83 | **0,9420** ✅ |
| Macro F1 | ≥ 0,84 | **0,9452** ✅ |
| Recall lớp `lily` | > 0,79 | **0,97** ✅ |
| Checkpoint có metadata tự mô tả | có | có ✅ |

---

## 2. Bộ dữ liệu

### 2.1 Nguồn

- Kaggle: `utkarshsaxenadn/flower-classification-5-classes-roselilyetc` (Version 1)
- Bộ gốc có 5 lớp; đồ án **lọc giữ đúng 3 lớp** `daisy`, `lily`, `rose`, giữ nguyên cách chia
  train/validation/test của tác giả dataset.
- Toàn bộ logic tải + lọc nằm trong `src/data/downloader.py`, chạy qua `python download_data.py`.

### 2.2 Phân bố dữ liệu

| Lớp | Train | Validation | Test |
|---|---|---|---|
| `daisy` (Hoa Cúc) | 1.000 | 500 | 260 |
| `lily` (Hoa Ly) | 1.000 | 500 | 350 |
| `rose` (Hoa Hồng) | 1.000 | 500 | **97** |
| **Tổng** | **3.000** | **1.500** | **707** |

**Nhận xét quan trọng:**

1. Tập train **cân bằng hoàn hảo** (1.000 ảnh/lớp), nhưng tập **test rất lệch**: `rose` chỉ có 97 ảnh
   (13,7% tập test) so với `lily` 350 ảnh → **dùng macro F1 làm chỉ số chính khi so sánh phiên bản**.
2. Với n = 707, sai số chuẩn của accuracy ≈ √(0,94·0,06/707) ≈ **0,9 pp**. Chênh lệch dưới ~2 pp
   giữa hai lần chạy **không có ý nghĩa thống kê**.
3. 3.000 ảnh train là **rất nhỏ** so với nhu cầu của AlexNet (57M tham số) → đây là nguyên nhân
   gốc khiến bản *from scratch* chỉ đạt ~80–85%.

### 2.3 Tiền xử lý & tăng cường dữ liệu

| Giai đoạn | Pipeline |
|---|---|
| **Train** | `RandomResizedCrop(224)` → `RandomHorizontalFlip()` → `RandomRotation(15°)` → `ColorJitter(brightness/contrast/saturation=0.2)` → `ToTensor()` → `Normalize(ImageNet)` |
| **Val/Test/Inference** | `Resize(256)` → `CenterCrop(224)` → `ToTensor()` → `Normalize(ImageNet)` |

- Chuẩn hoá theo thống kê ImageNet: `mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`.
- Không dùng augmentation ở val/test để kết quả đánh giá ổn định và tái lập được.
- Ảnh upload từ điện thoại được chỉnh hướng theo **EXIF** (`ImageOps.exif_transpose`) trước khi dự đoán.

---

## 3. Kiến trúc mô hình

### 3.1 AlexNet (`src/models/alexnet.py`)

| Thành phần | Cấu hình |
|---|---|
| `features` (5 conv) | `Conv(3→64, k=11, s=4, p=2)` → MaxPool → `Conv(64→192, k=5, p=2)` → MaxPool → `Conv(192→384, k=3, p=1)` → `Conv(384→256, k=3, p=1)` → `Conv(256→256, k=3, p=1)` → MaxPool |
| `avgpool` | `AdaptiveAvgPool2d((6,6))` |
| `classifier` | `Dropout(0.5)` → `Linear(9216→4096)` → ReLU → `Dropout(0.5)` → `Linear(4096→4096)` → ReLU → `Linear(4096→3)` |
| **Tổng tham số** | **57.016.131** (~57,0M) |

Hai biến thể, chỉ khác nhau ở **điểm khởi tạo trọng số**:

1. **`AlexNetFromScratch`** — khởi tạo ngẫu nhiên, huấn luyện từ đầu.
2. **`get_alexnet_pretrained`** — nạp trọng số **ImageNet** (`AlexNet_Weights.DEFAULT`), sau đó **thay
   lớp cuối** `classifier[6] = Linear(4096, num_classes)`. Chiến lược: **fine-tune toàn bộ mạng**
   (không đóng băng `features`) với learning rate nhỏ (1e-4).

### 3.2 Hàm mất mát & tối ưu

| Thành phần | Lựa chọn | Lý do |
|---|---|---|
| Loss | `CrossEntropyLoss` | Phân loại đa lớp, nhãn rời rạc |
| Optimizer | `Adam(lr=1e-4, weight_decay=1e-4)` | Hội tụ nhanh, phù hợp fine-tune |
| Scheduler | `ReduceLROnPlateau(mode='min', factor=0.5, patience=2)` | Giảm LR khi `val_loss` chững lại |
| Early stopping | `patience = 5` epoch | Tránh overfit, tiết kiệm thời gian |
| Chọn model | Lưu checkpoint theo **`val_acc` tốt nhất** | Không dùng test set để chọn model |

> Thứ tự `patience` có chủ đích: scheduler (2) < early stopping (5) → scheduler có ít nhất 1–2 lần
> giảm LR rồi thử lại trước khi quyết định dừng.

---

## 4. Quy trình huấn luyện

**Cấu hình chung cho cả 3 phiên bản:** 224×224, batch 32, Adam lr=1e-4 wd=1e-4, 15 epoch tối đa,
seed 42, GPU Quadro T1000, `torch 2.5.1+cu121`.

```bash
python download_data.py                      # tải & lọc dữ liệu
python -m src.pipelines.trainer              # huấn luyện (USE_PRETRAINED trong config.py)
python -m src.pipelines.evaluator            # đánh giá trên tập test
```

**Các cơ chế đã có trong pipeline:**

1. **Early stopping + đo thời gian từng epoch** → kiểm soát overfit và biết chi phí thật.
2. **`set_seed(42)`** cho `random`/`numpy`/`torch` → giảm dao động giữa các lần chạy.
3. **Checkpoint tự mô tả**: lưu kèm `arch`, `use_pretrained`, `classes`, `num_classes`, `image_size`,
   `batch_size`, `learning_rate`, `val_acc`, `trained_at` → `FlowerPredictor` đọc **kiến trúc và thứ tự
   lớp từ chính checkpoint**, load được cả bản scratch lẫn pretrained mà không cần sửa `config.py`.
4. **Rào chắn dữ liệu**: báo lỗi rõ ràng nếu thiếu `train/val/test` hoặc một lớp bị rỗng, thay vì
   tự sinh ảnh ngẫu nhiên như bản cũ.
5. **`history.json` + `training_curves.png`** tự động sau mỗi lần train.
6. **Checkpoint gọn**: không lưu `optimizer_state_dict` (trạng thái Adam nặng gấp ~3 lần trọng số và
   không bao giờ dùng lại) → **652MB → ~218MB**; `load_checkpoint_data()` cũng lọc bỏ key này khỏi
   `metadata` để app web không giữ hàng trăm MB tensor trong RAM.

---

## 5. Kết quả

### 5.1 Ba phiên bản & so sánh trên tập test (707 ảnh)

| Mã | Loại | `USE_PRETRAINED` | Checkpoint | Ghi chú |
|---|---|---|---|---|
| **v1** | Baseline (code cũ) | False | `..._v1_scratch.pth` | Trước khi sửa, không có metadata — **đã xoá 2026-10-24** |
| **v2** | Scratch (code mới) | False | `..._v2_scratch.pth` | Train lại để kiểm chứng — **đã xoá 2026-10-24** |
| **v3** | **Transfer learning** ✅ | **True** | `best_alexnet_flowers.pth` | **Đang triển khai** |

| Chỉ số | v1 Baseline | v2 Scratch | **v3 Pretrained** | v3 so với v1 |
|---|---|---|---|---|
| **Accuracy** | 0,8345 | 0,8034 | **0,9420** | 🟢 **+10,75 pp** |
| **Macro F1** | 0,8360 | 0,8038 | **0,9452** | 🟢 **+10,92 pp** |
| Macro Precision | 0,82 | 0,78 | **0,95** | +13 pp |
| Macro Recall | 0,86 | 0,84 | **0,94** | +8 pp |
| Val Acc (best) | 0,8540 | 0,8500 | **0,9660** | +11,20 pp |
| Best epoch | 15 | 13 | 13 | — |

**Chi tiết F1 theo lớp:**

| Lớp | Support | v1 Baseline | v2 Scratch | **v3 Pretrained** |
|---|---|---|---|---|
| `daisy` | 260 | 0,84 | 0,82 | **0,93** |
| `lily` | 350 | 0,83 | 0,79 | **0,94** |
| `rose` | 97 | 0,84 | 0,80 | **0,96** |

### 5.2 Classification report của model triển khai (v3)

| Lớp | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| `daisy` | 0,97 | **0,90** | 0,93 | 260 |
| `lily` | 0,92 | 0,97 | 0,94 | 350 |
| `rose` | 0,95 | 0,97 | 0,96 | 97 |
| **accuracy** | | | **0,94** | 707 |
| **macro avg** | 0,95 | 0,94 | **0,95** | 707 |
| **weighted avg** | 0,94 | 0,94 | 0,94 | 707 |

**Confusion matrix** (hàng = nhãn thật, cột = nhãn dự đoán):

| true ↓ / pred → | `daisy` | `lily` | `rose` | Tổng |
|---|---|---|---|---|
| `daisy` | **233** | 26 | 1 | 260 |
| `lily` | 7 | **339** | 4 | 350 |
| `rose` | 0 | 3 | **94** | 97 |

**Phân tích lỗi:**

- Tổng số ảnh sai: **41/707 (5,8%)**.
- **Nhầm chủ yếu `daisy` → `lily` (26 ảnh, 63% tổng số lỗi).** Hoa cúc trắng và hoa ly trắng có
  hình dạng cánh/nhị rất giống nhau.
- Chiều ngược lại ít hơn nhiều (`lily` → `daisy` chỉ 7 ảnh) → model **thiên về `lily`** khi gặp ảnh
  hoa trắng nhiều cánh, hệ quả của việc `lily` là lớp đông nhất trong test.
- `rose` gần như hoàn hảo (0 ảnh bị đoán nhầm sang `daisy`).

### 5.3 Diễn biến huấn luyện v3 (transfer learning)

| Epoch | Train Loss | Train Acc | Val Loss | Val Acc | Time |
|---|---|---|---|---|---|
| 01 | 0,4295 | 82,83% | 0,2012 | **92,47%** | 29,4s |
| 02 | 0,2980 | 88,27% | 0,1726 | 93,80% | 29,9s |
| 03 | 0,2661 | 89,67% | 0,1440 | 95,20% | 33,8s |
| 04 | 0,2413 | 89,90% | 0,1650 | 94,00% | 36,4s |
| 05 | 0,2354 | 91,57% | 0,1496 | 94,93% | 36,2s |
| 06 | 0,1983 | 92,43% | 0,1560 | 94,80% | 36,1s |
| 07 | 0,1870 | 92,23% | 0,1208 | 96,27% | 43,3s |
| 08 | 0,1872 | 92,47% | 0,1488 | 94,80% | 40,4s |
| 09 | 0,1793 | 93,23% | 0,1279 | 95,87% | 41,8s |
| 10 | 0,1592 | 93,70% | 0,1122 | 96,40% | 40,5s |
| 11 | 0,1589 | 93,53% | 0,1217 | 96,13% | 43,5s |
| 12 | 0,1609 | 93,37% | 0,1213 | 96,40% | 41,4s |
| **13** | **0,1509** | **93,97%** | **0,1102** | **96,60%** ✅ | 40,4s |
| 14 | 0,1438 | 94,47% | 0,1348 | 95,87% | 39,7s |
| 15 | 0,1531 | 93,80% | 0,1275 | 96,00% | 39,9s |

- **Best val_acc = 96,60% tại epoch 13** → đã lưu vào `checkpoints/best_alexnet_flowers.pth`.
- Early stopping (patience 5) **không kích hoạt** — chuỗi không cải thiện dài nhất là 3 epoch.
- Thời gian: **~9,5 phút** cho 15 epoch (≈ 30–43 giây/epoch, sau khi tải weights ImageNet 233MB).
- **Epoch 1 đã đạt 92,47%** — bằng chứng rõ nhất cho giá trị của pre-trained features: chỉ 1 epoch đã
  vượt toàn bộ 15 epoch của bản scratch.

### 5.4 Diễn biến v2 (scratch) — để so sánh

| Epoch | Train Loss | Train Acc | Val Loss | Val Acc |
|---|---|---|---|---|
| 01 | 0,8847 | 55,20% | 0,7170 | 65,33% |
| 05 | 0,5903 | 74,63% | 0,5172 | 79,13% |
| 10 | 0,5442 | 76,77% | 0,4290 | 82,13% |
| **13** | 0,5165 | 77,90% | 0,3976 | **85,00%** ✅ |
| 15 | 0,4822 | 79,53% | 0,4119 | 84,00% |

### 5.5 Baseline v1 (trước khi sửa) — chi tiết

| Lớp | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| `daisy` | 0,82 | 0,87 | 0,84 | 260 |
| `lily` | 0,87 | **0,79** | 0,83 | 350 |
| `rose` | **0,78** | 0,91 | 0,84 | 97 |
| **Accuracy** | | | **0,8345** | 707 |
| **Macro avg** | 0,82 | 0,86 | **0,8360** | 707 |

Điểm yếu baseline: `lily` recall thấp nhất (0,79), `rose` precision thấp nhất (0,78).

### 5.6 Kiểm chứng không hồi quy

v2 (scratch, code mới) cho kết quả *thấp hơn* v1 (0,8034 vs 0,8345). Do sai số chuẩn ≈ 0,9–1,5 pp trên
707 ảnh, nghi vấn đầu tiên là **lỗi code**. Cách kiểm chứng: chạy lại evaluator **mới** trên checkpoint
**cũ** (v1) → thu được đúng `0,8345 / 0,8360`, trùng khớp tuyệt đối với baseline ⇒ pipeline đánh giá mới
**không hồi quy**; chênh lệch nằm trong dao động ngẫu nhiên do seed.

---

## 6. Ứng dụng

### 6.1 Cấu trúc phần mềm

```
config.py                     ← cấu hình trung tâm (đường dẫn, hyperparameter, seed, giới hạn upload)
download_data.py              ← CLI tải & lọc dữ liệu Kaggle
src/data/                     downloader · dataset · dataloader · transforms
src/models/                   alexnet · builder
src/pipelines/                trainer · evaluator · predictor
src/utils/                    console · logger · plotting · seed
app/                          main.py (FastAPI) · static/ · templates/
tests/                        pytest (69 passed / 1 skipped)
scripts/                      make_sample_images.py
```

**Nguyên tắc thiết kế:**

- **Một nguồn sự thật duy nhất**: metadata của checkpoint quyết định `arch`, `use_pretrained`, thứ tự
  lớp — evaluator, predictor và app đều đọc từ đó thay vì hard-code.
- **Library vs entry point**: module trong `src/` chỉ gọi `logging.getLogger(__name__)` và KHÔNG tự gắn
  handler; chỉ entry point gọi `setup_logging()`. Entry point chạy bằng `python -m` đặt tên logger cố
  định để log hiện đúng tên module thay vì `__main__`.
- **Không âm thầm chịu lỗi**: thiếu dữ liệu/checkpoint → ném lỗi rõ ràng kèm gợi ý lệnh cần chạy.

### 6.2 REST API

| Method | Endpoint | Chức năng |
|---|---|---|
| `GET` | `/` | Web UI (Glassmorphism, kéo & thả, 3 ảnh mẫu thật) |
| `GET` | `/api/health` | Trạng thái + metadata model (arch, val_acc, classes, trained_at…) |
| `GET` | `/api/samples` | Danh sách ảnh mẫu hoa thật |
| `POST` | `/api/predict` | Dự đoán từ ảnh upload |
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

- Model được nạp **một lần** khi server khởi động qua `lifespan` context manager, giải phóng khi tắt.
- Giới hạn dung lượng do `config.MAX_UPLOAD_SIZE_MB` quyết định và được truyền xuống UI → client và
  server kiểm tra cùng một con số.
- Nếu thiếu checkpoint, server vẫn chạy nhưng trả `model_trained: false` và UI hiện banner cảnh báo.

### 6.3 Kiểm thử tự động

```bash
pytest -q        # 69 passed, 1 skipped (~6 giây)
```

| Module | Nội dung kiểm thử |
|---|---|
| `test_model.py` | Forward pass, số lớp đầu ra, nhánh pretrained |
| `test_transforms.py` | Shape `3×224×224`, công thức normalize, augmentation |
| `test_checkpoint.py` | Format checkpoint cũ/mới, thứ tự lớp + `use_pretrained` từ checkpoint |
| `test_predictor.py` | Cấu trúc kết quả, tổng xác suất = 100%, nhãn tiếng Việt |
| `test_downloader.py` | Lọc đuôi file, cấu trúc Kaggle (không cần mạng) |
| `test_dataloader.py` | Rào chắn thiếu split / lớp rỗng |
| `test_api.py` | Validate upload, mã lỗi 400/413, `/api/health`, `/api/samples`, ảnh mẫu |

> Test dùng `TestClient` + `FakePredictor` nên **không cần checkpoint 218MB** — chạy được cả trên máy
> chưa train model.

### 6.4 Kiểm thử thủ công end-to-end (server thật + checkpoint v3)

| Ảnh mẫu | Dự đoán | Độ tin cậy |
|---|---|---|
| `daisy.jpg` | Hoa Cúc (Daisy) | 97,33% |
| `lily.jpg` | Hoa Ly (Lily) | 99,99% |
| `rose.jpg` | Hoa Hồng (Rose) | 100,00% |

Toàn bộ trường hợp lỗi ở mục 6.2 đều trả đúng mã HTTP + thông báo tiếng Việt.

---

## 7. Hạn chế

1. **Mất cân bằng tập test**: `rose` chỉ 97 ảnh → sai số chuẩn lớn, chỉ số của lớp này kém ổn định.
2. **Nhầm `daisy` ↔ `lily`**: 26/260 ảnh hoa cúc bị đoán thành hoa ly (recall `daisy` = 0,90).
3. **AlexNet from scratch kém**: chỉ ~80–85% vì 3.000 ảnh train quá nhỏ so với 57M tham số; AlexNet
   cũng là kiến trúc 2012, đã lạc hậu so với ResNet/EfficientNet/ViT.
4. **Chỉ nhận ảnh chứa đúng 1 bông hoa**: chưa có phát hiện/định vị đối tượng.
5. **Chưa có lớp từ chối (reject option)**: model luôn trả về 1 trong 3 lớp, kể cả khi ảnh không phải
   hoa → độ tin cậy cao nhưng sai.
6. **Fine-tune toàn bộ mạng**: chưa thử đóng băng có chọn lọc / discriminative learning rate.
7. **Chưa đóng gói triển khai**: chưa có Docker/hosting, chưa export ONNX, chưa có CI/CD.

---

## 8. Hướng phát triển

| Ưu tiên | Việc cần làm | Kỳ vọng |
|---|---|---|
| Cao | Bổ sung dữ liệu `rose` (đặc biệt tập test) | Đánh giá công bằng, giảm sai số chuẩn |
| Cao | `WeightedRandomSampler` / class weight cho `CrossEntropyLoss` | Giảm thiên lệch về `lily` |
| Cao | Ngưỡng từ chối: nếu `max(softmax) < τ` → "không xác định" | Tránh kết quả tự tin nhưng sai |
| Trung bình | Unfreeze có chọn lọc + LR riêng cho `features` | Tăng nhẹ accuracy |
| Trung bình | Export ONNX / `torch.compile` | Inference nhanh hơn cho web app |
| Trung bình | Thêm test cho CLI, coverage ≥ 80% | Tăng độ tin cậy khi bảo trì |
| Thấp | Docker hoá + GitHub Actions | Triển khai và kiểm thử tự động |
| Thấp | So sánh tham khảo với ResNet50/EfficientNet-B0 | Đặt kết quả vào bối cảnh |

---

## 9. Môi trường, artifact & ảnh mẫu

### 9.1 Môi trường đã kiểm thử

| Thành phần | Phiên bản |
|---|---|
| Python | 3.12 |
| torch / torchvision | 2.5.1+cu121 / 0.20.1+cu121 |
| GPU | NVIDIA Quadro T1000 (CUDA) |
| fastapi / uvicorn | 0.141.1 / 0.53.0 |
| scikit-learn / matplotlib / seaborn | 1.9.1 / 3.11.2 / 0.13.2 |
| pytest / httpx | 9.1.1 / 0.28.1 |

### 9.2 Artifact

| File | Nội dung |
|---|---|
| `checkpoints/best_alexnet_flowers.pth` | **Model v3 đang triển khai** (epoch 13, val_acc 0,966, pretrained) — ~218MB |
| `outputs/history.json`, `outputs/training_curves.png` | Lịch sử & đồ thị huấn luyện v3 |
| `outputs/confusion_matrix.png` | Confusion matrix v3 trên tập test |
| `outputs/train_run_v3_pretrained.log`, `outputs/eval_run_v3_pretrained.log` | Log train/eval v3 |
| `outputs/train_run_v2.log`, `outputs/after_fix_eval.log` | Log v2 & log kiểm chứng không hồi quy |
| `checkpoints/*_v1_scratch.pth`, `*_v2_scratch.pth` | Đã xoá 2026-10-24 (~435MB); số liệu vẫn giữ ở mục 5 |

> ⚠️ `checkpoints/*.pth`, `flower_data_3classes/` và `outputs/*` đều **bị `.gitignore`** → không commit.
> Sau khi clone cần chạy `download_data.py` và `src.pipelines.trainer` để tái tạo (kết quả có thể lệch
> ±1 pp do seed/GPU).

### 9.3 Ảnh mẫu cho web app

| File | Lớp | Nguồn |
|---|---|---|
| `samples/rose.jpg` | Hoa Hồng (`rose`) | `flower_data_3classes/test/rose/` |
| `samples/daisy.jpg` | Hoa Cúc (`daisy`) | `flower_data_3classes/test/daisy/` |
| `samples/lily.jpg` | Hoa Ly (`lily`) | `flower_data_3classes/test/lily/` |

- Trích từ tập test của bộ dữ liệu Kaggle ở mục 2.1 → là **ảnh thật**, kết quả dự đoán có ý nghĩa.
- Nếu bộ dữ liệu gốc hạn chế phân phối lại, xoá 3 file khỏi Git và tạo lại cục bộ bằng
  `python scripts/make_sample_images.py` (script thu nhỏ về tối đa 640px, JPEG quality 85, tổng ~23KB).
- Phục vụ tại `/samples/{rose,daisy,lily}.jpg` và liệt kê qua `GET /api/samples`.

---

## 10. Lịch sử sửa chữa & dọn dẹp

### 10.1 Các lỗi đúng/sai đã sửa

| Lỗi | Cách sửa |
|---|---|
| Tự sinh ảnh random khi thiếu dữ liệu → train trên nhiễu mà vẫn "thành công" | `raise RuntimeError` kèm hướng dẫn tải dữ liệu |
| Dò thư mục lớp bằng fuzzy match (`'ly' in dir_name`) → nhận nhầm lớp | So khớp **chính xác** tên lớp, bỏ qua thư mục split |
| Logic tải dữ liệu bị copy-paste ở 2 nơi | Gom về một nguồn duy nhất `src/data/downloader.py`; `download_data.py` chỉ là CLI wrapper |
| Thứ tự lớp hard-code từ `config` → sai nhãn nếu đổi cấu hình | Đọc `classes` từ checkpoint |
| Không lưu `use_pretrained`/`arch` → load checkpoint lỗi khi đổi config | Checkpoint tự mô tả; `load_trained_model()` build đúng kiến trúc theo checkpoint |
| `torch.load` thiếu `weights_only` → vỡ khi torch ≥ 2.6 | Thêm `weights_only=False` tường minh |
| Không kiểm tra đủ split trước khi train | `_ensure_split_ready()` raise lỗi rõ ràng |
| Điều kiện lưu checkpoint dùng `>=` → ghi đè liên tục | Đổi sang `>` |
| `UnicodeEncodeError` khi in tiếng Việt trên console Windows | `src/utils/console.py::setup_console()` dùng chung mọi entry point |
| Import vòng gây `RuntimeWarning` của runpy | `__init__.py` chuyển sang docstring (không re-export) |
| `@app.on_event("startup")` deprecated | Chuyển sang `lifespan` context manager |
| Ảnh chụp điện thoại bị xoay | `ImageOps.exif_transpose()` trước khi dự đoán |
| Upload không được validate thật | Chặn content-type/đuôi/ảnh hỏng/file rỗng/>10MB với mã lỗi rõ ràng |

### 10.2 Dọn dẹp

| Ngày | Việc đã làm | Kết quả |
|---|---|---|
| 2026-10-19 | Quét code chết (ruff + grep symbol), HTML/CSS mồ côi, notebook trùng lặp | Xoá ~107 dòng code chết + ~45 dòng trùng lặp; 5 `__init__.py` từ 73 → 5 dòng |
| 2026-10-19 | Bỏ `optimizer_state_dict` khỏi checkpoint và khỏi `metadata` | 652MB → 217,5MB/file (~1,28GB tiết kiệm); kết quả model không đổi |
| 2026-10-24 | Xoá 2 checkpoint đối chứng v1/v2 | Tiết kiệm thêm ~435MB (số liệu vẫn giữ ở mục 5) |
| 2026-10-29 | Gộp 5 file tài liệu (`REFACTOR_PLAN.md`, `docs/baseline.md`, `docs/training_report.md`, `docs/CLEANUP_REPORT.md`, `samples/README.md`) vào báo cáo này; rút gọn `README.md` | ~1.000 dòng tài liệu → 1 file |
| 2026-10-29 | Xoá nhánh `source_path` (tự chia 80/10/10) trong `src/data/dataset.py` — 74 dòng không có người gọi | `dataset.py` 134 → 51 dòng |

### 10.3 Những thứ cố ý giữ

| Hạng mục | Vì sao |
|---|---|
| `BASE_DIR` + `sys.path.insert` ở các entry point | Phải chạy **trước** `import config`; không gộp helper được |
| Các file `__init__.py` chỉ có docstring | Xoá hẳn sẽ đổi hành vi import package và kéo theo torch/matplotlib |
| `notebooks/*.ipynb` (11 cell, chỉ import từ `src/`) | Là sản phẩm bàn giao, đã làm mỏng, không lặp logic |
| `python-multipart`, `Jinja2` trong `requirements.txt` | Không import trực tiếp nhưng FastAPI bắt buộc cần (`UploadFile`, `Jinja2Templates`) |
| `samples/*.jpg` (~23KB) | Cần cho tính năng "ảnh mẫu" của web app, được commit |

---

## 11. Chạy nhanh

```bash
# 1. Cài đặt
pip install -r requirements.txt && pip install -r requirements-dev.txt

# 2. Dữ liệu
python download_data.py

# 3. Huấn luyện (transfer learning — cấu hình mặc định)
python -m src.pipelines.trainer

# 4. Đánh giá
python -m src.pipelines.evaluator

# 5. Ảnh mẫu + web app
python scripts/make_sample_images.py
python -m uvicorn app.main:app --reload      # http://127.0.0.1:8000

# 6. Dự đoán nhanh bằng CLI (chạy trên 3 ảnh mẫu thật)
python -m src.pipelines.predictor

# 7. Test
pytest -q
```
