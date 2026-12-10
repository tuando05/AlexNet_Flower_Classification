# 🌸 Phân Loại Ảnh Hoa — AlexNet (PyTorch)

Phân loại 3 loại hoa (**Hoa Hồng**, **Hoa Cúc**, **Hoa Ly**) bằng **AlexNet** (PyTorch), kèm
**REST API FastAPI** và giao diện web.

> **Kết quả:** Accuracy **94,20%** · Macro F1 **94,52%** trên 707 ảnh test
> (transfer learning từ ImageNet).

---

## 🚀 Chạy nhanh

```bash
# 1. Cài đặt (Python 3.10+, GPU tùy chọn)
python -m venv .venv
.venv\Scripts\activate                 # Windows
source .venv/bin/activate              # Linux/macOS
pip install -r requirements.txt
pip install -r requirements-dev.txt    # nếu chạy test

# 2. Tải dữ liệu (cần ~/.kaggle/kaggle.json)
python download_data.py

# 3. Huấn luyện
python -m src.pipelines.trainer

# 4. Đánh giá
python -m src.pipelines.evaluator

# 5. Chạy web app → http://127.0.0.1:8000
python -m uvicorn app.main:app --reload

# 6. Test
pytest -q
```

Dự đoán nhanh bằng CLI: `python -m src.pipelines.predictor`.

---

## 📁 Cấu trúc

```
config.py              # Cấu hình chung
download_data.py       # Tải & lọc dữ liệu Kaggle
src/data/              # downloader · dataset · dataloader · transforms
src/models/            # alexnet · builder
src/pipelines/         # trainer · evaluator · predictor
src/utils/             # console · logger · plotting · seed · report_figures
app/                   # FastAPI + static/ + templates/
tests/                 # pytest
notebooks/             # demo huấn luyện · visualize_results (sinh đồ thị báo cáo)
scripts/               # make_sample_images · generate_report_figures
docs/BAO_CAO.md        # Báo cáo kỹ thuật gốc
docs/BAO_CAO_CHI_TIET.md  # Báo cáo chi tiết kèm đồ thị (docs/figures/)
```

---

## 📊 Báo cáo & trực quan hoá

```bash
# Sinh 10 hình kết quả + outputs/report_metrics.json
python scripts/generate_report_figures.py

# Hoặc mở notebook để xem từng biểu đồ inline
jupyter notebook notebooks/visualize_results.ipynb
```

Hình được lưu tại `docs/figures/` và nhúng trực tiếp trong
[`docs/BAO_CAO_CHI_TIET.md`](docs/BAO_CAO_CHI_TIET.md):
phân bố dữ liệu, đường cong huấn luyện, confusion matrix, chỉ số từng lớp,
so sánh v1/v2/v3, phân tích lỗi, độ tin cậy và dashboard tổng hợp.

---

## 🌐 API

| Method | Endpoint | Mô tả |
|---|---|---|
| `GET` | `/` | Web UI |
| `GET` | `/api/health` | Trạng thái + metadata model |
| `GET` | `/api/samples` | Danh sách ảnh mẫu |
| `POST` | `/api/predict` | Upload ảnh → nhãn + xác suất 3 lớp |
| `GET` | `/docs` | Swagger UI |

```bash
curl -X POST "http://127.0.0.1:8000/api/predict" -F "file=@samples/rose.jpg"
```

Lỗi: `400` file không hợp lệ · `413` ảnh > 10MB · `503` model chưa sẵn sàng.

---

## ⚙️ Cấu hình (`config.py`)

Các tham số chính: `TARGET_CLASSES`, `IMAGE_SIZE` (224), `BATCH_SIZE` (32),
`NUM_EPOCHS` (15), `LEARNING_RATE` (1e-4), `USE_PRETRAINED` (True/False),
`EARLY_STOPPING_PATIENCE` (5), `SEED` (42), `MAX_UPLOAD_SIZE_MB` (10).

Đặt `USE_PRETRAINED = False` để huấn luyện from scratch.

---

## 📦 Ghi chú

`checkpoints/*.pth`, `flower_data_3classes/` và `outputs/*` bị `.gitignore`.
Sau khi clone, chạy lại bước 2–3 để tái tạo. Ảnh mẫu trong `samples/` được commit sẵn.
