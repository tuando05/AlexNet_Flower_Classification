# Tổng quan kiến trúc & chức năng các file trong `src/`

Tài liệu này mô tả cấu trúc, vai trò, đầu vào/đầu ra và luồng tương tác của toàn bộ **19 file** bên trong thư mục `src/` của dự án **Phân loại ảnh hoa bằng AlexNet (PyTorch)**.

---

## 1. Cấu trúc thư mục `src/`

```text
src/
├── __init__.py
├── data/
│   ├── __init__.py
│   ├── downloader.py      # Tải & lọc dataset Kaggle (daisy, lily, rose)
│   ├── dataset.py         # Chuẩn bị cấu trúc thư mục & kiểm tra dữ liệu thật
│   ├── transforms.py      # Pipeline tiền xử lý & data augmentation
│   └── dataloader.py      # Kiểm tra từng split và tạo PyTorch DataLoader
├── models/
│   ├── __init__.py
│   ├── alexnet.py         # Kiến trúc AlexNetFromScratch & get_alexnet_pretrained
│   └── builder.py         # Khởi tạo model, đọc checkpoint & metadata
├── pipelines/
│   ├── __init__.py
│   ├── trainer.py         # Vòng lặp huấn luyện, early stopping & lưu artifacts
│   ├── evaluator.py       # Đánh giá tập test, classification report & confusion matrix
│   └── predictor.py       # Lớp FlowerPredictor phục vụ suy luận (CLI & Web API)
└── utils/
    ├── __init__.py
    ├── console.py         # Ép UTF-8 cho stdout/stderr trên Windows
    ├── logger.py          # Cấu hình logging thống nhất cho entry point
    ├── plotting.py        # Chọn Matplotlib backend 'Agg' khi chạy script
    ├── seed.py            # Cố định random seed (Python, NumPy, PyTorch, cuDNN)
    └── report_figures.py  # Sinh 10 biểu đồ báo cáo & outputs/report_metrics.json
```

---

## 2. Sơ đồ kiến trúc & luồng dữ liệu

```mermaid
flowchart LR
    CFG["config.py (Cấu hình chung)"]
    KAGGLE["Kaggle Dataset (5 lớp)"]

    subgraph DATA["src/data/"]
        DL["downloader.py"]
        DS["dataset.py"]
        TF["transforms.py"]
        DLDR["dataloader.py"]
    end

    subgraph MODELS["src/models/"]
        AX["alexnet.py"]
        BLD["builder.py"]
    end

    subgraph PIPELINES["src/pipelines/"]
        TR["trainer.py"]
        EV["evaluator.py"]
        PR["predictor.py"]
    end

    subgraph UTILS["src/utils/"]
        UT["console.py / logger.py / plotting.py / seed.py"]
        RF["report_figures.py"]
    end

    CKPT["checkpoints/best_alexnet_flowers.pth"]
    OUT["outputs/ (history.json, logs, metrics, cache)"]
    FIGS["docs/figures/*.png"]
    WEB["app/main.py (FastAPI Web UI)"]

    KAGGLE --> DL
    DL --> DS
    DS --> DLDR
    TF --> DLDR
    CFG --> DATA
    CFG --> MODELS
    CFG --> PIPELINES

    AX --> BLD
    DLDR --> TR
    DLDR --> EV
    BLD --> TR
    BLD --> EV
    BLD --> PR
    TF --> PR

    UT --> TR
    UT --> EV
    UT --> PR
    UT --> RF

    TR --> CKPT
    TR --> OUT
    CKPT --> EV
    CKPT --> PR
    CKPT --> RF
    EV --> OUT
    OUT --> RF
    DLDR --> RF
    RF --> FIGS
    RF --> OUT
    PR --> WEB
```

---

## 3. Bảng tra cứu nhanh các file trong `src/`

| Đường dẫn | Nhóm | Thành phần chính | Nơi sử dụng chính |
|---|---|---|---|
| `src/__init__.py` | Package root | File đánh dấu package (rỗng) | Python import system |
| `src/data/__init__.py` | Dữ liệu | File đánh dấu subpackage (rỗng) | Python import system |
| `src/data/downloader.py` | Dữ liệu | `KAGGLE_DATASET_HANDLE`, `SPLIT_MAP`, `CLASS_MAP`, `IMAGE_EXTENSIONS`, `list_images`, `has_existing_data`, `_find_v1_root`, `download_and_filter_dataset` | `download_data.py`, `src/data/dataset.py`, `src/data/dataloader.py`, `scripts/make_sample_images.py`, `src/utils/report_figures.py` |
| `src/data/dataset.py` | Dữ liệu | `prepare_flower_dataset` | `src/data/dataloader.py`, `notebooks/alexnet_flower_classification.ipynb` |
| `src/data/transforms.py` | Dữ liệu | `get_transforms` | `src/data/dataloader.py`, `src/pipelines/predictor.py` |
| `src/data/dataloader.py` | Dữ liệu | `SPLITS`, `_ensure_split_ready`, `create_dataloaders` | `src/pipelines/trainer.py`, `src/pipelines/evaluator.py`, `src/utils/report_figures.py` |
| `src/models/__init__.py` | Mô hình | File đánh dấu subpackage (rỗng) | Python import system |
| `src/models/alexnet.py` | Mô hình | `AlexNetFromScratch`, `get_alexnet_pretrained` | `src/models/builder.py` |
| `src/models/builder.py` | Mô hình | `_NON_METADATA_KEYS`, `build_model`, `load_checkpoint_data`, `load_trained_model` | `src/pipelines/trainer.py`, `src/pipelines/evaluator.py`, `src/pipelines/predictor.py`, `src/utils/report_figures.py` |
| `src/pipelines/__init__.py` | Pipeline | File đánh dấu subpackage (rỗng) | Python import system |
| `src/pipelines/trainer.py` | Pipeline | `_run_epoch`, `train_model`, `save_training_artifacts`, `main` | CLI `python -m src.pipelines.trainer`, notebook demo |
| `src/pipelines/evaluator.py` | Pipeline | `remap_predictions`, `evaluate_model` | CLI `python -m src.pipelines.evaluator`, notebook demo |
| `src/pipelines/predictor.py` | Pipeline | `FlowerPredictor` (`predict_image`) | `app/main.py`, CLI `python -m src.pipelines.predictor`, notebook demo |
| `src/utils/__init__.py` | Tiện ích | File đánh dấu subpackage (rỗng) | Python import system |
| `src/utils/console.py` | Tiện ích | `setup_console` | Mọi entry point (`trainer`, `evaluator`, `predictor`, `app/main.py`, `download_data.py`, `scripts/*`) |
| `src/utils/logger.py` | Tiện ích | `LOG_FORMAT`, `DATE_FORMAT`, `DEFAULT_LEVEL`, `setup_logging` | Mọi entry point |
| `src/utils/plotting.py` | Tiện ích | `configure_matplotlib_backend` | `trainer.py`, `evaluator.py`, `report_figures.py` |
| `src/utils/seed.py` | Tiện ích | `set_seed` | `src/pipelines/trainer.py`, notebook demo |
| `src/utils/report_figures.py` | Tiện ích & Báo cáo | `collect_test_predictions`, `compute_metrics`, 10 hàm `plot_*`, `generate_all` | `scripts/generate_report_figures.py`, `notebooks/visualize_results.ipynb` |

---

## 4. Mô tả chi tiết từng file

### 4.1 Package gốc & các file `__init__.py`

- **`src/__init__.py`**, **`src/data/__init__.py`**, **`src/models/__init__.py`**, **`src/pipelines/__init__.py`**, **`src/utils/__init__.py`**:
  Các file đánh dấu Python package (đều được giữ trống hoàn toàn). Nhờ không import sẵn các module nặng (như `torch`, `torchvision`, `matplotlib`) trong `__init__.py`, việc import một module con nhẹ (ví dụ `src.data.downloader`) không kéo theo chi phí nạp PyTorch và tránh cảnh báo `runpy` khi chạy dạng `python -m src.pipelines.<module>`.

---

### 4.2 Nhóm xử lý dữ liệu (`src/data/`)

#### `src/data/downloader.py`
Là nguồn duy nhất phụ trách tải và trích xuất dữ liệu hoa từ Kaggle:
- **Hằng số cấu hình:**
  - `KAGGLE_DATASET_HANDLE = "utkarshsaxenadn/flower-classification-5-classes-roselilyetc"`
  - `SPLIT_MAP`: ánh xạ `'Training Data' -> 'train'`, `'Validation Data' -> 'val'`, `'Testing Data' -> 'test'`.
  - `CLASS_MAP`: lọc và đổi tên 3 lớp `'Daisy' -> 'daisy'`, `'Lily' -> 'lily'`, `'Rose' -> 'rose'`.
  - `IMAGE_EXTENSIONS`: `('.jpg', '.jpeg', '.png', '.bmp')`.
- **Các hàm chính:**
  - `list_images(directory)`: trả về danh sách tên file ảnh hợp lệ trong `directory`.
  - `has_existing_data(target_base_dir=config.DATA_DIR)`: kiểm tra xem ít nhất 1 cặp `(split, class)` đã có ảnh chưa để tránh tải đè không cần thiết.
  - `_find_v1_root(download_path)`: duyệt tìm thư mục gốc chứa đồng thời `Training Data` và `Validation Data` trong cache Kaggle.
  - `download_and_filter_dataset(target_base_dir=config.DATA_DIR, force=False)`: nếu `force=True` sẽ xóa thư mục cũ, gọi `kagglehub.dataset_download(...)`, sao chép chỉ 3 lớp hoa mục tiêu vào đúng cấu trúc `train/val/test`, và trả về `True`/`False` kèm log hướng dẫn nếu thiếu `kagglehub` hoặc tải lỗi.

#### `src/data/dataset.py`
- **`prepare_flower_dataset(target_base_dir=config.DATA_DIR)`**:
  - Tạo sẵn cây thư mục `{target_base_dir}/{train,val,test}/{daisy,lily,rose}`.
  - Nếu `has_existing_data` đúng thì trả về `True` ngay.
  - Ngược lại gọi `download_and_filter_dataset(...)`; nếu vẫn không có dữ liệu thật thì raise `RuntimeError` hướng dẫn cách khắc phục (không tự sinh ảnh nhiễu giả lập).

#### `src/data/transforms.py`
- **`get_transforms()`**: trả về tuple `(train_transforms, val_test_transforms)`:
  - Phần chuẩn hóa dùng chung (`common`): `ToTensor()` + `Normalize(mean=config.NORMALIZE_MEAN, std=config.NORMALIZE_STD)` theo chuẩn ImageNet.
  - `train_transforms`: thêm augmentation gồm `RandomResizedCrop(config.IMAGE_SIZE)`, `RandomHorizontalFlip()`, `RandomRotation(15)`, `ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2)` rồi nối `*common`.
  - `val_test_transforms`: biến đổi tất định gồm `Resize(256)`, `CenterCrop(config.IMAGE_SIZE)` rồi nối `*common` (dùng cho validation, test và inference).

#### `src/data/dataloader.py`
- **`_ensure_split_ready(data_dir, split)`**: kiểm tra thư mục split tồn tại và mọi lớp trong `config.TARGET_CLASSES` đều có ít nhất 1 ảnh hợp lệ; nếu thiếu sẽ raise `RuntimeError` kèm lệnh `python download_data.py --force`.
- **`create_dataloaders(data_dir=config.DATA_DIR, batch_size=config.BATCH_SIZE, num_workers=config.NUM_WORKERS, pin_memory=config.PIN_MEMORY)`**:
  - Lấy transforms từ `get_transforms()`, đảm bảo dữ liệu qua `prepare_flower_dataset()`, kiểm tra đủ 3 split `'train'`, `'val'`, `'test'`.
  - Tạo 3 `torchvision.datasets.ImageFolder` và bọc bằng PyTorch `DataLoader` (`shuffle=True` cho train, `shuffle=False` cho val/test).
  - Trả về `(train_loader, val_loader, test_loader, train_dataset.classes)`.

---

### 4.3 Nhóm kiến trúc & tải mô hình (`src/models/`)

#### `src/models/alexnet.py`
Định nghĩa 2 biến thể kiến trúc AlexNet cho bài toán phân loại `num_classes` lớp (mặc định 3):
- **`AlexNetFromScratch(nn.Module)`**:
  - `features`: 5 lớp `Conv2d` kèm `ReLU` và 3 lớp `MaxPool2d`.
  - `avgpool`: `AdaptiveAvgPool2d((6, 6))`.
  - `classifier`: `Dropout(0.5) -> Linear(256*6*6, 4096) -> ReLU -> Dropout(0.5) -> Linear(4096, 4096) -> ReLU -> Linear(4096, num_classes)`.
- **`get_alexnet_pretrained(num_classes=3)`**:
  - Nạp `torchvision.models.alexnet(weights=models.AlexNet_Weights.DEFAULT)` (trọng số ImageNet) và thay lớp cuối `model.classifier[6]` bằng `nn.Linear(4096, num_classes)`.

#### `src/models/builder.py`
- **`_NON_METADATA_KEYS = ('model_state_dict', 'optimizer_state_dict')`**: danh sách key trọng số/optimizer bị loại khi trích xuất metadata để tránh giữ tensor nặng trong RAM.
- **`build_model(use_pretrained=False, num_classes=3, device='cpu')`**: chọn `get_alexnet_pretrained` hoặc `AlexNetFromScratch` và chuyển sang `device`.
- **`load_checkpoint_data(model_path, device='cpu')`**: gọi `torch.load(model_path, map_location=device, weights_only=False)`, hỗ trợ cả checkpoint mới (dict chứa `'model_state_dict'` + metadata) lẫn checkpoint cũ (`state_dict` thuần), trả về `(state_dict, metadata)`.
- **`load_trained_model(model_path, device='cpu', default_classes=None)`**: đọc `classes` và `use_pretrained` từ metadata trong checkpoint (fallback về `default_classes` hoặc `config.TARGET_CLASSES` / `config.USE_PRETRAINED`), dựng đúng kiến trúc model, nạp `state_dict`, chuyển sang `model.eval()` và trả về `(model, metadata, class_names)`.

---

### 4.4 Nhóm các pipeline ML (`src/pipelines/`)

#### `src/pipelines/trainer.py`
Quản lý toàn bộ quy trình huấn luyện và lưu artifact:
- **`_run_epoch(model, loader, criterion, device, amp_enabled, optimizer=None, scaler=None)`**: hàm dùng chung cho cả pha train (khi có `optimizer`) và validation (khi `optimizer=None`), hỗ trợ `torch.amp.autocast` và `GradScaler` khi bật AMP trên CUDA, trả về `(avg_loss, accuracy)`.
- **`train_model(...)`**: chạy vòng lặp `num_epochs` với `early_stopping_patience` (mặc định `config.EARLY_STOPPING_PATIENCE`), cập nhật `ReduceLROnPlateau` theo `val_loss`, lưu checkpoint tốt nhất theo `val_acc` vào `config.MODEL_PATH` kèm đầy đủ metadata (`epoch`, `model_state_dict`, `val_acc`, `classes`, `arch`, `use_pretrained`, `num_classes`, `image_size`, `batch_size`, `learning_rate`, `trained_at`), trả về `history`.
- **`save_training_artifacts(history, class_names)`**: ghi `outputs/history.json` và vẽ biểu đồ loss/accuracy `outputs/training_curves.png`.
- **`main()`**: thiết lập console/logging/seed, tạo dataloader, dựng model, dùng `CrossEntropyLoss` + `Adam` + `ReduceLROnPlateau`, chạy `train_model` và lưu artifacts.

#### `src/pipelines/evaluator.py`
Đánh giá mô hình đã lưu trên tập test:
- **`remap_predictions(preds, model_classes, target_classes)`**: ánh xạ lại chỉ số nhãn dự đoán nếu thứ tự lớp trong checkpoint khác với thứ tự lớp của `ImageFolder` (raise `ValueError` nếu tập lớp không khớp).
- **`evaluate_model()`**:
  - Kiểm tra tồn tại `config.MODEL_PATH`, nạp `test_loader` từ `create_dataloaders()`, nạp model qua `load_trained_model(...)`.
  - Chạy suy luận không gradient trên tập test, remap nhãn nếu cần.
  - In `classification_report`, tính `accuracy` và `macro_f1`, vẽ và lưu heatmap `outputs/confusion_matrix.png`.
  - Trả về `{'accuracy': accuracy, 'macro_f1': macro_f1, 'class_names': list(loader_classes)}` (hoặc `None` nếu chưa có checkpoint).

#### `src/pipelines/predictor.py`
Cung cấp engine suy luận dùng chung cho CLI và FastAPI (`app/main.py`):
- **`FlowerPredictor`**:
  - `__init__(model_path=config.MODEL_PATH, device=config.DEVICE, confidence_threshold=config.CONFIDENCE_THRESHOLD, temperature=config.TEMPERATURE)`: kiểm tra hợp lệ `confidence_threshold` trong `[0.0, 1.0]` và `temperature > 0`; lấy `val_test_transforms` từ `get_transforms()`; nếu tồn tại checkpoint thì nạp qua `load_trained_model(...)` (`is_trained=True`), ngược lại dựng model chưa train (`is_trained=False`) và ghi cảnh báo.
  - `predict_image(image_input)`: nhận đường dẫn `str` hoặc `PIL.Image.Image` (chuyển sang `'RGB'`), transform thành tensor `(1, 3, 224, 224)`, chạy forward + `softmax(outputs / temperature)`, tính nhãn có xác suất cao nhất, kiểm tra ngưỡng từ chối `is_uncertain = confidence < confidence_threshold`, và trả về dict gồm `prediction`, `prediction_vi`, `confidence`, `confidence_percentage`, `is_uncertain`, `confidence_threshold`, `model_trained`, `probabilities`.
- Khối `__main__`: chạy thử `FlowerPredictor` trên các ảnh trong `samples/*.jpg` (hoặc ảnh RGB ngẫu nhiên nếu chưa có ảnh mẫu).

---

### 4.5 Nhóm tiện ích & sinh biểu đồ báo cáo (`src/utils/`)

- **`src/utils/console.py` — `setup_console()`**: trên Windows (`sys.platform == 'win32'`), gọi `reconfigure(encoding='utf-8')` cho `stdout`/`stderr` để in tiếng Việt không bị lỗi encoding.
- **`src/utils/logger.py` — `setup_logging(level=DEFAULT_LEVEL)`**: cấu hình `logging.basicConfig` xuất ra `sys.stdout` với format `%(asctime)s | %(levelname)-7s | %(name)-24s | %(message)s` và `force=True`.
- **`src/utils/plotting.py` — `configure_matplotlib_backend()`**: chọn backend `'Agg'` khi chạy script bình thường, giữ nguyên backend mặc định nếu phát hiện `'IPython'` trong `sys.modules`.
- **`src/utils/seed.py` — `set_seed(seed=config.SEED, deterministic=False)`**: cố định seed cho `random`, `numpy`, `torch` (CPU & tất cả GPU); nếu `deterministic=True` thì bật `cudnn.deterministic` và tắt `cudnn.benchmark`.
- **`src/utils/report_figures.py`**: module tập trung toàn bộ logic thu thập số liệu và vẽ 10 biểu đồ báo cáo lưu vào `docs/figures/`:
  - **Đọc & tính số liệu:** `get_dataset_counts`, `get_history`, `get_epoch_times`, `collect_test_predictions(force=False)` (cache suy luận tập test vào `outputs/report_test_predictions.npz`), `compute_metrics`, `get_version_stats`.
  - **10 hàm vẽ biểu đồ (`01` → `10`):**
    1. `plot_dataset_distribution`: phân bố số ảnh theo lớp và split (`01_dataset_distribution.png`).
    2. `plot_training_curves`: loss & accuracy theo epoch (`02_training_curves.png`).
    3. `plot_training_cost(times=None, filename='03_training_cost.png')`: thời gian từng epoch và tích luỹ (`03_training_cost.png`).
    4. `plot_confusion_matrix`: confusion matrix thô và chuẩn hóa theo hàng (`04_confusion_matrix.png`).
    5. `plot_per_class_metrics`: Precision, Recall, F1 từng lớp (`05_per_class_metrics.png`).
    6. `plot_version_comparison`: so sánh v1, v2, v3 (`06_version_comparison.png`).
    7. `plot_error_analysis`: các cặp nhầm lẫn và tỷ lệ đúng/sai (`07_error_analysis.png`).
    8. `plot_confidence_analysis`: phân bố độ tin cậy đúng/sai và đường cong đánh đổi coverage–accuracy theo ngưỡng từ chối (`08_confidence_analysis.png`).
    9. `plot_sample_predictions`: lưới ảnh test thật kèm nhãn thật/dự đoán (`09_sample_predictions.png`).
    10. `plot_summary_dashboard`: dashboard tổng hợp 2×2 (`10_summary_dashboard.png`).
  - **Điều phối:** `generate_all(force=False)` sinh đủ 10 hình và ghi file tổng hợp `outputs/report_metrics.json`.

---

## 5. Tóm tắt các luồng chạy chính

| Luồng công việc | Lệnh thực thi | Chuỗi module trong `src/` được gọi | Kết quả đầu ra |
|---|---|---|---|
| **1. Tải dữ liệu** | `python download_data.py` | `utils.console` → `utils.logger` → `data.downloader.download_and_filter_dataset` | `flower_data_3classes/{train,val,test}/{daisy,lily,rose}` |
| **2. Huấn luyện** | `python -m src.pipelines.trainer` | `utils.*` → `data.dataloader` (`dataset`, `transforms`, `downloader`) → `models.builder` (`alexnet`) → `pipelines.trainer` | `checkpoints/best_alexnet_flowers.pth`, `outputs/history.json`, `outputs/training_curves.png` |
| **3. Đánh giá & Báo cáo** | `python -m src.pipelines.evaluator` & `python scripts/generate_report_figures.py` | `data.dataloader` → `models.builder` → `pipelines.evaluator` / `utils.report_figures` | `outputs/confusion_matrix.png`, `docs/figures/*.png`, `outputs/report_metrics.json` |
| **4. Suy luận & Web API** | `python -m uvicorn app.main:app --reload` | `utils.console` → `utils.logger` → `pipelines.predictor.FlowerPredictor` (`models.builder`, `data.transforms`) | REST API (`/api/health`, `/api/samples`, `/api/predict`) & Web UI (`/`) |
