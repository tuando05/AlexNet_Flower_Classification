import json
import logging
import os
import re
import sys
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.utils.plotting import configure_matplotlib_backend

configure_matplotlib_backend()

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.gridspec import GridSpec
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

import config

logger = logging.getLogger(__name__)

SPLITS = ('train', 'val', 'test')
SPLIT_LABELS = {'train': 'Train', 'val': 'Validation', 'test': 'Test'}

CLASS_LABELS = {'daisy': 'Hoa Cúc', 'lily': 'Hoa Ly', 'rose': 'Hoa Hồng'}
CLASS_COLORS = {'daisy': '#F4B400', 'lily': '#7B61FF', 'rose': '#E84393'}

FIGURE_DIR = os.path.join(config.BASE_DIR, 'docs', 'figures')
HISTORY_PATH = os.path.join(config.OUTPUT_DIR, 'history.json')
PREDICTION_CACHE = os.path.join(config.OUTPUT_DIR, 'report_test_predictions.npz')
METRICS_PATH = os.path.join(config.OUTPUT_DIR, 'report_metrics.json')
TRAIN_LOG_PATH = os.path.join(config.OUTPUT_DIR, 'train_run_v3_pretrained.log')

VERSION_STATS = {
    'v1': {
        'label': 'v1\nBaseline (scratch)',
        'accuracy': 0.8345,
        'macro_f1': 0.8360,
        'val_acc': 0.8540,
        'color': '#9AA5B1',
    },
    'v2': {
        'label': 'v2\nScratch (code mới)',
        'accuracy': 0.8034,
        'macro_f1': 0.8038,
        'val_acc': 0.8500,
        'color': '#F0A04B',
    },
    'v3': {
        'label': 'v3\nTransfer learning',
        'accuracy': None,
        'macro_f1': None,
        'val_acc': None,
        'color': '#2E9E6B',
    },
}


def _apply_style():
    plt.rcParams.update({
        'font.sans-serif': ['Segoe UI', 'Arial', 'DejaVu Sans'],
        'font.family': 'sans-serif',
        'axes.unicode_minus': False,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.titleweight': 'bold',
        'axes.titlesize': 12,
        'figure.facecolor': 'white',
        'savefig.facecolor': 'white',
        'savefig.bbox': 'tight',
        'savefig.dpi': 150,
    })


def _vi(class_name):
    return CLASS_LABELS.get(class_name, class_name)


def _ensure_figure_dir():
    os.makedirs(FIGURE_DIR, exist_ok=True)
    return FIGURE_DIR


def _save(fig, filename):
    _ensure_figure_dir()
    path = os.path.join(FIGURE_DIR, filename)
    fig.savefig(path)
    plt.close(fig)
    logger.info('Đã lưu hình: %s', path)
    return path


def _require(path, hint):
    if not os.path.exists(path):
        raise FileNotFoundError(f'Không tìm thấy {path}. {hint}')
    return path


def get_dataset_counts(data_dir=config.DATA_DIR):
    from src.data.downloader import list_images

    counts = {}
    for split in SPLITS:
        counts[split] = {}
        for class_name in config.TARGET_CLASSES:
            class_dir = os.path.join(data_dir, split, class_name)
            counts[split][class_name] = len(list_images(class_dir))
    return counts


def plot_dataset_distribution(counts=None, filename='01_dataset_distribution.png'):
    _apply_style()
    counts = counts or get_dataset_counts()

    x = np.arange(len(config.TARGET_CLASSES))
    width = 0.26
    split_colors = {'train': '#4C72B0', 'val': '#55A868', 'test': '#C44E52'}

    fig, ax = plt.subplots(figsize=(10, 5.4))
    for i, split in enumerate(SPLITS):
        values = [counts[split][c] for c in config.TARGET_CLASSES]
        bars = ax.bar(
            x + (i - 1) * width, values, width,
            label=SPLIT_LABELS[split], color=split_colors[split],
            edgecolor='white', linewidth=0.8,
        )
        ax.bar_label(bars, padding=2, fontsize=8, color='#333333')

    ax.set_xticks(x)
    ax.set_xticklabels(
        [f'{_vi(c)}\n({c})' for c in config.TARGET_CLASSES], fontsize=10,
    )
    totals = {s: sum(counts[s].values()) for s in SPLITS}
    ax.set_ylabel('Số ảnh')
    ax.set_title(
        'Phân bố dữ liệu theo lớp và tập dữ liệu\n'
        f"(tổng {totals['train']:,} train · {totals['val']:,} validation · {totals['test']:,} test)"
    )
    ax.set_ylim(0, max(max(counts[s].values()) for s in SPLITS) * 1.28)
    ax.legend(frameon=False, ncol=3, loc='upper right')
    ax.grid(axis='y', alpha=0.25)
    ax.set_axisbelow(True)
    return _save(fig, filename)


def get_history(path=HISTORY_PATH):
    _require(path, 'Hãy chạy `python -m src.pipelines.trainer` trước.')
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def _read_text(path):
    with open(path, 'rb') as f:
        raw = f.read()
    for encoding in ('utf-8-sig', 'utf-16', 'utf-8'):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode('utf-8', errors='ignore')


def get_epoch_times(log_path=TRAIN_LOG_PATH):
    if not os.path.exists(log_path):
        return None
    text = _read_text(log_path)
    times = [float(t) for t in re.findall(r'Time:\s*([\d.]+)s', text)]
    return times or None


def plot_training_curves(history=None, filename='02_training_curves.png'):
    _apply_style()
    history = history or get_history()
    epochs = np.arange(1, len(history['train_loss']) + 1)

    train_acc = np.array(history['train_acc']) * 100
    val_acc = np.array(history['val_acc']) * 100
    best_epoch = int(np.argmax(val_acc)) + 1
    best_acc = float(val_acc[best_epoch - 1])

    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(13, 5))

    ax_loss.plot(epochs, history['train_loss'], 'o-', color='#4C72B0', label='Train Loss', linewidth=2)
    ax_loss.plot(epochs, history['val_loss'], 'o-', color='#C44E52', label='Val Loss', linewidth=2)
    ax_loss.axvline(best_epoch, color='#2E9E6B', linestyle='--', alpha=0.7)
    ax_loss.set_title('Loss theo epoch')
    ax_loss.set_xlabel('Epoch')
    ax_loss.set_ylabel('Cross-entropy loss')
    ax_loss.legend(frameon=False)
    ax_loss.grid(alpha=0.25)
    ax_loss.set_axisbelow(True)

    ax_acc.plot(epochs, train_acc, 'o-', color='#4C72B0', label='Train Acc', linewidth=2)
    ax_acc.plot(epochs, val_acc, 'o-', color='#C44E52', label='Val Acc', linewidth=2)
    ax_acc.axvline(best_epoch, color='#2E9E6B', linestyle='--', alpha=0.7, label=f'Best epoch ({best_epoch})')
    ax_acc.scatter([best_epoch], [best_acc], s=110, color='#2E9E6B', zorder=5,
                   edgecolor='white', linewidth=1.5)
    ax_acc.annotate(
        f'{best_acc:.2f}%',
        xy=(best_epoch, best_acc), xytext=(8, -18), textcoords='offset points',
        fontsize=9, color='#2E9E6B', fontweight='bold',
    )
    ax_acc.set_title('Accuracy theo epoch')
    ax_acc.set_xlabel('Epoch')
    ax_acc.set_ylabel('Accuracy (%)')
    ax_acc.set_ylim(min(train_acc.min(), val_acc.min()) - 3, 100)
    ax_acc.legend(frameon=False, fontsize=9)
    ax_acc.grid(alpha=0.25)
    ax_acc.set_axisbelow(True)

    fig.suptitle('Diễn biến huấn luyện AlexNet — transfer learning (v3)', fontsize=13)
    return _save(fig, filename)


def plot_training_cost(times=None, filename='03_training_cost.png'):
    _apply_style()
    times = times if times is not None else get_epoch_times()
    if not times:
        raise FileNotFoundError(
            f'Không đọc được thời gian epoch từ {TRAIN_LOG_PATH}. '
            'Hãy chạy lại train hoặc kiểm tra file log.'
        )

    epochs = np.arange(1, len(times) + 1)
    times = np.asarray(times, dtype=float)
    cumulative_min = np.cumsum(times) / 60

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))

    bars = ax1.bar(epochs, times, color='#6C8EBF', edgecolor='white')
    ax1.axhline(times.mean(), color='#C44E52', linestyle='--', linewidth=1.5,
                label=f'Trung bình {times.mean():.1f}s')
    ax1.bar_label(bars, fmt='%.0f', fontsize=7, padding=1, color='#444444')
    ax1.set_title('Thời gian huấn luyện mỗi epoch')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Giây')
    ax1.set_ylim(0, times.max() * 1.18)
    ax1.legend(frameon=False, fontsize=9)
    ax1.grid(axis='y', alpha=0.25)
    ax1.set_axisbelow(True)

    ax2.plot(epochs, cumulative_min, 'o-', color='#2E9E6B', linewidth=2)
    ax2.fill_between(epochs, cumulative_min, color='#2E9E6B', alpha=0.12)
    ax2.annotate(
        f'Tổng {cumulative_min[-1]:.1f} phút',
        xy=(epochs[-1], cumulative_min[-1]), xytext=(-90, -8),
        textcoords='offset points', fontsize=10, fontweight='bold', color='#2E9E6B',
    )
    ax2.set_title('Thời gian tích luỹ')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Phút')
    ax2.grid(alpha=0.25)
    ax2.set_axisbelow(True)

    fig.suptitle('Chi phí huấn luyện thực tế (GPU Quadro T1000)', fontsize=13)
    return _save(fig, filename)


def collect_test_predictions(force=False):
    if os.path.exists(PREDICTION_CACHE) and not force:
        data = np.load(PREDICTION_CACHE, allow_pickle=True)
        return {
            'labels': data['labels'].astype(int),
            'preds': data['preds'].astype(int),
            'probs': data['probs'].astype(np.float32),
            'classes': [str(c) for c in data['classes']],
            'paths': [str(p) for p in data['paths']],
            'metadata': json.loads(str(data['metadata'])),
        }

    _require(
        config.MODEL_PATH,
        'Hãy huấn luyện mô hình trước: `python -m src.pipelines.trainer`.',
    )

    import torch

    from src.data.dataloader import create_dataloaders
    from src.models.builder import load_trained_model

    _, _, test_loader, loader_classes = create_dataloaders()
    model, metadata, model_classes = load_trained_model(
        model_path=config.MODEL_PATH,
        device=config.DEVICE,
        default_classes=loader_classes,
    )

    if list(model_classes) != list(loader_classes):
        order = [list(model_classes).index(c) for c in loader_classes]
    else:
        order = list(range(len(loader_classes)))

    logger.info('Đang chạy suy luận trên %d ảnh test...', len(test_loader.dataset))
    model.eval()
    all_probs, all_labels = [], []
    with torch.no_grad():
        for inputs, labels in test_loader:
            outputs = model(inputs.to(config.DEVICE))
            probs = torch.softmax(outputs, dim=1).cpu().numpy()
            all_probs.append(probs[:, order])
            all_labels.extend(labels.numpy())

    probs = np.concatenate(all_probs, axis=0)
    labels = np.asarray(all_labels, dtype=int)
    preds = probs.argmax(axis=1)
    paths = [sample[0] for sample in test_loader.dataset.samples]

    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    np.savez_compressed(
        PREDICTION_CACHE,
        labels=labels,
        preds=preds,
        probs=probs,
        classes=np.array(list(loader_classes), dtype=object),
        paths=np.array(paths, dtype=object),
        metadata=np.array(json.dumps(metadata, ensure_ascii=False, default=str)),
    )
    logger.info('Đã cache dự đoán tập test: %s', PREDICTION_CACHE)

    return {
        'labels': labels,
        'preds': preds,
        'probs': probs,
        'classes': list(loader_classes),
        'paths': paths,
        'metadata': metadata,
    }


def compute_metrics(results):
    labels = np.asarray(results['labels'])
    preds = np.asarray(results['preds'])
    classes = list(results['classes'])

    precision, recall, f1, support = precision_recall_fscore_support(
        labels, preds, labels=range(len(classes)), zero_division=0,
    )
    cm = confusion_matrix(labels, preds, labels=range(len(classes)))

    return {
        'accuracy': float(accuracy_score(labels, preds)),
        'macro_f1': float(f1_score(labels, preds, average='macro', zero_division=0)),
        'weighted_f1': float(f1_score(labels, preds, average='weighted', zero_division=0)),
        'macro_precision': float(precision.mean()),
        'macro_recall': float(recall.mean()),
        'per_class': {
            classes[i]: {
                'precision': float(precision[i]),
                'recall': float(recall[i]),
                'f1': float(f1[i]),
                'support': int(support[i]),
            }
            for i in range(len(classes))
        },
        'confusion_matrix': cm.tolist(),
        'classes': classes,
        'n_test': len(labels),
        'n_errors': int((labels != preds).sum()),
        'mean_confidence': float(np.asarray(results['probs']).max(axis=1).mean()),
        'metadata': results.get('metadata', {}),
    }


def plot_confusion_matrix(results=None, filename='04_confusion_matrix.png'):
    _apply_style()
    results = results or collect_test_predictions()
    classes = results['classes']
    labels = np.asarray(results['labels'])
    preds = np.asarray(results['preds'])

    cm = confusion_matrix(labels, preds, labels=range(len(classes)))
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0) * 100
    tick_labels = [f'{_vi(c)}\n({c})' for c in classes]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))

    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues', cbar=False,
        xticklabels=tick_labels, yticklabels=tick_labels, ax=axes[0],
        annot_kws={'fontsize': 13, 'fontweight': 'bold'},
    )
    axes[0].set_title('Số lượng ảnh')
    axes[0].set_xlabel('Nhãn dự đoán')
    axes[0].set_ylabel('Nhãn thật')

    sns.heatmap(
        cm_norm, annot=True, fmt='.1f', cmap='Greens', cbar=False,
        vmin=0, vmax=100, xticklabels=tick_labels, yticklabels=tick_labels,
        ax=axes[1], annot_kws={'fontsize': 12},
    )
    axes[1].set_title('Tỷ lệ theo hàng (%) — recall từng lớp')
    axes[1].set_xlabel('Nhãn dự đoán')
    axes[1].set_ylabel('Nhãn thật')

    acc = float(np.trace(cm) / cm.sum())
    fig.suptitle(f'Confusion matrix trên tập test (n = {cm.sum():,}) — accuracy {acc * 100:.2f}%',
                 fontsize=13)
    return _save(fig, filename)


def plot_per_class_metrics(results=None, filename='05_per_class_metrics.png'):
    _apply_style()
    results = results or collect_test_predictions()
    metrics = compute_metrics(results)
    classes = metrics['classes']

    precision = [metrics['per_class'][c]['precision'] for c in classes]
    recall = [metrics['per_class'][c]['recall'] for c in classes]
    f1 = [metrics['per_class'][c]['f1'] for c in classes]
    support = [metrics['per_class'][c]['support'] for c in classes]

    x = np.arange(len(classes))
    width = 0.25
    fig, ax = plt.subplots(figsize=(10, 5.6))

    series = [
        ('Precision', precision, '#4C72B0'),
        ('Recall', recall, '#DD8452'),
        ('F1-score', f1, '#55A868'),
    ]
    for i, (name, values, color) in enumerate(series):
        bars = ax.bar(x + (i - 1) * width, values, width, label=name, color=color,
                      edgecolor='white', linewidth=0.8)
        ax.bar_label(bars, fmt='%.2f', fontsize=8, padding=2, color='#333333')

    ax.axhline(metrics['macro_f1'], color='#7B61FF', linestyle='--', linewidth=1.4)
    ax.text(len(classes) - 1, 1.06,
            f"Macro F1 = {metrics['macro_f1']:.2f}",
            ha='right', fontsize=9, color='#7B61FF', fontweight='bold')

    ax.set_xticks(x)
    ax.set_xticklabels([f'{_vi(c)}\n({c})\nn = {s}' for c, s in zip(classes, support)])
    ax.set_ylim(0, 1.14)
    ax.set_ylabel('Điểm số')
    ax.set_title('Chỉ số đánh giá theo từng lớp — model v3 trên tập test')
    ax.legend(frameon=False, ncol=3, loc='lower right')
    ax.grid(axis='y', alpha=0.25)
    ax.set_axisbelow(True)
    return _save(fig, filename)


def get_version_stats(metrics):
    stats = {k: dict(v) for k, v in VERSION_STATS.items()}
    stats['v3']['accuracy'] = metrics['accuracy']
    stats['v3']['macro_f1'] = metrics['macro_f1']
    stats['v3']['val_acc'] = float(metrics['metadata'].get('val_acc', np.nan))
    return stats


def plot_version_comparison(results=None, filename='06_version_comparison.png'):
    _apply_style()
    results = results or collect_test_predictions()
    metrics = compute_metrics(results)
    stats = get_version_stats(metrics)

    versions = ['v1', 'v2', 'v3']
    metric_specs = [
        ('Accuracy (test)', 'accuracy'),
        ('Macro F1 (test)', 'macro_f1'),
        ('Val accuracy (best)', 'val_acc'),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    for ax, (title, key) in zip(axes, metric_specs):
        values = [stats[v][key] for v in versions]
        bars = ax.bar(
            [stats[v]['label'] for v in versions], values,
            color=[stats[v]['color'] for v in versions],
            edgecolor='white', linewidth=0.8,
        )
        ax.bar_label(bars, labels=[f'{v * 100:.2f}%' for v in values], padding=3, fontsize=9)
        ax.set_title(title)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel('Tỷ lệ')
        ax.grid(axis='y', alpha=0.25)
        ax.set_axisbelow(True)
        ax.tick_params(axis='x', labelsize=8.5)

    delta = (stats['v3']['accuracy'] - stats['v1']['accuracy']) * 100
    fig.suptitle(
        f'So sánh 3 phiên bản trên tập test (707 ảnh) — v3 vượt v1 {delta:+.2f} điểm %',
        fontsize=13,
    )
    return _save(fig, filename)


def plot_error_analysis(results=None, filename='07_error_analysis.png'):
    _apply_style()
    results = results or collect_test_predictions()
    classes = results['classes']
    labels = np.asarray(results['labels'])
    preds = np.asarray(results['preds'])
    cm = confusion_matrix(labels, preds, labels=range(len(classes)))

    errors = []
    for i, true_cls in enumerate(classes):
        for j, pred_cls in enumerate(classes):
            if i != j and cm[i, j] > 0:
                errors.append((f'{_vi(true_cls)} → {_vi(pred_cls)}', int(cm[i, j])))
    errors.sort(key=lambda item: item[1], reverse=True)

    fig, (ax_bar, ax_pie) = plt.subplots(
        1, 2, figsize=(13, 5), gridspec_kw={'width_ratios': [2.1, 1]},
    )

    if errors:
        names = [e[0] for e in errors]
        values = [e[1] for e in errors]
        colors = plt.cm.Reds(np.linspace(0.85, 0.35, len(values)))
        bars = ax_bar.barh(names[::-1], values[::-1], color=colors, edgecolor='white')
        ax_bar.bar_label(bars, padding=3, fontsize=9)
        ax_bar.set_xlabel('Số ảnh')
        total_errors = sum(values)
        ax_bar.set_title(f'Các cặp nhầm lẫn ({total_errors} ảnh sai)')
        ax_bar.grid(axis='x', alpha=0.25)
        ax_bar.set_axisbelow(True)
    else:
        ax_bar.text(0.5, 0.5, 'Không có ảnh dự đoán sai', ha='center', va='center',
                    transform=ax_bar.transAxes, fontsize=12)
        ax_bar.axis('off')

    n_correct = int(np.trace(cm))
    n_wrong = int(cm.sum() - n_correct)
    ax_pie.pie(
        [n_correct, n_wrong], labels=['Đúng', 'Sai'],
        colors=['#2E9E6B', '#E05A5A'], autopct='%1.2f%%',
        startangle=90, counterclock=False,
        wedgeprops={'width': 0.42, 'edgecolor': 'white'},
        textprops={'fontsize': 10},
    )
    ax_pie.text(0, 0, f'{n_correct}/{n_correct + n_wrong}', ha='center', va='center',
                fontsize=13, fontweight='bold', color='#2E9E6B')
    ax_pie.set_title('Tỷ lệ dự đoán đúng / sai')

    fig.suptitle('Phân tích lỗi của model v3', fontsize=13)
    return _save(fig, filename)


def plot_confidence_analysis(results=None, filename='08_confidence_analysis.png'):
    _apply_style()
    results = results or collect_test_predictions()
    labels = np.asarray(results['labels'])
    preds = np.asarray(results['preds'])
    probs = np.asarray(results['probs'])
    confidence = probs.max(axis=1) * 100
    correct = labels == preds

    fig, (ax_hist, ax_thr) = plt.subplots(1, 2, figsize=(13.5, 5))

    bins = np.linspace(0, 100, 21)
    ax_hist.hist(confidence[correct], bins=bins, alpha=0.65, label='Dự đoán đúng',
                 color='#2E9E6B', edgecolor='white')
    ax_hist.hist(confidence[~correct], bins=bins, alpha=0.8, label='Dự đoán sai',
                 color='#E05A5A', edgecolor='white')
    ax_hist.axvline(confidence[correct].mean(), color='#2E9E6B', linestyle='--',
                    linewidth=1.5, label=f'TB đúng {confidence[correct].mean():.1f}%')
    if (~correct).any():
        ax_hist.axvline(confidence[~correct].mean(), color='#E05A5A', linestyle=':',
                        linewidth=1.5, label=f'TB sai {confidence[~correct].mean():.1f}%')
    ax_hist.set_xlabel('Độ tin cậy max(softmax) (%)')
    ax_hist.set_ylabel('Số ảnh')
    ax_hist.set_title('Phân bố độ tin cậy')
    ax_hist.legend(frameon=False, fontsize=9)
    ax_hist.grid(axis='y', alpha=0.25)
    ax_hist.set_axisbelow(True)

    thresholds = np.linspace(0, 99, 100)
    coverage, accuracy = [], []
    for t in thresholds:
        keep = confidence >= t
        coverage.append(keep.mean() * 100)
        accuracy.append((correct[keep].mean() * 100) if keep.any() else np.nan)
    coverage = np.asarray(coverage)
    accuracy = np.asarray(accuracy)

    ax_thr.plot(thresholds, coverage, color='#4C72B0', linewidth=2, label='Coverage (% ảnh được trả lời)')
    ax_thr.plot(thresholds, accuracy, color='#2E9E6B', linewidth=2, label='Accuracy trong phần được trả lời')
    ax_thr.set_xlabel('Ngưỡng tin cậy τ (%)')
    ax_thr.set_ylabel('%')
    ax_thr.set_ylim(0, 102)
    ax_thr.set_title('Đánh đổi coverage ↔ accuracy nếu thêm ngưỡng từ chối')
    ax_thr.legend(frameon=False, fontsize=9, loc='lower left')
    ax_thr.grid(alpha=0.25)
    ax_thr.set_axisbelow(True)

    fig.suptitle('Độ tin cậy của model và tiềm năng thêm "reject option"', fontsize=13)
    return _save(fig, filename)


def plot_sample_predictions(results=None, filename='09_sample_predictions.png', per_class=3):
    _apply_style()
    results = results or collect_test_predictions()
    labels = np.asarray(results['labels'])
    preds = np.asarray(results['preds'])
    probs = np.asarray(results['probs'])
    classes = results['classes']
    paths = results['paths']

    selected = []
    for cls_idx, _ in enumerate(classes):
        idx = np.where(labels == cls_idx)[0]
        wrong = [i for i in idx if preds[i] != labels[i]][:1]
        right = [i for i in idx if preds[i] == labels[i]][:per_class]
        chosen = (wrong + right)[:per_class]
        selected.extend(chosen)

    n = len(selected)
    ncols = per_class
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.0 * ncols, 4.3 * nrows))
    axes = np.atleast_2d(axes)

    for ax in axes.ravel():
        ax.axis('off')

    for ax, idx in zip(axes.ravel(), selected):
        image = Image.open(paths[idx]).convert('RGB')
        ax.imshow(image)
        is_correct = preds[idx] == labels[idx]
        color = '#2E9E6B' if is_correct else '#E05A5A'
        ax.set_title(
            f'Thật: {_vi(classes[labels[idx]])}  ·  Dự đoán: {_vi(classes[preds[idx]])}\n'
            f'Độ tin cậy: {probs[idx].max() * 100:.1f}%',
            fontsize=9, color=color,
        )
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_edgecolor(color)
            spine.set_linewidth(4)
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle('Dự đoán trên ảnh test thật (viền xanh = đúng, viền đỏ = sai)', fontsize=13)
    return _save(fig, filename)


def plot_summary_dashboard(results=None, history=None, filename='10_summary_dashboard.png'):
    _apply_style()
    results = results or collect_test_predictions()
    metrics = compute_metrics(results)
    history = history or get_history()
    classes = metrics['classes']
    cm = np.asarray(metrics['confusion_matrix'])

    fig = plt.figure(figsize=(15, 9.5))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[0.95, 1.05], hspace=0.32, wspace=0.26)

    ax_kpi = fig.add_subplot(gs[0, 0])
    ax_kpi.axis('off')
    ax_kpi.set_xlim(0, 1)
    ax_kpi.set_ylim(0, 1)
    ax_kpi.set_title('Kết quả then chốt', loc='left', fontsize=12)
    kpis = [
        ('Accuracy', f"{metrics['accuracy'] * 100:.2f}%", '#2E9E6B'),
        ('Macro F1', f"{metrics['macro_f1'] * 100:.2f}%", '#4C72B0'),
        ('Tập test', f"{metrics['n_test']} ảnh", '#7B61FF'),
        ('Sai', f"{metrics['n_errors']} ảnh ({metrics['n_errors'] / metrics['n_test'] * 100:.1f}%)", '#E05A5A'),
    ]
    for i, (label, value, color) in enumerate(kpis):
        y = 0.68 - i * 0.21
        ax_kpi.text(0.02, y, label, fontsize=11, color='#555555', va='center')
        ax_kpi.text(0.98, y, value, fontsize=20, fontweight='bold', color=color,
                    ha='right', va='center')
        ax_kpi.plot([0.02, 0.98], [y - 0.085, y - 0.085], color='#E5E7EB', linewidth=1)

    ax_curve = fig.add_subplot(gs[0, 1])
    epochs = np.arange(1, len(history['train_acc']) + 1)
    val_acc = np.asarray(history['val_acc']) * 100
    ax_curve.plot(epochs, np.asarray(history['train_acc']) * 100, 'o-', color='#4C72B0',
                  label='Train', linewidth=1.8, markersize=4)
    ax_curve.plot(epochs, val_acc, 'o-', color='#C44E52', label='Validation',
                  linewidth=1.8, markersize=4)
    best_epoch = int(np.argmax(val_acc))
    ax_curve.scatter([best_epoch + 1], [val_acc[best_epoch]], s=90, color='#2E9E6B', zorder=5,
                     edgecolor='white', linewidth=1.5)
    ax_curve.annotate(f'{val_acc[best_epoch]:.2f}%', xy=(best_epoch + 1, val_acc[best_epoch]),
                      xytext=(6, -16), textcoords='offset points', fontsize=9,
                      color='#2E9E6B', fontweight='bold')
    ax_curve.set_title('Accuracy theo epoch', loc='left')
    ax_curve.set_xlabel('Epoch')
    ax_curve.set_ylabel('%')
    ax_curve.legend(frameon=False, fontsize=9)
    ax_curve.grid(alpha=0.25)
    ax_curve.set_axisbelow(True)

    ax_cm = fig.add_subplot(gs[1, 0])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                xticklabels=[_vi(c) for c in classes], yticklabels=[_vi(c) for c in classes],
                ax=ax_cm, annot_kws={'fontsize': 11, 'fontweight': 'bold'})
    ax_cm.set_title('Confusion matrix (hàng = thật, cột = dự đoán)', loc='left')
    ax_cm.set_xlabel('Dự đoán')
    ax_cm.set_ylabel('Thật')

    ax_f1 = fig.add_subplot(gs[1, 1])
    f1_values = [metrics['per_class'][c]['f1'] for c in classes]
    bars = ax_f1.bar([_vi(c) for c in classes], f1_values,
                     color=[CLASS_COLORS.get(c, '#888888') for c in classes],
                     edgecolor='white', linewidth=0.8)
    ax_f1.bar_label(bars, fmt='%.3f', padding=3, fontsize=10, fontweight='bold')
    ax_f1.axhline(metrics['macro_f1'], color='#555555', linestyle='--', linewidth=1.2,
                  label=f"Macro F1 {metrics['macro_f1']:.3f}")
    ax_f1.set_ylim(0, 1.12)
    ax_f1.set_ylabel('F1-score')
    ax_f1.set_title('F1-score theo lớp', loc='left')
    ax_f1.legend(frameon=False, fontsize=8, loc='lower right')
    ax_f1.grid(axis='y', alpha=0.25)
    ax_f1.set_axisbelow(True)

    trained_at = metrics['metadata'].get('trained_at', '')
    subtitle = f'AlexNet · 3 lớp hoa · n_test = {metrics["n_test"]}'
    if trained_at:
        subtitle += f' · checkpoint: {trained_at}'
    fig.suptitle('TỔNG QUAN KẾT QUẢ — PHÂN LOẠI ẢNH HOA BẰNG ALEXNET', fontsize=16, y=0.98)
    fig.text(0.5, 0.935, subtitle, ha='center', fontsize=10, color='#666666')
    return _save(fig, filename)


def generate_all(force=False):
    _apply_style()
    _ensure_figure_dir()

    counts = get_dataset_counts()
    history = get_history()
    times = get_epoch_times()
    results = collect_test_predictions(force=force)
    metrics = compute_metrics(results)

    figures = {
        'dataset_distribution': plot_dataset_distribution(counts),
        'training_curves': plot_training_curves(history),
        'training_cost': plot_training_cost(times),
        'confusion_matrix': plot_confusion_matrix(results),
        'per_class_metrics': plot_per_class_metrics(results),
        'version_comparison': plot_version_comparison(results),
        'error_analysis': plot_error_analysis(results),
        'confidence_analysis': plot_confidence_analysis(results),
        'sample_predictions': plot_sample_predictions(results),
        'summary_dashboard': plot_summary_dashboard(results, history),
    }

    payload = {
        'generated_at': datetime.now().isoformat(timespec='seconds'),
        'dataset_counts': counts,
        'test_metrics': metrics,
        'history': {
            'epochs': len(history['train_loss']),
            'best_epoch': int(np.argmax(history['val_acc'])) + 1,
            'best_val_acc': float(max(history['val_acc'])),
            'epoch_times_seconds': times,
            'total_train_minutes': float(sum(times) / 60) if times else None,
        },
        'version_stats': get_version_stats(metrics),
        'figures': figures,
    }
    with open(METRICS_PATH, 'w', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    logger.info('Đã lưu số liệu tổng hợp: %s', METRICS_PATH)

    return payload
