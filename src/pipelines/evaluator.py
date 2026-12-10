import logging
import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.utils.console import setup_console
from src.utils.logger import setup_logging
from src.utils.plotting import configure_matplotlib_backend

configure_matplotlib_backend()
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score

import config
from src.models.builder import load_trained_model
from src.data.dataloader import create_dataloaders

logger = logging.getLogger('src.pipelines.evaluator')


def remap_predictions(preds, model_classes, target_classes):
    model_classes = list(model_classes)
    target_classes = list(target_classes)

    if set(model_classes) != set(target_classes):
        raise ValueError(
            f"Tập lớp trong checkpoint ({model_classes}) không khớp tập lớp đánh giá ({target_classes})."
        )

    if model_classes == target_classes:
        return [int(p) for p in preds]

    index_map = {i: target_classes.index(cls) for i, cls in enumerate(model_classes)}
    return [index_map[int(p)] for p in preds]


def evaluate_model():
    if not os.path.exists(config.MODEL_PATH):
        logger.error(
            "Không tìm thấy checkpoint tại %s. Hãy huấn luyện mô hình trước.",
            config.MODEL_PATH,
        )
        return None

    _, _, test_loader, loader_classes = create_dataloaders()

    model, metadata, class_names = load_trained_model(
        model_path=config.MODEL_PATH,
        device=config.DEVICE,
        default_classes=loader_classes,
    )

    if metadata:
        logger.info(
            "Thông tin checkpoint: epoch=%s | val_acc=%s | arch=%s | use_pretrained=%s",
            metadata.get('epoch'), metadata.get('val_acc'),
            metadata.get('arch'), metadata.get('use_pretrained'),
        )

    if list(class_names) != list(loader_classes):
        logger.warning(
            "Thứ tự lớp trong checkpoint khác thứ tự của ImageFolder "
            "(%s vs %s) -> tự động ánh xạ lại chỉ số dự đoán cho khớp.",
            class_names, loader_classes,
        )

    all_preds = []
    all_labels = []

    logger.info("Đang đánh giá mô hình trên tập test...")
    with torch.no_grad():
        for inputs, labels in test_loader:
            outputs = model(inputs.to(config.DEVICE))
            all_preds.extend(outputs.argmax(dim=1).cpu().tolist())
            all_labels.extend(labels.tolist())

    all_preds = remap_predictions(all_preds, class_names, loader_classes)

    report = classification_report(all_labels, all_preds, target_names=loader_classes)

    logger.info("================ BÁO CÁO ĐÁNH GIÁ TẬP TEST ================")
    for line in report.splitlines():
        logger.info("%s", line)

    accuracy = float((np.array(all_preds) == np.array(all_labels)).mean())
    macro_f1 = float(f1_score(all_labels, all_preds, average='macro'))
    logger.info("Accuracy: %.4f | Macro F1: %.4f", accuracy, macro_f1)

    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(7, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=loader_classes, yticklabels=loader_classes)
    plt.title('Confusion Matrix - Tập Test')
    plt.xlabel('Nhãn Dự Đoán (Predicted)')
    plt.ylabel('Nhãn Thực Thể (True)')
    plt.tight_layout()

    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    save_path = os.path.join(config.OUTPUT_DIR, "confusion_matrix.png")
    plt.savefig(save_path)
    logger.info("Đã lưu Confusion Matrix tại: %s", save_path)
    plt.close()

    return {'accuracy': accuracy, 'macro_f1': macro_f1, 'class_names': list(loader_classes)}


if __name__ == '__main__':
    setup_console()
    setup_logging()
    evaluate_model()
