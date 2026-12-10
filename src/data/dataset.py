import logging
import os

import config
from src.data.downloader import (
    SPLIT_MAP,
    has_existing_data,
    download_and_filter_dataset,
)

logger = logging.getLogger(__name__)


def prepare_flower_dataset(target_base_dir=config.DATA_DIR):
    for split in SPLIT_MAP.values():
        for cls in config.TARGET_CLASSES:
            os.makedirs(os.path.join(target_base_dir, split, cls), exist_ok=True)

    if has_existing_data(target_base_dir):
        logger.info("Dữ liệu đã sẵn sàng tại: %s", target_base_dir)
        return True

    logger.info("Dataset trống, đang tải bộ dữ liệu Kaggle v1...")
    if download_and_filter_dataset(target_base_dir=target_base_dir):
        return True

    raise RuntimeError(
        "Không lấy được dữ liệu hoa thật để huấn luyện.\n"
        "  Cách 1: cài 'kagglehub' rồi chạy: python download_data.py\n"
        "  Cách 2: tự chuẩn bị ảnh đúng cấu trúc "
        "flower_data_3classes/{train,val,test}/{daisy,lily,rose}/\n"
        "Dự án CHỦ ĐÍCH không còn sinh ảnh random vì làm vậy mô hình sẽ học trên nhiễu."
    )
