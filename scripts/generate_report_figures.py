import argparse
import logging
import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import config
from src.utils.console import setup_console
from src.utils.logger import setup_logging
from src.utils.report_figures import generate_all

setup_console()
setup_logging()

logger = logging.getLogger('scripts.generate_report_figures')


def main():
    parser = argparse.ArgumentParser(description="Sinh hình ảnh và số liệu báo cáo")
    parser.add_argument(
        "--force", action="store_true",
        help="Chạy lại suy luận trên tập test thay vì dùng cache",
    )
    args = parser.parse_args()

    payload = generate_all(force=args.force)
    metrics = payload['test_metrics']

    logger.info("=" * 62)
    logger.info("Accuracy: %.4f | Macro F1: %.4f | Lỗi: %d/%d",
                metrics['accuracy'], metrics['macro_f1'],
                metrics['n_errors'], metrics['n_test'])
    logger.info("Hình đã lưu tại: %s", os.path.dirname(next(iter(payload['figures'].values()))))
    logger.info("Số liệu tổng hợp: %s", config.OUTPUT_DIR)
    logger.info("=" * 62)


if __name__ == '__main__':
    main()
