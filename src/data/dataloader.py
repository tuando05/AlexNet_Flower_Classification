import os

from torch.utils.data import DataLoader
import torchvision

import config
from src.data.downloader import list_images
from src.data.transforms import get_transforms
from src.data.dataset import prepare_flower_dataset

SPLITS = ('train', 'val', 'test')


def _ensure_split_ready(data_dir, split):
    split_dir = os.path.join(data_dir, split)
    if not os.path.isdir(split_dir):
        raise RuntimeError(
            f"Thiếu thư mục split '{split}': {split_dir}\n"
            f"  Hãy chạy: python download_data.py --force"
        )

    empty_classes = [
        cls for cls in config.TARGET_CLASSES
        if not list_images(os.path.join(split_dir, cls))
    ]
    if empty_classes:
        raise RuntimeError(
            f"Split '{split}' không có ảnh cho các lớp: {', '.join(empty_classes)}.\n"
            f"  Hãy chạy: python download_data.py --force"
        )


def create_dataloaders(
    data_dir=config.DATA_DIR,
    batch_size=config.BATCH_SIZE,
    num_workers=config.NUM_WORKERS,
    pin_memory=config.PIN_MEMORY,
):
    train_transforms, val_test_transforms = get_transforms()

    prepare_flower_dataset(target_base_dir=data_dir)

    for split in SPLITS:
        _ensure_split_ready(data_dir, split)

    train_dataset = torchvision.datasets.ImageFolder(
        root=os.path.join(data_dir, 'train'), transform=train_transforms
    )
    val_dataset = torchvision.datasets.ImageFolder(
        root=os.path.join(data_dir, 'val'), transform=val_test_transforms
    )
    test_dataset = torchvision.datasets.ImageFolder(
        root=os.path.join(data_dir, 'test'), transform=val_test_transforms
    )

    loader_kwargs = {'batch_size': batch_size, 'num_workers': num_workers, 'pin_memory': pin_memory}
    return (
        DataLoader(train_dataset, shuffle=True, **loader_kwargs),
        DataLoader(val_dataset, shuffle=False, **loader_kwargs),
        DataLoader(test_dataset, shuffle=False, **loader_kwargs),
        train_dataset.classes,
    )
