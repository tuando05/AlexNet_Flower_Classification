import os
import torch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(BASE_DIR, "flower_data_3classes")
CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")
MODEL_PATH = os.path.join(CHECKPOINT_DIR, "best_alexnet_flowers.pth")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
SAMPLE_DIR = os.path.join(BASE_DIR, "samples")

TARGET_CLASSES = ['daisy', 'lily', 'rose']
CLASS_NAMES_VI = {
    'daisy': 'Hoa Cúc (Daisy)',
    'lily': 'Hoa Ly (Lily)',
    'rose': 'Hoa Hồng (Rose)'
}

SEED = 42

IMAGE_SIZE = 224
BATCH_SIZE = 32
NUM_EPOCHS = 15
LEARNING_RATE = 0.0001
WEIGHT_DECAY = 1e-4

EARLY_STOPPING_PATIENCE = 5

USE_PRETRAINED = True

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

NUM_WORKERS = 0
PIN_MEMORY = DEVICE.type == 'cuda'
USE_AMP = DEVICE.type == 'cuda'
LABEL_SMOOTHING = 0.0

CONFIDENCE_THRESHOLD = 0.80
TEMPERATURE = 1.0

MAX_UPLOAD_SIZE_MB = 10
UPLOAD_CHUNK_SIZE = 1024 * 1024
ALLOWED_UPLOAD_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
CORS_ALLOW_ORIGINS = [
    origin.strip() for origin in os.getenv("CORS_ALLOW_ORIGINS", "").split(",") if origin.strip()
]

NORMALIZE_MEAN = [0.485, 0.456, 0.406]
NORMALIZE_STD = [0.229, 0.224, 0.225]
