import logging
import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import torch
import torch.nn.functional as F
from PIL import Image

import config
from src.models.builder import build_model, load_trained_model
from src.data.transforms import get_transforms

logger = logging.getLogger('src.pipelines.predictor')


class FlowerPredictor:
    def __init__(
        self,
        model_path=config.MODEL_PATH,
        device=config.DEVICE,
        confidence_threshold=config.CONFIDENCE_THRESHOLD,
        temperature=config.TEMPERATURE,
    ):
        if not (0.0 <= confidence_threshold <= 1.0):
            raise ValueError("confidence_threshold phải nằm trong đoạn [0.0, 1.0].")
        if temperature <= 0:
            raise ValueError("temperature phải lớn hơn 0.")

        self.device = device
        self.model_path = model_path
        self.class_names_vi = config.CLASS_NAMES_VI
        self.confidence_threshold = float(confidence_threshold)
        self.temperature = float(temperature)
        self.metadata = {}
        self.is_trained = os.path.exists(model_path)

        _, self.transform = get_transforms()

        if self.is_trained:
            self.model, self.metadata, self.class_names = load_trained_model(
                model_path=model_path,
                device=device,
                default_classes=config.TARGET_CLASSES,
            )
            logger.info("Đã load checkpoint: %s", model_path)
            logger.info("Các lớp (từ checkpoint): %s", self.class_names)
        else:
            self.class_names = list(config.TARGET_CLASSES)
            self.model = build_model(
                use_pretrained=config.USE_PRETRAINED,
                num_classes=len(self.class_names),
                device=device,
            )
            self.model.eval()
            logger.warning(
                "Không tìm thấy checkpoint '%s'! Mô hình sẽ dùng trọng số ngẫu nhiên chưa huấn luyện.",
                model_path,
            )

    def predict_image(self, image_input):
        if isinstance(image_input, str):
            image = Image.open(image_input).convert('RGB')
        elif isinstance(image_input, Image.Image):
            image = image_input.convert('RGB')
        else:
            raise ValueError("image_input must be a file path string or PIL Image object.")

        img_tensor = self.transform(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            outputs = self.model(img_tensor)
            probabilities = F.softmax(outputs / self.temperature, dim=1)[0]

        top_catid = int(probabilities.argmax().item())
        predicted_class = self.class_names[top_catid]
        predicted_class_vi = self.class_names_vi.get(predicted_class, predicted_class)
        confidence = float(probabilities[top_catid].item())
        is_uncertain = confidence < self.confidence_threshold

        all_probabilities = {
            cls: {
                'name_en': cls,
                'name_vi': self.class_names_vi.get(cls, cls),
                'probability': round(prob, 4),
                'percentage': round(prob * 100, 2),
            }
            for cls, prob in zip(self.class_names, probabilities.tolist())
        }

        return {
            'prediction': predicted_class,
            'prediction_vi': predicted_class_vi,
            'confidence': confidence,
            'confidence_percentage': round(confidence * 100, 2),
            'is_uncertain': is_uncertain,
            'confidence_threshold': self.confidence_threshold,
            'model_trained': self.is_trained,
            'probabilities': all_probabilities,
        }


if __name__ == '__main__':
    import glob

    import numpy as np

    from src.utils.console import setup_console
    from src.utils.logger import setup_logging

    setup_console()
    setup_logging()

    predictor = FlowerPredictor()

    sample_paths = sorted(glob.glob(os.path.join(config.SAMPLE_DIR, '*.jpg')))

    if sample_paths:
        for sample_path in sample_paths:
            result = predictor.predict_image(sample_path)
            logger.info(
                "Ảnh mẫu '%s' -> %s (%.2f%%)",
                os.path.basename(sample_path),
                result['prediction_vi'],
                result['confidence_percentage'],
            )
    else:
        logger.warning(
            "Không tìm thấy ảnh mẫu trong '%s'. Chạy `python scripts/make_sample_images.py` "
            "để kiểm tra bằng ảnh hoa thật. Tạm dùng ảnh ngẫu nhiên (kết quả vô nghĩa).",
            config.SAMPLE_DIR,
        )
        dummy_img = Image.fromarray(np.random.randint(0, 256, (224, 224, 3), dtype=np.uint8))
        result = predictor.predict_image(dummy_img)
        logger.info("Kết quả dự đoán thử: %s", result)
