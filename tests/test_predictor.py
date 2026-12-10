import numpy as np
import pytest
import torch
from PIL import Image

import config
from src.pipelines.predictor import FlowerPredictor
from tests._helpers import TinyModel


@pytest.fixture
def random_image():
    rng = np.random.default_rng(config.SEED)
    return Image.fromarray(rng.integers(0, 256, (240, 260, 3), dtype=np.uint8), mode='RGB')


def _make_checkpoint(tmp_path, classes, name='ckpt.pth'):
    path = tmp_path / name
    torch.save(
        {
            'model_state_dict': TinyModel(len(classes)).state_dict(),
            'classes': classes,
            'use_pretrained': False,
            'epoch': 13,
            'val_acc': 0.966,
        },
        path,
    )
    return str(path)


def test_predict_returns_expected_structure(tmp_path, fake_model_builder, random_image):
    path = _make_checkpoint(tmp_path, ['daisy', 'lily', 'rose'])

    result = FlowerPredictor(model_path=path, device='cpu').predict_image(random_image)

    assert set(result) == {
        'prediction', 'prediction_vi', 'confidence',
        'confidence_percentage', 'is_uncertain', 'confidence_threshold',
        'model_trained', 'probabilities',
    }
    assert result['model_trained'] is True
    assert result['prediction'] in ['daisy', 'lily', 'rose']
    assert 0.0 <= result['confidence'] <= 1.0
    assert isinstance(result['is_uncertain'], bool)
    assert result['confidence_threshold'] == config.CONFIDENCE_THRESHOLD


def test_probabilities_cover_all_classes_and_sum_to_100(tmp_path, fake_model_builder, random_image):
    path = _make_checkpoint(tmp_path, ['daisy', 'lily', 'rose'])

    result = FlowerPredictor(model_path=path, device='cpu').predict_image(random_image)
    probabilities = result['probabilities']

    assert list(probabilities) == ['daisy', 'lily', 'rose']
    assert sum(p['percentage'] for p in probabilities.values()) == pytest.approx(100.0, abs=0.05)
    assert sum(p['probability'] for p in probabilities.values()) == pytest.approx(1.0, abs=0.001)


def test_prediction_matches_highest_probability(tmp_path, fake_model_builder, random_image):
    path = _make_checkpoint(tmp_path, ['daisy', 'lily', 'rose'])

    result = FlowerPredictor(model_path=path, device='cpu').predict_image(random_image)

    best = max(result['probabilities'].items(), key=lambda kv: kv[1]['percentage'])
    assert result['prediction'] == best[0]
    assert result['confidence_percentage'] == pytest.approx(best[1]['percentage'], abs=0.01)


def test_uses_class_order_from_checkpoint(tmp_path, fake_model_builder, random_image):
    path = _make_checkpoint(tmp_path, ['rose', 'daisy', 'lily'])

    predictor = FlowerPredictor(model_path=path, device='cpu')

    assert predictor.class_names == ['rose', 'daisy', 'lily']
    assert list(predictor.predict_image(random_image)['probabilities']) == ['rose', 'daisy', 'lily']


def test_vietnamese_label_is_attached(tmp_path, fake_model_builder, random_image):
    path = _make_checkpoint(tmp_path, ['daisy', 'lily', 'rose'])

    result = FlowerPredictor(model_path=path, device='cpu').predict_image(random_image)

    assert result['prediction_vi'] == config.CLASS_NAMES_VI[result['prediction']]


def test_accepts_file_path(tmp_path, fake_model_builder, random_image):
    path = _make_checkpoint(tmp_path, ['daisy', 'lily', 'rose'])
    image_path = tmp_path / 'flower.jpg'
    random_image.save(image_path)

    result = FlowerPredictor(model_path=path, device='cpu').predict_image(str(image_path))

    assert result['prediction'] in ['daisy', 'lily', 'rose']


def test_missing_checkpoint_flags_untrained_and_still_predicts(tmp_path, fake_model_builder, random_image):
    predictor = FlowerPredictor(model_path=str(tmp_path / 'khong_ton_tai.pth'), device='cpu')

    assert predictor.is_trained is False
    result = predictor.predict_image(random_image)
    assert result['model_trained'] is False
    assert len(result['probabilities']) == len(config.TARGET_CLASSES)


def test_invalid_input_type_raises(tmp_path, fake_model_builder):
    path = _make_checkpoint(tmp_path, ['daisy', 'lily', 'rose'])
    predictor = FlowerPredictor(model_path=path, device='cpu')

    with pytest.raises(ValueError):
        predictor.predict_image(12345)


def test_grayscale_and_rgba_inputs_are_converted(tmp_path, fake_model_builder):
    path = _make_checkpoint(tmp_path, ['daisy', 'lily', 'rose'])
    predictor = FlowerPredictor(model_path=path, device='cpu')

    gray = Image.new('L', (224, 224), 90)
    rgba = Image.new('RGBA', (224, 224), (10, 20, 30, 128))

    assert predictor.predict_image(gray)['prediction'] in ['daisy', 'lily', 'rose']
    assert predictor.predict_image(rgba)['prediction'] in ['daisy', 'lily', 'rose']


def test_reject_option_flags_low_confidence(tmp_path, fake_model_builder, random_image):
    path = _make_checkpoint(tmp_path, ['daisy', 'lily', 'rose'])

    strict = FlowerPredictor(model_path=path, device='cpu', confidence_threshold=0.9999)
    permissive = FlowerPredictor(model_path=path, device='cpu', confidence_threshold=0.0)

    assert strict.predict_image(random_image)['is_uncertain'] is True
    assert permissive.predict_image(random_image)['is_uncertain'] is False


def test_temperature_scaling_softens_probabilities(tmp_path, fake_model_builder, random_image):
    path = _make_checkpoint(tmp_path, ['daisy', 'lily', 'rose'])

    sharp = FlowerPredictor(model_path=path, device='cpu', temperature=0.5)
    soft = FlowerPredictor(model_path=path, device='cpu', temperature=5.0)

    assert soft.predict_image(random_image)['confidence'] <= sharp.predict_image(random_image)['confidence']


@pytest.mark.parametrize("kwargs", [
    {'confidence_threshold': -0.1},
    {'confidence_threshold': 1.1},
    {'temperature': 0.0},
    {'temperature': -1.0},
])
def test_invalid_calibration_params_raise(tmp_path, fake_model_builder, kwargs):
    path = _make_checkpoint(tmp_path, ['daisy', 'lily', 'rose'])

    with pytest.raises(ValueError):
        FlowerPredictor(model_path=path, device='cpu', **kwargs)
