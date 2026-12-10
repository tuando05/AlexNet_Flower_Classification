import pytest

from src.pipelines.evaluator import remap_predictions


def test_remap_predictions_identity_order():
    preds = [0, 1, 2, 1, 0]
    classes = ['daisy', 'lily', 'rose']

    assert remap_predictions(preds, classes, classes) == [0, 1, 2, 1, 0]


def test_remap_predictions_permuted_order():
    model_classes = ['rose', 'daisy', 'lily']
    target_classes = ['daisy', 'lily', 'rose']
    preds = [0, 1, 2, 0]

    assert remap_predictions(preds, model_classes, target_classes) == [2, 0, 1, 2]


def test_remap_predictions_raises_on_mismatched_class_set():
    with pytest.raises(ValueError, match="không khớp"):
        remap_predictions([0, 1], ['daisy', 'lily'], ['daisy', 'rose'])
