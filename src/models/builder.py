import torch

import config
from src.models.alexnet import AlexNetFromScratch, get_alexnet_pretrained

_NON_METADATA_KEYS = ('model_state_dict', 'optimizer_state_dict')


def build_model(use_pretrained=False, num_classes=3, device='cpu'):
    model = get_alexnet_pretrained(num_classes) if use_pretrained else AlexNetFromScratch(num_classes)
    return model.to(device)


def load_checkpoint_data(model_path, device='cpu'):
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)

    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
        metadata = {k: v for k, v in checkpoint.items() if k not in _NON_METADATA_KEYS}
    else:
        state_dict = checkpoint
        metadata = {}

    return state_dict, metadata


def load_trained_model(model_path, device='cpu', default_classes=None):
    state_dict, metadata = load_checkpoint_data(model_path, device)

    class_names = list(metadata.get('classes') or default_classes or config.TARGET_CLASSES)
    use_pretrained = bool(metadata.get('use_pretrained', config.USE_PRETRAINED))

    model = build_model(
        use_pretrained=use_pretrained,
        num_classes=len(class_names),
        device=device,
    )
    model.load_state_dict(state_dict)
    model.eval()

    return model, metadata, class_names
