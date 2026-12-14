"""Model factory for the FG-PTD experiments."""

from .clip_models import CLIPModel


def get_model(name, num_classes, select_k, training, **kwargs):
    if name != "CLIP:ViT-L/14":
        raise ValueError("The detector expects CLIP:ViT-L/14.")
    return CLIPModel(name[5:], num_classes, select_k, training, **kwargs)
