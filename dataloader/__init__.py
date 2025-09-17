# saliency_model/dataloader/__init__.py

from .image_loader import get_image_loaders
from .video_loader import get_video_loaders

__all__ = ['get_image_loaders', 'get_video_loaders']