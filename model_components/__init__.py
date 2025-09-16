"""
Video Saliency Detection Model Components
========================================

This package contains all the core components for the video saliency detection model:
- enc.py: Encoder backbone (ConvNeXt-XL/SwinV2-Huge style)
- tbn.py: Temporal bottleneck (transformer across frame tokens)
- fpn.py: Feature pyramid network (multi-scale fusion)
- dec.py: Decoder producing saliency map
- unc.py: Uncertainty head (pixel-wise gating map)
- flow.py: Learnable flow head (for temporal loss/warping)
- refine.py: Iterative gated refinement
- model.py: Main model that assembles all components
"""

from .enc import Encoder
from .tbn import TemporalBottleneck
from .fpn import FeaturePyramidNetwork
from .dec import Decoder
from .unc import UncertaintyHead
from .flow import FlowHead
from .refine import RefinementModule
from .model import VideoSaliencyModel

__all__ = [
    'Encoder',
    'TemporalBottleneck', 
    'FeaturePyramidNetwork',
    'Decoder',
    'UncertaintyHead',
    'FlowHead',
    'RefinementModule',
    'VideoSaliencyModel'
]

__version__ = "1.0.0"
__author__ = "Video Saliency Team"