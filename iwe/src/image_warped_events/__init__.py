"""
Image Warped Events library.

Provides tools for evaluating sharpness of accumulated events from event cameras
using various motion models and sharpness metrics.

Main components:
- ImageWarpedEventsEvaluator: Core class for warping events and computing sharpness
- SharpnessLossFunctionSuite: Collection of sharpness loss functions for CMAX/A-CMAX
"""

from .image_warped_events_evaluator import ImageWarpedEventsEvaluator
from .sharpness_loss_fns import SharpnessLossFunctionSuite

__all__ = [
    "ImageWarpedEventsEvaluator",
    "SharpnessLossFunctionSuite",
]
