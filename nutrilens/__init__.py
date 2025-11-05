"""
NutriLens: Interpretable Multi-Modal Nutritional Assessment System

An efficient attention-guided encoder-decoder architecture for interpretable
multi-modal nutritional assessment in resource-constrained healthcare environments.
"""

__version__ = "1.0.0"
__author__ = "NutriLens Research Team"

from nutrilens.models.nutrilens import NutriLens
from nutrilens.models.attention import ChannelAttention, SpatialAttention, CrossModalAttention

__all__ = [
    "NutriLens",
    "ChannelAttention",
    "SpatialAttention",
    "CrossModalAttention",
]
