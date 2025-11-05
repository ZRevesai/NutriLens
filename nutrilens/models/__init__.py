"""
NutriLens Models Module

Contains the core model architectures including:
- NutriLens main architecture
- Attention mechanisms
- Encoder-decoder components
- Multi-modal processing streams
"""

from nutrilens.models.attention import (
    ChannelAttention,
    SpatialAttention,
    CrossModalAttention,
    AttentionGuidedConv,
)
from nutrilens.models.encoder import NutriLensEncoder
from nutrilens.models.decoder import NutriLensDecoder
from nutrilens.models.multimodal_streams import (
    ImageStream,
    TextStream,
    DemographicStream,
    MultiModalIntegration,
)
from nutrilens.models.nutrilens import NutriLens

__all__ = [
    "ChannelAttention",
    "SpatialAttention",
    "CrossModalAttention",
    "AttentionGuidedConv",
    "NutriLensEncoder",
    "NutriLensDecoder",
    "ImageStream",
    "TextStream",
    "DemographicStream",
    "MultiModalIntegration",
    "NutriLens",
]
