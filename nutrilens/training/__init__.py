"""
NutriLens Training Module

Contains training-related components including:
- Loss functions with interpretability constraints
- Training loops and optimization
- Data augmentation strategies
- Learning rate scheduling
"""

from nutrilens.training.losses import (
    NutriLensLoss,
    NutrientLoss,
    DeficiencyLoss,
    InterpretabilityLoss
)
from nutrilens.training.trainer import NutriLensTrainer

__all__ = [
    "NutriLensLoss",
    "NutrientLoss",
    "DeficiencyLoss",
    "InterpretabilityLoss",
    "NutriLensTrainer",
]
