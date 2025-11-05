"""
NutriLens Interpretability Module

Provides comprehensive interpretability mechanisms including:
- SHAP value computation
- Attention visualization
- Feature attribution
- Explanation generation
"""

from nutrilens.interpretability.explainer import NutriLensExplainer
from nutrilens.interpretability.attribution import FeatureAttributor
from nutrilens.interpretability.metrics import InterpretabilityMetrics

__all__ = [
    "NutriLensExplainer",
    "FeatureAttributor",
    "InterpretabilityMetrics",
]
