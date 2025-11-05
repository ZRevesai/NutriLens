"""
NutriLens Explainer Module

Provides comprehensive explanation capabilities including:
- SHAP-based feature attribution
- Attention map visualization
- Multi-modal contribution analysis
- Clinical interpretation generation

References:
- Section 3.3: Interpretability Module
- Equation (12): ImportanceScore(i) = α * normalised(φᵢ) + (1 - α) * normalised(Aᵢ)
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
import warnings

# Suppress SHAP warnings
warnings.filterwarnings('ignore')

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    warnings.warn("SHAP not available. Install with: pip install shap")


class NutriLensExplainer:
    """
    Main explainer class for NutriLens interpretability.

    Integrates multiple explanation methods to provide comprehensive
    insights into model predictions for clinical users.

    Args:
        model (nn.Module): Trained NutriLens model
        device (str): Device for computations ('cpu' or 'cuda')
        alpha (float): Weight for combining SHAP and attention (default: 0.5)
    """

    def __init__(
        self,
        model: nn.Module,
        device: str = 'cpu',
        alpha: float = 0.5
    ):
        self.model = model
        self.device = device
        self.alpha = alpha

        # Set model to evaluation mode
        self.model.eval()
        self.model.to(device)

        # Initialize SHAP explainer if available
        self.shap_explainer = None
        if SHAP_AVAILABLE:
            self._initialize_shap()

    def _initialize_shap(self):
        """Initialize SHAP explainer with the model."""
        try:
            # For deep learning models, we'll use GradientExplainer
            # This requires a background dataset, which should be set later
            pass
        except Exception as e:
            warnings.warn(f"Failed to initialize SHAP: {e}")

    def explain(
        self,
        images: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        demographic: torch.Tensor,
        background_data: Optional[Dict[str, torch.Tensor]] = None
    ) -> Dict[str, Any]:
        """
        Generate comprehensive explanation for a prediction.

        Args:
            images: Input images (B, 3, H, W)
            input_ids: Text token IDs (B, seq_len)
            attention_mask: Text attention mask (B, seq_len)
            demographic: Demographic features (B, num_features)
            background_data: Optional background data for SHAP

        Returns:
            Dictionary containing explanations and visualizations
        """
        with torch.no_grad():
            # Get model predictions with interpretability info
            outputs = self.model(
                images=images,
                input_ids=input_ids,
                attention_mask=attention_mask,
                demographic=demographic,
                return_interpretability=True
            )

        # Extract attention maps
        attention_maps = outputs.get('attention_maps', {})

        # Compute feature importance scores
        importance_scores = self._compute_importance_scores(
            attention_maps=attention_maps,
            images=images,
            input_ids=input_ids,
            demographic=demographic,
            background_data=background_data
        )

        # Generate clinical interpretation
        clinical_interp = self._generate_clinical_interpretation(
            predictions=outputs,
            importance_scores=importance_scores,
            attention_maps=attention_maps
        )

        explanation = {
            'predictions': {
                'nutrients': outputs['nutrients'].cpu().numpy(),
                'deficiencies': outputs['deficiencies'].cpu().numpy()
            },
            'importance_scores': importance_scores,
            'attention_maps': self._process_attention_maps(attention_maps),
            'modality_importance': outputs.get('modality_importance', {}),
            'clinical_interpretation': clinical_interp
        }

        return explanation

    def _compute_importance_scores(
        self,
        attention_maps: Dict[str, torch.Tensor],
        images: torch.Tensor,
        input_ids: torch.Tensor,
        demographic: torch.Tensor,
        background_data: Optional[Dict[str, torch.Tensor]] = None
    ) -> Dict[str, np.ndarray]:
        """
        Compute feature importance scores combining SHAP and attention.

        Implements Equation (12):
        ImportanceScore(i) = α * normalised(φᵢ) + (1 - α) * normalised(Aᵢ)

        Args:
            attention_maps: Dictionary of attention maps
            images: Input images
            input_ids: Text token IDs
            demographic: Demographic features
            background_data: Background data for SHAP

        Returns:
            Dictionary of importance scores per modality
        """
        importance = {}

        # Attention-based importance (always available)
        attention_importance = self._compute_attention_importance(attention_maps)

        # SHAP-based importance (if available and background provided)
        shap_importance = None
        if SHAP_AVAILABLE and background_data is not None:
            try:
                shap_importance = self._compute_shap_importance(
                    images=images,
                    input_ids=input_ids,
                    demographic=demographic,
                    background_data=background_data
                )
            except Exception as e:
                warnings.warn(f"SHAP computation failed: {e}")

        # Combine importance scores (Equation 12)
        if shap_importance is not None:
            for modality in attention_importance:
                if modality in shap_importance:
                    # Normalize both
                    attn_norm = self._normalize(attention_importance[modality])
                    shap_norm = self._normalize(shap_importance[modality])

                    # Combine with alpha weighting
                    importance[modality] = (
                        self.alpha * shap_norm +
                        (1 - self.alpha) * attn_norm
                    )
                else:
                    importance[modality] = attention_importance[modality]
        else:
            # Use attention-only if SHAP not available
            importance = attention_importance

        return importance

    def _compute_attention_importance(
        self,
        attention_maps: Dict[str, torch.Tensor]
    ) -> Dict[str, np.ndarray]:
        """
        Extract importance scores from attention maps.

        Args:
            attention_maps: Dictionary of attention maps

        Returns:
            Dictionary of attention-based importance per modality
        """
        importance = {}

        # Image attention
        if 'image_attention' in attention_maps:
            img_attn = attention_maps['image_attention']
            # Average over spatial dimensions
            importance['image'] = img_attn.mean(dim=[2, 3]).cpu().numpy()

        # Text attention
        if 'text_attention' in attention_maps:
            text_attn = attention_maps['text_attention']
            importance['text'] = text_attn.cpu().numpy()

        # Demographic attention
        if 'demographic_attention' in attention_maps:
            demo_attn = attention_maps['demographic_attention']
            importance['demographic'] = demo_attn.cpu().numpy()

        # Fusion attention (modality weights)
        if 'fusion_attention' in attention_maps:
            fusion = attention_maps['fusion_attention']
            if isinstance(fusion, dict):
                importance['fusion'] = {
                    'image': fusion.get('image_weight', torch.tensor(0.0)).mean().item(),
                    'text': fusion.get('text_weight', torch.tensor(0.0)).mean().item(),
                    'demographic': fusion.get('demographic_weight', torch.tensor(0.0)).mean().item()
                }

        return importance

    def _compute_shap_importance(
        self,
        images: torch.Tensor,
        input_ids: torch.Tensor,
        demographic: torch.Tensor,
        background_data: Dict[str, torch.Tensor]
    ) -> Dict[str, np.ndarray]:
        """
        Compute SHAP-based feature importance.

        Args:
            images: Input images
            input_ids: Text token IDs
            demographic: Demographic features
            background_data: Background samples for SHAP

        Returns:
            Dictionary of SHAP-based importance scores
        """
        importance = {}

        # Note: Full SHAP computation can be expensive
        # This is a placeholder for the actual implementation
        # In practice, you would use shap.GradientExplainer or similar

        try:
            # For demographic features (most straightforward)
            if 'demographic' in background_data:
                demo_explainer = shap.DeepExplainer(
                    self.model,
                    background_data
                )
                # Compute SHAP values
                shap_values = demo_explainer.shap_values(demographic)
                importance['demographic'] = np.abs(shap_values).mean(axis=0)

        except Exception as e:
            warnings.warn(f"SHAP computation error: {e}")

        return importance

    def _normalize(self, values: np.ndarray) -> np.ndarray:
        """
        Normalize values to [0, 1] range.

        Args:
            values: Input values

        Returns:
            Normalized values
        """
        min_val = values.min()
        max_val = values.max()

        if max_val - min_val < 1e-8:
            return np.zeros_like(values)

        return (values - min_val) / (max_val - min_val)

    def _process_attention_maps(
        self,
        attention_maps: Dict[str, torch.Tensor]
    ) -> Dict[str, np.ndarray]:
        """
        Process attention maps for visualization.

        Args:
            attention_maps: Raw attention maps from model

        Returns:
            Processed attention maps as numpy arrays
        """
        processed = {}

        for key, value in attention_maps.items():
            if isinstance(value, torch.Tensor):
                processed[key] = value.cpu().numpy()
            elif isinstance(value, dict):
                processed[key] = {
                    k: v.cpu().numpy() if isinstance(v, torch.Tensor) else v
                    for k, v in value.items()
                }
            elif isinstance(value, list):
                processed[key] = [
                    v.cpu().numpy() if isinstance(v, torch.Tensor) else v
                    for v in value
                ]

        return processed

    def _generate_clinical_interpretation(
        self,
        predictions: Dict[str, torch.Tensor],
        importance_scores: Dict[str, np.ndarray],
        attention_maps: Dict[str, torch.Tensor]
    ) -> Dict[str, Any]:
        """
        Generate clinical interpretation of predictions.

        Args:
            predictions: Model predictions
            importance_scores: Feature importance scores
            attention_maps: Attention maps

        Returns:
            Clinical interpretation dictionary
        """
        interpretation = {
            'summary': [],
            'key_factors': [],
            'confidence_indicators': {}
        }

        # Analyze nutrient predictions
        nutrients = predictions['nutrients'].cpu().numpy()[0]  # First sample
        interpretation['nutrients'] = {
            'values': nutrients.tolist(),
            'interpretation': self._interpret_nutrients(nutrients)
        }

        # Analyze deficiency predictions
        deficiencies = predictions['deficiencies'].cpu().numpy()[0]
        interpretation['deficiencies'] = {
            'probabilities': deficiencies.tolist(),
            'interpretation': self._interpret_deficiencies(deficiencies)
        }

        # Identify key contributing factors
        if 'fusion' in importance_scores:
            fusion_scores = importance_scores['fusion']
            top_modality = max(fusion_scores, key=fusion_scores.get)
            interpretation['key_factors'].append(
                f"Primary information source: {top_modality} "
                f"({fusion_scores[top_modality]:.2%} contribution)"
            )

        # Confidence indicators based on attention consistency
        interpretation['confidence_indicators'] = self._assess_confidence(
            attention_maps
        )

        return interpretation

    def _interpret_nutrients(self, nutrients: np.ndarray) -> List[str]:
        """
        Generate textual interpretation of nutrient predictions.

        Args:
            nutrients: Predicted nutrient values

        Returns:
            List of interpretation strings
        """
        interpretations = []

        # This is a placeholder - actual interpretation would depend on
        # the specific nutrients being predicted and their reference ranges
        nutrient_names = [
            'calories', 'protein', 'carbohydrates', 'fats',
            'fiber', 'vitamins', 'minerals', 'water', 'sugar', 'sodium'
        ]

        for i, (name, value) in enumerate(zip(nutrient_names[:len(nutrients)], nutrients)):
            interpretations.append(f"{name}: {value:.2f}")

        return interpretations

    def _interpret_deficiencies(self, deficiencies: np.ndarray) -> List[str]:
        """
        Generate textual interpretation of deficiency predictions.

        Args:
            deficiencies: Predicted deficiency probabilities

        Returns:
            List of interpretation strings
        """
        interpretations = []

        deficiency_names = [
            'iron', 'vitamin_a', 'vitamin_d', 'calcium', 'vitamin_b12'
        ]

        for i, (name, prob) in enumerate(zip(deficiency_names[:len(deficiencies)], deficiencies)):
            risk_level = "High" if prob > 0.7 else "Medium" if prob > 0.4 else "Low"
            interpretations.append(
                f"{name.replace('_', ' ').title()} deficiency risk: "
                f"{risk_level} ({prob:.2%})"
            )

        return interpretations

    def _assess_confidence(
        self,
        attention_maps: Dict[str, torch.Tensor]
    ) -> Dict[str, float]:
        """
        Assess prediction confidence based on attention patterns.

        Args:
            attention_maps: Attention maps from model

        Returns:
            Dictionary of confidence indicators
        """
        confidence = {}

        # Attention sparsity (higher = more focused = higher confidence)
        if 'encoder_attention' in attention_maps:
            encoder_attn = attention_maps['encoder_attention']
            if len(encoder_attn) > 0:
                # Compute entropy of attention distribution
                first_attn = encoder_attn[0]
                flat_attn = first_attn.flatten()
                probs = flat_attn / (flat_attn.sum() + 1e-8)
                entropy = -(probs * torch.log(probs + 1e-8)).sum().item()
                max_entropy = np.log(len(flat_attn))
                sparsity = 1 - (entropy / max_entropy)
                confidence['attention_focus'] = float(sparsity)

        # Modality agreement
        if 'fusion_attention' in attention_maps:
            fusion = attention_maps['fusion_attention']
            if isinstance(fusion, dict):
                weights = [
                    fusion.get('image_weight', torch.tensor(0.0)).mean().item(),
                    fusion.get('text_weight', torch.tensor(0.0)).mean().item(),
                    fusion.get('demographic_weight', torch.tensor(0.0)).mean().item()
                ]
                # High variance suggests disagreement between modalities
                weight_std = np.std(weights)
                confidence['modality_agreement'] = float(1 - weight_std)

        return confidence

    def get_top_features(
        self,
        importance_scores: Dict[str, np.ndarray],
        top_k: int = 10
    ) -> Dict[str, List[Tuple[int, float]]]:
        """
        Get top-k most important features per modality.

        Args:
            importance_scores: Feature importance scores
            top_k: Number of top features to return

        Returns:
            Dictionary of (feature_index, importance) tuples per modality
        """
        top_features = {}

        for modality, scores in importance_scores.items():
            if isinstance(scores, np.ndarray) and scores.ndim == 1:
                # Get top-k indices
                top_indices = np.argsort(scores)[-top_k:][::-1]
                top_features[modality] = [
                    (int(idx), float(scores[idx]))
                    for idx in top_indices
                ]

        return top_features
