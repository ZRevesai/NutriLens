"""
Loss Functions for NutriLens

Implements the complete loss function design including:
- Nutrient estimation loss (MSE)
- Deficiency classification loss (BCE)
- Interpretability constraints (sparsity, consistency, attribution)

References:
- Equation (19): L_total = αL_nutrient + βL_deficiency + γ(L_sparse + L_consist + L_attrib)
- Equation (20): L_nutrient = 1/N Σ(y_i - ŷ_i)²
- Equation (21): L_deficiency = -1/M Σ[d_j log(p_j) + (1-d_j)log(1-p_j)]
- Equation (22): L_sparse = λ_s Σ||A||₁
- Equation (23): L_consist = λ_c Σ(norm(SHAP) - norm(A))²
- Equation (24): L_attrib = -λ_a Σ log(p(e|x))
- Section 3.4: Loss Function Design
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple


class NutrientLoss(nn.Module):
    """
    Nutrient estimation loss for continuous nutrient values.

    Implements Equation (20):
    L_nutrient = 1/N Σ(y_i - ŷ_i)²

    Uses Mean Squared Error for precise nutrient value prediction.

    Args:
        reduction (str): Reduction method ('mean', 'sum', 'none')
    """

    def __init__(self, reduction: str = 'mean'):
        super(NutrientLoss, self).__init__()
        self.mse_loss = nn.MSELoss(reduction=reduction)

    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute nutrient estimation loss.

        Args:
            predictions: Predicted nutrient values (B, num_nutrients)
            targets: Ground truth nutrient values (B, num_nutrients)

        Returns:
            Nutrient loss value
        """
        return self.mse_loss(predictions, targets)


class DeficiencyLoss(nn.Module):
    """
    Deficiency classification loss for binary deficiency detection.

    Implements Equation (21):
    L_deficiency = -1/M Σ[d_j log(p_j) + (1-d_j)log(1-p_j)]

    Uses Binary Cross-Entropy for multi-label deficiency classification.

    Args:
        pos_weight (Optional[torch.Tensor]): Positive class weights for handling imbalance
        reduction (str): Reduction method ('mean', 'sum', 'none')
    """

    def __init__(
        self,
        pos_weight: Optional[torch.Tensor] = None,
        reduction: str = 'mean'
    ):
        super(DeficiencyLoss, self).__init__()
        self.bce_loss = nn.BCELoss(reduction=reduction)
        self.pos_weight = pos_weight

    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute deficiency classification loss.

        Args:
            predictions: Predicted deficiency probabilities (B, num_deficiencies)
            targets: Ground truth deficiency labels (B, num_deficiencies)

        Returns:
            Deficiency loss value
        """
        if self.pos_weight is not None:
            # Apply pos_weight manually
            loss = -(self.pos_weight * targets * torch.log(predictions + 1e-8) +
                    (1 - targets) * torch.log(1 - predictions + 1e-8))
            return loss.mean()
        else:
            return self.bce_loss(predictions, targets)


class AttentionSparsityLoss(nn.Module):
    """
    Attention sparsity regularization for focused feature selection.

    Implements Equation (22):
    L_sparse = λ_s Σ||A||₁

    Encourages attention to focus on relevant nutritional features.

    Args:
        lambda_s (float): Sparsity regularization strength (default: 0.1)
    """

    def __init__(self, lambda_s: float = 0.1):
        super(AttentionSparsityLoss, self).__init__()
        self.lambda_s = lambda_s

    def forward(self, attention_maps: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Compute attention sparsity loss.

        Args:
            attention_maps: Dictionary of attention maps from model

        Returns:
            Sparsity loss value
        """
        total_sparsity = 0.0
        count = 0

        # Iterate through all attention maps
        for key, attn_map in attention_maps.items():
            if isinstance(attn_map, torch.Tensor):
                # L1 norm of attention weights
                total_sparsity += torch.norm(attn_map, p=1)
                count += 1
            elif isinstance(attn_map, dict):
                # Handle nested dictionaries (e.g., fusion_attention)
                for sub_key, sub_map in attn_map.items():
                    if isinstance(sub_map, torch.Tensor):
                        total_sparsity += torch.norm(sub_map, p=1)
                        count += 1
            elif isinstance(attn_map, list):
                # Handle lists of attention maps
                for sub_map in attn_map:
                    if isinstance(sub_map, torch.Tensor):
                        total_sparsity += torch.norm(sub_map, p=1)
                        count += 1

        # Average and apply lambda
        if count > 0:
            avg_sparsity = total_sparsity / count
            return self.lambda_s * avg_sparsity
        else:
            return torch.tensor(0.0, device=attention_maps.get('image_attention', torch.tensor(0.0)).device)


class FeatureConsistencyLoss(nn.Module):
    """
    Feature consistency preservation between attention and SHAP attributions.

    Implements Equation (23):
    L_consist = λ_c Σ(norm(SHAP) - norm(A))²

    Ensures stable interpretations across different explanation methods.

    Args:
        lambda_c (float): Consistency regularization strength (default: 0.3)
    """

    def __init__(self, lambda_c: float = 0.3):
        super(FeatureConsistencyLoss, self).__init__()
        self.lambda_c = lambda_c

    def forward(
        self,
        attention_weights: torch.Tensor,
        shap_values: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute feature consistency loss.

        Args:
            attention_weights: Attention-based attributions
            shap_values: SHAP-based attributions (optional, computed if None)

        Returns:
            Consistency loss value
        """
        if shap_values is None:
            # If SHAP values not provided, use attention as proxy
            # In practice, SHAP should be computed during training
            return torch.tensor(0.0, device=attention_weights.device)

        # Normalize both attributions
        norm_attention = F.normalize(attention_weights.flatten(), p=2, dim=0)
        norm_shap = F.normalize(shap_values.flatten(), p=2, dim=0)

        # Ensure same size
        min_size = min(norm_attention.size(0), norm_shap.size(0))
        norm_attention = norm_attention[:min_size]
        norm_shap = norm_shap[:min_size]

        # Compute L2 difference
        consistency_loss = torch.sum((norm_attention - norm_shap) ** 2)

        return self.lambda_c * consistency_loss


class AttributionPreservationLoss(nn.Module):
    """
    Attribution preservation for stable explanations across similar inputs.

    Implements Equation (24):
    L_attrib = -λ_a Σ log(p(e|x))

    Promotes consistent explanations for similar nutritional inputs.

    Args:
        lambda_a (float): Attribution preservation strength (default: 0.2)
    """

    def __init__(self, lambda_a: float = 0.2):
        super(AttributionPreservationLoss, self).__init__()
        self.lambda_a = lambda_a

    def forward(
        self,
        current_attention: torch.Tensor,
        reference_attention: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute attribution preservation loss.

        Args:
            current_attention: Current batch attention maps
            reference_attention: Reference attention from similar samples

        Returns:
            Attribution preservation loss value
        """
        if reference_attention is None:
            # If no reference, use entropy regularization
            # Encourage consistent attention patterns
            flat_attn = current_attention.flatten(start_dim=1)
            # Normalize to probabilities
            probs = F.softmax(flat_attn, dim=1)
            # Compute entropy
            entropy = -(probs * torch.log(probs + 1e-8)).sum(dim=1).mean()
            return self.lambda_a * entropy
        else:
            # Compute KL divergence between current and reference
            current_flat = current_attention.flatten(start_dim=1)
            reference_flat = reference_attention.flatten(start_dim=1)

            current_probs = F.softmax(current_flat, dim=1)
            reference_probs = F.softmax(reference_flat, dim=1)

            kl_div = F.kl_div(
                torch.log(current_probs + 1e-8),
                reference_probs,
                reduction='batchmean'
            )

            return self.lambda_a * kl_div


class InterpretabilityLoss(nn.Module):
    """
    Combined interpretability loss with all constraints.

    Combines sparsity, consistency, and attribution preservation losses
    to maintain explainability throughout training.

    Args:
        lambda_s (float): Sparsity weight (default: 0.1)
        lambda_c (float): Consistency weight (default: 0.3)
        lambda_a (float): Attribution preservation weight (default: 0.2)
    """

    def __init__(
        self,
        lambda_s: float = 0.1,
        lambda_c: float = 0.3,
        lambda_a: float = 0.2
    ):
        super(InterpretabilityLoss, self).__init__()

        self.sparsity_loss = AttentionSparsityLoss(lambda_s)
        self.consistency_loss = FeatureConsistencyLoss(lambda_c)
        self.attribution_loss = AttributionPreservationLoss(lambda_a)

    def forward(
        self,
        attention_maps: Dict[str, torch.Tensor],
        shap_values: Optional[torch.Tensor] = None,
        reference_attention: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Compute total interpretability loss.

        Args:
            attention_maps: Dictionary of attention maps
            shap_values: Optional SHAP attributions
            reference_attention: Optional reference attention

        Returns:
            Tuple of (total interpretability loss, individual loss dict)
        """
        # Compute individual losses
        l_sparse = self.sparsity_loss(attention_maps)

        # For consistency, use image attention if available
        if 'image_attention' in attention_maps:
            l_consist = self.consistency_loss(
                attention_maps['image_attention'],
                shap_values
            )
        else:
            l_consist = torch.tensor(0.0)

        # For attribution, use encoder attention if available
        if 'encoder_attention' in attention_maps and len(attention_maps['encoder_attention']) > 0:
            # Use first encoder attention map
            first_encoder_attn = attention_maps['encoder_attention'][0]
            l_attrib = self.attribution_loss(
                first_encoder_attn,
                reference_attention
            )
        else:
            l_attrib = torch.tensor(0.0)

        # Total interpretability loss
        total_loss = l_sparse + l_consist + l_attrib

        # Individual loss components for logging
        loss_dict = {
            'sparsity': l_sparse,
            'consistency': l_consist,
            'attribution': l_attrib
        }

        return total_loss, loss_dict


class NutriLensLoss(nn.Module):
    """
    Complete NutriLens loss function.

    Implements Equation (19):
    L_total = αL_nutrient + βL_deficiency + γ(L_sparse + L_consist + L_attrib)

    Combines prediction accuracy with interpretability constraints.

    Args:
        alpha (float): Weight for nutrient loss (default: 0.4)
        beta (float): Weight for deficiency loss (default: 0.3)
        gamma (float): Weight for interpretability loss (default: 0.3)
        lambda_s (float): Sparsity regularization (default: 0.1)
        lambda_c (float): Consistency regularization (default: 0.3)
        lambda_a (float): Attribution preservation (default: 0.2)
        pos_weight (Optional[torch.Tensor]): Positive weights for deficiency classes
    """

    def __init__(
        self,
        alpha: float = 0.4,
        beta: float = 0.3,
        gamma: float = 0.3,
        lambda_s: float = 0.1,
        lambda_c: float = 0.3,
        lambda_a: float = 0.2,
        pos_weight: Optional[torch.Tensor] = None
    ):
        super(NutriLensLoss, self).__init__()

        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma

        # Prediction losses
        self.nutrient_loss = NutrientLoss()
        self.deficiency_loss = DeficiencyLoss(pos_weight=pos_weight)

        # Interpretability losses
        self.interpretability_loss = InterpretabilityLoss(
            lambda_s=lambda_s,
            lambda_c=lambda_c,
            lambda_a=lambda_a
        )

    def forward(
        self,
        predictions: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
        shap_values: Optional[torch.Tensor] = None,
        reference_attention: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Compute total NutriLens loss.

        Args:
            predictions: Dictionary containing:
                - 'nutrients': Predicted nutrient values
                - 'deficiencies': Predicted deficiency probabilities
                - 'attention_maps': Attention maps for interpretability
            targets: Dictionary containing:
                - 'nutrients': Ground truth nutrient values
                - 'deficiencies': Ground truth deficiency labels
            shap_values: Optional SHAP attributions
            reference_attention: Optional reference attention

        Returns:
            Tuple of (total loss, loss component dictionary)
        """
        # Prediction losses
        l_nutrient = self.nutrient_loss(
            predictions['nutrients'],
            targets['nutrients']
        )

        l_deficiency = self.deficiency_loss(
            predictions['deficiencies'],
            targets['deficiencies']
        )

        # Interpretability loss
        if 'attention_maps' in predictions:
            l_interpret, interpret_dict = self.interpretability_loss(
                predictions['attention_maps'],
                shap_values,
                reference_attention
            )
        else:
            l_interpret = torch.tensor(0.0)
            interpret_dict = {}

        # Total loss (Equation 19)
        total_loss = (
            self.alpha * l_nutrient +
            self.beta * l_deficiency +
            self.gamma * l_interpret
        )

        # Loss components for logging
        loss_dict = {
            'total': total_loss,
            'nutrient': l_nutrient,
            'deficiency': l_deficiency,
            'interpretability': l_interpret,
            **{f'interpret_{k}': v for k, v in interpret_dict.items()}
        }

        return total_loss, loss_dict

    def update_weights(self, alpha: float, beta: float, gamma: float):
        """
        Update loss component weights during training.

        Args:
            alpha: New nutrient loss weight
            beta: New deficiency loss weight
            gamma: New interpretability loss weight
        """
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
