"""
Feature Attribution Module

Provides feature attribution analysis for understanding
which input features contribute most to predictions.
"""

import torch
import numpy as np
from typing import Dict, List, Tuple, Optional


class FeatureAttributor:
    """
    Computes feature attributions for NutriLens predictions.

    Args:
        model: NutriLens model
        device: Computing device
    """

    def __init__(self, model, device='cpu'):
        self.model = model
        self.device = device
        self.model.eval()

    def attribute_prediction(
        self,
        images: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        demographic: torch.Tensor,
        target_class: Optional[int] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Compute feature attributions for a prediction.

        Args:
            images: Input images
            input_ids: Text tokens
            attention_mask: Text mask
            demographic: Demographic features
            target_class: Target class for attribution (nutrient or deficiency index)

        Returns:
            Dictionary of attributions per modality
        """
        attributions = {}

        # Gradient-based attribution for images
        images.requires_grad_(True)
        demographic.requires_grad_(True)

        outputs = self.model(
            images=images,
            input_ids=input_ids,
            attention_mask=attention_mask,
            demographic=demographic,
            return_interpretability=False
        )

        # Compute gradients
        if target_class is not None:
            target_output = outputs['nutrients'][:, target_class]
        else:
            target_output = outputs['nutrients'].sum()

        target_output.backward()

        # Store gradients as attributions
        if images.grad is not None:
            attributions['image'] = images.grad.abs().cpu()

        if demographic.grad is not None:
            attributions['demographic'] = demographic.grad.abs().cpu()

        return attributions

    def integrated_gradients(
        self,
        images: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        demographic: torch.Tensor,
        baseline: Optional[Dict[str, torch.Tensor]] = None,
        steps: int = 50
    ) -> Dict[str, torch.Tensor]:
        """
        Compute integrated gradients attribution.

        Args:
            images: Input images
            input_ids: Text tokens
            attention_mask: Text mask
            demographic: Demographic features
            baseline: Baseline inputs (zeros if None)
            steps: Number of integration steps

        Returns:
            Dictionary of integrated gradient attributions
        """
        if baseline is None:
            baseline = {
                'images': torch.zeros_like(images),
                'demographic': torch.zeros_like(demographic)
            }

        attributions = {
            'image': torch.zeros_like(images),
            'demographic': torch.zeros_like(demographic)
        }

        for step in range(steps):
            alpha = step / steps

            # Interpolate between baseline and input
            interp_images = baseline['images'] + alpha * (images - baseline['images'])
            interp_demo = baseline['demographic'] + alpha * (demographic - baseline['demographic'])

            # Compute gradients at interpolated point
            step_attrs = self.attribute_prediction(
                images=interp_images,
                input_ids=input_ids,
                attention_mask=attention_mask,
                demographic=interp_demo
            )

            # Accumulate
            if 'image' in step_attrs:
                attributions['image'] += step_attrs['image']
            if 'demographic' in step_attrs:
                attributions['demographic'] += step_attrs['demographic']

        # Average and scale by input difference
        attributions['image'] = (attributions['image'] / steps) * (images - baseline['images'])
        attributions['demographic'] = (attributions['demographic'] / steps) * (demographic - baseline['demographic'])

        return attributions
