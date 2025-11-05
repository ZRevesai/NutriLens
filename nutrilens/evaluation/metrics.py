"""
Evaluation Metrics for NutriLens

Comprehensive metrics for nutritional assessment performance.
"""

import torch
import numpy as np
from typing import Dict, List, Tuple
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)


class NutritionMetrics:
    """
    Comprehensive metrics for nutritional assessment.
    """

    @staticmethod
    def nutrient_metrics(
        predictions: np.ndarray,
        targets: np.ndarray
    ) -> Dict[str, float]:
        """
        Compute metrics for continuous nutrient predictions.

        Args:
            predictions: Predicted nutrient values (N, num_nutrients)
            targets: Ground truth values (N, num_nutrients)

        Returns:
            Dictionary of metrics
        """
        metrics = {}

        # Overall metrics
        metrics['mse'] = mean_squared_error(targets, predictions)
        metrics['rmse'] = np.sqrt(metrics['mse'])
        metrics['mae'] = mean_absolute_error(targets, predictions)
        metrics['r2'] = r2_score(targets, predictions)

        # Per-nutrient metrics
        num_nutrients = predictions.shape[1]
        for i in range(num_nutrients):
            metrics[f'nutrient_{i}_mse'] = mean_squared_error(
                targets[:, i], predictions[:, i]
            )
            metrics[f'nutrient_{i}_mae'] = mean_absolute_error(
                targets[:, i], predictions[:, i]
            )

        return metrics

    @staticmethod
    def deficiency_metrics(
        predictions: np.ndarray,
        targets: np.ndarray,
        threshold: float = 0.5
    ) -> Dict[str, float]:
        """
        Compute metrics for binary deficiency classifications.

        Args:
            predictions: Predicted probabilities (N, num_deficiencies)
            targets: Ground truth labels (N, num_deficiencies)
            threshold: Classification threshold

        Returns:
            Dictionary of metrics
        """
        metrics = {}

        # Convert probabilities to binary predictions
        binary_preds = (predictions >= threshold).astype(int)

        # Overall metrics (macro-averaged)
        metrics['accuracy'] = accuracy_score(targets, binary_preds)
        metrics['precision'] = precision_score(
            targets, binary_preds, average='macro', zero_division=0
        )
        metrics['recall'] = recall_score(
            targets, binary_preds, average='macro', zero_division=0
        )
        metrics['f1'] = f1_score(
            targets, binary_preds, average='macro', zero_division=0
        )

        # AUC-ROC
        try:
            metrics['auc_roc'] = roc_auc_score(targets, predictions, average='macro')
        except:
            metrics['auc_roc'] = 0.0

        # Per-deficiency metrics
        num_deficiencies = predictions.shape[1]
        for i in range(num_deficiencies):
            metrics[f'deficiency_{i}_precision'] = precision_score(
                targets[:, i], binary_preds[:, i], zero_division=0
            )
            metrics[f'deficiency_{i}_recall'] = recall_score(
                targets[:, i], binary_preds[:, i], zero_division=0
            )
            metrics[f'deficiency_{i}_f1'] = f1_score(
                targets[:, i], binary_preds[:, i], zero_division=0
            )

        return metrics

    @staticmethod
    def compute_all_metrics(
        nutrient_preds: np.ndarray,
        nutrient_targets: np.ndarray,
        deficiency_preds: np.ndarray,
        deficiency_targets: np.ndarray
    ) -> Dict[str, float]:
        """
        Compute all metrics.

        Args:
            nutrient_preds: Nutrient predictions
            nutrient_targets: Nutrient ground truth
            deficiency_preds: Deficiency predictions
            deficiency_targets: Deficiency ground truth

        Returns:
            Combined metrics dictionary
        """
        metrics = {}

        # Nutrient metrics
        nutrient_metrics = NutritionMetrics.nutrient_metrics(
            nutrient_preds, nutrient_targets
        )
        metrics.update({f'nutrient_{k}': v for k, v in nutrient_metrics.items()})

        # Deficiency metrics
        deficiency_metrics = NutritionMetrics.deficiency_metrics(
            deficiency_preds, deficiency_targets
        )
        metrics.update({f'deficiency_{k}': v for k, v in deficiency_metrics.items()})

        return metrics


def evaluate_model(
    model,
    data_loader,
    device: str = 'cpu'
) -> Dict[str, float]:
    """
    Evaluate model on a dataset.

    Args:
        model: NutriLens model
        data_loader: DataLoader for evaluation
        device: Computing device

    Returns:
        Evaluation metrics
    """
    model.eval()

    all_nutrient_preds = []
    all_nutrient_targets = []
    all_deficiency_preds = []
    all_deficiency_targets = []

    with torch.no_grad():
        for batch in data_loader:
            images = batch['images'].to(device)
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            demographic = batch['demographic'].to(device)

            # Forward pass
            outputs = model(
                images=images,
                input_ids=input_ids,
                attention_mask=attention_mask,
                demographic=demographic,
                return_interpretability=False
            )

            # Collect predictions and targets
            all_nutrient_preds.append(outputs['nutrients'].cpu().numpy())
            all_nutrient_targets.append(batch['nutrients'].numpy())
            all_deficiency_preds.append(outputs['deficiencies'].cpu().numpy())
            all_deficiency_targets.append(batch['deficiencies'].numpy())

    # Concatenate all batches
    nutrient_preds = np.concatenate(all_nutrient_preds, axis=0)
    nutrient_targets = np.concatenate(all_nutrient_targets, axis=0)
    deficiency_preds = np.concatenate(all_deficiency_preds, axis=0)
    deficiency_targets = np.concatenate(all_deficiency_targets, axis=0)

    # Compute metrics
    metrics = NutritionMetrics.compute_all_metrics(
        nutrient_preds,
        nutrient_targets,
        deficiency_preds,
        deficiency_targets
    )

    return metrics
