"""
Visualization Tools for NutriLens

Provides comprehensive visualization for:
- Attention maps
- Feature attributions
- Prediction results
- Training curves

References:
- Equation (13): V(x,y) = ColorMap(A(x,y))
- Section 3.3.1: Visualisation Architecture
"""

import matplotlib.pyplot as plt
import numpy as np
import torch
from typing import Dict, List, Optional, Tuple
import seaborn as sns


class NutriLensVisualizer:
    """
    Visualization utilities for NutriLens interpretability and results.
    """

    def __init__(self, figsize: Tuple[int, int] = (12, 8)):
        self.figsize = figsize
        sns.set_style("whitegrid")

    def visualize_attention_map(
        self,
        image: np.ndarray,
        attention_map: np.ndarray,
        title: str = "Attention Map",
        save_path: Optional[str] = None
    ):
        """
        Visualize attention map overlaid on image.

        Implements Equation (13): V(x,y) = ColorMap(A(x,y))

        Args:
            image: Original image (H, W, 3)
            attention_map: Attention weights (H, W)
            title: Plot title
            save_path: Path to save figure
        """
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        # Original image
        axes[0].imshow(image)
        axes[0].set_title("Original Image")
        axes[0].axis('off')

        # Attention map
        im = axes[1].imshow(attention_map, cmap='jet')
        axes[1].set_title("Attention Map")
        axes[1].axis('off')
        plt.colorbar(im, ax=axes[1])

        # Overlay
        axes[2].imshow(image)
        axes[2].imshow(attention_map, alpha=0.5, cmap='jet')
        axes[2].set_title("Attention Overlay")
        axes[2].axis('off')

        plt.suptitle(title)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

    def visualize_modality_importance(
        self,
        importance: Dict[str, float],
        title: str = "Modality Importance",
        save_path: Optional[str] = None
    ):
        """
        Visualize importance of different modalities.

        Args:
            importance: Dictionary of modality importance scores
            title: Plot title
            save_path: Path to save figure
        """
        fig, ax = plt.subplots(figsize=(8, 6))

        modalities = list(importance.keys())
        scores = list(importance.values())

        colors = sns.color_palette("husl", len(modalities))
        bars = ax.bar(modalities, scores, color=colors)

        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.,
                height,
                f'{height:.3f}',
                ha='center',
                va='bottom'
            )

        ax.set_ylabel('Importance Score')
        ax.set_title(title)
        ax.set_ylim(0, 1.0)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

    def visualize_feature_attribution(
        self,
        features: np.ndarray,
        feature_names: List[str],
        title: str = "Feature Attribution",
        top_k: int = 10,
        save_path: Optional[str] = None
    ):
        """
        Visualize top-k most important features.

        Args:
            features: Feature importance scores
            feature_names: Names of features
            title: Plot title
            top_k: Number of top features to show
            save_path: Path to save figure
        """
        # Get top-k indices
        top_indices = np.argsort(features)[-top_k:][::-1]
        top_features = features[top_indices]
        top_names = [feature_names[i] for i in top_indices]

        fig, ax = plt.subplots(figsize=(10, 6))

        colors = ['green' if f > 0 else 'red' for f in top_features]
        bars = ax.barh(range(len(top_features)), top_features, color=colors)

        ax.set_yticks(range(len(top_features)))
        ax.set_yticklabels(top_names)
        ax.set_xlabel('Attribution Score')
        ax.set_title(title)
        ax.axvline(x=0, color='black', linestyle='-', linewidth=0.5)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

    def visualize_predictions(
        self,
        predictions: Dict[str, np.ndarray],
        targets: Dict[str, np.ndarray],
        nutrient_names: Optional[List[str]] = None,
        deficiency_names: Optional[List[str]] = None,
        save_path: Optional[str] = None
    ):
        """
        Visualize predictions vs targets.

        Args:
            predictions: Dictionary with 'nutrients' and 'deficiencies'
            targets: Dictionary with ground truth values
            nutrient_names: Names of nutrients
            deficiency_names: Names of deficiencies
            save_path: Path to save figure
        """
        fig = plt.figure(figsize=(15, 6))

        # Nutrient predictions
        ax1 = plt.subplot(1, 2, 1)
        nutrient_preds = predictions['nutrients'][0]
        nutrient_targets = targets['nutrients'][0]

        if nutrient_names is None:
            nutrient_names = [f'Nutrient {i}' for i in range(len(nutrient_preds))]

        x = np.arange(len(nutrient_preds))
        width = 0.35

        ax1.bar(x - width/2, nutrient_targets, width, label='Ground Truth', alpha=0.8)
        ax1.bar(x + width/2, nutrient_preds, width, label='Prediction', alpha=0.8)

        ax1.set_ylabel('Value')
        ax1.set_title('Nutrient Predictions')
        ax1.set_xticks(x)
        ax1.set_xticklabels(nutrient_names, rotation=45, ha='right')
        ax1.legend()

        # Deficiency predictions
        ax2 = plt.subplot(1, 2, 2)
        deficiency_preds = predictions['deficiencies'][0]
        deficiency_targets = targets['deficiencies'][0]

        if deficiency_names is None:
            deficiency_names = [f'Deficiency {i}' for i in range(len(deficiency_preds))]

        x = np.arange(len(deficiency_preds))

        ax2.bar(x - width/2, deficiency_targets, width, label='Ground Truth', alpha=0.8)
        ax2.bar(x + width/2, deficiency_preds, width, label='Prediction', alpha=0.8)

        ax2.set_ylabel('Probability')
        ax2.set_title('Deficiency Predictions')
        ax2.set_xticks(x)
        ax2.set_xticklabels(deficiency_names, rotation=45, ha='right')
        ax2.legend()
        ax2.set_ylim(0, 1.0)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

    def visualize_training_curves(
        self,
        history: Dict[str, List[float]],
        save_path: Optional[str] = None
    ):
        """
        Visualize training curves.

        Args:
            history: Training history with losses and metrics
            save_path: Path to save figure
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))

        # Total loss
        axes[0, 0].plot(history['train_loss'], label='Train')
        axes[0, 0].plot(history['val_loss'], label='Validation')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Total Loss')
        axes[0, 0].set_title('Training Progress')
        axes[0, 0].legend()
        axes[0, 0].grid(True)

        # Learning rate
        if 'learning_rates' in history:
            axes[0, 1].plot(history['learning_rates'])
            axes[0, 1].set_xlabel('Epoch')
            axes[0, 1].set_ylabel('Learning Rate')
            axes[0, 1].set_title('Learning Rate Schedule')
            axes[0, 1].set_yscale('log')
            axes[0, 1].grid(True)

        # Component losses (train)
        if 'train_metrics' in history and len(history['train_metrics']) > 0:
            epochs = range(len(history['train_metrics']))
            nutrient_loss = [m['nutrient'] for m in history['train_metrics']]
            deficiency_loss = [m['deficiency'] for m in history['train_metrics']]
            interpret_loss = [m['interpretability'] for m in history['train_metrics']]

            axes[1, 0].plot(epochs, nutrient_loss, label='Nutrient')
            axes[1, 0].plot(epochs, deficiency_loss, label='Deficiency')
            axes[1, 0].plot(epochs, interpret_loss, label='Interpretability')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Loss')
            axes[1, 0].set_title('Training Loss Components')
            axes[1, 0].legend()
            axes[1, 0].grid(True)

        # Component losses (validation)
        if 'val_metrics' in history and len(history['val_metrics']) > 0:
            epochs = range(len(history['val_metrics']))
            nutrient_loss = [m['nutrient'] for m in history['val_metrics']]
            deficiency_loss = [m['deficiency'] for m in history['val_metrics']]
            interpret_loss = [m['interpretability'] for m in history['val_metrics']]

            axes[1, 1].plot(epochs, nutrient_loss, label='Nutrient')
            axes[1, 1].plot(epochs, deficiency_loss, label='Deficiency')
            axes[1, 1].plot(epochs, interpret_loss, label='Interpretability')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Loss')
            axes[1, 1].set_title('Validation Loss Components')
            axes[1, 1].legend()
            axes[1, 1].grid(True)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

    def create_interpretation_report(
        self,
        explanation: Dict,
        save_path: Optional[str] = None
    ):
        """
        Create comprehensive interpretation report.

        Args:
            explanation: Explanation dictionary from NutriLensExplainer
            save_path: Path to save figure
        """
        fig = plt.figure(figsize=(16, 12))

        # Predictions
        ax1 = plt.subplot(3, 2, 1)
        nutrients = explanation['predictions']['nutrients'][0]
        ax1.bar(range(len(nutrients)), nutrients)
        ax1.set_title('Nutrient Predictions')
        ax1.set_ylabel('Value')

        ax2 = plt.subplot(3, 2, 2)
        deficiencies = explanation['predictions']['deficiencies'][0]
        ax2.bar(range(len(deficiencies)), deficiencies)
        ax2.set_title('Deficiency Predictions')
        ax2.set_ylabel('Probability')
        ax2.set_ylim(0, 1.0)

        # Modality importance
        if 'modality_importance' in explanation:
            ax3 = plt.subplot(3, 2, 3)
            modalities = list(explanation['modality_importance'].keys())
            importance = list(explanation['modality_importance'].values())
            ax3.bar(modalities, importance)
            ax3.set_title('Modality Importance')
            ax3.set_ylabel('Importance Score')
            ax3.set_ylim(0, 1.0)

        # Clinical interpretation
        if 'clinical_interpretation' in explanation:
            ax4 = plt.subplot(3, 2, 4)
            ax4.axis('off')
            interp = explanation['clinical_interpretation']

            text_parts = []
            if 'nutrients' in interp:
                text_parts.append("Nutrient Analysis:\n")
                for line in interp['nutrients']['interpretation'][:3]:
                    text_parts.append(f"  • {line}\n")

            if 'deficiencies' in interp:
                text_parts.append("\nDeficiency Risk:\n")
                for line in interp['deficiencies']['interpretation'][:3]:
                    text_parts.append(f"  • {line}\n")

            ax4.text(0.1, 0.9, ''.join(text_parts),
                    verticalalignment='top',
                    fontsize=10,
                    family='monospace')
            ax4.set_title('Clinical Interpretation')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
