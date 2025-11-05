"""
NutriLens Main Architecture

Integrates all components into the complete NutriLens system:
- Multi-modal data processing streams
- Attention-guided encoder-decoder architecture
- Skip connections with attention weighting
- Interpretability mechanisms

This is the main model for nutritional assessment.

References:
- Figure 1: NutriLens End-to-End Architecture
- Section 3.2: Network Architecture
"""

import torch
import torch.nn as nn
from typing import Dict, Tuple, Optional, List

from nutrilens.models.multimodal_streams import (
    ImageStream,
    TextStream,
    DemographicStream,
    MultiModalIntegration
)
from nutrilens.models.encoder import NutriLensEncoder
from nutrilens.models.decoder import NutriLensDecoder


class NutriLens(nn.Module):
    """
    Complete NutriLens architecture for interpretable nutritional assessment.

    The model processes multi-modal inputs (images, text, demographics) through
    specialized streams, fuses them using attention mechanisms, and produces
    nutritional predictions through an encoder-decoder architecture.

    Args:
        num_nutrients (int): Number of continuous nutrients to predict
        num_deficiencies (int): Number of deficiency classes to predict
        image_size (int): Input image size (default: 224)
        pretrained_backbone (bool): Use pretrained backbones (default: True)
        demographic_features (int): Number of demographic features (default: 20)
    """

    def __init__(
        self,
        num_nutrients: int = 10,
        num_deficiencies: int = 5,
        image_size: int = 224,
        pretrained_backbone: bool = True,
        demographic_features: int = 20
    ):
        super(NutriLens, self).__init__()

        self.num_nutrients = num_nutrients
        self.num_deficiencies = num_deficiencies
        self.image_size = image_size

        # =====================================================================
        # Multi-Modal Processing Streams
        # =====================================================================

        self.image_stream = ImageStream(
            pretrained=pretrained_backbone,
            feature_dim=512,
            freeze_backbone=False
        )

        self.text_stream = TextStream(
            bert_model_name='bert-base-uncased',
            feature_dim=512,
            freeze_bert=False
        )

        self.demographic_stream = DemographicStream(
            num_features=demographic_features,
            feature_dim=256,
            hidden_dims=[128, 256, 512]
        )

        # =====================================================================
        # Multi-Modal Integration
        # =====================================================================

        self.multimodal_integration = MultiModalIntegration(
            image_dim=512,
            text_dim=512,
            demographic_dim=256,
            output_channels=832,
            spatial_size=7
        )

        # =====================================================================
        # Encoder-Decoder Architecture
        # =====================================================================

        self.encoder = NutriLensEncoder(
            input_channels=832,
            base_channels=32
        )

        self.decoder = NutriLensDecoder(
            output_channels=512,  # Feature dimension before final heads
            base_channels=32
        )

        # =====================================================================
        # Prediction Heads
        # =====================================================================

        # Calculate decoder output spatial size
        # After 5 pooling operations: 224 -> 112 -> 56 -> 28 -> 14 -> 7
        # After 5 upsampling operations: 7 -> 14 -> 28 -> 56 -> 112 -> 224
        self.spatial_size = image_size

        # Global pooling before prediction heads
        self.global_pool = nn.AdaptiveAvgPool2d(1)

        # Nutrient prediction head (continuous values)
        self.nutrient_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, num_nutrients)
        )

        # Deficiency classification head (binary)
        self.deficiency_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, num_deficiencies),
            nn.Sigmoid()  # Binary classification per deficiency
        )

    def forward(
        self,
        images: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        demographic: torch.Tensor,
        return_interpretability: bool = True
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through NutriLens.

        Args:
            images: Input images (B, 3, H, W)
            input_ids: Text token IDs (B, seq_len)
            attention_mask: Text attention mask (B, seq_len)
            demographic: Demographic features (B, num_features)
            return_interpretability: Whether to return interpretability info

        Returns:
            Dictionary containing:
                - 'nutrients': Predicted nutrient values (B, num_nutrients)
                - 'deficiencies': Predicted deficiency probabilities (B, num_deficiencies)
                - 'attention_maps': Dict of attention visualizations (if requested)
                - 'feature_attributions': Feature importance scores (if requested)
        """
        # =====================================================================
        # Multi-Modal Feature Extraction
        # =====================================================================

        # Extract image features
        image_features, image_attention = self.image_stream(images)

        # Extract text features
        text_features, text_attention = self.text_stream(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        # Extract demographic features
        demo_features, demo_attention = self.demographic_stream(demographic)

        # =====================================================================
        # Multi-Modal Fusion
        # =====================================================================

        fused_features, fusion_attention = self.multimodal_integration(
            image_features=image_features,
            text_features=text_features,
            demographic_features=demo_features
        )

        # =====================================================================
        # Encoder-Decoder Processing
        # =====================================================================

        # Encode
        bottleneck, skip_connections, encoder_attention = self.encoder(fused_features)

        # Decode
        decoder_output, decoder_attention = self.decoder(bottleneck, skip_connections)

        # =====================================================================
        # Prediction Heads
        # =====================================================================

        # Global pooling
        pooled_features = self.global_pool(decoder_output)

        # Predict nutrients (continuous values)
        nutrient_predictions = self.nutrient_head(pooled_features)

        # Predict deficiencies (binary classifications)
        deficiency_predictions = self.deficiency_head(pooled_features)

        # =====================================================================
        # Prepare Output
        # =====================================================================

        output = {
            'nutrients': nutrient_predictions,
            'deficiencies': deficiency_predictions
        }

        if return_interpretability:
            # Collect all attention maps for interpretability
            attention_maps = {
                'image_attention': image_attention,
                'text_attention': text_attention,
                'demographic_attention': demo_attention,
                'fusion_attention': fusion_attention,
                'encoder_attention': encoder_attention,
                'decoder_attention': decoder_attention
            }

            output['attention_maps'] = attention_maps

            # Feature attributions (relative importance of each modality)
            output['modality_importance'] = {
                'image': fusion_attention['image_weight'].mean().item(),
                'text': fusion_attention['text_weight'].mean().item(),
                'demographic': fusion_attention['demographic_weight'].mean().item()
            }

        return output

    def get_interpretability_summary(
        self,
        attention_maps: Dict[str, torch.Tensor]
    ) -> Dict[str, float]:
        """
        Generate interpretability summary from attention maps.

        Args:
            attention_maps: Dictionary of attention maps

        Returns:
            Dictionary of interpretability metrics
        """
        summary = {}

        # Average attention strength per modality
        if 'fusion_attention' in attention_maps:
            fusion_attn = attention_maps['fusion_attention']
            summary['image_importance'] = fusion_attn['image_weight'].mean().item()
            summary['text_importance'] = fusion_attn['text_weight'].mean().item()
            summary['demographic_importance'] = fusion_attn['demographic_weight'].mean().item()

        # Attention sparsity (how focused the attention is)
        if 'encoder_attention' in attention_maps:
            for i, attn_map in enumerate(attention_maps['encoder_attention']):
                sparsity = self._compute_sparsity(attn_map)
                summary[f'encoder_layer_{i}_sparsity'] = sparsity

        return summary

    def _compute_sparsity(self, attention_map: torch.Tensor) -> float:
        """
        Compute sparsity of attention map (higher = more focused).

        Args:
            attention_map: Attention weights

        Returns:
            Sparsity score
        """
        # Flatten and normalize
        flat_attn = attention_map.flatten()
        flat_attn = flat_attn / (flat_attn.sum() + 1e-8)

        # Compute entropy (lower entropy = higher sparsity)
        entropy = -(flat_attn * torch.log(flat_attn + 1e-8)).sum()

        # Convert to sparsity score (0-1, higher = more sparse)
        max_entropy = torch.log(torch.tensor(float(len(flat_attn))))
        sparsity = 1 - (entropy / max_entropy)

        return sparsity.item()


class NutriLensLite(nn.Module):
    """
    Lightweight version of NutriLens for resource-constrained environments.

    Reduces model size through:
    - Smaller backbone networks
    - Reduced feature dimensions
    - Fewer layers in prediction heads
    - Shared parameters across modalities

    Args:
        num_nutrients (int): Number of nutrients to predict
        num_deficiencies (int): Number of deficiencies to predict
        feature_dim (int): Reduced feature dimension (default: 256)
    """

    def __init__(
        self,
        num_nutrients: int = 10,
        num_deficiencies: int = 5,
        feature_dim: int = 256
    ):
        super(NutriLensLite, self).__init__()

        # Reduced complexity streams
        self.image_stream = ImageStream(
            pretrained=False,  # Train from scratch for smaller model
            feature_dim=feature_dim,
            freeze_backbone=False
        )

        self.text_stream = TextStream(
            bert_model_name='bert-base-uncased',
            feature_dim=feature_dim,
            freeze_bert=True  # Freeze to reduce training time
        )

        self.demographic_stream = DemographicStream(
            num_features=20,
            feature_dim=feature_dim // 2,
            hidden_dims=[64, 128]  # Fewer layers
        )

        # Simplified fusion
        total_dim = feature_dim * 2 + feature_dim // 2
        self.fusion = nn.Sequential(
            nn.Linear(total_dim, feature_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2)
        )

        # Direct prediction (no encoder-decoder)
        self.nutrient_head = nn.Sequential(
            nn.Linear(feature_dim, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_nutrients)
        )

        self.deficiency_head = nn.Sequential(
            nn.Linear(feature_dim, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_deficiencies),
            nn.Sigmoid()
        )

    def forward(
        self,
        images: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        demographic: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through NutriLensLite.

        Args:
            images: Input images
            input_ids: Text token IDs
            attention_mask: Text attention mask
            demographic: Demographic features

        Returns:
            Dictionary with predictions
        """
        # Extract features
        img_feat, _ = self.image_stream(images)
        img_feat = img_feat.mean(dim=[2, 3])  # Global average pooling

        text_feat, _ = self.text_stream(input_ids, attention_mask)
        demo_feat, _ = self.demographic_stream(demographic)

        # Fuse
        fused = torch.cat([img_feat, text_feat, demo_feat], dim=1)
        fused = self.fusion(fused)

        # Predict
        nutrients = self.nutrient_head(fused)
        deficiencies = self.deficiency_head(fused)

        return {
            'nutrients': nutrients,
            'deficiencies': deficiencies
        }
