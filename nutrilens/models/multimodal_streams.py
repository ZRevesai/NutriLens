"""
Multi-Modal Processing Streams for NutriLens

Implements three specialized neural processing streams:
1. Image Stream: Modified ResNet50 for visual feature extraction
2. Text Stream: BERT-based encoder for semantic parsing
3. Demographic Stream: Custom neural network for socio-economic attributes

References:
- Section 3.1: Multi-Modal Data Processing
- Section 3.1.2: Feature Extraction Streams
- Section 3.1.3: Kernel Transformation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Dict, Optional
import torchvision.models as models
from transformers import BertModel, BertConfig


class ImageStream(nn.Module):
    """
    Image processing stream using modified ResNet50 architecture.

    Extracts visual features from food images with attention mechanisms
    for nutritionally relevant feature detection.

    Args:
        pretrained (bool): Whether to use pretrained ImageNet weights
        feature_dim (int): Output feature dimension (default: 512)
        freeze_backbone (bool): Whether to freeze backbone weights
    """

    def __init__(
        self,
        pretrained: bool = True,
        feature_dim: int = 512,
        freeze_backbone: bool = False
    ):
        super(ImageStream, self).__init__()

        # Load ResNet50 backbone
        resnet = models.resnet50(pretrained=pretrained)

        # Remove final FC layer
        self.backbone = nn.Sequential(*list(resnet.children())[:-2])

        # Freeze backbone if specified
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

        # Adaptive pooling to fixed spatial size
        self.adaptive_pool = nn.AdaptiveAvgPool2d((7, 7))

        # Feature projection
        self.feature_proj = nn.Sequential(
            nn.Conv2d(2048, 1024, kernel_size=1),
            nn.BatchNorm2d(1024),
            nn.ReLU(inplace=True),
            nn.Conv2d(1024, feature_dim, kernel_size=1),
            nn.BatchNorm2d(feature_dim),
            nn.ReLU(inplace=True)
        )

        # Nutrition-aware attention
        self.attention = nn.Sequential(
            nn.Conv2d(feature_dim, feature_dim // 4, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(feature_dim // 4, feature_dim, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Extract visual features from images.

        Args:
            x: Input images (B, 3, H, W)

        Returns:
            Tuple of (feature maps, attention weights)
        """
        # Extract backbone features
        features = self.backbone(x)  # (B, 2048, H', W')

        # Apply adaptive pooling
        features = self.adaptive_pool(features)  # (B, 2048, 7, 7)

        # Project to feature dimension
        features = self.feature_proj(features)  # (B, feature_dim, 7, 7)

        # Apply nutrition-aware attention
        attention_weights = self.attention(features)
        attended_features = features * attention_weights

        return attended_features, attention_weights


class TextStream(nn.Module):
    """
    Text processing stream using BERT-based encoder.

    Processes textual descriptions of meals, dietary habits, and
    nutritional information for semantic understanding.

    Args:
        bert_model_name (str): BERT model name (default: 'bert-base-uncased')
        feature_dim (int): Output feature dimension (default: 512)
        freeze_bert (bool): Whether to freeze BERT weights
    """

    def __init__(
        self,
        bert_model_name: str = 'bert-base-uncased',
        feature_dim: int = 512,
        freeze_bert: bool = False
    ):
        super(TextStream, self).__init__()

        # Load BERT model
        try:
            self.bert = BertModel.from_pretrained(bert_model_name)
        except:
            # Fallback to config if model download fails
            config = BertConfig()
            self.bert = BertModel(config)

        # Freeze BERT if specified
        if freeze_bert:
            for param in self.bert.parameters():
                param.requires_grad = False

        # Get BERT hidden size
        bert_hidden_size = self.bert.config.hidden_size

        # Feature projection
        self.feature_proj = nn.Sequential(
            nn.Linear(bert_hidden_size, 1024),
            nn.LayerNorm(1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(1024, feature_dim),
            nn.LayerNorm(feature_dim),
            nn.ReLU(inplace=True)
        )

        # Attention for important tokens
        self.token_attention = nn.Sequential(
            nn.Linear(bert_hidden_size, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
            nn.Softmax(dim=1)
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Extract semantic features from text.

        Args:
            input_ids: Token IDs (B, seq_len)
            attention_mask: Attention mask (B, seq_len)

        Returns:
            Tuple of (text features, token attention weights)
        """
        # Get BERT outputs
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True
        )

        # Get sequence output (all tokens)
        sequence_output = outputs.last_hidden_state  # (B, seq_len, hidden_size)

        # Compute token attention weights
        token_weights = self.token_attention(sequence_output)  # (B, seq_len, 1)

        # Apply attention weighting
        weighted_output = sequence_output * token_weights  # (B, seq_len, hidden_size)

        # Sum over tokens
        pooled_output = torch.sum(weighted_output, dim=1)  # (B, hidden_size)

        # Project to feature dimension
        features = self.feature_proj(pooled_output)  # (B, feature_dim)

        return features, token_weights.squeeze(-1)


class DemographicStream(nn.Module):
    """
    Demographic processing stream for socio-economic attributes.

    Processes demographic information including age, gender, location,
    income level, dietary restrictions, and health conditions.

    Args:
        num_features (int): Number of input demographic features
        feature_dim (int): Output feature dimension (default: 256)
        hidden_dims (list): Hidden layer dimensions
    """

    def __init__(
        self,
        num_features: int = 20,
        feature_dim: int = 256,
        hidden_dims: list = [128, 256, 512]
    ):
        super(DemographicStream, self).__init__()

        self.num_features = num_features
        self.feature_dim = feature_dim

        # Build MLP layers
        layers = []
        in_dim = num_features

        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(in_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(0.2)
            ])
            in_dim = hidden_dim

        # Final projection
        layers.extend([
            nn.Linear(in_dim, feature_dim),
            nn.BatchNorm1d(feature_dim),
            nn.ReLU(inplace=True)
        ])

        self.network = nn.Sequential(*layers)

        # Feature importance attention
        self.feature_attention = nn.Sequential(
            nn.Linear(num_features, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, num_features),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Process demographic features.

        Args:
            x: Input demographic features (B, num_features)

        Returns:
            Tuple of (processed features, feature attention weights)
        """
        # Compute feature importance
        attention_weights = self.feature_attention(x)

        # Apply attention weighting
        weighted_input = x * attention_weights

        # Process through network
        features = self.network(weighted_input)

        return features, attention_weights


class MultiModalIntegration(nn.Module):
    """
    Multi-modal integration layer for fusing features from all streams.

    Implements kernel transformation K ⊗ {I, T, D} for dynamic
    information fusion across heterogeneous data sources.

    Args:
        image_dim (int): Image feature dimension
        text_dim (int): Text feature dimension
        demographic_dim (int): Demographic feature dimension
        output_channels (int): Number of output channels for encoder input
        spatial_size (int): Spatial size for feature maps (default: 7)
    """

    def __init__(
        self,
        image_dim: int = 512,
        text_dim: int = 512,
        demographic_dim: int = 256,
        output_channels: int = 832,
        spatial_size: int = 7
    ):
        super(MultiModalIntegration, self).__init__()

        self.image_dim = image_dim
        self.text_dim = text_dim
        self.demographic_dim = demographic_dim
        self.output_channels = output_channels
        self.spatial_size = spatial_size

        # Project text features to spatial format
        self.text_spatial_proj = nn.Sequential(
            nn.Linear(text_dim, text_dim * spatial_size * spatial_size),
            nn.ReLU(inplace=True)
        )
        self.text_conv = nn.Conv2d(text_dim, 128, kernel_size=1)

        # Project demographic features to spatial format
        self.demo_spatial_proj = nn.Sequential(
            nn.Linear(demographic_dim, demographic_dim * spatial_size * spatial_size),
            nn.ReLU(inplace=True)
        )
        self.demo_conv = nn.Conv2d(demographic_dim, 192, kernel_size=1)

        # Image feature adjustment
        self.image_conv = nn.Conv2d(image_dim, 512, kernel_size=1)

        # Total: 512 (image) + 128 (text) + 192 (demo) = 832 channels

        # Cross-modal fusion
        total_channels = 512 + 128 + 192
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(total_channels, output_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(inplace=True)
        )

        # Multi-modal attention
        self.modal_attention = nn.Sequential(
            nn.Conv2d(output_channels, output_channels // 4, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(output_channels // 4, 3, kernel_size=1),  # 3 modalities
            nn.Softmax(dim=1)
        )

    def forward(
        self,
        image_features: torch.Tensor,
        text_features: torch.Tensor,
        demographic_features: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Fuse multi-modal features.

        Args:
            image_features: Image features (B, image_dim, H, W)
            text_features: Text features (B, text_dim)
            demographic_features: Demographic features (B, demographic_dim)

        Returns:
            Tuple of (fused features, attention weights dict)
        """
        batch_size = image_features.shape[0]

        # Process image features
        img_feat = self.image_conv(image_features)  # (B, 512, H, W)

        # Project text to spatial
        text_spatial = self.text_spatial_proj(text_features)
        text_spatial = text_spatial.view(
            batch_size, self.text_dim, self.spatial_size, self.spatial_size
        )
        text_feat = self.text_conv(text_spatial)  # (B, 128, H, W)

        # Resize text features to match image spatial dimensions
        if text_feat.shape[2:] != img_feat.shape[2:]:
            text_feat = F.interpolate(
                text_feat, size=img_feat.shape[2:],
                mode='bilinear', align_corners=False
            )

        # Project demographic to spatial
        demo_spatial = self.demo_spatial_proj(demographic_features)
        demo_spatial = demo_spatial.view(
            batch_size, self.demographic_dim, self.spatial_size, self.spatial_size
        )
        demo_feat = self.demo_conv(demo_spatial)  # (B, 192, H, W)

        # Resize demographic features
        if demo_feat.shape[2:] != img_feat.shape[2:]:
            demo_feat = F.interpolate(
                demo_feat, size=img_feat.shape[2:],
                mode='bilinear', align_corners=False
            )

        # Concatenate all modalities
        concat_features = torch.cat([img_feat, text_feat, demo_feat], dim=1)

        # Fuse features
        fused = self.fusion_conv(concat_features)

        # Compute modal attention weights
        modal_weights = self.modal_attention(fused)  # (B, 3, H, W)

        # Collect attention information
        attention_dict = {
            'image_weight': modal_weights[:, 0:1, :, :],
            'text_weight': modal_weights[:, 1:2, :, :],
            'demographic_weight': modal_weights[:, 2:3, :, :],
            'fused_features': fused
        }

        return fused, attention_dict
