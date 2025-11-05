"""
Attention Mechanisms for NutriLens

Implements various attention mechanisms including:
- Channel-wise attention for selective feature emphasis
- Spatial attention for location-specific focus
- Cross-modal attention for multi-modal fusion
- Attention-guided convolutions

References:
- Equation (2): A(F) = σ(W^a·f(F) + b^a)
- Equation (8): Channel-wise attention computation
- Equation (10): Cross-modal fusion mechanism
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


class ChannelAttention(nn.Module):
    """
    Channel-wise attention mechanism for selective feature emphasis.

    Implements Equation (8) from the paper:
    A(y,x,z,c) = Σ K_A(u,v,w,c) · I(y+u-1,x+v-1,z+w-1,c)

    Args:
        in_channels (int): Number of input channels
        reduction_ratio (int): Channel reduction ratio for efficiency (default: 4)
    """

    def __init__(self, in_channels: int, reduction_ratio: int = 4):
        super(ChannelAttention, self).__init__()
        self.in_channels = in_channels
        self.reduction_ratio = reduction_ratio

        # Shared MLP for channel attention
        self.fc1 = nn.Linear(in_channels, in_channels // reduction_ratio, bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Linear(in_channels // reduction_ratio, in_channels, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply channel attention to input features.

        Args:
            x: Input tensor of shape (B, C, H, W) or (B, C, D, H, W)

        Returns:
            Attention-weighted features of same shape as input
        """
        batch_size, channels = x.shape[0], x.shape[1]

        # Global average pooling and max pooling
        if len(x.shape) == 4:  # 2D case
            avg_pool = F.adaptive_avg_pool2d(x, 1).view(batch_size, channels)
            max_pool = F.adaptive_max_pool2d(x, 1).view(batch_size, channels)
        else:  # 3D case
            avg_pool = F.adaptive_avg_pool3d(x, 1).view(batch_size, channels)
            max_pool = F.adaptive_max_pool3d(x, 1).view(batch_size, channels)

        # Shared MLP
        avg_out = self.fc2(self.relu(self.fc1(avg_pool)))
        max_out = self.fc2(self.relu(self.fc1(max_pool)))

        # Combine and apply sigmoid
        attention = self.sigmoid(avg_out + max_out)

        # Reshape for broadcasting
        if len(x.shape) == 4:
            attention = attention.view(batch_size, channels, 1, 1)
        else:
            attention = attention.view(batch_size, channels, 1, 1, 1)

        return x * attention


class SpatialAttention(nn.Module):
    """
    Spatial attention mechanism for location-specific focus.

    Highlights spatially relevant nutritional features.

    Args:
        kernel_size (int): Convolution kernel size (default: 7)
    """

    def __init__(self, kernel_size: int = 7):
        super(SpatialAttention, self).__init__()
        self.kernel_size = kernel_size
        padding = kernel_size // 2

        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size,
                             padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply spatial attention to input features.

        Args:
            x: Input tensor of shape (B, C, H, W)

        Returns:
            Attention-weighted features of same shape as input
        """
        # Channel-wise statistics
        avg_pool = torch.mean(x, dim=1, keepdim=True)
        max_pool, _ = torch.max(x, dim=1, keepdim=True)

        # Concatenate and apply convolution
        concat = torch.cat([avg_pool, max_pool], dim=1)
        attention = self.sigmoid(self.conv(concat))

        return x * attention


class CrossModalAttention(nn.Module):
    """
    Cross-modal attention for multi-modal information fusion.

    Implements Equation (10) from the paper:
    CMF(I,T,D) = softmax(QK^T/√d)V

    Args:
        embed_dim (int): Embedding dimension for all modalities
        num_heads (int): Number of attention heads (default: 8)
        dropout (float): Dropout probability (default: 0.1)
    """

    def __init__(self, embed_dim: int, num_heads: int = 8, dropout: float = 0.1):
        super(CrossModalAttention, self).__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        assert self.head_dim * num_heads == embed_dim, \
            "embed_dim must be divisible by num_heads"

        # Query, Key, Value projections
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)

        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

        self.scale = self.head_dim ** -0.5

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply cross-modal attention.

        Args:
            query: Query tensor (B, N, D)
            key: Key tensor (B, M, D)
            value: Value tensor (B, M, D)
            attention_mask: Optional attention mask

        Returns:
            Tuple of (output features, attention weights)
        """
        batch_size = query.shape[0]

        # Project and reshape for multi-head attention
        Q = self.q_proj(query).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.k_proj(key).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.v_proj(value).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)

        # Compute attention scores: QK^T / √d
        attention_scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale

        # Apply mask if provided
        if attention_mask is not None:
            attention_scores = attention_scores.masked_fill(
                attention_mask.unsqueeze(1).unsqueeze(2), float('-inf')
            )

        # Apply softmax and dropout
        attention_weights = F.softmax(attention_scores, dim=-1)
        attention_weights = self.dropout(attention_weights)

        # Apply attention to values
        output = torch.matmul(attention_weights, V)

        # Reshape and project output
        output = output.transpose(1, 2).contiguous().view(
            batch_size, -1, self.embed_dim
        )
        output = self.out_proj(output)

        return output, attention_weights


class AttentionGuidedConv(nn.Module):
    """
    Attention-guided convolutional layer.

    Combines convolution with attention mechanisms for efficient
    and interpretable feature extraction.

    Implements Equation (1) from the paper:
    E_i(x) = Pool(σ(BN(Conv(A(x)))))

    Args:
        in_channels (int): Number of input channels
        out_channels (int): Number of output channels
        kernel_size (int): Convolution kernel size
        stride (int): Convolution stride
        padding (int): Convolution padding
        reduction_ratio (int): Attention reduction ratio
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        reduction_ratio: int = 4
    ):
        super(AttentionGuidedConv, self).__init__()

        # Attention mechanism
        self.channel_attention = ChannelAttention(in_channels, reduction_ratio)
        self.spatial_attention = SpatialAttention(kernel_size=7)

        # Convolution
        self.conv = nn.Conv2d(
            in_channels, out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=False
        )

        # Batch normalization and activation
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply attention-guided convolution.

        Args:
            x: Input tensor of shape (B, C, H, W)

        Returns:
            Tuple of (output features, attention map for interpretability)
        """
        # Apply channel attention
        x_ca = self.channel_attention(x)

        # Apply spatial attention
        x_sa = self.spatial_attention(x_ca)

        # Store attention map for interpretability
        attention_map = x_sa / (x + 1e-8)  # Relative attention

        # Apply convolution, batch norm, and activation
        out = self.conv(x_sa)
        out = self.bn(out)
        out = self.relu(out)

        return out, attention_map


class NutritionAwareAttention(nn.Module):
    """
    Nutrition-aware attention mechanism that focuses on
    nutritionally relevant features across all modalities.

    This module combines channel, spatial, and cross-modal
    attention for comprehensive nutritional feature extraction.

    Args:
        channels (int): Number of feature channels
        reduction_ratio (int): Channel reduction ratio
    """

    def __init__(self, channels: int, reduction_ratio: int = 4):
        super(NutritionAwareAttention, self).__init__()

        self.channel_attention = ChannelAttention(channels, reduction_ratio)
        self.spatial_attention = SpatialAttention()

        # Learnable weights for combining attention types
        self.channel_weight = nn.Parameter(torch.ones(1))
        self.spatial_weight = nn.Parameter(torch.ones(1))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, dict]:
        """
        Apply nutrition-aware attention.

        Args:
            x: Input features

        Returns:
            Tuple of (attended features, attention maps dict)
        """
        # Apply channel attention
        x_ca = self.channel_attention(x)

        # Apply spatial attention
        x_sa = self.spatial_attention(x)

        # Combine with learnable weights
        x_out = self.channel_weight * x_ca + self.spatial_weight * x_sa

        # Collect attention maps for interpretability
        attention_maps = {
            'channel_attention': x_ca / (x + 1e-8),
            'spatial_attention': x_sa / (x + 1e-8),
            'combined': x_out / (x + 1e-8)
        }

        return x_out, attention_maps
