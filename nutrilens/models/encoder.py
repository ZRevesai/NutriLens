"""
NutriLens Encoder Module

Implements the encoder pathway of the NutriLens architecture with:
- 5 sequential attention-guided convolutional layers
- Progressive feature expansion (32→64→128→256→512)
- Max pooling for spatial dimension reduction
- Skip connection outputs for decoder integration

References:
- Equation (1): E_i(x) = Pool(σ(BN(Conv(A(x)))))
- Section 3.2.1: Encoder-Decoder Structure
"""

import torch
import torch.nn as nn
from typing import List, Tuple, Dict
from nutrilens.models.attention import AttentionGuidedConv


class EncoderBlock(nn.Module):
    """
    Single encoder block with attention-guided convolution and pooling.

    Args:
        in_channels (int): Number of input channels
        out_channels (int): Number of output channels
        use_pooling (bool): Whether to apply max pooling
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        use_pooling: bool = True
    ):
        super(EncoderBlock, self).__init__()

        self.attention_conv = AttentionGuidedConv(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=3,
            stride=1,
            padding=1
        )

        self.use_pooling = use_pooling
        if use_pooling:
            self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass through encoder block.

        Args:
            x: Input tensor (B, C, H, W)

        Returns:
            Tuple of (output after pooling, output before pooling, attention map)
        """
        # Apply attention-guided convolution
        conv_out, attention_map = self.attention_conv(x)

        # Apply pooling if specified
        if self.use_pooling:
            pooled_out = self.pool(conv_out)
        else:
            pooled_out = conv_out

        # Return both pooled (for next layer) and unpooled (for skip connection)
        return pooled_out, conv_out, attention_map


class NutriLensEncoder(nn.Module):
    """
    NutriLens encoder pathway with 5 progressive layers.

    The encoder progressively transforms multi-modal input through
    attention-guided convolutions with expanding feature channels:
    Input (832) → 32 → 64 → 128 → 256 → 512

    Args:
        input_channels (int): Number of input channels (default: 832 for multi-modal)
        base_channels (int): Base number of channels (default: 32)
    """

    def __init__(
        self,
        input_channels: int = 832,
        base_channels: int = 32
    ):
        super(NutriLensEncoder, self).__init__()

        self.input_channels = input_channels
        self.base_channels = base_channels

        # Define channel progression for 5 layers
        self.channel_progression = [
            base_channels,      # 32
            base_channels * 2,  # 64
            base_channels * 4,  # 128
            base_channels * 8,  # 256
            base_channels * 16  # 512
        ]

        # Build encoder blocks
        self.encoder_blocks = nn.ModuleList()

        # First block: input_channels → base_channels
        self.encoder_blocks.append(
            EncoderBlock(
                in_channels=input_channels,
                out_channels=self.channel_progression[0],
                use_pooling=True
            )
        )

        # Subsequent blocks: progressive channel expansion
        for i in range(1, 5):
            self.encoder_blocks.append(
                EncoderBlock(
                    in_channels=self.channel_progression[i-1],
                    out_channels=self.channel_progression[i],
                    use_pooling=True
                )
            )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor], List[torch.Tensor]]:
        """
        Forward pass through encoder.

        Args:
            x: Input tensor of shape (B, C, H, W) where C = 832

        Returns:
            Tuple of:
                - bottleneck: Final encoder output (B, 512, H/32, W/32)
                - skip_connections: List of features before pooling for skip connections
                - attention_maps: List of attention maps for interpretability
        """
        skip_connections = []
        attention_maps = []

        current = x

        # Process through encoder blocks
        for i, block in enumerate(self.encoder_blocks):
            current, skip_out, attention_map = block(current)

            # Store skip connection output and attention map
            skip_connections.append(skip_out)
            attention_maps.append(attention_map)

        # The final output is the bottleneck
        bottleneck = current

        return bottleneck, skip_connections, attention_maps

    def get_feature_dimensions(self, input_height: int, input_width: int) -> List[Tuple[int, int, int]]:
        """
        Calculate feature map dimensions at each encoder stage.

        Args:
            input_height: Input image height
            input_width: Input image width

        Returns:
            List of (channels, height, width) tuples for each stage
        """
        dimensions = []
        h, w = input_height, input_width

        for channels in self.channel_progression:
            h, w = h // 2, w // 2  # Each stage has pooling
            dimensions.append((channels, h, w))

        return dimensions


class EfficientEncoderBlock(nn.Module):
    """
    Efficient encoder block using depth-wise separable convolutions
    for resource-constrained environments.

    This implements the architecture shown in Figure 2 of the paper
    with inverted residuals and linear bottlenecks.

    Args:
        in_channels (int): Number of input channels
        out_channels (int): Number of output channels
        expansion_ratio (int): Channel expansion ratio (default: 6)
        stride (int): Stride for depth-wise convolution (default: 1)
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        expansion_ratio: int = 6,
        stride: int = 1
    ):
        super(EfficientEncoderBlock, self).__init__()

        hidden_dim = in_channels * expansion_ratio
        self.use_residual = (stride == 1 and in_channels == out_channels)

        layers = []

        # Expansion phase (1x1 convolution)
        if expansion_ratio != 1:
            layers.extend([
                nn.Conv2d(in_channels, hidden_dim, 1, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True)
            ])

        # Depth-wise convolution phase
        layers.extend([
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride=stride,
                     padding=1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True)
        ])

        # Projection phase (1x1 convolution, linear bottleneck)
        layers.extend([
            nn.Conv2d(hidden_dim, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels)
        ])

        self.conv = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with optional residual connection.

        Args:
            x: Input tensor

        Returns:
            Output tensor
        """
        if self.use_residual:
            return x + self.conv(x)
        else:
            return self.conv(x)
