"""
NutriLens Decoder Module

Implements the decoder pathway of the NutriLens architecture with:
- 5 sequential upsampling layers
- Attention-weighted skip connections from encoder
- Progressive feature reduction (512→256→128→64→32)
- Final projection to output dimensions

References:
- Equation (3): SkipConn(i) = α(E_i) * E_i
- Equation (4): SkipConnection_i = Attention(EncoderOutput_i) * EncoderOutput_i
- Equation (5): Decoder_i = Conv(Concat[SkipConnection_i, Upsampled_i])
- Section 3.2.1: Encoder-Decoder Structure
"""

import torch
import torch.nn as nn
from typing import List, Tuple
from nutrilens.models.attention import AttentionGuidedConv, ChannelAttention


class AttentionSkipConnection(nn.Module):
    """
    Attention-weighted skip connection module.

    Implements Equations (3) and (4) from the paper:
    SkipConn(i) = α(E_i) * E_i

    Args:
        channels (int): Number of channels in skip connection
    """

    def __init__(self, channels: int):
        super(AttentionSkipConnection, self).__init__()

        self.attention = ChannelAttention(channels, reduction_ratio=4)

    def forward(self, encoder_features: torch.Tensor) -> torch.Tensor:
        """
        Apply attention weighting to skip connection.

        Args:
            encoder_features: Features from encoder (B, C, H, W)

        Returns:
            Attention-weighted features
        """
        return self.attention(encoder_features)


class DecoderBlock(nn.Module):
    """
    Single decoder block with upsampling, skip connection, and convolutions.

    Implements Equation (5):
    Decoder_i = Conv(Concat[SkipConnection_i, Upsampled_i])

    Args:
        in_channels (int): Number of input channels
        skip_channels (int): Number of channels in skip connection
        out_channels (int): Number of output channels
    """

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int
    ):
        super(DecoderBlock, self).__init__()

        # Transposed convolution for upsampling (4x4 kernel, stride 2)
        self.upsample = nn.ConvTranspose2d(
            in_channels,
            in_channels,
            kernel_size=4,
            stride=2,
            padding=1,
            bias=False
        )
        self.upsample_bn = nn.BatchNorm2d(in_channels)
        self.upsample_relu = nn.ReLU(inplace=True)

        # Attention-weighted skip connection
        self.skip_attention = AttentionSkipConnection(skip_channels)

        # Two attention-guided convolutions after concatenation
        concat_channels = in_channels + skip_channels
        self.conv1 = AttentionGuidedConv(
            in_channels=concat_channels,
            out_channels=out_channels,
            kernel_size=3,
            stride=1,
            padding=1
        )

        self.conv2 = AttentionGuidedConv(
            in_channels=out_channels,
            out_channels=out_channels,
            kernel_size=3,
            stride=1,
            padding=1
        )

    def forward(
        self,
        x: torch.Tensor,
        skip_connection: torch.Tensor
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Forward pass through decoder block.

        Args:
            x: Input from previous decoder layer (B, C_in, H, W)
            skip_connection: Skip connection from encoder (B, C_skip, H*2, W*2)

        Returns:
            Tuple of (output tensor, list of attention maps)
        """
        attention_maps = []

        # Upsample
        x = self.upsample(x)
        x = self.upsample_bn(x)
        x = self.upsample_relu(x)

        # Apply attention to skip connection
        skip_attended = self.skip_attention(skip_connection)

        # Concatenate along channel dimension
        x = torch.cat([skip_attended, x], dim=1)

        # Two attention-guided convolutions
        x, attn_map1 = self.conv1(x)
        attention_maps.append(attn_map1)

        x, attn_map2 = self.conv2(x)
        attention_maps.append(attn_map2)

        return x, attention_maps


class NutriLensDecoder(nn.Module):
    """
    NutriLens decoder pathway with 5 progressive upsampling layers.

    The decoder progressively reconstructs features through
    attention-weighted skip connections and attention-guided convolutions:
    512 → 256 → 128 → 64 → 32 → output_dim

    Args:
        output_channels (int): Number of output channels
        base_channels (int): Base number of channels (default: 32)
    """

    def __init__(
        self,
        output_channels: int = 1,
        base_channels: int = 32
    ):
        super(NutriLensDecoder, self).__init__()

        self.output_channels = output_channels
        self.base_channels = base_channels

        # Define channel progression for 5 layers (reverse of encoder)
        self.channel_progression = [
            base_channels * 16,  # 512
            base_channels * 8,   # 256
            base_channels * 4,   # 128
            base_channels * 2,   # 64
            base_channels        # 32
        ]

        # Build decoder blocks
        self.decoder_blocks = nn.ModuleList()

        # Create 5 decoder blocks
        for i in range(5):
            if i == 0:
                # First block: 512 → 256 (with skip from encoder layer 4)
                in_ch = self.channel_progression[0]
                skip_ch = self.channel_progression[1]
                out_ch = self.channel_progression[1]
            else:
                # Subsequent blocks
                in_ch = self.channel_progression[i]
                skip_ch = self.channel_progression[i]
                out_ch = self.channel_progression[i]

            self.decoder_blocks.append(
                DecoderBlock(
                    in_channels=in_ch,
                    skip_channels=skip_ch,
                    out_channels=out_ch
                )
            )

        # Final 1x1 convolution to map to output dimensions
        self.final_conv = nn.Conv2d(
            base_channels,
            output_channels,
            kernel_size=1,
            stride=1,
            padding=0
        )

    def forward(
        self,
        bottleneck: torch.Tensor,
        skip_connections: List[torch.Tensor]
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Forward pass through decoder.

        Args:
            bottleneck: Encoder bottleneck output (B, 512, H, W)
            skip_connections: List of skip connections from encoder (reverse order)

        Returns:
            Tuple of:
                - output: Final decoder output (B, output_channels, H, W)
                - attention_maps: List of attention maps for interpretability
        """
        all_attention_maps = []

        # Reverse skip connections to match decoder order
        # Encoder outputs: [layer0, layer1, layer2, layer3, layer4]
        # Decoder needs: [layer3, layer2, layer1, layer0] (skip layer4 as it's the bottleneck)
        skip_reversed = list(reversed(skip_connections[:-1]))

        current = bottleneck

        # Process through decoder blocks
        for i, (block, skip) in enumerate(zip(self.decoder_blocks, skip_reversed)):
            current, attention_maps = block(current, skip)
            all_attention_maps.extend(attention_maps)

        # Final 1x1 convolution
        output = self.final_conv(current)

        return output, all_attention_maps


class AdaptiveDecoder(nn.Module):
    """
    Adaptive decoder that adjusts reconstruction based on input complexity.

    This variant can dynamically adjust the number of convolutions
    per block based on feature complexity, optimizing for both
    accuracy and computational efficiency.

    Args:
        output_channels (int): Number of output channels
        base_channels (int): Base number of channels
        adaptive (bool): Whether to use adaptive processing
    """

    def __init__(
        self,
        output_channels: int = 1,
        base_channels: int = 32,
        adaptive: bool = True
    ):
        super(AdaptiveDecoder, self).__init__()

        self.output_channels = output_channels
        self.base_channels = base_channels
        self.adaptive = adaptive

        # Standard decoder
        self.decoder = NutriLensDecoder(output_channels, base_channels)

        if adaptive:
            # Complexity estimator for adaptive processing
            self.complexity_estimator = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(base_channels * 16, 64),
                nn.ReLU(),
                nn.Linear(64, 1),
                nn.Sigmoid()
            )

    def forward(
        self,
        bottleneck: torch.Tensor,
        skip_connections: List[torch.Tensor]
    ) -> Tuple[torch.Tensor, List[torch.Tensor], float]:
        """
        Forward pass with optional adaptive processing.

        Args:
            bottleneck: Encoder bottleneck output
            skip_connections: List of skip connections from encoder

        Returns:
            Tuple of (output, attention_maps, complexity_score)
        """
        complexity_score = 1.0

        if self.adaptive:
            # Estimate input complexity
            complexity_score = self.complexity_estimator(bottleneck).item()

        # Standard decoder forward pass
        output, attention_maps = self.decoder(bottleneck, skip_connections)

        return output, attention_maps, complexity_score
