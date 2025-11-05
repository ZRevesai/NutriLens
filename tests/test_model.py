"""
Unit Tests for NutriLens Model
"""

import pytest
import torch
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nutrilens.models.nutrilens import NutriLens, NutriLensLite
from nutrilens.models.attention import (
    ChannelAttention,
    SpatialAttention,
    CrossModalAttention,
    AttentionGuidedConv
)
from nutrilens.models.encoder import NutriLensEncoder
from nutrilens.models.decoder import NutriLensDecoder


class TestAttentionMechanisms:
    """Test attention mechanism modules."""

    def test_channel_attention(self):
        """Test channel attention."""
        attn = ChannelAttention(in_channels=64, reduction_ratio=4)
        x = torch.randn(2, 64, 28, 28)
        out = attn(x)

        assert out.shape == x.shape
        assert not torch.isnan(out).any()

    def test_spatial_attention(self):
        """Test spatial attention."""
        attn = SpatialAttention(kernel_size=7)
        x = torch.randn(2, 64, 28, 28)
        out = attn(x)

        assert out.shape == x.shape
        assert not torch.isnan(out).any()

    def test_cross_modal_attention(self):
        """Test cross-modal attention."""
        attn = CrossModalAttention(embed_dim=512, num_heads=8)
        query = torch.randn(2, 10, 512)
        key = torch.randn(2, 15, 512)
        value = torch.randn(2, 15, 512)

        out, weights = attn(query, key, value)

        assert out.shape == (2, 10, 512)
        assert weights.shape == (2, 8, 10, 15)
        assert not torch.isnan(out).any()

    def test_attention_guided_conv(self):
        """Test attention-guided convolution."""
        conv = AttentionGuidedConv(
            in_channels=64,
            out_channels=128,
            kernel_size=3,
            stride=1,
            padding=1
        )
        x = torch.randn(2, 64, 28, 28)
        out, attn_map = conv(x)

        assert out.shape == (2, 128, 28, 28)
        assert not torch.isnan(out).any()


class TestEncoderDecoder:
    """Test encoder and decoder modules."""

    def test_encoder(self):
        """Test encoder."""
        encoder = NutriLensEncoder(input_channels=832, base_channels=32)
        x = torch.randn(2, 832, 7, 7)

        bottleneck, skip_connections, attention_maps = encoder(x)

        assert bottleneck.shape[0] == 2
        assert bottleneck.shape[1] == 512  # Final channel count
        assert len(skip_connections) == 5
        assert len(attention_maps) == 5

    def test_decoder(self):
        """Test decoder."""
        decoder = NutriLensDecoder(output_channels=512, base_channels=32)

        # Create dummy bottleneck and skip connections
        bottleneck = torch.randn(2, 512, 1, 1)
        skip_connections = [
            torch.randn(2, 32, 7, 7),
            torch.randn(2, 64, 3, 3),
            torch.randn(2, 128, 1, 1),
            torch.randn(2, 256, 1, 1),
            torch.randn(2, 512, 1, 1)
        ]

        output, attention_maps = decoder(bottleneck, skip_connections)

        assert output.shape[0] == 2
        assert output.shape[1] == 512
        assert len(attention_maps) > 0


class TestNutriLensModel:
    """Test complete NutriLens model."""

    def test_forward_pass(self):
        """Test forward pass."""
        model = NutriLens(
            num_nutrients=10,
            num_deficiencies=5,
            image_size=224
        )
        model.eval()

        batch_size = 2
        images = torch.randn(batch_size, 3, 224, 224)
        input_ids = torch.randint(0, 1000, (batch_size, 128))
        attention_mask = torch.ones(batch_size, 128)
        demographic = torch.randn(batch_size, 20)

        with torch.no_grad():
            outputs = model(
                images=images,
                input_ids=input_ids,
                attention_mask=attention_mask,
                demographic=demographic,
                return_interpretability=False
            )

        assert 'nutrients' in outputs
        assert 'deficiencies' in outputs
        assert outputs['nutrients'].shape == (batch_size, 10)
        assert outputs['deficiencies'].shape == (batch_size, 5)
        assert not torch.isnan(outputs['nutrients']).any()
        assert not torch.isnan(outputs['deficiencies']).any()

    def test_forward_with_interpretability(self):
        """Test forward pass with interpretability."""
        model = NutriLens(
            num_nutrients=10,
            num_deficiencies=5,
            image_size=224
        )
        model.eval()

        batch_size = 1
        images = torch.randn(batch_size, 3, 224, 224)
        input_ids = torch.randint(0, 1000, (batch_size, 128))
        attention_mask = torch.ones(batch_size, 128)
        demographic = torch.randn(batch_size, 20)

        with torch.no_grad():
            outputs = model(
                images=images,
                input_ids=input_ids,
                attention_mask=attention_mask,
                demographic=demographic,
                return_interpretability=True
            )

        assert 'attention_maps' in outputs
        assert 'modality_importance' in outputs
        assert isinstance(outputs['attention_maps'], dict)
        assert isinstance(outputs['modality_importance'], dict)

    def test_lite_model(self):
        """Test lightweight model."""
        model = NutriLensLite(
            num_nutrients=10,
            num_deficiencies=5
        )
        model.eval()

        batch_size = 2
        images = torch.randn(batch_size, 3, 224, 224)
        input_ids = torch.randint(0, 1000, (batch_size, 128))
        attention_mask = torch.ones(batch_size, 128)
        demographic = torch.randn(batch_size, 20)

        with torch.no_grad():
            outputs = model(
                images=images,
                input_ids=input_ids,
                attention_mask=attention_mask,
                demographic=demographic
            )

        assert outputs['nutrients'].shape == (batch_size, 10)
        assert outputs['deficiencies'].shape == (batch_size, 5)

        # Check parameter count is smaller
        full_model = NutriLens()
        full_params = sum(p.numel() for p in full_model.parameters())
        lite_params = sum(p.numel() for p in model.parameters())
        assert lite_params < full_params


class TestOutputRanges:
    """Test output value ranges."""

    def test_deficiency_probabilities(self):
        """Test that deficiency outputs are in [0, 1]."""
        model = NutriLens()
        model.eval()

        images = torch.randn(1, 3, 224, 224)
        input_ids = torch.randint(0, 1000, (1, 128))
        attention_mask = torch.ones(1, 128)
        demographic = torch.randn(1, 20)

        with torch.no_grad():
            outputs = model(
                images=images,
                input_ids=input_ids,
                attention_mask=attention_mask,
                demographic=demographic,
                return_interpretability=False
            )

        deficiencies = outputs['deficiencies']
        assert (deficiencies >= 0).all()
        assert (deficiencies <= 1).all()


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
