"""Tests for temporal motion engine."""

import torch
import pytest

from relx.temporal import (
    TemporalAttentionBlock,
    TemporalMotionEngine,
    TemporalCrossAttentionBlock,
    MotionConditionedTemporalEngine,
)


class TestTemporalAttentionBlock:
    """Test TemporalAttentionBlock."""

    def test_block_forward(self):
        """Test that block processes [B, T, D] input."""
        block = TemporalAttentionBlock(latent_dim=768, num_heads=8)

        x = torch.randn(2, 8, 768)  # [B, T, D]
        out = block(x)

        assert out.shape == x.shape

    def test_block_residual_connection(self):
        """Test that output is not identical to input (has residual effect)."""
        block = TemporalAttentionBlock(latent_dim=768, num_heads=8)

        x = torch.randn(2, 8, 768)
        out = block(x)

        # Output should differ from input (residual modifies it)
        assert not torch.allclose(x, out, atol=1e-3)


class TestTemporalMotionEngine:
    """Test TemporalMotionEngine."""

    def test_engine_forward(self):
        """Test engine takes image latent + motion vector → frame latents."""
        engine = TemporalMotionEngine(
            latent_dim=768,
            motion_dim=12,
            num_temporal_blocks=3,
        )

        image_latent = torch.randn(2, 768)  # [B, D]
        motion_vector = torch.randn(2, 12)  # [B, 12]

        frame_latents = engine(image_latent, motion_vector)

        assert frame_latents.shape == (2, 8, 768)  # [B, T, D]

    def test_engine_different_motions_produce_different_outputs(self):
        """Test that different motion vectors produce different frame latents."""
        engine = TemporalMotionEngine(latent_dim=768, motion_dim=12)

        image_latent = torch.randn(1, 768)
        motion1 = torch.randn(1, 12)
        motion2 = torch.randn(1, 12)

        out1 = engine(image_latent, motion1)
        out2 = engine(image_latent, motion2)

        assert not torch.allclose(out1, out2, atol=1e-3)


class TestMotionConditionedEngine:
    """Test motion-conditioned temporal engine."""

    def test_cross_attention_engine(self):
        """Test cross-attention style motion injection."""
        engine = MotionConditionedTemporalEngine(latent_dim=768, motion_dim=12)

        image_latent = torch.randn(2, 768)
        motion_vector = torch.randn(2, 12)

        out = engine(image_latent, motion_vector)

        assert out.shape == (2, 8, 768)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])