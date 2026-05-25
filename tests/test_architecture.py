"""Tests for RELX architecture."""

import torch
import pytest

from relx.architecture import RELXModel, count_parameters
from relx.motion import KenBurnsMotion, MotionDirection, SpeedCurve, motion_to_vector


class TestRELXModel:
    """Test RELX model architecture."""

    def test_model_initialization(self):
        """Test that RELX initializes without errors."""
        model = RELXModel()
        assert model is not None
        assert model.latent_dim == 768
        assert model.num_frames == 8

    def test_trainable_parameter_count(self):
        """Test that trainable params are ~80M (temporal engine only)."""
        model = RELXModel()
        counts = count_parameters(model)

        assert counts["trainable"] > 50_000_000  # At least 50M
        assert counts["trainable"] < 200_000_000  # At most 200M
        assert counts["frozen"] > counts["trainable"]  # Most params frozen

    def test_forward_pass(self):
        """Test that forward pass produces correct output shape."""
        model = RELXModel()
        model.eval()

        # Dummy input
        images = torch.randn(1, 3, 512, 512)
        motion = KenBurnsMotion(
            direction=MotionDirection.ZOOM_IN,
            zoom_ratio=1.5,
            duration_s=5.0,
            speed_curve=SpeedCurve.EASE_IN_OUT,
        )

        with torch.no_grad():
            output = model(images, motion)

        # Check output structure
        assert output.video_frames.shape[0] == 1  # batch
        assert output.video_frames.shape[1] == 8  # frames
        assert output.video_frames.shape[2] == 3  # channels

    def test_encoder_frozen(self):
        """Test that CLIP encoder is frozen (no gradients)."""
        model = RELXModel()
        model.train()

        for p in model.clip_encoder.parameters():
            assert not p.requires_grad


class TestMotionVector:
    """Test motion vector encoding/decoding."""

    def test_motion_to_vector(self):
        """Test that motion encodes to 12-dimensional vector."""
        motion = KenBurnsMotion(
            direction=MotionDirection.PAN_LEFT,
            zoom_ratio=1.3,
            duration_s=5.0,
            speed_curve=SpeedCurve.LINEAR,
        )

        vec = motion_to_vector(motion)
        assert len(vec) == 12

    def test_vector_roundtrip(self):
        """Test that vector decodes back to equivalent motion."""
        from relx.motion import vector_to_motion

        original = KenBurnsMotion(
            direction=MotionDirection.ZOOM_OUT,
            zoom_ratio=1.6,
            duration_s=7.0,
            speed_curve=SpeedCurve.EASE_OUT,
        )

        vec = motion_to_vector(original)
        decoded = vector_to_motion(vec)

        assert decoded.direction == original.direction
        assert abs(decoded.zoom_ratio - original.zoom_ratio) < 0.01
        assert abs(decoded.duration_s - original.duration_s) < 0.01


class TestTemporalEngine:
    """Test temporal motion engine."""

    def test_temporal_block_forward(self):
        """Test that temporal attention block processes frames."""
        from relx.temporal import TemporalMotionEngine

        engine = TemporalMotionEngine(
            latent_dim=768,
            motion_dim=12,
            num_temporal_blocks=3,
        )

        image_latent = torch.randn(2, 768)  # batch of 2
        motion_vector = torch.randn(2, 12)

        frame_latents = engine(image_latent, motion_vector)

        assert frame_latents.shape == (2, 8, 768)  # batch, frames, dim


if __name__ == "__main__":
    pytest.main([__file__, "-v"])