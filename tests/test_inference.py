"""Tests for RELX inference pipeline."""

import torch
from PIL import Image
import pytest

from relx.architecture import RELXModel
from relx.motion import KenBurnsMotion, MotionDirection, SpeedCurve
from relx.inference import RELXInferencer


class TestRELXInferencer:
    """Test RELX inference interface."""

    @pytest.fixture
    def model(self):
        """Create a fresh model for each test."""
        return RELXModel()

    @pytest.fixture
    def inferencer(self, model):
        """Create an inferencer for each test."""
        device = "cuda" if torch.cuda.is_available() else "cpu"
        return RELXInferencer(model, device=device)

    @pytest.fixture
    def dummy_image(self):
        """Create a dummy PIL image."""
        return Image.new("RGB", (512, 512), color=(128, 128, 128))

    @pytest.fixture
    def dummy_motion(self):
        """Create a dummy motion."""
        return KenBurnsMotion(
            direction=MotionDirection.ZOOM_IN,
            zoom_ratio=1.5,
            duration_s=5.0,
            speed_curve=SpeedCurve.EASE_IN,
        )

    def test_inferencer_initialization(self, model):
        """Test that inferencer initializes without errors."""
        device = "cuda" if torch.cuda.is_available() else "cpu"
        inf = RELXInferencer(model, device=device)
        assert inf is not None
        assert inf.device == device

    def test_generate_returns_output(self, inferencer, dummy_image, dummy_motion):
        """Test that generate() returns a valid output."""
        output = inferencer.generate(dummy_image, dummy_motion)

        assert output.video_frames is not None
        assert output.motion is not None

    def test_generate_video_frames_shape(self, inferencer, dummy_image, dummy_motion):
        """Test that output frames have correct shape [T, 3, H, W]."""
        output = inferencer.generate(dummy_image, dummy_motion)

        T, C, H, W = output.video_frames.shape
        assert T == 8  # 8 frames
        assert C == 3  # RGB
        assert H == 512
        assert W == 512

    def test_batch_generate(self, inferencer, dummy_image, dummy_motion):
        """Test batch generation with multiple images and motions."""
        images = [dummy_image, dummy_image]
        motions = [dummy_motion, dummy_motion]

        outputs = inferencer.generate_batch(images, motions)

        assert len(outputs) == 2
        assert all(o.video_frames is not None for o in outputs)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    def test_benchmark(self, inferencer, dummy_image, dummy_motion):
        """Test latency benchmarking."""
        results = inferencer.benchmark(dummy_image, dummy_motion, num_runs=5)

        assert "mean_ms" in results
        assert "median_ms" in results
        assert "p95_ms" in results
        assert results["mean_ms"] > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])