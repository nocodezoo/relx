"""Tests for Ken Burns motion module."""

import pytest
from relx.motion import (
    KenBurnsMotion,
    MotionDirection,
    SpeedCurve,
    sample_random_motion,
    motion_to_vector,
    vector_to_motion,
)


class TestKenBurnsMotion:
    """Test KenBurnsMotion dataclass."""

    def test_total_frames_calculation(self):
        """Test that total_frames = duration_s * fps."""
        motion = KenBurnsMotion(
            direction=MotionDirection.ZOOM_IN,
            zoom_ratio=1.5,
            duration_s=5.0,
            speed_curve=SpeedCurve.LINEAR,
            fps=24,
        )
        assert motion.total_frames == 120

    def test_all_directions_valid(self):
        """Test all 8 motion directions are valid."""
        for direction in MotionDirection:
            motion = KenBurnsMotion(
                direction=direction,
                zoom_ratio=1.0,
                duration_s=3.0,
                speed_curve=SpeedCurve.LINEAR,
            )
            assert motion.direction == direction

    def test_all_speed_curves_valid(self):
        """Test all 4 speed curves are valid."""
        for curve in SpeedCurve:
            motion = KenBurnsMotion(
                direction=MotionDirection.ZOOM_IN,
                zoom_ratio=1.0,
                duration_s=3.0,
                speed_curve=curve,
            )
            assert motion.speed_curve == curve


class TestMotionSampling:
    """Test random motion sampling."""

    def test_sample_random_motion(self):
        """Test random motion sampling."""
        motion = sample_random_motion()

        assert isinstance(motion, KenBurnsMotion)
        assert 1.0 <= motion.zoom_ratio <= 1.8
        assert 3.0 <= motion.duration_s <= 8.0

    def test_sample_with_direction_override(self):
        """Test sampling with forced direction."""
        motion = sample_random_motion(direction=MotionDirection.PAN_RIGHT)

        assert motion.direction == MotionDirection.PAN_RIGHT

    def test_sample_batch(self):
        """Test batch sampling."""
        motions = [sample_random_motion() for _ in range(100)]

        assert len(motions) == 100
        assert all(isinstance(m, KenBurnsMotion) for m in motions)


class TestVectorEncoding:
    """Test motion vector encoding/decoding."""

    def test_vector_length(self):
        """Test that vector has exactly 12 dimensions."""
        motion = KenBurnsMotion(
            direction=MotionDirection.TILT_UP,
            zoom_ratio=1.5,
            duration_s=6.0,
            speed_curve=SpeedCurve.EASE_IN,
        )
        vec = motion_to_vector(motion)
        assert len(vec) == 12

    def test_vector_normalization(self):
        """Test that zoom and duration are normalized to [0, 1]."""
        motion = KenBurnsMotion(
            direction=MotionDirection.ZOOM_IN,
            zoom_ratio=1.4,  # mid-range
            duration_s=5.5,  # mid-range
            speed_curve=SpeedCurve.LINEAR,
        )
        vec = motion_to_vector(motion)

        # First two elements are normalized
        assert 0.0 <= vec[0] <= 1.0  # zoom normalized
        assert 0.0 <= vec[1] <= 1.0  # duration normalized


if __name__ == "__main__":
    pytest.main([__file__, "-v"])