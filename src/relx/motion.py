"""Ken Burns motion vector definitions and parameter samplers."""

from dataclasses import dataclass
from enum import Enum
from typing import Optional
import random


class MotionDirection(str, Enum):
    ZOOM_IN = "zoom_in"
    ZOOM_OUT = "zoom_out"
    PAN_LEFT = "pan_left"
    PAN_RIGHT = "pan_right"
    TILT_UP = "tilt_up"
    TILT_DOWN = "tilt_down"
    DOLLY_FORWARD = "dolly_forward"
    DOLLY_BACK = "dolly_back"


class SpeedCurve(str, Enum):
    LINEAR = "linear"
    EASE_IN = "ease_in"
    EASE_OUT = "ease_out"
    EASE_IN_OUT = "ease_in_out"


@dataclass
class KenBurnsMotion:
    direction: MotionDirection
    zoom_ratio: float  # 1.0 to 1.8
    duration_s: float  # 3.0 to 8.0
    speed_curve: SpeedCurve
    fps: int = 24

    @property
    def total_frames(self) -> int:
        return int(self.duration_s * self.fps)


def sample_random_motion(
    direction: Optional[MotionDirection] = None,
    zoom_min: float = 1.0,
    zoom_max: float = 1.8,
    duration_min: float = 3.0,
    duration_max: float = 8.0,
) -> KenBurnsMotion:
    """Generate a random Ken Burns motion vector."""
    return KenBurnsMotion(
        direction=direction or random.choice(list(MotionDirection)),
        zoom_ratio=random.uniform(zoom_min, zoom_max),
        duration_s=random.uniform(duration_min, duration_max),
        speed_curve=random.choice(list(SpeedCurve)),
        fps=24,
    )


def motion_to_vector(motion: KenBurnsMotion) -> list[float]:
    """
    Encode a KenBurnsMotion into a flat feature vector for the temporal engine.

    Vector layout (12 dims):
    - [0]: zoom_ratio (normalized 1.0–1.8 → 0.0–1.0)
    - [1]: duration_s (normalized 3.0–8.0 → 0.0–1.0)
    - [2:10]: one-hot direction (8 dims)
    - [10]: speed_curve_ease_in
    - [11]: speed_curve_ease_out
    (linear and ease_in_out encoded as absence of both flags)
    """
    zoom_norm = (motion.zoom_ratio - 1.0) / 0.8  # 0.0–1.0
    duration_norm = (motion.duration_s - 3.0) / 5.0  # 0.0–1.0

    direction_one_hot = [0.0] * 8
    dir_idx = list(MotionDirection).index(motion.direction)
    direction_one_hot[dir_idx] = 1.0

    ease_in = 1.0 if motion.speed_curve == SpeedCurve.EASE_IN else 0.0
    ease_out = 1.0 if motion.speed_curve == SpeedCurve.EASE_OUT else 0.0

    return [zoom_norm, duration_norm] + direction_one_hot + [ease_in, ease_out]


def vector_to_motion(vec: list[float]) -> KenBurnsMotion:
    """Decode a feature vector back into a KenBurnsMotion."""
    zoom_ratio = vec[0] * 0.8 + 1.0
    duration_s = vec[1] * 5.0 + 3.0

    dir_one_hot = vec[2:10]
    direction = MotionDirection(list(MotionDirection)[dir_one_hot.index(1.0)])

    ease_in = vec[10] > 0.5
    ease_out = vec[11] > 0.5

    if ease_in and not ease_out:
        speed_curve = SpeedCurve.EASE_IN
    elif ease_out and not ease_in:
        speed_curve = SpeedCurve.EASE_OUT
    else:
        speed_curve = SpeedCurve.LINEAR

    return KenBurnsMotion(
        direction=direction,
        zoom_ratio=zoom_ratio,
        duration_s=duration_s,
        speed_curve=speed_curve,
        fps=24,
    )