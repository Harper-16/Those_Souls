"""Common, dependency-free 2D math helpers."""

import math


def clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(maximum, value))


def wrap_angle(angle: float) -> float:
    return (angle + math.pi) % math.tau - math.pi


def to_local(dx: float, dy: float, heading: float) -> tuple[float, float]:
    """Convert a world-space direction into forward/sideways coordinates."""
    cosine = math.cos(heading)
    sine = math.sin(heading)
    return dx * cosine + dy * sine, -dx * sine + dy * cosine
