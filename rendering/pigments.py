"""Shared pigment helpers for organism rendering and Forge previews.

Patterns are pure functions of the pattern name, angle around the organism
centre and normalised radial distance.  Keeping them here means the live world
renderer and the Forge designer preview always agree.
"""

from __future__ import annotations

import colorsys

import numpy as np

PATTERN_NAMES = ("solid", "banded", "spotted", "gradient")


def hsv_rgb(hue: float, saturation: float, value: float = 1.0) -> tuple[float, float, float]:
    return colorsys.hsv_to_rgb(hue % 1.0, max(0.0, min(1.0, saturation)), value)


def pattern_factor(
    pattern: str,
    angle,
    radius_fraction,
    phase: float = 0.0,
):
    """Return a multiplicative brightness factor for an organism pattern."""
    angle = np.asarray(angle, dtype=np.float32)
    radius = np.clip(np.asarray(radius_fraction, dtype=np.float32), 0.0, 1.4)
    if pattern == "banded":
        return np.where(np.cos(4.0 * angle + phase) > 0.0, 1.18, 0.62)
    if pattern == "spotted":
        spots = np.cos(5.0 * angle + phase) * np.cos(9.0 * radius + phase * 0.5)
        return np.where(spots > 0.25, 1.26, 0.66)
    if pattern == "gradient":
        return 0.58 + 0.64 * radius
    if isinstance(angle, np.ndarray):
        return np.ones_like(angle, dtype=np.float32)
    return 1.0


def preview_rgba(
    shape: str,
    arms: int,
    twist: float,
    hue: float,
    saturation: float,
    pattern: str,
    brain_seed: int,
    body_size: float = 5.0,
    resolution: int = 140,
) -> np.ndarray:
    """Procedurally draw a creature icon as an RGB array (resolution, resolution, 3)."""
    axis = np.linspace(-1.0, 1.0, resolution, dtype=np.float32)
    xs, ys = np.meshgrid(axis, axis)
    radius = np.hypot(xs, ys)
    angle = np.arctan2(ys, xs)
    phase = ((int(brain_seed) % 6283) / 1000.0)
    arms = int(max(2, min(6, arms)))
    twist = float(twist)
    size_scale = max(0.62, min(1.25, 0.82 + (float(body_size) - 5.0) * 0.065))

    if shape == "radial":
        boundary = 0.56 + 0.17 * np.cos(arms * angle + twist * 2.6 + phase)
        boundary = boundary + 0.05 * np.cos(2.0 * angle - phase * 1.4)
        inner = None
    elif shape == "branch":
        lobes = np.maximum(0.0, np.cos(arms * 0.5 * angle + twist * 2.2 + phase))
        boundary = 0.34 + 0.48 * lobes**1.4 + 0.06 * np.cos(3.0 * angle - phase)
        inner = None
    elif shape == "ring":
        boundary = 0.70 + 0.12 * np.cos(arms * angle + twist * 2.0 + phase)
        inner = 0.40 + 0.045 * np.cos(arms * angle - phase + twist)
    else:  # spiral
        boundary = 0.50 + 0.21 * np.cos(arms * angle + 3.4 * twist * radius * 2.0 + phase)
        boundary = boundary + 0.06 * np.sin(2.0 * angle + radius * 8.0 + phase)
        inner = None

    boundary = np.clip(boundary * size_scale, 0.16, 0.92)
    inside = radius <= boundary
    if inner is not None:
        inside &= radius >= inner * size_scale * 0.82
    halo = (radius <= boundary + 0.055) & (~inside)

    factor = pattern_factor(pattern, angle, radius / np.maximum(boundary, 0.15), phase * 1.7)
    cell_texture = 0.84 + 0.16 * np.cos(radius * 44.0 + phase * 3.0)
    red, green, blue = hsv_rgb(hue, saturation, 1.0)
    base = np.array([red, green, blue], dtype=np.float32) * 255.0

    background = np.array([8.0, 12.0, 20.0], dtype=np.float32)
    glow = background + base * 0.16
    rgb = np.broadcast_to(background, (resolution, resolution, 3)).astype(np.float32).copy()
    rgb[halo] = np.clip(glow, 0.0, 255.0)
    shade = (factor * cell_texture)[..., None]
    rgb[inside] = np.clip(base * shade, 0.0, 255.0)[inside]
    return rgb.astype(np.uint8)
