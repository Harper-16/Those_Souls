"""Lenia: a continuous cellular automaton living alongside the cell grid.

The field is a coarse toroidal grid of biomolecule-like density in ``[0, 1]``.
Each step convolves the field with a smooth ring kernel and applies a
Gaussian growth mapping around ``LENIA_MU``.  In the unified world this layer
acts as photosynthetic microbial mist: it exchanges gases with the chemistry
fields, consumes a trickle of nutrients, and can be grazed by herbivores.
"""

from __future__ import annotations

import math

import numpy as np

from config import (
    LENIA_CO2_UPTAKE_RATE,
    LENIA_GRAZE_AMOUNT,
    LENIA_GRAZE_ENERGY,
    LENIA_GRAZE_THRESHOLD,
    LENIA_HEIGHT,
    LENIA_KERNEL_CENTER,
    LENIA_KERNEL_RADIUS,
    LENIA_KERNEL_WIDTH,
    LENIA_MU,
    LENIA_NUTRIENT_USE_RATE,
    LENIA_RATE,
    LENIA_RESOURCE_GAIN,
    LENIA_SCALE,
    LENIA_SEED_BLOBS,
    LENIA_SIGMA,
    LENIA_WIDTH,
)


class LeniaField:
    """A toroidal Lenia field with mild nutrient coupling."""

    def __init__(
        self,
        width: int = LENIA_WIDTH,
        height: int = LENIA_HEIGHT,
        seed: int | None = None,
        scale: int = LENIA_SCALE,
        blobs: int = LENIA_SEED_BLOBS,
    ) -> None:
        if width < 4 or height < 4:
            raise ValueError("the Lenia field must be at least 4 by 4")
        if scale < 1:
            raise ValueError("scale must be at least 1")
        self.width = width
        self.height = height
        self.scale = scale
        self._rng = np.random.default_rng(seed)
        self._kernel = self._build_kernel()
        self._kernel_fft = self._prepare_kernel_fft()
        self.field = self._build_viable_field(seed, blobs).astype(np.float32)
        shape = self.field.shape
        self._values = np.empty(shape, dtype=np.float32)
        self._spectrum = np.empty(
            (shape[0], shape[1] // 2 + 1), dtype=np.complex64
        )
        self._kernel_fft32 = self._kernel_fft.astype(np.complex64)
        self._potential = np.empty(shape, dtype=np.float32)
        self._growth = np.empty(shape, dtype=np.float32)
        self._resource_factor = np.empty(shape, dtype=np.float32)

    def _build_viable_field(self, seed: int | None, blobs: int) -> np.ndarray:
        """Seed the field, retrying deterministically until it is self-sustaining.

        Lenia's growth window is narrow: some random initial scatterings decay
        to zero within a second while others ignite into persistent colonies.
        A cheap 36-step trial on a copy rejects the dying layouts so every
        world seed starts with a living microbial mist.
        """
        if seed is None:
            base = int(np.random.default_rng().integers(0, 2**62))
        else:
            base = int(seed)
        candidate = None
        for attempt in range(32):
            attempt_seed = (base + attempt * 0x9E3779B1) % (2**62)
            self._rng = np.random.default_rng(attempt_seed)
            candidate = self._seed_field(blobs)
            if self._trial_viable(candidate):
                break
        if candidate is None:
            self._rng = np.random.default_rng(base % (2**62))
            candidate = self._seed_field(blobs)
        return np.clip(candidate, 0.0, 1.0).astype(np.float32)

    def _trial_viable(self, field: np.ndarray) -> bool:
        values = field.astype(np.float64, copy=True)
        scale = 1.0 / 30.0 * LENIA_RATE
        for step in range(120):
            potential = np.fft.irfft2(
                np.fft.rfft2(values) * self._kernel_fft, s=values.shape
            )
            growth = 2.0 * np.exp(-((potential - LENIA_MU) / LENIA_SIGMA) ** 2) - 1.0
            values = np.clip(values + scale * growth, 0.0, 1.0)
            if step >= 10 and float(values.mean()) < 0.0006:
                return False
        return float(values.mean()) > 0.012

    # ------------------------------------------------------------------ setup
    @staticmethod
    def _build_kernel(radius: int = LENIA_KERNEL_RADIUS) -> np.ndarray:
        """Return a normalized ring kernel centered at (0, 0) for FFT use."""
        size = radius * 2 + 1
        centre = radius
        kernel = np.zeros((size, size), dtype=np.float64)
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                # Shortest toroidal distance is not needed for the tiny kernel,
                # but the wrapped layout keeps the convolution periodic.
                distance = math.hypot(dx, dy)
                ring = (
                    (distance - LENIA_KERNEL_CENTER) / LENIA_KERNEL_WIDTH
                ) ** 2
                kernel[(dy + centre) % size, (dx + centre) % size] = math.exp(-ring)
        total = float(kernel.sum())
        if total > 0:
            kernel /= total
        return kernel

    def _prepare_kernel_fft(self) -> np.ndarray:
        """Align the kernel centre with the origin and cache its 2-D FFT."""
        centre = self._kernel.shape[0] // 2
        aligned = np.roll(self._kernel, (-centre, -centre), axis=(0, 1))
        padded = np.zeros((self.height, self.width), dtype=np.float64)
        kh = min(self.height, aligned.shape[0])
        kw = min(self.width, aligned.shape[1])
        padded[:kh, :kw] = aligned[:kh, :kw]
        return np.fft.rfft2(padded)

    def _seed_field(self, blobs: int) -> np.ndarray:
        """Scatter smooth, slightly asymmetric colonies into the field."""
        field = np.zeros((self.height, self.width), dtype=np.float64)
        ys, xs = np.indices(field.shape)
        for _ in range(max(0, blobs)):
            cx = self._rng.uniform(0, self.width)
            cy = self._rng.uniform(0, self.height)
            radius = self._rng.uniform(1.8, 4.6)
            stretch = self._rng.uniform(0.75, 1.35)
            angle = self._rng.uniform(0, math.tau)
            dx = ((xs - cx + self.width / 2) % self.width) - self.width / 2
            dy = ((ys - cy + self.height / 2) % self.height) - self.height / 2
            cos_a, sin_a = math.cos(angle), math.sin(angle)
            rx = dx * cos_a + dy * sin_a
            ry = (-dx * sin_a + dy * cos_a) / stretch
            dist = np.sqrt(rx * rx + ry * ry)
            # A bright core with a partial ring makes richer growth fronts.
            core = np.exp(-((dist - radius) / (radius * 0.55)) ** 2)
            phase = np.arctan2(ry, rx)
            spokes = 0.65 + 0.35 * np.cos(3 * phase + self._rng.uniform(0, math.tau))
            field += core * spokes * self._rng.uniform(0.35, 0.7)
        # A whisper of noise breaks perfect symmetry without filling the map.
        field += self._rng.uniform(0.0, 0.015, size=field.shape)
        return np.clip(field, 0.0, 1.0)

    # ---------------------------------------------------------------- dynamics
    def _convolve(self, values: np.ndarray) -> np.ndarray:
        """Periodic convolution with the precomputed kernel via FFT."""
        return np.fft.irfft2(
            np.fft.rfft2(values) * self._kernel_fft, s=values.shape
        )

    def advance(self, dt: float, resource: np.ndarray | None = None) -> float:
        """Advance the Lenia field by ``dt`` seconds and return mean biomass."""
        if dt <= 0:
            return float(self.field.mean())
        resource_factor = None
        if resource is not None:
            resource = np.asarray(resource, dtype=np.float32)
            if resource.shape != self.field.shape:
                raise ValueError("resource map must match the Lenia field")
            resource_factor = self._resource_factor
            np.multiply(resource, np.float32(LENIA_RESOURCE_GAIN), out=resource_factor)
            np.clip(resource_factor, np.float32(0.12), np.float32(1.0), out=resource_factor)
        values = self._values
        spectrum = self._spectrum
        potential = self._potential
        growth = self._growth
        np.copyto(values, self.field)
        np.fft.rfft2(values, out=spectrum)
        np.multiply(spectrum, self._kernel_fft32, out=spectrum)
        np.fft.irfft2(spectrum, s=values.shape, out=potential)
        np.subtract(potential, np.float32(LENIA_MU), out=growth)
        np.divide(growth, np.float32(LENIA_SIGMA), out=growth)
        np.square(growth, out=growth)
        np.negative(growth, out=growth)
        np.exp(growth, out=growth)
        np.multiply(growth, np.float32(2.0), out=growth)
        np.subtract(growth, np.float32(1.0), out=growth)
        np.multiply(growth, np.float32(dt * LENIA_RATE), out=growth)
        if resource_factor is not None:
            np.multiply(growth, resource_factor, out=growth)
        np.add(values, growth, out=values)
        np.clip(values, np.float32(0.0), np.float32(1.0), out=values)
        self.field, self._values = values, self.field
        return float(self.field.mean())

    # ------------------------------------------------------------- interactions
    def consume_resources(self, resource: np.ndarray, dt: float) -> np.ndarray:
        """Return nutrients consumed by the microbial layer in ``dt``."""
        if dt <= 0:
            return np.zeros_like(self.field, dtype=np.float32)
        used = np.minimum(
            np.asarray(resource, dtype=np.float32),
            self.field * LENIA_NUTRIENT_USE_RATE * dt,
        )
        return used.astype(np.float32)

    def gas_exchange(
        self, carbon_dioxide: np.ndarray, daylight: float, dt: float
    ) -> np.ndarray:
        """Compute CO2 uptake (and matching O2 output) for the Lenia layer."""
        if dt <= 0 or daylight <= 0:
            return np.zeros_like(self.field, dtype=np.float32)
        demand = self.field * (LENIA_CO2_UPTAKE_RATE * daylight * dt)
        return np.minimum(
            np.asarray(carbon_dioxide, dtype=np.float32), demand
        ).astype(np.float32)

    def density_at(self, world_x: int, world_y: int) -> float:
        """Sample the Lenia density under a logical world coordinate."""
        lx = min(self.width - 1, max(0, world_x // self.scale))
        ly = min(self.height - 1, max(0, world_y // self.scale))
        return float(self.field[ly, lx])

    def graze(self, world_x: int, world_y: int, amount: float = LENIA_GRAZE_AMOUNT) -> float:
        """Let a herbivore crop Lenia at a world coordinate; return energy."""
        lx = min(self.width - 1, max(0, world_x // self.scale))
        ly = min(self.height - 1, max(0, world_y // self.scale))
        density = float(self.field[ly, lx])
        if density <= LENIA_GRAZE_THRESHOLD:
            return 0.0
        eaten = min(density, max(0.0, amount))
        self.field[ly, lx] = np.float32(density - eaten)
        return eaten * LENIA_GRAZE_ENERGY

    def clear_around_world_cell(self, world_x: int, world_y: int, radius: int = 1) -> None:
        """Clear a small patch; used to keep newborn organisms out of dense mist."""
        lx = min(self.width - 1, max(0, world_x // self.scale))
        ly = min(self.height - 1, max(0, world_y // self.scale))
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                x = (lx + dx) % self.width
                y = (ly + dy) % self.height
                self.field[y, x] = 0.0

    def upsample(self, height: int, width: int) -> np.ndarray:
        """Nearest-neighbour expansion to the logical world grid."""
        expanded = np.repeat(
            np.repeat(self.field, self.scale, axis=0), self.scale, axis=1
        )
        expanded = expanded[:height, :width]
        if expanded.shape != (height, width):
            padded = np.zeros((height, width), dtype=np.float32)
            padded[: expanded.shape[0], : expanded.shape[1]] = expanded
            return padded
        return expanded

    # -------------------------------------------------------------------- stats
    @property
    def mean_density(self) -> float:
        return float(self.field.mean())

    @property
    def active_cells(self) -> int:
        return int(np.count_nonzero(self.field > 0.12))

    def stats(self) -> dict[str, float | int]:
        return {
            "mean_density": self.mean_density,
            "active_cells": self.active_cells,
            "coverage": float(np.count_nonzero(self.field > 0.12))
            / float(self.field.size),
        }
