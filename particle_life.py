"""Particle Life: species-driven attraction and repulsion on a torus.

Particles feel an asymmetric interaction matrix: particle species ``i`` is
attracted to or repelled by species ``j`` according to ``matrix[i, j]``.  The
short-range repulsive core prevents collapse, producing orbiting clusters,
membranes, and travelling swarms.  In the unified world the particle field
slowly weathers into bioavailable soil nutrients where particles gather.
"""

from __future__ import annotations

import colorsys
import math

import numpy as np

from config import (
    PARTICLE_BETA,
    PARTICLE_COUNT,
    PARTICLE_FORCE_SCALE,
    PARTICLE_FRICTION_HALF_LIFE,
    PARTICLE_MAX_SPEED,
    PARTICLE_NUTRIENT_RATE,
    PARTICLE_RADIUS,
    PARTICLE_SPECIES,
    PARTICLE_SUBSTEPS,
)


def _wrap_delta(delta: np.ndarray, extent: float) -> np.ndarray:
    """Shortest displacement on a torus of size ``extent``."""
    return delta - extent * np.round(delta / extent)


class ParticleSystem:
    def __init__(
        self,
        width: int,
        height: int,
        seed: int | None = None,
        count: int = PARTICLE_COUNT,
        species_count: int = PARTICLE_SPECIES,
        interaction_matrix: np.ndarray | list[list[float]] | None = None,
        r_max: float | None = None,
    ) -> None:
        if width <= 0 or height <= 0:
            raise ValueError("world dimensions must be positive")
        if count < 1:
            raise ValueError("count must be at least 1")
        if species_count < 1:
            raise ValueError("species_count must be at least 1")
        self.width = float(width)
        self.height = float(height)
        self.count = int(count)
        self.species_count = int(species_count)
        self.r_max = float(
            r_max if r_max is not None else min(PARTICLE_RADIUS, max(3.0, 0.24 * min(width, height)))
        )
        self.beta = float(PARTICLE_BETA)
        self._rng = np.random.default_rng(seed)

        if interaction_matrix is None:
            matrix = self._rng.uniform(-1.0, 1.0, size=(species_count, species_count))
            # A mild self-attraction creates recognisable species clusters while
            # leaving cross-species forces asymmetric and surprising.
            np.fill_diagonal(matrix, self._rng.uniform(0.15, 0.75, size=species_count))
            self.interaction_matrix = matrix.astype(np.float32)
        else:
            matrix = np.asarray(interaction_matrix, dtype=np.float32)
            if matrix.shape != (species_count, species_count):
                raise ValueError("interaction matrix must be species_count by species_count")
            self.interaction_matrix = matrix.copy()

        self.positions = np.column_stack(
            (
                self._rng.uniform(0.0, self.width, self.count),
                self._rng.uniform(0.0, self.height, self.count),
            )
        ).astype(np.float32)
        angle = self._rng.uniform(0.0, math.tau, self.count)
        speed = self._rng.uniform(0.0, 6.0, self.count)
        self.velocities = (
            np.column_stack((np.cos(angle), np.sin(angle))) * speed[:, None]
        ).astype(np.float32)
        self.species = self._rng.integers(0, species_count, size=self.count)
        # Guarantee every species gets at least one member in small populations.
        for index in range(min(species_count, self.count)):
            self.species[index] = index
        # Row i / column j affinity is looked up every step; cache it once.
        self._affinity = self.interaction_matrix[
            self.species[:, None], self.species[None, :]
        ]
        self.species_colors = self._build_palette()
        self.time = 0.0

    def _build_palette(self) -> np.ndarray:
        palette = []
        for index in range(self.species_count):
            hue = (index / max(1, self.species_count) + 0.03) % 1.0
            rgb = colorsys.hsv_to_rgb(hue, 0.78, 1.0)
            palette.append([int(channel * 255) for channel in rgb])
        return np.asarray(palette, dtype=np.uint8)

    @staticmethod
    def force_law(normalized_distance: np.ndarray | float, affinity) -> np.ndarray:
        """Radial force: repulsive core, then affinity-shaped shell."""
        r = np.asarray(normalized_distance, dtype=np.float64)
        a = np.asarray(affinity, dtype=np.float64)
        beta = PARTICLE_BETA
        core = r / beta - 1.0
        if beta < 1.0:
            shell = a * (1.0 - np.abs(2.0 * r - 1.0 - beta) / (1.0 - beta))
        else:
            shell = np.zeros_like(a)
        return np.where(r < beta, core, shell)

    def advance(self, dt: float) -> None:
        """Integrate particle motion for ``dt`` seconds."""
        if dt <= 0:
            return
        sub_dt = np.float32(dt / PARTICLE_SUBSTEPS)
        cutoff = np.float32(self.r_max * self.r_max)
        inv_r_max = np.float32(1.0 / self.r_max)
        inv_beta = np.float32(1.0 / self.beta)
        inv_shell = np.float32(1.0 / (1.0 - self.beta)) if self.beta < 1.0 else np.float32(0.0)
        beta = np.float32(self.beta)
        force_scale = np.float32(PARTICLE_FORCE_SCALE * self.r_max)
        width = np.float32(self.width)
        height = np.float32(self.height)
        friction = np.float32(0.5 ** (dt / PARTICLE_FRICTION_HALF_LIFE))
        max_speed = np.float32(PARTICLE_MAX_SPEED)
        for _ in range(PARTICLE_SUBSTEPS):
            dx = self.positions[None, :, 0] - self.positions[:, None, 0]
            dx -= width * np.round(dx / width)
            dy = self.positions[None, :, 1] - self.positions[:, None, 1]
            dy -= height * np.round(dy / height)
            distance_sq = dx * dx + dy * dy
            np.fill_diagonal(distance_sq, np.float32(1e12))
            mask = distance_sq < cutoff
            distance = np.sqrt(np.where(mask, distance_sq, np.float32(1.0)))
            normalized = distance * inv_r_max
            shell = self._affinity * (
                np.float32(1.0)
                - np.abs(np.float32(2.0) * normalized - np.float32(1.0) - beta) * inv_shell
            )
            radial = np.where(normalized < beta, normalized * inv_beta - 1.0, shell)
            scale = radial * mask / distance * force_scale
            ax = np.sum(scale * dx, axis=1)
            ay = np.sum(scale * dy, axis=1)
            self.velocities[:, 0] = self.velocities[:, 0] * friction + ax * sub_dt
            self.velocities[:, 1] = self.velocities[:, 1] * friction + ay * sub_dt
            speeds = np.hypot(self.velocities[:, 0], self.velocities[:, 1])
            too_fast = speeds > max_speed
            if np.any(too_fast):
                self.velocities[too_fast] *= (
                    max_speed / speeds[too_fast]
                )[:, None]
            self.positions += self.velocities * sub_dt
            self.positions[:, 0] %= width
            self.positions[:, 1] %= height
            self.time += float(sub_dt)

    def deposit_nutrients(
        self,
        nutrients: np.ndarray,
        rate: float = PARTICLE_NUTRIENT_RATE,
        dt: float = 1.0,
    ) -> float:
        """Weather tiny amounts of mineral dust into ``nutrients`` in place.

        Returns the total amount deposited.  The host grid's shape is used so
        this works with both logical worlds and small test grids.
        """
        if dt <= 0 or rate <= 0:
            return 0.0
        height, width = nutrients.shape
        xs = np.floor(self.positions[:, 0]).astype(np.intp) % width
        ys = np.floor(self.positions[:, 1]).astype(np.intp) % height
        amount = rate * dt
        np.add.at(nutrients, (ys, xs), amount)
        return float(amount * self.count)

    @property
    def mean_speed(self) -> float:
        return float(np.mean(np.hypot(self.velocities[:, 0], self.velocities[:, 1])))

    @property
    def kinetic_energy(self) -> float:
        return float(0.5 * np.sum(self.velocities * self.velocities))

    def stats(self) -> dict[str, float | int]:
        return {
            "population": self.count,
            "species": self.species_count,
            "mean_speed": self.mean_speed,
            "kinetic_energy": self.kinetic_energy,
        }
