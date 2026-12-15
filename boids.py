"""Boids: autonomous flocking agents with three local rules plus fear.

Each agent steers using only nearby flock-mates and nearby predators:
separation (avoid crowding), alignment (match neighbours' heading), and
cohesion (move toward the local centre).  In the unified world boids act as
pollinators: they carry seeds between plant patches and drop a trickle of
nutrients, while carnivorous organisms act as moving threats.
"""

from __future__ import annotations

import math

import numpy as np

from config import (
    BOID_ALIGNMENT_WEIGHT,
    BOID_COHESION_WEIGHT,
    BOID_COUNT,
    BOID_MAX_ACCEL,
    BOID_MAX_SPEED,
    BOID_MIN_SPEED,
    BOID_SEPARATION_RADIUS,
    BOID_SEPARATION_WEIGHT,
    BOID_THREAT_RADIUS,
    BOID_THREAT_WEIGHT,
    BOID_VISION_RADIUS,
    BOID_WANDER_STRENGTH,
)


class BoidFlock:
    def __init__(
        self,
        width: int,
        height: int,
        seed: int | None = None,
        count: int = BOID_COUNT,
    ) -> None:
        if width <= 0 or height <= 0:
            raise ValueError("world dimensions must be positive")
        if count < 1:
            raise ValueError("count must be at least 1")
        self.width = float(width)
        self.height = float(height)
        self.count = int(count)
        self._rng = np.random.default_rng(seed)
        self.positions = np.column_stack(
            (
                self._rng.uniform(0.0, self.width, self.count),
                self._rng.uniform(0.0, self.height, self.count),
            )
        ).astype(np.float32)
        angle = self._rng.uniform(0.0, math.tau, self.count)
        speed = self._rng.uniform(BOID_MIN_SPEED, BOID_MAX_SPEED, self.count)
        self.velocities = (
            np.column_stack((np.cos(angle), np.sin(angle))) * speed[:, None]
        ).astype(np.float32)
        self.last_threat_count = 0

    # ------------------------------------------------------------------ motion
    def advance(self, dt: float, threats: np.ndarray | list | None = None) -> None:
        """Advance the flock by ``dt`` seconds, avoiding optional threats."""
        if dt <= 0:
            return
        n = self.count
        width = np.float32(self.width)
        height = np.float32(self.height)
        positions = self.positions
        velocities = self.velocities

        # Pairwise wrapped displacement from boid i to boid j.
        dx = positions[None, :, 0] - positions[:, None, 0]
        dx -= width * np.round(dx / width)
        dy = positions[None, :, 1] - positions[:, None, 1]
        dy -= height * np.round(dy / height)
        distance_sq = dx * dx + dy * dy
        np.fill_diagonal(distance_sq, np.float32(1e12))
        distance = np.sqrt(distance_sq)

        vision_mask = (distance < BOID_VISION_RADIUS).astype(np.float32)
        neighbor_count = np.maximum(vision_mask.sum(axis=1, keepdims=True), 1.0)

        # Alignment: average neighbour velocity.
        average_velocity = (
            np.einsum("ij,jk->ik", vision_mask, velocities) / neighbor_count
        )
        align_desired = self._limit_vectors(average_velocity, BOID_MAX_SPEED)
        align_steer = align_desired - velocities

        # Cohesion: vector toward the wrapped centre of nearby neighbours.
        avg_dx = (dx * vision_mask).sum(axis=1) / neighbor_count[:, 0]
        avg_dy = (dy * vision_mask).sum(axis=1) / neighbor_count[:, 0]
        centre = np.column_stack((avg_dx, avg_dy))
        cohesion_desired = self._limit_vectors(centre, BOID_MAX_SPEED)
        cohesion_steer = cohesion_desired - velocities

        # Separation: push away from crowded neighbours, stronger when close.
        separation_mask = ((distance < BOID_SEPARATION_RADIUS) & (distance > 1e-4)).astype(np.float32)
        inverse = np.where(distance > 1e-4, 1.0 / distance, 0.0)
        weight = np.maximum(
            np.float32(0.0),
            np.float32(1.0) - distance / np.float32(BOID_SEPARATION_RADIUS),
        )
        away_x = (-dx * inverse * weight * separation_mask).sum(axis=1)
        away_y = (-dy * inverse * weight * separation_mask).sum(axis=1)
        away = np.column_stack((away_x, away_y))
        separation_desired = self._limit_vectors(away, BOID_MAX_SPEED)
        separation_steer = separation_desired - velocities

        # Predator avoidance from organism positions supplied by the world.
        threat_steer = np.zeros((n, 2), dtype=np.float32)
        self.last_threat_count = 0
        if threats is not None:
            threat_array = np.asarray(threats, dtype=np.float32)
            if threat_array.ndim == 1 and threat_array.size == 0:
                threat_array = threat_array.reshape(0, 2)
            if threat_array.ndim == 2 and threat_array.shape[1] >= 2 and threat_array.shape[0] > 0:
                threat_array = threat_array[:, :2]
                tdx = positions[:, None, 0] - threat_array[None, :, 0]
                tdx -= width * np.round(tdx / width)
                tdy = positions[:, None, 1] - threat_array[None, :, 1]
                tdy -= height * np.round(tdy / height)
                td2 = tdx * tdx + tdy * tdy
                near = td2 < np.float32(BOID_THREAT_RADIUS * BOID_THREAT_RADIUS)
                td = np.sqrt(np.maximum(td2, np.float32(1e-6)))
                influence = (
                    np.float32(1.0) - td / np.float32(BOID_THREAT_RADIUS)
                ) * near
                self.last_threat_count = int(np.count_nonzero(near))
                # Direction from threat to boid.
                fx = (tdx / td * influence).sum(axis=1)
                fy = (tdy / td * influence).sum(axis=1)
                flee = np.column_stack((fx, fy))
                flee_desired = self._limit_vectors(flee, BOID_MAX_SPEED)
                threat_steer = flee_desired - velocities

        wander = self._rng.normal(
            0.0, BOID_WANDER_STRENGTH, size=(n, 2)
        ).astype(np.float32)

        steering = (
            BOID_SEPARATION_WEIGHT * separation_steer
            + BOID_ALIGNMENT_WEIGHT * align_steer
            + BOID_COHESION_WEIGHT * cohesion_steer
            + BOID_THREAT_WEIGHT * threat_steer
            + wander
        )
        steering = self._limit_vectors(steering, BOID_MAX_ACCEL)
        new_velocities = velocities + steering * np.float32(dt)
        speeds = np.hypot(new_velocities[:, 0], new_velocities[:, 1])
        # Respect minimum and maximum cruise speeds.
        too_slow = speeds < BOID_MIN_SPEED
        too_fast = speeds > BOID_MAX_SPEED
        safe = np.maximum(speeds, np.float32(1e-6))
        scale = np.ones(n, dtype=np.float32)
        scale = np.where(too_slow, np.float32(BOID_MIN_SPEED) / safe, scale)
        scale = np.where(too_fast, np.float32(BOID_MAX_SPEED) / safe, scale)
        new_velocities *= scale[:, None]
        self.velocities = new_velocities
        self.positions[:, 0] = (positions[:, 0] + new_velocities[:, 0] * np.float32(dt)) % width
        self.positions[:, 1] = (positions[:, 1] + new_velocities[:, 1] * np.float32(dt)) % height

    @staticmethod
    def _limit_vectors(vectors: np.ndarray, maximum: float) -> np.ndarray:
        lengths = np.hypot(vectors[:, 0], vectors[:, 1])
        too_long = lengths > maximum
        result = vectors.astype(np.float32, copy=True)
        if np.any(too_long):
            result[too_long] *= (maximum / lengths[too_long])[:, None]
        return result

    # ------------------------------------------------------------------- stats
    @property
    def order_parameter(self) -> float:
        """Polarisation: 1 means every boid flies the same way, 0 is chaos."""
        speeds = np.hypot(self.velocities[:, 0], self.velocities[:, 1])
        valid = speeds > 1e-6
        if not np.any(valid):
            return 0.0
        unit = self.velocities[valid] / speeds[valid, None]
        return float(np.hypot(unit[:, 0].mean(), unit[:, 1].mean()))

    @property
    def mean_speed(self) -> float:
        return float(np.mean(np.hypot(self.velocities[:, 0], self.velocities[:, 1])))

    def stats(self) -> dict[str, float | int]:
        return {
            "population": self.count,
            "order_parameter": self.order_parameter,
            "mean_speed": self.mean_speed,
            "threatened": self.last_threat_count,
        }
