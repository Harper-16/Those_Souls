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
        n = self.count
        self._dx = np.empty((n, n), dtype=np.float32)
        self._dy = np.empty((n, n), dtype=np.float32)
        self._distance_sq = np.empty((n, n), dtype=np.float32)
        self._distance = np.empty((n, n), dtype=np.float32)
        self._vision = np.empty((n, n), dtype=np.float32)
        self._vision_bool = np.empty((n, n), dtype=np.bool_)
        self._neighbor_count = np.empty((n, 1), dtype=np.float32)
        self._avg = np.empty((n, 2), dtype=np.float32)
        self._avg_dx = np.empty(n, dtype=np.float32)
        self._avg_dy = np.empty(n, dtype=np.float32)
        self._centre = np.empty((n, 2), dtype=np.float32)
        self._separation = np.empty((n, n), dtype=np.float32)
        self._away = np.empty((n, 2), dtype=np.float32)
        self._tmp2d = np.empty((n, n), dtype=np.float32)
        self._tmp_vec = np.empty((n, 2), dtype=np.float32)
        self._align_desired = np.empty((n, 2), dtype=np.float32)
        self._align_steer = np.empty((n, 2), dtype=np.float32)
        self._cohesion_desired = np.empty((n, 2), dtype=np.float32)
        self._cohesion_steer = np.empty((n, 2), dtype=np.float32)
        self._separation_desired = np.empty((n, 2), dtype=np.float32)
        self._separation_steer = np.empty((n, 2), dtype=np.float32)
        self._threat_steer = np.zeros((n, 2), dtype=np.float32)
        self._steering = np.empty((n, 2), dtype=np.float32)
        self._lengths = np.empty(n, dtype=np.float32)
        self._speeds = np.empty(n, dtype=np.float32)
        self._safe = np.empty(n, dtype=np.float32)
        self._scale = np.empty(n, dtype=np.float32)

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
        dx = self._dx
        dy = self._dy
        distance_sq = self._distance_sq
        distance = self._distance
        tmp2d = self._tmp2d
        np.subtract(positions[None, :, 0], positions[:, None, 0], out=dx)
        np.divide(dx, width, out=tmp2d)
        np.round(tmp2d, out=tmp2d)
        np.multiply(tmp2d, width, out=tmp2d)
        np.subtract(dx, tmp2d, out=dx)
        np.subtract(positions[None, :, 1], positions[:, None, 1], out=dy)
        np.divide(dy, height, out=tmp2d)
        np.round(tmp2d, out=tmp2d)
        np.multiply(tmp2d, height, out=tmp2d)
        np.subtract(dy, tmp2d, out=dy)
        np.multiply(dx, dx, out=distance_sq)
        np.multiply(dy, dy, out=tmp2d)
        np.add(distance_sq, tmp2d, out=distance_sq)
        np.fill_diagonal(distance_sq, np.float32(1e12))
        np.sqrt(distance_sq, out=distance)

        vision = self._vision
        np.less(distance, np.float32(BOID_VISION_RADIUS), out=self._vision_bool)
        vision[:] = self._vision_bool
        neighbor_count = self._neighbor_count
        np.sum(vision, axis=1, keepdims=True, out=neighbor_count)
        np.maximum(neighbor_count, np.float32(1.0), out=neighbor_count)

        # Alignment: average neighbour velocity.
        average_velocity = self._avg
        np.dot(vision, velocities, out=average_velocity)
        np.divide(average_velocity, neighbor_count, out=average_velocity)
        align_steer = self._align_steer
        self._limit_into(average_velocity, BOID_MAX_SPEED, self._align_desired)
        np.subtract(self._align_desired, velocities, out=align_steer)

        # Cohesion: vector toward the wrapped centre of nearby neighbours.
        avg_dx = self._avg_dx
        avg_dy = self._avg_dy
        np.multiply(dx, vision, out=tmp2d)
        np.sum(tmp2d, axis=1, out=avg_dx)
        np.divide(avg_dx, neighbor_count[:, 0], out=avg_dx)
        np.multiply(dy, vision, out=tmp2d)
        np.sum(tmp2d, axis=1, out=avg_dy)
        np.divide(avg_dy, neighbor_count[:, 0], out=avg_dy)
        centre = self._centre
        centre[:, 0] = avg_dx
        centre[:, 1] = avg_dy
        cohesion_steer = self._cohesion_steer
        self._limit_into(centre, BOID_MAX_SPEED, self._cohesion_desired)
        np.subtract(self._cohesion_desired, velocities, out=cohesion_steer)

        # Separation: push away from crowded neighbours, stronger when close.
        separation = self._separation
        np.divide(np.float32(1.0), distance, out=separation)
        np.divide(
            distance, np.float32(BOID_SEPARATION_RADIUS), out=tmp2d
        )
        np.subtract(np.float32(1.0), tmp2d, out=tmp2d)
        np.maximum(tmp2d, np.float32(0.0), out=tmp2d)
        np.multiply(separation, tmp2d, out=separation)
        separation[distance <= np.float32(1e-4)] = 0.0
        separation[distance >= np.float32(BOID_SEPARATION_RADIUS)] = 0.0
        away = self._away
        np.multiply(dx, separation, out=tmp2d)
        np.sum(tmp2d, axis=1, out=away[:, 0])
        np.negative(away[:, 0], out=away[:, 0])
        np.multiply(dy, separation, out=tmp2d)
        np.sum(tmp2d, axis=1, out=away[:, 1])
        np.negative(away[:, 1], out=away[:, 1])
        separation_steer = self._separation_steer
        self._limit_into(away, BOID_MAX_SPEED, self._separation_desired)
        np.subtract(self._separation_desired, velocities, out=separation_steer)

        # Predator avoidance from organism positions supplied by the world.
        threat_steer = self._threat_steer
        threat_steer.fill(0.0)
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
                flee = self._tmp_vec
                flee[:, 0] = fx
                flee[:, 1] = fy
                self._limit_into(flee, BOID_MAX_SPEED, self._align_desired)
                np.subtract(self._align_desired, velocities, out=threat_steer)

        wander = self._rng.normal(
            0.0, BOID_WANDER_STRENGTH, size=(n, 2)
        ).astype(np.float32)

        steering = self._steering
        tmp_vec = self._tmp_vec
        np.multiply(
            separation_steer, np.float32(BOID_SEPARATION_WEIGHT), out=steering
        )
        np.multiply(
            align_steer, np.float32(BOID_ALIGNMENT_WEIGHT), out=tmp_vec
        )
        np.add(steering, tmp_vec, out=steering)
        np.multiply(
            cohesion_steer, np.float32(BOID_COHESION_WEIGHT), out=tmp_vec
        )
        np.add(steering, tmp_vec, out=steering)
        np.multiply(
            threat_steer, np.float32(BOID_THREAT_WEIGHT), out=tmp_vec
        )
        np.add(steering, tmp_vec, out=steering)
        np.add(steering, wander, out=steering)
        self._limit_into(steering, BOID_MAX_ACCEL, steering)
        np.multiply(steering, np.float32(dt), out=steering)
        np.add(velocities, steering, out=velocities)
        speeds = self._speeds
        np.hypot(velocities[:, 0], velocities[:, 1], out=speeds)
        # Respect minimum and maximum cruise speeds.
        too_slow = speeds < BOID_MIN_SPEED
        too_fast = speeds > BOID_MAX_SPEED
        safe = self._safe
        np.maximum(speeds, np.float32(1e-6), out=safe)
        scale = self._scale
        np.copyto(scale, np.float32(1.0))
        np.divide(np.float32(BOID_MIN_SPEED), safe, out=scale, where=too_slow)
        np.divide(np.float32(BOID_MAX_SPEED), safe, out=scale, where=too_fast)
        np.multiply(velocities, scale[:, None], out=velocities)
        self.positions[:, 0] = (
            positions[:, 0] + velocities[:, 0] * np.float32(dt)
        ) % width
        self.positions[:, 1] = (
            positions[:, 1] + velocities[:, 1] * np.float32(dt)
        ) % height

    def _limit_into(
        self, vectors: np.ndarray, maximum: float, out: np.ndarray
    ) -> None:
        lengths = self._lengths
        np.hypot(vectors[:, 0], vectors[:, 1], out=lengths)
        np.copyto(out, vectors)
        too_long = lengths > maximum
        if np.any(too_long):
            out[too_long] *= (maximum / lengths[too_long])[:, None]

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
