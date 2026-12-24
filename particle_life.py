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

try:
    import warnings as _warnings

    with _warnings.catch_warnings():
        _warnings.simplefilter("ignore")
        from scipy.spatial import cKDTree as _cKDTree
except Exception:  # pragma: no cover - optional acceleration
    _cKDTree = None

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
        # Preallocated pairwise force buffers keep advance() allocation-free.
        pair_shape = (self.count, self.count)
        self._dx = np.empty(pair_shape, dtype=np.float32)
        self._dy = np.empty(pair_shape, dtype=np.float32)
        self._dist_sq = np.empty(pair_shape, dtype=np.float32)
        self._tmp = np.empty(pair_shape, dtype=np.float32)
        self._dist = np.empty(pair_shape, dtype=np.float32)
        self._norm = np.empty(pair_shape, dtype=np.float32)
        self._radial = np.empty(pair_shape, dtype=np.float32)
        self._shell = np.empty(pair_shape, dtype=np.float32)
        self._mask = np.empty(pair_shape, dtype=np.bool_)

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
        inv_width = np.float32(1.0 / width)
        inv_height = np.float32(1.0 / height)
        friction = np.float32(0.5 ** (dt / PARTICLE_FRICTION_HALF_LIFE))
        max_speed = np.float32(PARTICLE_MAX_SPEED)
        positions = self.positions
        velocities = self.velocities
        dx = self._dx
        dy = self._dy
        dist_sq = self._dist_sq
        tmp = self._tmp
        dist = self._dist
        norm = self._norm
        radial = self._radial
        shell = self._shell
        mask = self._mask
        affinity = self._affinity
        use_sparse = (
            _cKDTree is not None
            and self.count > 1
            and 2.0 * self.r_max < min(self.width, self.height)
        )
        eps = np.float32(1e-6)
        two = np.float32(2.0)
        one_plus_beta = np.float32(1.0) + beta
        for _ in range(PARTICLE_SUBSTEPS):
            pos_x = positions[:, 0]
            pos_y = positions[:, 1]
            if use_sparse:
                tree = _cKDTree(positions, boxsize=[self.width, self.height])
                pairs = tree.query_pairs(float(self.r_max), output_type="ndarray")
                if pairs.shape[0] == 0:
                    ax = ay = None
                else:
                    i = pairs[:, 0]
                    j = pairs[:, 1]
                    ddx = pos_x[j] - pos_x[i]
                    tmp = ddx * inv_width
                    np.rint(tmp, out=tmp)
                    tmp *= width
                    ddx -= tmp
                    ddy = pos_y[j] - pos_y[i]
                    tmp = ddy * inv_height
                    np.rint(tmp, out=tmp)
                    tmp *= height
                    ddy -= tmp
                    d2 = ddx * ddx
                    d2 += ddy * ddy
                    keep = d2 < cutoff
                    if not keep.all():
                        i = i[keep]
                        j = j[keep]
                        ddx = ddx[keep]
                        ddy = ddy[keep]
                        d2 = d2[keep]
                    if i.size == 0:
                        ax = ay = None
                    else:
                        dist = np.sqrt(d2)
                        norm = dist * inv_r_max
                        shell_f = norm * two
                        shell_f -= one_plus_beta
                        np.abs(shell_f, out=shell_f)
                        shell_f *= inv_shell
                        shell_f = np.float32(1.0) - shell_f
                        core = norm * inv_beta
                        core -= np.float32(1.0)
                        is_core = norm < beta
                        aij = affinity[i, j]
                        aji = affinity[j, i]
                        radial_ij = np.where(is_core, core, shell_f * aij)
                        radial_ji = np.where(is_core, core, shell_f * aji)
                        np.maximum(dist, eps, out=dist)
                        radial_ij /= dist
                        radial_ij *= force_scale
                        radial_ji /= dist
                        radial_ji *= force_scale
                        fxi = radial_ij * ddx
                        fxj = radial_ji * ddx
                        fyi = radial_ij * ddy
                        fyj = radial_ji * ddy
                        idx = np.concatenate((i, j))
                        ax = np.bincount(idx, weights=np.concatenate((fxi, -fxj)), minlength=self.count)
                        ay = np.bincount(idx, weights=np.concatenate((fyi, -fyj)), minlength=self.count)
                        ax = ax.astype(np.float32)
                        ay = ay.astype(np.float32)
            else:
                np.subtract(pos_x[None, :], pos_x[:, None], out=dx)
                np.multiply(dx, inv_width, out=tmp)
                np.rint(tmp, out=tmp)
                np.multiply(tmp, width, out=tmp)
                dx -= tmp
                np.subtract(pos_y[None, :], pos_y[:, None], out=dy)
                np.multiply(dy, inv_height, out=tmp)
                np.rint(tmp, out=tmp)
                np.multiply(tmp, height, out=tmp)
                dy -= tmp
                np.multiply(dx, dx, out=dist_sq)
                np.multiply(dy, dy, out=tmp)
                dist_sq += tmp
                np.fill_diagonal(dist_sq, np.float32(1e12))
                np.less(dist_sq, cutoff, out=mask)
                np.sqrt(dist_sq, out=dist)
                np.multiply(dist, inv_r_max, out=norm)
                # shell = affinity * (1 - |2*norm - 1 - beta| / (1 - beta))
                np.multiply(norm, two, out=shell)
                shell -= one_plus_beta
                np.abs(shell, out=shell)
                shell *= inv_shell
                np.subtract(np.float32(1.0), shell, out=shell)
                shell *= affinity
                # radial = where(norm < beta, norm / beta - 1, shell)
                np.multiply(norm, inv_beta, out=radial)
                radial -= np.float32(1.0)
                np.copyto(radial, shell, where=norm >= beta)
                radial *= mask
                np.maximum(dist, eps, out=dist)
                radial /= dist
                radial *= force_scale
                ax = np.einsum("ij,ij->i", radial, dx)
                ay = np.einsum("ij,ij->i", radial, dy)
            vel_x = velocities[:, 0]
            vel_y = velocities[:, 1]
            vel_x *= friction
            vel_y *= friction
            if ax is not None:
                vel_x += ax * sub_dt
                vel_y += ay * sub_dt
            speeds = np.hypot(vel_x, vel_y)
            too_fast = speeds > max_speed
            if np.any(too_fast):
                scale = max_speed / speeds[too_fast]
                vel_x[too_fast] *= scale
                vel_y[too_fast] *= scale
            positions[:, 0] = (pos_x + vel_x * sub_dt) % width
            positions[:, 1] = (pos_y + vel_y * sub_dt) % height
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
