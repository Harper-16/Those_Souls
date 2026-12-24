"""Relative-concentration chemistry fields for the cell-grid world."""

import numpy as np

from config import (
    ANIMAL_OXYGEN_USE_RATE,
    CHEMICAL_DIFFUSION_RATE,
    PLANT_CO2_UPTAKE_RATE,
    WASTE_RECYCLING_RATE,
    WEATHERING_RATE,
)


class Chemistry:
    def __init__(self, width: int, height: int) -> None:
        shape = (height, width)
        self.nutrients = np.full(shape, 0.8, dtype=np.float32)
        self.oxygen = np.full(shape, 0.55, dtype=np.float32)
        self.carbon_dioxide = np.full(shape, 0.3, dtype=np.float32)
        self.waste = np.zeros(shape, dtype=np.float32)
        self.mineral_reserve = float(width * height) * 0.08
        self._width = width
        self._height = height
        self._channels = width * height
        self._diff_h = np.empty(max(0, self._channels - 1), dtype=np.float32)
        self._diff_v = np.empty((max(0, height - 1), width), dtype=np.float32)
        self._recycled = np.empty(shape, dtype=np.float32)

    def _diffuse_buffered(self, field: np.ndarray, fraction: float) -> None:
        """Diffuse one field using reusable scratch arrays (hot path)."""
        width = self._width
        total = self._channels
        flat = field.ravel()
        horizontal = self._diff_h
        np.subtract(flat[:-1], flat[1:], out=horizontal)
        # Row-boundary pairs belong to different rows; neutralise them.
        horizontal[width - 1 : total - 1 : width] = 0.0
        horizontal *= fraction
        flat[:-1] -= horizontal
        flat[1:] += horizontal
        vertical = self._diff_v
        np.subtract(field[:-1, :], field[1:, :], out=vertical)
        vertical *= fraction
        field[:-1, :] -= vertical
        field[1:, :] += vertical

    def advance(self, dt: float) -> None:
        fraction = min(0.125, CHEMICAL_DIFFUSION_RATE * dt)
        if fraction > 0:
            for field in (
                self.nutrients,
                self.oxygen,
                self.carbon_dioxide,
                self.waste,
            ):
                self._diffuse_buffered(field, fraction)

        recycle_rate = min(1.0, WASTE_RECYCLING_RATE * dt)
        if recycle_rate > 0:
            recycled = self._recycled
            np.multiply(self.waste, recycle_rate, out=recycled)
            self.waste -= recycled
            self.nutrients += recycled

        weathered = min(self.mineral_reserve, WEATHERING_RATE * dt)
        if weathered > 0:
            self.mineral_reserve -= weathered
            deposit = weathered / (2 * self.nutrients.shape[1])
            self.nutrients[0, :] += deposit
            self.nutrients[-1, :] += deposit

    @staticmethod
    def diffuse_field(field: np.ndarray, dt: float) -> None:
        fraction = min(0.125, CHEMICAL_DIFFUSION_RATE * dt)
        if fraction <= 0:
            return

        horizontal = field[:, :-1] - field[:, 1:]
        horizontal *= fraction
        field[:, :-1] -= horizontal
        field[:, 1:] += horizontal
        vertical = field[:-1, :] - field[1:, :]
        vertical *= fraction
        field[:-1, :] -= vertical
        field[1:, :] += vertical

    def photosynthesize(
        self,
        xs: np.ndarray,
        ys: np.ndarray,
        daylight: float,
        dt: float,
        efficiency: float = 1.0,
    ) -> np.ndarray:
        if xs.size == 0:
            return np.empty(0, dtype=np.float32)
        potential = PLANT_CO2_UPTAKE_RATE * daylight * efficiency * dt
        if potential <= 0:
            return np.zeros(xs.size, dtype=np.float32)

        available = self.carbon_dioxide[ys, xs]
        uptake = np.minimum(available, potential)
        self.carbon_dioxide[ys, xs] = available - uptake
        self.oxygen[ys, xs] += uptake
        return uptake / potential

    def photosynthesize_flat(
        self,
        flat_cells: np.ndarray,
        daylight: float,
        dt: float,
        efficiency: float = 1.0,
    ) -> np.ndarray:
        if flat_cells.size == 0:
            return np.empty(0, dtype=np.float32)
        potential = PLANT_CO2_UPTAKE_RATE * daylight * efficiency * dt
        if potential <= 0:
            return np.zeros(flat_cells.size, dtype=np.float32)
        carbon_dioxide = self.carbon_dioxide.ravel()
        oxygen = self.oxygen.ravel()
        available = carbon_dioxide[flat_cells]
        uptake = np.minimum(available, potential)
        carbon_dioxide[flat_cells] = available - uptake
        oxygen[flat_cells] += uptake
        return uptake / potential

    def respire_arrays(
        self,
        xs: np.ndarray,
        ys: np.ndarray,
        dt: float,
        activity: float = 1.0,
    ) -> float:
        """Respiration using cached coordinate arrays (hot path)."""
        if xs.size == 0 or activity <= 0:
            return 1.0
        demand = ANIMAL_OXYGEN_USE_RATE * activity * dt
        if demand <= 0:
            return 1.0

        available = self.oxygen[ys, xs]
        consumed = np.minimum(available, demand)
        self.oxygen[ys, xs] = available - consumed
        self.carbon_dioxide[ys, xs] += consumed * 0.8
        self.waste[ys, xs] += consumed * 0.2
        return float(np.mean(consumed / demand))

    def respire_many(
        self,
        xs: np.ndarray,
        ys: np.ndarray,
        dt: float,
        activities: np.ndarray,
        counts: np.ndarray,
    ) -> np.ndarray:
        """Respire many organisms in one gather/scatter pass.

        ``activities`` and ``counts`` describe contiguous groups of cells in
        the flattened coordinate arrays.  All counts must be positive.
        """
        activities = np.asarray(activities, dtype=np.float64)
        counts = np.asarray(counts, dtype=np.intp)
        if xs.size == 0:
            return np.ones(activities.size, dtype=np.float32)
        group_demand = (ANIMAL_OXYGEN_USE_RATE * activities * dt).astype(
            np.float32
        )
        demand_cells = np.repeat(group_demand, counts)
        available = self.oxygen[ys, xs]
        consumed = np.minimum(available, demand_cells)
        self.oxygen[ys, xs] = available - consumed
        self.carbon_dioxide[ys, xs] += consumed * 0.8
        self.waste[ys, xs] += consumed * 0.2
        ratios = consumed / demand_cells
        starts = np.empty(counts.size, dtype=np.intp)
        starts[0] = 0
        if counts.size > 1:
            np.cumsum(counts[:-1], out=starts[1:])
        sums = np.add.reduceat(ratios, starts, dtype=np.float32)
        return sums / counts.astype(np.float32)

    def respire_many_flat(
        self,
        flat_cells: np.ndarray,
        dt: float,
        activities: np.ndarray,
        counts: np.ndarray,
    ) -> np.ndarray:
        """Flat-index equivalent of :meth:`respire_many`."""
        activities = np.asarray(activities, dtype=np.float64)
        counts = np.asarray(counts, dtype=np.intp)
        if flat_cells.size == 0:
            return np.ones(activities.size, dtype=np.float32)
        group_demand = (ANIMAL_OXYGEN_USE_RATE * activities * dt).astype(
            np.float32
        )
        demand_cells = np.repeat(group_demand, counts)
        oxygen = self.oxygen.ravel()
        carbon_dioxide = self.carbon_dioxide.ravel()
        waste = self.waste.ravel()
        available = oxygen[flat_cells]
        consumed = np.minimum(available, demand_cells)
        oxygen[flat_cells] = available - consumed
        carbon_dioxide[flat_cells] += consumed * 0.8
        waste[flat_cells] += consumed * 0.2
        ratios = consumed / demand_cells
        starts = np.empty(counts.size, dtype=np.intp)
        starts[0] = 0
        if counts.size > 1:
            np.cumsum(counts[:-1], out=starts[1:])
        sums = np.add.reduceat(ratios, starts, dtype=np.float32)
        return sums / counts.astype(np.float32)

    def photosynthesis_uptake_many(
        self,
        xs: np.ndarray,
        ys: np.ndarray,
        daylight: float,
        dt: float,
        efficiencies: np.ndarray,
        counts: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Measure per-group photosynthesis without mutating the fields.

        Returns ``(mean_availability, uptake_cells)`` where the first array
        holds each group's mean uptake/efficiency ratio and the second holds
        the per-cell uptake to scatter later.
        """
        efficiencies = np.asarray(efficiencies, dtype=np.float64)
        counts = np.asarray(counts, dtype=np.intp)
        if xs.size == 0:
            return (
                np.zeros(efficiencies.size, dtype=np.float32),
                np.zeros(0, dtype=np.float32),
            )
        potentials = PLANT_CO2_UPTAKE_RATE * daylight * efficiencies * dt
        potential_cells = np.repeat(potentials.astype(np.float32), counts)
        available = self.carbon_dioxide[ys, xs]
        uptake = np.minimum(available, potential_cells)
        positive = potential_cells > 0
        ratios = np.zeros_like(uptake)
        np.divide(uptake, potential_cells, out=ratios, where=positive)
        starts = np.empty(counts.size, dtype=np.intp)
        starts[0] = 0
        if counts.size > 1:
            np.cumsum(counts[:-1], out=starts[1:])
        sums = np.add.reduceat(ratios, starts, dtype=np.float32)
        means = sums / counts.astype(np.float32)
        return means, uptake

    def photosynthesis_uptake_many_flat(
        self,
        flat_cells: np.ndarray,
        daylight: float,
        dt: float,
        efficiencies: np.ndarray,
        counts: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Flat-index equivalent of :meth:`photosynthesis_uptake_many`."""
        efficiencies = np.asarray(efficiencies, dtype=np.float64)
        counts = np.asarray(counts, dtype=np.intp)
        if flat_cells.size == 0:
            return (
                np.zeros(efficiencies.size, dtype=np.float32),
                np.zeros(0, dtype=np.float32),
            )
        potentials = PLANT_CO2_UPTAKE_RATE * daylight * efficiencies * dt
        potential_cells = np.repeat(potentials.astype(np.float32), counts)
        available = self.carbon_dioxide.ravel()[flat_cells]
        uptake = np.minimum(available, potential_cells)
        positive = potential_cells > 0
        ratios = np.zeros_like(uptake)
        np.divide(uptake, potential_cells, out=ratios, where=positive)
        starts = np.empty(counts.size, dtype=np.intp)
        starts[0] = 0
        if counts.size > 1:
            np.cumsum(counts[:-1], out=starts[1:])
        sums = np.add.reduceat(ratios, starts, dtype=np.float32)
        means = sums / counts.astype(np.float32)
        return means, uptake

    def photosynthesize_many(
        self,
        xs: np.ndarray,
        ys: np.ndarray,
        daylight: float,
        dt: float,
        efficiencies: np.ndarray,
        counts: np.ndarray,
    ) -> np.ndarray:
        """Photosynthesize many organisms in one gather/scatter pass."""
        means, uptake = self.photosynthesis_uptake_many(
            xs, ys, daylight, dt, efficiencies, counts
        )
        if xs.size:
            self.carbon_dioxide[ys, xs] -= uptake
            self.oxygen[ys, xs] += uptake
        return means

    def respire(
        self, cells: set[tuple[int, int]], dt: float, activity: float = 1.0
    ) -> float:
        if not cells or activity <= 0:
            return 1.0
        xs = np.fromiter((x for x, _ in cells), dtype=np.intp, count=len(cells))
        ys = np.fromiter((y for _, y in cells), dtype=np.intp, count=len(cells))
        return self.respire_arrays(xs, ys, dt, activity)
