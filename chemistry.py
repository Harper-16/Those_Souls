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

    def advance(self, dt: float) -> None:
        for field in (
            self.nutrients,
            self.oxygen,
            self.carbon_dioxide,
            self.waste,
        ):
            self.diffuse_field(field, dt)

        recycled = self.waste * min(1.0, WASTE_RECYCLING_RATE * dt)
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

        change = np.zeros_like(field)
        horizontal = (field[:, :-1] - field[:, 1:]) * fraction
        change[:, :-1] -= horizontal
        change[:, 1:] += horizontal
        vertical = (field[:-1, :] - field[1:, :]) * fraction
        change[:-1, :] -= vertical
        change[1:, :] += vertical
        field += change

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
        self.carbon_dioxide[ys, xs] -= uptake
        self.oxygen[ys, xs] += uptake
        return uptake / potential

    def respire(
        self, cells: set[tuple[int, int]], dt: float, activity: float = 1.0
    ) -> float:
        if not cells or activity <= 0:
            return 1.0
        xs = np.fromiter((x for x, _ in cells), dtype=np.intp)
        ys = np.fromiter((y for _, y in cells), dtype=np.intp)
        demand = ANIMAL_OXYGEN_USE_RATE * activity * dt
        if demand <= 0:
            return 1.0

        available = self.oxygen[ys, xs]
        consumed = np.minimum(available, demand)
        self.oxygen[ys, xs] -= consumed
        self.carbon_dioxide[ys, xs] += consumed * 0.8
        self.waste[ys, xs] += consumed * 0.2
        return float(np.mean(consumed / demand))
