"""Simulation state and user-facing controls."""

from config import CELL_PIXEL_SIZE, SIMULATION_HZ, SYSTEM_ORDER
from world import World


class Simulation:
    def __init__(self, seed: int | None = None) -> None:
        self._fixed_seed = seed
        self.fixed_dt = 1.0 / SIMULATION_HZ
        self.paused = False
        self.speed_multiplier = 1
        self.world = World(seed)
        self.seed = self.world.seed
        self.selected_organism = None

    def update(self) -> None:
        if self.paused:
            return
        for _ in range(self.speed_multiplier):
            self.world.update(self.fixed_dt)
            self._prune_selection()

    def step_once(self) -> None:
        """Advance the world by one fixed tick (useful while paused)."""
        self.world.update(self.fixed_dt)
        self._prune_selection()

    def _prune_selection(self) -> None:
        if self.selected_organism not in self.world.organisms.values():
            self.selected_organism = None

    def reset(self) -> None:
        self.world = World(self._fixed_seed)
        self.seed = self.world.seed
        self.selected_organism = None

    def select_at(self, x: float, y: float) -> None:
        cell_x = int(x // CELL_PIXEL_SIZE)
        cell_y = int(y // CELL_PIXEL_SIZE)
        self.selected_organism = self.world.select_organism(cell_x, cell_y)

    # ------------------------------------------------------ unified layers
    def toggle_system(self, name: str) -> bool:
        if name not in self.world.systems:
            raise KeyError(f"unknown subsystem: {name}")
        self.world.systems[name] = not self.world.systems[name]
        return self.world.systems[name]

    def set_system(self, name: str, enabled: bool) -> None:
        if name not in self.world.systems:
            raise KeyError(f"unknown subsystem: {name}")
        self.world.systems[name] = bool(enabled)

    def enabled_systems(self) -> list[str]:
        return [name for name in SYSTEM_ORDER if self.world.systems.get(name, False)]
