"""State and shared physiology for a connected group of cells."""

import numpy as np

from brain import Brain
from config import (
    BRAIN_FORMATION_CELLS,
    CELL_CRAWL_INTERVAL,
    CELL_ENERGY_CAPACITY,
    CREATURE_MAX_SPEED,
    CREATURE_MAX_ENERGY,
    CREATURE_STARTING_HEALTH,
    LENIA_SCALE,
)
from evolution.genome import Genome


class Organism:
    def __init__(
        self,
        organism_id: int,
        cells: set[tuple[int, int]],
        genome: Genome,
        brain: Brain | None,
        world_width: int,
        world_height: int,
        starting_energy: float,
        seed: int,
    ) -> None:
        self.organism_id = organism_id
        # Precomputed little-endian int32 id, used for fast grid validation.
        self._id_bytes = np.int32(organism_id).tobytes()
        self.cells = set(cells)
        self.genome = genome
        # Live genomes are immutable after birth, so cache their common flags.
        self.diet = genome.diet
        self.eats_plants = genome.eats_plants
        self.hunts = genome.hunts
        self.is_carnivore = genome.diet == "carnivore"
        self.is_herbivore = genome.diet == "herbivore"
        self.can_hibernate = genome.abilities.get("hibernate", True)
        self.shape_genes_tuple = tuple(genome.shape_genes)
        self.shape_genes_array = np.asarray(genome.shape_genes, dtype=np.float64)
        self.brain = brain if len(cells) >= BRAIN_FORMATION_CELLS else None
        self.world_width = world_width
        self.world_height = world_height
        self.visual_seed = seed
        self.heading = (seed % 6283) / 1000.0
        self.max_energy = CREATURE_MAX_ENERGY
        self.energy = starting_energy
        self.max_health = CREATURE_STARTING_HEALTH
        self.health = CREATURE_STARTING_HEALTH
        self.vision_radius = genome.vision_radius
        self.age = 0.0
        self.growth_cooldown = 0.0
        self.migration_counter = 0
        self.movement_interval = (
            CELL_CRAWL_INTERVAL * CREATURE_MAX_SPEED / genome.max_speed
        )
        self.movement_cooldown = self.movement_interval
        self.reproduction_cooldown = 0.0
        self.predation_cooldown = 0.0
        self.dormant = False
        self.last_wall_hit = False
        self.alive = True
        self.x = 0.0
        self.y = 0.0
        self.cell_xs = np.empty(0, dtype=np.intp)
        self.cell_ys = np.empty(0, dtype=np.intp)
        self._flat_cells: np.ndarray | None = None
        self._padded_codes: np.ndarray | None = None
        self._lenia_x: np.ndarray = np.empty(0, dtype=np.intp)
        self._lenia_y: np.ndarray = np.empty(0, dtype=np.intp)
        self._shape_support: np.ndarray | None = None
        self._shape_support_key: tuple | None = None
        self.refresh_cells(cells)
        self.morphology_center = (self.x, self.y)

    @property
    def form_name(self) -> str:
        shape = self.genome.shape_genes[0]
        if shape < -0.5:
            return "branch"
        if shape < 0.0:
            return "spiral"
        if shape < 0.5:
            return "radial"
        return "ring"

    def refresh_cells(
        self,
        cells: set[tuple[int, int]],
        cell_xs: np.ndarray | None = None,
        cell_ys: np.ndarray | None = None,
        copy_cells: bool = True,
    ) -> None:
        self.cells = set(cells) if copy_cells else cells
        count = len(self.cells)
        if count:
            if cell_xs is None or cell_ys is None:
                xs = np.fromiter((x for x, _ in self.cells), dtype=np.intp, count=count)
                ys = np.fromiter((y for _, y in self.cells), dtype=np.intp, count=count)
            else:
                xs = cell_xs
                ys = cell_ys
            self.cell_xs = xs
            self.cell_ys = ys
            self.x = float(xs.sum()) / count
            self.y = float(ys.sum()) / count
            self._flat_cells = ys * self.world_width + xs
            self._padded_codes = (
                (ys + 1) * (self.world_width + 2) + xs + 1
            )
            self._lenia_x = np.clip(
                xs // LENIA_SCALE,
                0,
                (self.world_width + LENIA_SCALE - 1) // LENIA_SCALE - 1,
            )
            self._lenia_y = np.clip(
                ys // LENIA_SCALE,
                0,
                (self.world_height + LENIA_SCALE - 1) // LENIA_SCALE - 1,
            )
        else:
            self.cell_xs = np.empty(0, dtype=np.intp)
            self.cell_ys = np.empty(0, dtype=np.intp)
            self.x = 0.0
            self.y = 0.0
            self._flat_cells = np.empty(0, dtype=np.intp)
            self._padded_codes = np.empty(0, dtype=np.intp)
            self._lenia_x = np.empty(0, dtype=np.intp)
            self._lenia_y = np.empty(0, dtype=np.intp)
        self._shape_support = None
        self._shape_support_key = None
        self._flat_sorted = cell_xs is not None and cell_ys is not None
        self.max_energy = max(
            CREATURE_MAX_ENERGY, count * CELL_ENERGY_CAPACITY
        )
        self.energy = min(self.energy, self.max_energy)
        self.vision_radius = self.genome.vision_radius
