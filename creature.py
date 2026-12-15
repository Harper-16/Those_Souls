"""State and shared physiology for a connected group of cells."""

from brain import Brain
from config import (
    BRAIN_FORMATION_CELLS,
    CELL_CRAWL_INTERVAL,
    CELL_ENERGY_CAPACITY,
    CREATURE_MAX_SPEED,
    CREATURE_MAX_ENERGY,
    CREATURE_STARTING_HEALTH,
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
        self.cells = set(cells)
        self.genome = genome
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

    def refresh_cells(self, cells: set[tuple[int, int]]) -> None:
        self.cells = set(cells)
        if self.cells:
            self.x = sum(x for x, _ in self.cells) / len(self.cells)
            self.y = sum(y for _, y in self.cells) / len(self.cells)
        self.max_energy = max(
            CREATURE_MAX_ENERGY, len(self.cells) * CELL_ENERGY_CAPACITY
        )
        self.energy = min(self.energy, self.max_energy)
        self.vision_radius = self.genome.vision_radius
