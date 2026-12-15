"""Cell-grid world with local growth rules and connected organisms."""

from collections import Counter, deque
from dataclasses import dataclass
import heapq
import math
import random
import secrets

import numpy as np

from boids import BoidFlock
from brain import Brain
from brain.decision import Actions, interpret
from chemistry import Chemistry
from config import (
    BOID_COUNT,
    BOID_GUANO_RATE,
    BOID_POLLINATION_CHANCE,
    BOID_POLLINATION_RATE,
    BRAIN_FORMATION_CELLS,
    CELL_CRAWL_DIVISIONS,
    CELL_DIVISION_INTERVAL,
    CELL_GROWTH_COST,
    CELL_MAINTENANCE,
    CELL_MOVEMENT_COST,
    CREATURE_RADIUS,
    CREATURE_STARTING_ENERGY,
    DAY_CYCLE_SECONDS,
    DIGITAL_NUTRIENT_FLUX,
    HIBERNATION_ENERGY_FRACTION,
    HIBERNATION_HEALTH_DECAY,
    HIBERNATION_WAKE_ENERGY_FRACTION,
    HISTORY_INTERVAL,
    HISTORY_LENGTH,
    INITIAL_PLANTS,
    INITIAL_POPULATION,
    INITIAL_SEED_MAX_CELLS,
    INITIAL_SEED_MIN_CELLS,
    LENIA_GRAZE_THRESHOLD,
    LENIA_GROWTH_THRESHOLD,
    LENIA_SCALE,
    MAX_CELL_COUNT,
    MAX_POPULATION,
    MAX_PLANT_GROWTH_PER_STEP,
    PARTICLE_COUNT,
    PARTICLE_NUTRIENT_RATE,
    PLANT_COVERAGE_CAPACITY,
    PLANT_CELL_ENERGY,
    PLANT_GROWTH_RATE,
    PLANT_NUTRIENT_COST,
    PLANT_SPREAD_FACTOR,
    PHOTOSYNTHESIS_ENERGY_PER_CELL,
    PREDATION_ACTION_THRESHOLD,
    PREDATION_COOLDOWN,
    PREDATION_DAMAGE,
    PREDATION_ENERGY,
    PREDATION_RANGE,
    REPRODUCTION_ACTION_THRESHOLD,
    REPRODUCTION_CHILD_ENERGY,
    REPRODUCTION_COOLDOWN,
    REPRODUCTION_ENERGY_COST,
    REPRODUCTION_MIN_AGE,
    REPRODUCTION_MIN_CELLS,
    REPRODUCTION_MIN_ENERGY,
    SYSTEM_ORDER,
    TIERRA_INITIAL_POPULATION,
    TRAIL_FADE_RATE,
    WORLD_HEIGHT,
    WORLD_WIDTH,
)
from creature import Organism
from creature_creator.schema import CreatureTemplate
from digital.avida import AvidaPopulation
from digital.tierra import TierraPool
from evolution.genome import Genome
from lenia import LeniaField
from particle_life import ParticleSystem

EMPTY = 0
PLANT = 1
ANIMAL = 2
LENIA_DIAGONAL_WEIGHT = 0.70710678


@dataclass(frozen=True)
class GridTarget:
    x: float
    y: float
    energy: float


class World:
    def __init__(
        self,
        seed: int | None = None,
        width: int = WORLD_WIDTH,
        height: int = WORLD_HEIGHT,
        initial_population: int = INITIAL_POPULATION,
        initial_plants: int = INITIAL_PLANTS,
    ) -> None:
        if width < 7 or height < 7:
            raise ValueError("the cell grid must be at least 7 by 7")
        if seed is None:
            seed = secrets.randbits(32)
        self.width = width
        self.height = height
        self.seed = seed
        self.max_population = MAX_POPULATION
        self.rng = random.Random(seed)
        self._field_rng = np.random.default_rng(self._derive_seed(71))
        self.grid = np.zeros((height, width), dtype=np.uint8)
        self.organism_ids = np.zeros((height, width), dtype=np.int32)
        self.plant_energy = np.zeros((height, width), dtype=np.float32)
        self.cell_age = np.zeros((height, width), dtype=np.float32)
        self.trail = np.zeros((height, width), dtype=np.float32)
        self.chemistry = Chemistry(width, height)
        self.organisms: dict[int, Organism] = {}
        self._next_organism_id = 1
        self.deaths = 0
        self.cell_deaths = 0
        self.births = 0
        self.predations = 0
        self.highest_generation = 0
        self.elapsed = 0.0
        self.systems: dict[str, bool] = {name: True for name in SYSTEM_ORDER}
        self.species_records: dict[str, dict] = {}
        self.extinctions = 0
        self.pollinated = 0
        self.digital_flux_total = 0.0
        self._wild_counter = 0
        self._history_accumulator = 0.0
        self.history: dict[str, deque] = {
            key: deque(maxlen=HISTORY_LENGTH)
            for key in (
                "plants", "organisms", "tierra", "avida", "tasks",
                "particles", "boids", "lenia",
            )
        }

        self._create_initial_organisms(initial_population, seed)
        self._create_initial_plants(initial_plants)

        # Unified subsystems.  They derive reproducible seeds from the world
        # seed so that replaying a seed reproduces the whole six-layer world.
        self.lenia = LeniaField(
            (width + LENIA_SCALE - 1) // LENIA_SCALE,
            (height + LENIA_SCALE - 1) // LENIA_SCALE,
            seed=self._derive_seed(11),
            scale=LENIA_SCALE,
        )
        for organism in self.organisms.values():
            for cell_x, cell_y in organism.cells:
                self.lenia.clear_around_world_cell(cell_x, cell_y, radius=0)
        self.particles = ParticleSystem(
            width, height, seed=self._derive_seed(23), count=PARTICLE_COUNT
        )
        self.boids = BoidFlock(
            width, height, seed=self._derive_seed(37), count=BOID_COUNT
        )
        self.tierra = TierraPool(
            seed=self._derive_seed(41),
            initial_population=TIERRA_INITIAL_POPULATION,
        )
        self.avida = AvidaPopulation(seed=self._derive_seed(53))
        self._last_tierra_births = self.tierra.births
        self._last_avida_births = self.avida.births
        self._last_avida_tasks = sum(self.avida.task_counts.values())
        self._lenia_y = np.minimum(
            np.arange(self.lenia.height) * LENIA_SCALE, height - 1
        )
        self._lenia_x = np.minimum(
            np.arange(self.lenia.width) * LENIA_SCALE, width - 1
        )
        self._seen_organism_ids = set(self.organisms)
        self._update_species_status()
        self._record_history(0.0, force=True)

    def _derive_seed(self, tag: int) -> int:
        return (int(self.seed) * 2654435761 + tag * 40503) % (2**32)

    @property
    def plant_count(self) -> int:
        return int(np.count_nonzero(self.grid == PLANT))

    @property
    def animal_cell_count(self) -> int:
        return int(np.count_nonzero(self.grid == ANIMAL))

    @property
    def daylight(self) -> float:
        return 0.5 + 0.5 * math.sin(math.tau * self.elapsed / DAY_CYCLE_SECONDS)

    def update(self, dt: float) -> None:
        if dt <= 0:
            raise ValueError("dt must be greater than zero")
        self.elapsed += dt
        if self.systems["lenia"]:
            self._clear_lenia_under_newcomers()
            self._step_lenia(dt)
        if self.systems["particles"]:
            self.particles.advance(dt)
            if self.systems["ecosystem"]:
                self.particles.deposit_nutrients(
                    self.chemistry.nutrients, PARTICLE_NUTRIENT_RATE, dt
                )
        if self.systems["boids"]:
            self._step_boids(dt)
        if self.systems["tierra"]:
            self._step_tierra(dt)
        if self.systems["avida"]:
            self._step_avida(dt)
        if self.systems["ecosystem"]:
            self._update_ecosystem(dt)
            self._update_species_status()
        self._record_history(dt)

    # ------------------------------------------------------ unified layer steps
    def _clear_lenia_under_newcomers(self) -> None:
        unseen = [
            organism
            for organism_id, organism in self.organisms.items()
            if organism_id not in self._seen_organism_ids
        ]
        if not unseen:
            return
        for organism in unseen:
            for cell_x, cell_y in organism.cells:
                self.lenia.clear_around_world_cell(cell_x, cell_y, radius=0)
            self._seen_organism_ids.add(organism.organism_id)

    def _coarse_field(self, field: np.ndarray) -> np.ndarray:
        return field[np.ix_(self._lenia_y, self._lenia_x)].astype(np.float32)

    def _apply_coarse_delta(self, field: np.ndarray, delta: np.ndarray) -> None:
        expanded = np.repeat(
            np.repeat(delta, LENIA_SCALE, axis=0), LENIA_SCALE, axis=1
        )
        field += expanded[: self.height, : self.width]

    def _step_lenia(self, dt: float) -> None:
        coarse_nutrients = self._coarse_field(self.chemistry.nutrients)
        coarse_co2 = self._coarse_field(self.chemistry.carbon_dioxide)
        self.lenia.advance(dt, resource=coarse_nutrients)
        consumed = self.lenia.consume_resources(coarse_nutrients, dt)
        uptake = self.lenia.gas_exchange(coarse_co2, self.daylight, dt)
        if np.any(consumed):
            self._apply_coarse_delta(self.chemistry.nutrients, -consumed)
        if np.any(uptake):
            self._apply_coarse_delta(self.chemistry.carbon_dioxide, -uptake)
            self._apply_coarse_delta(self.chemistry.oxygen, uptake)
        np.clip(self.chemistry.nutrients, 0.0, None, out=self.chemistry.nutrients)
        np.clip(self.chemistry.oxygen, 0.0, None, out=self.chemistry.oxygen)
        np.clip(self.chemistry.carbon_dioxide, 0.0, None, out=self.chemistry.carbon_dioxide)

    def _step_boids(self, dt: float) -> None:
        threats = None
        if self.systems["ecosystem"] and self.organisms:
            threats = [
                (organism.x, organism.y)
                for organism in self.organisms.values()
                if organism.alive
                and organism.genome.hunts
                and organism.genome.diet == "carnivore"
            ]
        self.boids.advance(dt, threats)
        if self.systems["ecosystem"]:
            self._pollinate(dt)

    def _pollinate(self, dt: float) -> None:
        plant_limit = max(
            1, int(self.width * self.height * PLANT_COVERAGE_CAPACITY)
        )
        plant_count = self.plant_count
        if plant_count >= plant_limit:
            return
        for bx, by in self.boids.positions:
            if self.rng.random() >= BOID_POLLINATION_RATE * dt:
                continue
            px = int(bx) % self.width
            py = int(by) % self.height
            # A small nutrient dropping from passing pollinators.
            self.chemistry.waste[py, px] = min(
                1.5, self.chemistry.waste[py, px] + BOID_GUANO_RATE
            )
            if self.rng.random() >= BOID_POLLINATION_CHANCE:
                continue
            if self.grid[py, px] != EMPTY:
                continue
            if self.chemistry.nutrients[py, px] < PLANT_NUTRIENT_COST * 1.5:
                continue
            if plant_count >= plant_limit:
                break
            self.grid[py, px] = PLANT
            self.plant_energy[py, px] = PLANT_CELL_ENERGY * 0.5
            self.chemistry.nutrients[py, px] -= PLANT_NUTRIENT_COST
            self.pollinated += 1
            plant_count += 1

    def _step_tierra(self, dt: float) -> None:
        before = self.tierra.births
        self.tierra.step(dt)
        events = self.tierra.births - before
        self._last_tierra_births = self.tierra.births
        self._add_digital_nutrients(events)

    def _step_avida(self, dt: float) -> None:
        births_before = self.avida.births
        tasks_before = sum(self.avida.task_counts.values())
        self.avida.step(dt)
        events = (
            self.avida.births - births_before
            + sum(self.avida.task_counts.values()) - tasks_before
        )
        self._last_avida_births = self.avida.births
        self._last_avida_tasks = sum(self.avida.task_counts.values())
        self._add_digital_nutrients(events)

    def _add_digital_nutrients(self, events: int) -> None:
        if events <= 0 or not self.systems["ecosystem"]:
            return
        area = max(1, self.width * self.height)
        amount = min(0.02, events * DIGITAL_NUTRIENT_FLUX / area)
        self.chemistry.nutrients += amount
        self.digital_flux_total += amount * area

    def _update_ecosystem(self, dt: float) -> None:
        self.chemistry.advance(dt)
        self.trail *= math.exp(-TRAIL_FADE_RATE * dt)
        self.cell_age[self.grid == ANIMAL] += dt
        organisms = list(self.organisms.values())
        plant_y, plant_x = np.nonzero(self.grid == PLANT)
        plant_energy_values = self.plant_energy[plant_y, plant_x]
        actions_by_id: dict[int, Actions] = {}
        energy_before: dict[int, float] = {}
        cells_before: dict[int, int] = {}

        for organism in organisms:
            if not organism.alive:
                continue
            energy_before[organism.organism_id] = organism.energy
            cells_before[organism.organism_id] = len(organism.cells)
            organism.age += dt
            oxygen_availability = self.chemistry.respire(
                organism.cells, dt, activity=0.15 if organism.dormant else 1.0
            )
            if oxygen_availability < 0.2:
                organism.health = max(
                    0.0, organism.health - (0.2 - oxygen_availability) * dt
                )
            organism.growth_cooldown = max(0.0, organism.growth_cooldown - dt)
            organism.movement_cooldown = max(
                0.0, organism.movement_cooldown - dt
            )
            organism.reproduction_cooldown = max(
                0.0, organism.reproduction_cooldown - dt
            )
            organism.predation_cooldown = max(
                0.0, organism.predation_cooldown - dt
            )
            nearby_plants = self._nearby_plants(
                organism,
                plant_x,
                plant_y,
                plant_energy_values,
                organism.vision_radius,
            )
            nearby_organisms = [
                other
                for other in organisms
                if other is not organism
                and other.alive
                and self._distance_squared(organism, other)
                <= organism.vision_radius**2
            ]
            hibernation_threshold = organism.max_energy * (
                HIBERNATION_ENERGY_FRACTION + 0.12 * organism.genome.dormancy
            )
            can_hibernate = organism.genome.abilities.get("hibernate", True)
            food_within_reach = (
                self._food_within_reach(organism)
                if organism.dormant or organism.energy <= hibernation_threshold
                else False
            )
            if organism.dormant:
                if (
                    organism.energy >= organism.max_energy * HIBERNATION_WAKE_ENERGY_FRACTION
                    or food_within_reach
                ):
                    organism.dormant = False
                else:
                    self._hibernate(organism, dt)
                    if organism.health <= 0:
                        self._remove_organism(organism)
                    continue
            elif (
                can_hibernate
                and organism.energy <= hibernation_threshold
                and not food_within_reach
            ):
                organism.dormant = True
                self._hibernate(organism, dt)
                continue
            if organism.brain is not None:
                actions = organism.brain.think(
                    organism, nearby_plants, nearby_organisms
                )
            else:
                actions = interpret([0.0] * 8)
            targets = []
            if organism.genome.eats_plants:
                targets.extend(nearby_plants)
            if organism.genome.hunts:
                targets.extend(
                    other
                    for other in nearby_organisms
                    if (
                        other.genome.diet == "herbivore"
                        if organism.genome.diet == "carnivore"
                        else other.genome.diet != "carnivore"
                    )
                )
            target = (
                min(targets, key=lambda item: self._distance_squared(organism, item))
                if targets and organism.energy < organism.max_energy * 0.9
                else None
            )
            self._steer(organism, actions, target, nearby_organisms)
            actions_by_id[organism.organism_id] = actions
            self._feed(organism, actions)
            self._photosynthesize(organism, dt)
            organism.energy -= (
                organism.genome.metabolism
                + len(organism.cells) * CELL_MAINTENANCE
            ) * dt
            if organism.energy <= 0:
                organism.health = max(0.0, organism.health - 0.8 * dt)
            if organism.health <= 0:
                self._remove_organism(organism)

        for organism in organisms:
            if organism.alive and not organism.dormant:
                self._move_organism(organism)
        self._evolve_animal_cells(actions_by_id)
        self._grow_plants(dt)
        self._synchronize_organisms()

        for organism in organisms:
            if not organism.alive:
                continue
            if organism.brain is not None and organism.brain.has_thought:
                cell_count = int(np.count_nonzero(self.organism_ids == organism.organism_id))
                energy_change = organism.energy - energy_before.get(
                    organism.organism_id, organism.energy
                )
                growth = cell_count - cells_before.get(
                    organism.organism_id, cell_count
                )
                reward = energy_change / max(organism.max_energy, 1.0)
                reward += growth * 0.02
                organism.brain.learn(reward)

        for organism in list(self.organisms.values()):
            if organism.alive and not organism.dormant:
                actions = actions_by_id.get(organism.organism_id)
                self._try_reproduce(
                    organism, actions.reproduce if actions is not None else 0.0
                )

    def select_organism(self, x: int, y: int) -> Organism | None:
        if not (0 <= x < self.width and 0 <= y < self.height):
            return None
        organism_id = int(self.organism_ids[y, x])
        if organism_id in self.organisms:
            return self.organisms[organism_id]
        closest = None
        closest_distance = 36
        for organism in self.organisms.values():
            for cell_x, cell_y in organism.cells:
                distance = (cell_x - x) ** 2 + (cell_y - y) ** 2
                if distance < closest_distance:
                    closest = organism
                    closest_distance = distance
        return closest

    def _create_initial_organisms(self, count: int, seed: int) -> None:
        for index in range(max(0, count)):
            brain_seed = seed * 1000 + index
            brain = Brain(brain_seed)
            genome = Genome.from_brain(brain, brain_seed)
            genome.species_name = f"Primordial {index + 1}"
            genome.author = "nature"
            genome.description = "Naturally spawned founder lineage"
            self._ensure_species_identity(genome, origin="primordial")
            seed_pattern = self._find_empty_seed(genome)
            if seed_pattern is None:
                break
            cells, morphology_center = seed_pattern
            organism_id = self._allocate_organism_id()
            organism = Organism(
                organism_id,
                cells,
                genome,
                brain,
                self.width,
                self.height,
                CREATURE_STARTING_ENERGY,
                brain_seed,
            )
            organism.morphology_center = morphology_center
            self.organisms[organism_id] = organism
            self._write_cells(cells, ANIMAL, organism_id)

    def _create_initial_plants(self, count: int) -> None:
        planted = 0
        while planted < max(0, count):
            center = None
            for _attempt in range(100):
                x = self.rng.randrange(1, self.width - 1)
                y = self.rng.randrange(1, self.height - 1)
                if self.grid[y, x] == EMPTY:
                    center = (x, y)
                    break
            if center is None:
                return

            patch = {center}
            target_size = min(
                count - planted, self.rng.randint(18, 36)
            )
            while len(patch) < target_size:
                frontier = {
                    neighbor
                    for x, y in patch
                    for neighbor in self._neighbors(x, y)
                    if neighbor not in patch
                    and self.grid[neighbor[1], neighbor[0]] == EMPTY
                }
                if not frontier:
                    break
                patch.add(self.rng.choice(sorted(frontier)))
            self._write_cells(patch, PLANT)
            for x, y in patch:
                self.plant_energy[y, x] = PLANT_CELL_ENERGY
                self.chemistry.nutrients[y, x] = max(
                    0.0,
                    self.chemistry.nutrients[y, x] - PLANT_NUTRIENT_COST,
                )
            planted += len(patch)

    def _find_empty_seed(
        self, genome: Genome, center: tuple[int, int] | None = None
    ) -> tuple[set[tuple[int, int]], tuple[int, int]] | None:
        for attempt in range(100):
            margin = min(9, max(2, self.width // 10), max(2, self.height // 10))
            if center is not None and attempt < 50:
                spread = 4 + attempt // 3
                center_x = int(
                    min(
                        self.width - margin - 1,
                        max(margin, center[0] + self.rng.randint(-spread, spread)),
                    )
                )
                center_y = int(
                    min(
                        self.height - margin - 1,
                        max(margin, center[1] + self.rng.randint(-spread, spread)),
                    )
                )
            else:
                center_x = self.rng.randrange(margin, self.width - margin)
                center_y = self.rng.randrange(margin, self.height - margin)
            if self.grid[center_y, center_x] != EMPTY:
                continue
            if any(
                self.grid[neighbor_y, neighbor_x] == ANIMAL
                for neighbor_x, neighbor_y in self._neighbors(center_x, center_y)
            ):
                continue
            target_size = self.rng.randint(
                INITIAL_SEED_MIN_CELLS, INITIAL_SEED_MAX_CELLS
            )
            target_size = max(
                INITIAL_SEED_MIN_CELLS,
                round(target_size * genome.body_size / CREATURE_RADIUS),
            )
            cells = self._build_morphology(
                (center_x, center_y), genome, target_size
            )
            if len(cells) >= INITIAL_SEED_MIN_CELLS:
                return cells, (center_x, center_y)
        return None

    def _build_morphology(
        self,
        center: tuple[int, int],
        genome: Genome,
        target_size: int,
        avoid_cells: set[tuple[int, int]] | None = None,
    ) -> set[tuple[int, int]]:
        if not (1 <= center[0] < self.width - 1 and 1 <= center[1] < self.height - 1):
            return set()
        avoid_cells = avoid_cells or set()
        if center in avoid_cells or self.grid[center[1], center[0]] != EMPTY:
            return set()
        blocked = set(avoid_cells)
        width, height = self.width, self.height
        for x, y in avoid_cells:
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    blocked.add((x + dx, y + dy))
        cx, cy = center
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                neighbor = (cx + dx, cy + dy)
                if neighbor not in avoid_cells and self.grid[cy + dy, cx + dx] == ANIMAL:
                    return set()
        if self.grid[cy, cx] == ANIMAL:
            return set()

        # A candidate may not touch any pre-existing animal cell.  Compute that
        # forbidden halo once instead of re-checking eight neighbours per step.
        animals = self.grid == ANIMAL
        forbidden: set[tuple[int, int]] = set()
        if np.any(animals):
            padded = np.pad(animals, 1, mode="constant")
            halo = np.zeros_like(animals)
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    halo |= padded[1 + dy : 1 + dy + height, 1 + dx : 1 + dx + width]
            ys, xs = np.nonzero(halo)
            forbidden = set(zip(xs.tolist(), ys.tolist()))

        genes = genome.shape_genes
        arms = 2 + round(abs(genes[2]) * 4)
        phase = genes[3] * math.pi
        style = genes[0]
        style_twist = genes[4]

        def score_at(px: int, py: int) -> float:
            dx = px - cx
            dy = py - cy
            radius = math.hypot(dx, dy)
            if radius < 1.5:
                return 1.0
            angle = math.atan2(dy, dx)
            if style < -0.5:
                wave = arms * angle + radius * style_twist * 0.18 + phase
                return 0.5 + 0.5 * math.cos(wave)
            if style < 0.0:
                twist = 0.35 + abs(style_twist) * 0.3
                return 0.5 + 0.5 * math.cos(arms * (angle - radius * twist) + phase)
            if style < 0.5:
                return 0.5 + 0.5 * math.cos(arms * angle + phase)
            ring_radius = 4.0 + abs(style_twist) * 3.0
            ring_width = 1.0 + abs(genes[5]) * 0.8
            ring = math.exp(-((radius - ring_radius) / ring_width) ** 2)
            core = 0.8 * math.exp(-(radius / 1.7) ** 2)
            spokes = 0.7 * (0.5 + 0.5 * math.cos(arms * angle + phase))
            return max(ring, core, spokes)

        cells = {center}
        frontier: dict[tuple[int, int], float] = {}

        def offer(px: int, py: int) -> None:
            point = (px, py)
            if (
                point in cells
                or point in frontier
                or not (1 <= px < width - 1 and 1 <= py < height - 1)
                or self.grid[py, px] != EMPTY
                or point in blocked
                or point in forbidden
            ):
                return
            frontier[point] = score_at(px, py)

        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                offer(cx + dx, cy + dy)

        while len(cells) < target_size and frontier:
            top = heapq.nsmallest(
                4, frontier.items(), key=lambda item: (-item[1], item[0])
            )
            point = self.rng.choice([item[0] for item in top])
            frontier.pop(point, None)
            cells.add(point)
            px, py = point
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    offer(px + dx, py + dy)
        return cells

    @staticmethod
    def _morphology_score(
        genome: Genome, x: int, y: int, center_x: float, center_y: float
    ) -> float:
        dx = x - center_x
        dy = y - center_y
        radius = math.hypot(dx, dy)
        if radius < 1.5:
            return 1.0
        angle = math.atan2(dy, dx)
        genes = genome.shape_genes
        arms = 2 + round(abs(genes[2]) * 4)
        phase = genes[3] * math.pi
        style = genes[0]
        if style < -0.5:
            wave = arms * angle + radius * genes[4] * 0.18 + phase
            return 0.5 + 0.5 * math.cos(wave)
        if style < 0.0:
            twist = 0.35 + abs(genes[4]) * 0.3
            return 0.5 + 0.5 * math.cos(arms * (angle - radius * twist) + phase)
        if style < 0.5:
            return 0.5 + 0.5 * math.cos(arms * angle + phase)

        ring_radius = 4.0 + abs(genes[4]) * 3.0
        ring_width = 1.0 + abs(genes[5]) * 0.8
        ring = math.exp(-((radius - ring_radius) / ring_width) ** 2)
        core = 0.8 * math.exp(-(radius / 1.7) ** 2)
        spokes = 0.7 * (0.5 + 0.5 * math.cos(arms * angle + phase))
        return max(ring, core, spokes)

    def _write_cells(
        self, cells: set[tuple[int, int]], state: int, organism_id: int = 0
    ) -> None:
        for x, y in cells:
            self.grid[y, x] = state
            self.organism_ids[y, x] = organism_id
            self.cell_age[y, x] = 0.0

    def _allocate_organism_id(self) -> int:
        while self._next_organism_id in self.organisms:
            self._next_organism_id += 1
        organism_id = self._next_organism_id
        self._next_organism_id += 1
        return organism_id

    def _plant_targets(self) -> list[GridTarget]:
        targets = []
        for y, x in np.argwhere(self.grid == PLANT):
            targets.append(
                GridTarget(float(x), float(y), float(self.plant_energy[y, x]))
            )
        return targets

    @staticmethod
    def _distance_squared(first, second) -> float:
        dx = first.x - second.x
        dy = first.y - second.y
        return dx * dx + dy * dy

    @staticmethod
    def _steer(
        organism: Organism,
        actions: Actions,
        target,
        nearby_organisms: list[Organism] | None = None,
    ) -> None:
        turn = actions.turn * 0.08
        if target is not None:
            target_heading = math.atan2(target.y - organism.y, target.x - organism.x)
            difference = math.atan2(
                math.sin(target_heading - organism.heading),
                math.cos(target_heading - organism.heading),
            )
            attraction = 1.0 - 0.8 * organism.genome.exploration
            turn += max(-0.08, min(0.08, difference * 0.08)) * attraction
        peers = [
            other
            for other in nearby_organisms or ()
            if other.genome.diet == organism.genome.diet and other.alive
        ]
        if peers and organism.genome.gregariousness:
            peer_x = sum(other.x for other in peers) / len(peers)
            peer_y = sum(other.y for other in peers) / len(peers)
            social_heading = math.atan2(peer_y - organism.y, peer_x - organism.x)
            social_difference = math.atan2(
                math.sin(social_heading - organism.heading),
                math.cos(social_heading - organism.heading),
            )
            turn += (
                max(-0.05, min(0.05, social_difference * 0.05))
                * organism.genome.gregariousness
            )
        organism.heading = (organism.heading + turn) % math.tau

    def _nearby_plants(
        self,
        organism,
        plant_x: np.ndarray,
        plant_y: np.ndarray,
        plant_energy_values: np.ndarray,
        radius: float,
    ):
        if plant_x.size == 0:
            return []
        dx = plant_x - organism.x
        dy = plant_y - organism.y
        radius_squared = radius * radius
        indices = np.flatnonzero(dx * dx + dy * dy <= radius_squared)
        return [
            GridTarget(
                float(plant_x[index]),
                float(plant_y[index]),
                float(plant_energy_values[index]),
            )
            for index in indices
        ]

    def _nearby(self, organism, targets, radius: float):
        radius_squared = radius * radius
        return [
            target
            for target in targets
            if (target.x - organism.x) ** 2 + (target.y - organism.y) ** 2
            <= radius_squared
        ]

    def _feed(self, organism: Organism, actions: Actions) -> None:
        action_threshold = (
            0.35
            if organism.genome.diet == "herbivore"
            else PREDATION_ACTION_THRESHOLD
        )
        if (
            organism.energy >= organism.max_energy * 0.9
            or (
                actions.eat < action_threshold
                and organism.energy
                > organism.max_energy * HIBERNATION_ENERGY_FRACTION * 2
            )
        ):
            return
        if organism.genome.eats_plants:
            for x, y in organism.cells:
                for neighbor_x, neighbor_y in self._neighbors(x, y):
                    if self.grid[neighbor_y, neighbor_x] == PLANT:
                        self.grid[neighbor_y, neighbor_x] = EMPTY
                        self.plant_energy[neighbor_y, neighbor_x] = 0.0
                        organism.energy = min(
                            organism.max_energy,
                            organism.energy + PLANT_CELL_ENERGY,
                        )
                        return
            # No plant in reach: filter-feed on Lenia microbial mist.
            if self.systems.get("lenia", False):
                grazed_energy = 0.0
                for x, y in organism.cells:
                    if self.lenia.density_at(x, y) > LENIA_GRAZE_THRESHOLD:
                        grazed_energy += self.lenia.graze(x, y)
                        break
                if grazed_energy > 0.0:
                    organism.energy = min(
                        organism.max_energy, organism.energy + grazed_energy
                    )
                    if not organism.genome.hunts:
                        return
        if not organism.genome.hunts or organism.predation_cooldown > 0:
            return
        for prey in self._prey_in_reach(organism):
            success_chance = max(
                0.05,
                min(
                    0.95,
                    0.35
                    + organism.genome.aggression * 0.55
                    - prey.genome.armor * 0.4,
                ),
            )
            organism.predation_cooldown = PREDATION_COOLDOWN
            if self.rng.random() < success_chance:
                prey.health = max(
                    0.0,
                    prey.health - PREDATION_DAMAGE * (1.0 - 0.5 * prey.genome.armor),
                )
                organism.energy = min(
                    organism.max_energy,
                    organism.energy + PREDATION_ENERGY * 0.35,
                )
                if prey.health <= 0:
                    self._remove_organism(prey, count_death=True)
                    organism.energy = min(
                        organism.max_energy,
                        organism.energy + PREDATION_ENERGY * 0.65,
                    )
                    self.predations += 1
            else:
                organism.energy = max(0.0, organism.energy - 3.0)
            return

    def _prey_in_reach(self, hunter: Organism) -> list[Organism]:
        if not hunter.genome.hunts:
            return []
        prey_ids: set[int] = set()
        for x, y in hunter.cells:
            for dy in range(-PREDATION_RANGE, PREDATION_RANGE + 1):
                for dx in range(-PREDATION_RANGE, PREDATION_RANGE + 1):
                    if dx * dx + dy * dy > PREDATION_RANGE * PREDATION_RANGE:
                        continue
                    prey_x, prey_y = x + dx, y + dy
                    if not (0 <= prey_x < self.width and 0 <= prey_y < self.height):
                        continue
                    prey_id = int(self.organism_ids[prey_y, prey_x])
                    if prey_id and prey_id != hunter.organism_id:
                        prey_ids.add(prey_id)
        prey = []
        for prey_id in prey_ids:
            organism = self.organisms.get(prey_id)
            if (
                organism is not None
                and organism.alive
                and (
                    organism.genome.diet == "herbivore"
                    if hunter.genome.diet == "carnivore"
                    else organism.genome.diet != "carnivore"
                )
            ):
                prey.append(organism)
        return prey

    def _food_within_reach(self, organism: Organism) -> bool:
        if organism.genome.eats_plants and any(
            self.grid[neighbor_y, neighbor_x] == PLANT
            for x, y in organism.cells
            for neighbor_x, neighbor_y in self._neighbors(x, y)
        ):
            return True
        if (
            organism.genome.eats_plants
            and self.systems.get("lenia", False)
            and any(
                self.lenia.density_at(x, y) > LENIA_GRAZE_THRESHOLD
                for x, y in organism.cells
            )
        ):
            return True
        return bool(self._prey_in_reach(organism))

    def _hibernate(self, organism: Organism, dt: float) -> None:
        resting_cost = (
            organism.genome.metabolism * 0.02
            + len(organism.cells) * CELL_MAINTENANCE * 0.05
        ) * dt
        organism.energy = max(0.0, organism.energy - resting_cost)
        if organism.energy <= 0:
            organism.health = max(
                0.0, organism.health - HIBERNATION_HEALTH_DECAY * dt
            )

    def _photosynthesize(self, organism: Organism, dt: float) -> None:
        xs = np.fromiter((x for x, _ in organism.cells), dtype=np.intp)
        ys = np.fromiter((y for _, y in organism.cells), dtype=np.intp)
        co2_availability = self.chemistry.photosynthesize(
            xs,
            ys,
            self.daylight,
            dt,
            organism.genome.photosynthesis,
        )
        if co2_availability.size == 0:
            return
        energy_gain = (
            organism.genome.photosynthesis
            * len(organism.cells)
            * PHOTOSYNTHESIS_ENERGY_PER_CELL
            * self.daylight
            * dt
            * float(np.mean(co2_availability))
        )
        organism.energy = min(organism.max_energy, organism.energy + energy_gain)

    def _remove_organism(
        self, organism: Organism, count_death: bool = True
    ) -> None:
        if not organism.alive:
            return
        mask = self.organism_ids == organism.organism_id
        self.chemistry.waste[mask] += 0.04
        self.grid[mask] = EMPTY
        self.organism_ids[mask] = 0
        self.cell_age[mask] = 0.0
        self.trail[mask] = 1.0
        organism.alive = False
        self.organisms.pop(organism.organism_id, None)
        if count_death:
            self.deaths += 1

    def _evolve_animal_cells(self, actions_by_id: dict[int, Actions]) -> None:
        animals = self.grid == ANIMAL
        neighbors, potential = self._neighborhood(animals)
        shape_support = np.zeros(self.grid.shape, dtype=np.bool_)
        for organism in self.organisms.values():
            if not organism.cells:
                continue
            coords = np.asarray(list(organism.cells), dtype=np.int32)
            xs = coords[:, 0]
            ys = coords[:, 1]
            valid = (
                (xs >= 0)
                & (xs < self.width)
                & (ys >= 0)
                & (ys < self.height)
            )
            xs = xs[valid]
            ys = ys[valid]
            if xs.size == 0:
                continue
            alive_mask = self.grid[ys, xs] == ANIMAL
            if not np.any(alive_mask):
                continue
            xs = xs[alive_mask]
            ys = ys[alive_mask]
            center_x, center_y = organism.morphology_center
            scores = self._morphology_scores(
                organism.genome, xs, ys, center_x, center_y
            )
            shape_support[ys, xs] = scores >= 0.18
        smooth_survival = (
            (neighbors >= 1)
            & (neighbors <= 6)
            & (potential >= 0.15)
            & shape_support
        )
        life_survival = ((neighbors == 2) | (neighbors == 3)) & shape_support
        dormant_ids = [
            organism_id
            for organism_id, organism in self.organisms.items()
            if organism.dormant
        ]
        if dormant_ids:
            dormant_cells = animals & np.isin(self.organism_ids, dormant_ids)
        else:
            dormant_cells = np.zeros_like(animals)
        survives = animals & (smooth_survival | life_survival | dormant_cells)
        died = animals & ~survives
        self.grid[died] = EMPTY
        self.organism_ids[died] = 0
        self.cell_age[died] = 0.0
        self.chemistry.waste[died] += 0.04
        self.cell_deaths += int(np.count_nonzero(died))

        candidates = (self.grid == EMPTY) & (
            (neighbors == 3)
            | (
                (neighbors >= 2)
                & (potential >= LENIA_GROWTH_THRESHOLD - 0.15)
            )
        )
        cand_y, cand_x = np.nonzero(candidates)
        if cand_y.size == 0:
            return
        padded_ids = np.pad(self.organism_ids, 1, mode="constant", constant_values=0)
        offsets = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
        neighbor_ids = np.stack(
            [padded_ids[cand_y + 1 + dy, cand_x + 1 + dx] for dy, dx in offsets],
            axis=1,
        )
        max_ids = neighbor_ids.max(axis=1)
        consistent = np.all(
            (neighbor_ids == 0) | (neighbor_ids == max_ids[:, None]), axis=1
        )
        eligible = (max_ids > 0) & consistent
        if not np.any(eligible):
            return
        cand_x = cand_x[eligible]
        cand_y = cand_y[eligible]
        cand_ids = max_ids[eligible].astype(np.int64)
        valid_map = {}
        for raw_id in np.unique(cand_ids):
            oid = int(raw_id)
            organism = self.organisms.get(oid)
            if (
                organism is not None
                and organism.alive
                and not organism.dormant
                and organism.growth_cooldown <= 0
                and organism.energy >= CELL_GROWTH_COST
            ):
                valid_map[oid] = organism
        if not valid_map:
            return
        valid_mask = np.isin(cand_ids, np.fromiter(valid_map, dtype=np.int64))
        cand_x = cand_x[valid_mask]
        cand_y = cand_y[valid_mask]
        cand_ids = cand_ids[valid_mask]
        if cand_x.size == 0:
            return
        unique_ids = np.array(sorted(valid_map), dtype=np.int64)
        index = np.searchsorted(unique_ids, cand_ids)
        organisms = [valid_map[int(oid)] for oid in unique_ids]
        org_x = np.array([item.x for item in organisms], dtype=np.float64)[index]
        org_y = np.array([item.y for item in organisms], dtype=np.float64)[index]
        headings = np.array([item.heading for item in organisms], dtype=np.float64)[index]
        center_x = np.array([item.morphology_center[0] for item in organisms], dtype=np.float64)[index]
        center_y = np.array([item.morphology_center[1] for item in organisms], dtype=np.float64)[index]
        forwards = np.array(
            [
                actions_by_id[oid].forward if oid in actions_by_id else 0.5
                for oid in unique_ids
            ],
            dtype=np.float64,
        )[index]
        genes = np.array([item.genome.shape_genes for item in organisms], dtype=np.float64)[index]
        dx = cand_x.astype(np.float64) - center_x
        dy = cand_y.astype(np.float64) - center_y
        radius = np.hypot(dx, dy)
        angle = np.arctan2(dy, dx)
        arms = 2 + np.round(np.abs(genes[:, 2]) * 4)
        phase = genes[:, 3] * math.pi
        style = genes[:, 0]
        twist_gene = genes[:, 4]
        scores = np.zeros(cand_x.size, dtype=np.float64)
        mask = style < -0.5
        if np.any(mask):
            scores[mask] = 0.5 + 0.5 * np.cos(
                arms[mask] * angle[mask] + radius[mask] * twist_gene[mask] * 0.18 + phase[mask]
            )
        mask = (style >= -0.5) & (style < 0.0)
        if np.any(mask):
            twist = 0.35 + np.abs(twist_gene[mask]) * 0.3
            scores[mask] = 0.5 + 0.5 * np.cos(
                arms[mask] * (angle[mask] - radius[mask] * twist) + phase[mask]
            )
        mask = (style >= 0.0) & (style < 0.5)
        if np.any(mask):
            scores[mask] = 0.5 + 0.5 * np.cos(arms[mask] * angle[mask] + phase[mask])
        mask = style >= 0.5
        if np.any(mask):
            ring_radius = 4.0 + np.abs(twist_gene[mask]) * 3.0
            ring_width = 1.0 + np.abs(genes[mask, 5]) * 0.8
            ring = np.exp(-((radius[mask] - ring_radius) / ring_width) ** 2)
            core = 0.8 * np.exp(-(radius[mask] / 1.7) ** 2)
            spokes = 0.7 * (0.5 + 0.5 * np.cos(arms[mask] * angle[mask] + phase[mask]))
            scores[mask] = np.maximum(ring, np.maximum(core, spokes))
        scores = np.where(radius < 1.5, 1.0, scores)

        cell_dx = cand_x - org_x
        cell_dy = cand_y - org_y
        distance = np.maximum(1.0, np.hypot(cell_dx, cell_dy))
        facing = (cell_dx * np.cos(headings) + cell_dy * np.sin(headings)) / distance
        direction_bias = 0.1 + 0.9 * np.maximum(0.0, facing) * (0.35 + 0.65 * forwards)
        is_conway_birth = neighbors[cand_y, cand_x] == 3
        lenia_threshold = np.minimum(
            0.75,
            np.maximum(0.35, LENIA_GROWTH_THRESHOLD + genes[:, 0] * 0.08),
        )
        potential_ok = is_conway_birth | (potential[cand_y, cand_x] >= lenia_threshold)
        chance = direction_bias * (0.25 + 0.75 * scores)
        chance = np.where(is_conway_birth, chance, chance * 0.35)
        rolls = self._field_rng.random(cand_x.size)
        passing = np.flatnonzero((scores >= 0.18) & potential_ok & (rolls <= chance))
        if passing.size == 0:
            return
        order = self._field_rng.permutation(passing)
        divided: set[int] = set()
        cell_count = self.animal_cell_count
        for index_value in order:
            if cell_count >= MAX_CELL_COUNT:
                break
            x = int(cand_x[index_value])
            y = int(cand_y[index_value])
            organism_id = int(cand_ids[index_value])
            if organism_id in divided:
                continue
            organism = valid_map[organism_id]
            if self.grid[y, x] != EMPTY:
                continue
            self.grid[y, x] = ANIMAL
            self.organism_ids[y, x] = organism_id
            self.cell_age[y, x] = 0.0
            cell_count += 1
            organism.energy -= CELL_GROWTH_COST
            organism.migration_counter += 1
            if organism.migration_counter >= CELL_CRAWL_DIVISIONS:
                if self._shed_trailing_cell(organism, (x, y)):
                    cell_count -= 1
                    organism.migration_counter = 0
            organism.growth_cooldown = CELL_DIVISION_INTERVAL * max(
                0.5, 1.0 + organism.genome.shape_genes[1] * 0.35
            )
            divided.add(organism_id)

    @staticmethod
    def _morphology_scores(
        genome: Genome,
        xs: np.ndarray,
        ys: np.ndarray,
        center_x: float,
        center_y: float,
    ) -> np.ndarray:
        dx = xs.astype(np.float32) - center_x
        dy = ys.astype(np.float32) - center_y
        radius = np.hypot(dx, dy)
        angle = np.arctan2(dy, dx)
        genes = genome.shape_genes
        arms = 2 + round(abs(genes[2]) * 4)
        phase = genes[3] * math.pi
        style = genes[0]
        twist_gene = genes[4]
        if style < -0.5:
            wave = arms * angle + radius * twist_gene * 0.18 + phase
            scores = 0.5 + 0.5 * np.cos(wave)
        elif style < 0.0:
            twist = 0.35 + abs(twist_gene) * 0.3
            scores = 0.5 + 0.5 * np.cos(arms * (angle - radius * twist) + phase)
        elif style < 0.5:
            scores = 0.5 + 0.5 * np.cos(arms * angle + phase)
        else:
            ring_radius = 4.0 + abs(twist_gene) * 3.0
            ring_width = 1.0 + abs(genes[5]) * 0.8
            ring = np.exp(-((radius - ring_radius) / ring_width) ** 2)
            core = 0.8 * np.exp(-(radius / 1.7) ** 2)
            spokes = 0.7 * (0.5 + 0.5 * np.cos(arms * angle + phase))
            scores = np.maximum(ring, np.maximum(core, spokes))
        return np.where(radius < 1.5, 1.0, scores)

    def _move_organism(self, organism: Organism) -> bool:
        if organism.movement_cooldown > 0 or not organism.cells:
            return False
        dx = round(math.cos(organism.heading))
        dy = round(math.sin(organism.heading))
        if dx == 0 and dy == 0:
            return False
        old_cells = organism.cells
        new_cells = {(x + dx, y + dy) for x, y in old_cells}
        if any(
            x < 0 or x >= self.width or y < 0 or y >= self.height
            for x, y in new_cells
        ):
            if dx:
                organism.heading = (math.pi - organism.heading) % math.tau
            if dy:
                organism.heading = (-organism.heading) % math.tau
            organism.movement_cooldown = organism.movement_interval
            return False
        blocked = any(
            self.grid[neighbor_y, neighbor_x] == ANIMAL
            and self.organism_ids[neighbor_y, neighbor_x] != organism.organism_id
            for x, y in new_cells
            for neighbor_x, neighbor_y in {(x, y), *self._neighbors(x, y)}
        )
        if blocked:
            organism.heading = (
                organism.heading + self.rng.choice((-1, 1)) * math.pi / 2
            ) % math.tau
            organism.movement_cooldown = organism.movement_interval
            return False

        old_ages = {
            (x + dx, y + dy): self.cell_age[y, x] for x, y in old_cells
        }
        plants_touched = sum(self.grid[y, x] == PLANT for x, y in new_cells)
        for x, y in old_cells:
            self.grid[y, x] = EMPTY
            self.organism_ids[y, x] = 0
            self.cell_age[y, x] = 0.0
            if (x, y) not in new_cells:
                self.trail[y, x] = 1.0
        for x, y in new_cells:
            self.grid[y, x] = ANIMAL
            self.organism_ids[y, x] = organism.organism_id
            self.plant_energy[y, x] = 0.0
            self.cell_age[y, x] = old_ages[(x, y)]

        organism.refresh_cells(new_cells)
        center_x, center_y = organism.morphology_center
        organism.morphology_center = (center_x + dx, center_y + dy)
        if organism.genome.eats_plants and plants_touched:
            organism.energy = min(
                organism.max_energy,
                organism.energy + plants_touched * PLANT_CELL_ENERGY * 0.65,
            )
        organism.energy -= len(new_cells) * CELL_MOVEMENT_COST
        organism.movement_cooldown = organism.movement_interval
        return True

    def _grow_plants(self, dt: float) -> None:
        plants = self.grid == PLANT
        seasonal_growth = 0.25 + 0.75 * self.daylight
        plant_y, plant_x = np.where(plants)
        if plant_x.size:
            photo_efficiency = self.chemistry.photosynthesize(
                plant_x, plant_y, self.daylight, dt
            )
            nutrient_factor = np.clip(
                self.chemistry.nutrients[plant_y, plant_x] / 0.4, 0.0, 1.0
            )
            waste_factor = np.exp(-self.chemistry.waste[plant_y, plant_x])
            growth = (
                PLANT_GROWTH_RATE
                * self.daylight
                * dt
                * photo_efficiency
                * nutrient_factor
                * waste_factor
            )
            self.plant_energy[plant_y, plant_x] = np.minimum(
                PLANT_CELL_ENERGY,
                self.plant_energy[plant_y, plant_x] + growth,
            )
        plant_count = int(np.count_nonzero(plants))
        plant_limit = max(
            1, int(self.width * self.height * PLANT_COVERAGE_CAPACITY)
        )
        growth_budget = min(
            MAX_PLANT_GROWTH_PER_STEP, plant_limit - plant_count
        )
        if growth_budget <= 0:
            return
        neighbors, _ = self._neighborhood(plants)
        candidates = (
            (self.grid == EMPTY)
            & (neighbors >= 1)
            & (neighbors <= 3)
            & (self.chemistry.nutrients >= PLANT_NUTRIENT_COST)
        )
        cand_y, cand_x = np.nonzero(candidates)
        if cand_y.size == 0:
            return
        growth_chance = min(
            1.0,
            PLANT_GROWTH_RATE
            * seasonal_growth
            * dt
            * PLANT_SPREAD_FACTOR
            * (1.0 - plant_count / plant_limit),
        )
        order = self._field_rng.permutation(cand_y.size)
        rolls = self._field_rng.random(cand_y.size)
        grown = 0
        for index in order:
            if grown >= growth_budget:
                break
            if rolls[index] < growth_chance:
                y = int(cand_y[index])
                x = int(cand_x[index])
                self.grid[y, x] = PLANT
                self.plant_energy[y, x] = PLANT_CELL_ENERGY * 0.5
                self.chemistry.nutrients[y, x] -= PLANT_NUTRIENT_COST
                grown += 1

    def _try_reproduce(self, parent: Organism, desire: float) -> bool:
        if (
            not parent.genome.can_reproduce
            or desire < REPRODUCTION_ACTION_THRESHOLD
            or parent.age < REPRODUCTION_MIN_AGE
            or parent.energy < REPRODUCTION_MIN_ENERGY
            or parent.reproduction_cooldown > 0
            or len(parent.cells) < REPRODUCTION_MIN_CELLS
            or len(self.organisms) >= self.max_population
        ):
            return False
        child_genome = parent.genome.mutated(self.rng)
        child_genome.generation = parent.genome.generation + 1
        bud_pattern = self._find_bud_location(parent, child_genome)
        if bud_pattern is None:
            return False
        child_cells, morphology_center = bud_pattern

        child_seed = self.rng.randrange(1, 2**31)
        child_brain = Brain(child_seed, child_genome)
        child_id = self._allocate_organism_id()
        child = Organism(
            child_id,
            child_cells,
            child_genome,
            child_brain,
            self.width,
            self.height,
            REPRODUCTION_CHILD_ENERGY,
            child_seed,
        )
        child.morphology_center = morphology_center
        self.organisms[child_id] = child
        self._write_cells(child_cells, ANIMAL, child_id)
        parent.energy -= REPRODUCTION_ENERGY_COST
        parent.reproduction_cooldown = REPRODUCTION_COOLDOWN
        self.births += 1
        self.highest_generation = max(
            self.highest_generation, child_genome.generation
        )
        return True

    def _shed_trailing_cell(
        self, organism: Organism, newborn: tuple[int, int]
    ) -> bool:
        cells = {
            (x, y)
            for x, y in organism.cells
            if self.grid[y, x] == ANIMAL
            and self.organism_ids[y, x] == organism.organism_id
        }
        cells.add(newborn)
        if len(cells) <= 8:
            return False

        candidates = sorted(
            (
                (x - organism.x) * math.cos(organism.heading)
                + (y - organism.y) * math.sin(organism.heading),
                x,
                y,
            )
            for x, y in cells
            if (x, y) != newborn
        )
        for projection, x, y in candidates:
            if projection > -0.5:
                break
            remaining = cells - {(x, y)}
            start = next(iter(remaining))
            connected = {start}
            stack = [start]
            while stack:
                current_x, current_y = stack.pop()
                for neighbor in self._neighbors(current_x, current_y):
                    if neighbor in remaining and neighbor not in connected:
                        connected.add(neighbor)
                        stack.append(neighbor)
            if len(connected) == len(remaining):
                self.grid[y, x] = EMPTY
                self.organism_ids[y, x] = 0
                self.cell_age[y, x] = 0.0
                return True
        return False

    def _find_bud_location(
        self, parent: Organism, genome: Genome
    ) -> tuple[set[tuple[int, int]], tuple[int, int]] | None:
        target_size = self.rng.randint(
            max(12, INITIAL_SEED_MIN_CELLS // 2), INITIAL_SEED_MIN_CELLS
        )
        target_size = min(
            64, max(12, round(target_size * genome.body_size / CREATURE_RADIUS))
        )
        for radius in range(8, 21):
            for step in range(24):
                angle = math.tau * step / 24.0
                center_x = round(parent.x + math.cos(angle) * radius)
                center_y = round(parent.y + math.sin(angle) * radius)
                if not (1 <= center_x < self.width - 1 and 1 <= center_y < self.height - 1):
                    continue
                if self.grid[center_y, center_x] != EMPTY:
                    continue
                cells = self._build_morphology(
                    (center_x, center_y), genome, target_size, parent.cells
                )
                if len(cells) >= target_size * 0.8:
                    return cells, (center_x, center_y)
        return None

    def _connected_components_flat(self) -> list[list[int]]:
        width, height = self.width, self.height
        animal_flat = np.flatnonzero(self.grid.ravel() == ANIMAL)
        remaining = set(int(index) for index in animal_flat)
        offsets = (
            (-1, -1), (0, -1), (1, -1),
            (-1, 0),            (1, 0),
            (-1, 1),  (0, 1),   (1, 1),
        )
        components: list[list[int]] = []
        while remaining:
            start = remaining.pop()
            component = [start]
            stack = [start]
            while stack:
                index = stack.pop()
                y, x = divmod(index, width)
                for dx, dy in offsets:
                    nx = x + dx
                    ny = y + dy
                    if 0 <= nx < width and 0 <= ny < height:
                        neighbor = ny * width + nx
                        if neighbor in remaining:
                            remaining.remove(neighbor)
                            component.append(neighbor)
                            stack.append(neighbor)
            components.append(component)
        return components

    def _synchronize_organisms(self) -> None:
        width, height = self.width, self.height
        components = self._connected_components_flat()
        old_organisms = self.organisms
        ids_flat = self.organism_ids.ravel()
        animal_flat = self.grid.ravel() == ANIMAL
        observed_ids = {
            int(value) for value in np.unique(ids_flat[animal_flat]) if value > 0
        }
        for organism_id, organism in old_organisms.items():
            if organism_id not in observed_ids and organism.alive:
                organism.alive = False
                self.deaths += 1

        next_organisms: dict[int, Organism] = {}
        updated_flat = np.zeros(width * height, dtype=self.organism_ids.dtype)
        used_ids: set[int] = set()
        consumed_energy_ids: set[int] = set()
        for component in sorted(components, key=len, reverse=True):
            component_arr = np.asarray(component, dtype=np.intp)
            comp_ids = ids_flat[component_arr]
            nonzero = comp_ids[comp_ids > 0]
            if nonzero.size:
                unique_ids, counts = np.unique(nonzero, return_counts=True)
                pairs = sorted(
                    ((int(i), int(c)) for i, c in zip(unique_ids, counts)),
                    key=lambda item: (-item[1], item[0]),
                )
            else:
                pairs = []
            available_ids = [
                organism_id
                for organism_id, _ in pairs
                if organism_id in old_organisms and organism_id not in used_ids
            ]
            cells = {(index % width, index // width) for index in component}
            if available_ids:
                organism_id = available_ids[0]
                organism = old_organisms[organism_id]
                merged_ids = [
                    previous_id
                    for previous_id, _ in pairs
                    if previous_id in old_organisms
                    and previous_id not in consumed_energy_ids
                ]
                used_ids.add(organism_id)
                consumed_energy_ids.update(merged_ids)
                merged_energy = (
                    sum(
                        old_organisms[previous_id].energy
                        for previous_id in merged_ids
                    )
                    if len(merged_ids) > 1
                    else None
                )
            else:
                parent_id = pairs[0][0] if pairs else 0
                parent = old_organisms.get(parent_id)
                if parent is None:
                    brain_seed = self.rng.randrange(1, 2**31)
                    brain = Brain(brain_seed)
                    genome = Genome.from_brain(brain, brain_seed)
                    genome.author = "wild"
                    self._ensure_species_identity(genome, origin="wild")
                    energy = CREATURE_STARTING_ENERGY
                else:
                    genome = parent.genome.mutated(self.rng)
                    genome.generation = parent.genome.generation + 1
                    brain_seed = self.rng.randrange(1, 2**31)
                    brain = Brain(brain_seed, genome)
                    energy = parent.energy * 0.3
                    parent.energy -= energy
                organism_id = self._allocate_organism_id()
                organism = Organism(
                    organism_id,
                    cells,
                    genome,
                    brain if len(cells) >= BRAIN_FORMATION_CELLS else None,
                    width,
                    height,
                    energy,
                    brain_seed,
                )
                merged_energy = None
                self.births += 1
                self.highest_generation = max(
                    self.highest_generation, genome.generation
                )

            organism.refresh_cells(cells)
            if merged_energy is not None:
                organism.energy = min(organism.max_energy, merged_energy)
            if organism.brain is None and len(cells) >= BRAIN_FORMATION_CELLS:
                organism.brain = Brain(organism.visual_seed, organism.genome)
            next_organisms[organism_id] = organism
            updated_flat[component_arr] = organism_id

        self.organisms = next_organisms
        self.organism_ids = updated_flat.reshape(height, width)

    def _connected_components(self) -> list[set[tuple[int, int]]]:
        width = self.width
        return [
            {(index % width, index // width) for index in component}
            for component in self._connected_components_flat()
        ]

    def _neighborhood(self, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        padded = np.pad(mask, 1, mode="constant")
        neighbors = np.zeros(mask.shape, dtype=np.uint8)
        potential = np.zeros(mask.shape, dtype=np.float32)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                values = padded[
                    1 + dy : 1 + dy + self.height,
                    1 + dx : 1 + dx + self.width,
                ]
                neighbors += values
                weight = (
                    LENIA_DIAGONAL_WEIGHT if dx != 0 and dy != 0 else 1.0
                )
                potential += values * weight
        potential = np.exp(-((potential - 2.8) / 1.8) ** 2)
        return neighbors, potential

    def _neighbors(self, x: int, y: int):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                neighbor_x = x + dx
                neighbor_y = y + dy
                if 0 <= neighbor_x < self.width and 0 <= neighbor_y < self.height:
                    yield neighbor_x, neighbor_y

    # ------------------------------------------------- community / lineages
    def _ensure_species_identity(self, genome: Genome, origin: str = "wild") -> dict:
        if not genome.species_name:
            self._wild_counter += 1
            genome.species_name = f"Wild {self._wild_counter}"
        name = genome.species_name
        record = self.species_records.get(name)
        if record is None:
            record = {
                "name": name,
                "author": genome.author or "nature",
                "description": genome.description or "",
                "origin": origin,
                "introduced_at": round(self.elapsed, 2),
                "extinct_at": None,
                "alive": True,
                "releases": 1 if origin in ("community", "primordial") else 0,
                "current_population": 0,
                "peak_population": 0,
                "max_generation": genome.generation,
                "extinctions": 0,
            }
            self.species_records[name] = record
        else:
            if origin == "community":
                record["author"] = genome.author or record.get("author", "community")
                if genome.description:
                    record["description"] = genome.description
                record["releases"] = int(record.get("releases", 0)) + 1
                if not record.get("alive", True):
                    record["alive"] = True
                    record["extinct_at"] = None
                record["alive"] = True
            record["author"] = record.get("author") or genome.author
        return record

    def spawn_creature(
        self,
        template: CreatureTemplate | dict,
        copies: int = 1,
        near: tuple[int, int] | None = None,
    ) -> list[Organism]:
        """Release one or more author-designed creatures into the world.

        This is the only moment a community member influences the creature:
        its DNA is fixed before release.  From then on the simulation's own
        brains, physics and ecosystem decide what happens.
        """
        if isinstance(template, dict):
            template = CreatureTemplate.from_dict(template)
        if not isinstance(template, CreatureTemplate):
            raise TypeError("template must be a CreatureTemplate or dict")
        spawned: list[Organism] = []
        for _ in range(max(0, int(copies))):
            if len(self.organisms) >= self.max_population:
                break
            genome = template.build_genome()
            record = self._ensure_species_identity(genome, origin="community")
            seed_pattern = self._find_empty_seed(genome, center=near)
            if seed_pattern is None:
                record["releases"] = max(0, int(record.get("releases", 1)) - 1)
                break
            cells, morphology_center = seed_pattern
            organism_id = self._allocate_organism_id()
            brain_seed = self.rng.randrange(1, 2**31)
            brain = Brain(brain_seed, genome)
            organism = Organism(
                organism_id,
                cells,
                genome,
                brain,
                self.width,
                self.height,
                CREATURE_STARTING_ENERGY,
                brain_seed,
            )
            organism.energy = min(template.starting_energy, organism.max_energy)
            organism.morphology_center = morphology_center
            self.organisms[organism_id] = organism
            self._write_cells(cells, ANIMAL, organism_id)
            record["current_population"] = record.get("current_population", 0) + 1
            record["peak_population"] = max(
                record.get("peak_population", 0), record["current_population"]
            )
            if self.systems.get("lenia", False):
                for cell_x, cell_y in cells:
                    self.lenia.clear_around_world_cell(cell_x, cell_y, radius=0)
            self._seen_organism_ids.add(organism_id)
            spawned.append(organism)
        return spawned

    def _update_species_status(self) -> None:
        if not self.species_records and not self.organisms:
            return
        counts: dict[str, int] = {}
        peaks: dict[str, int] = {}
        gens: dict[str, int] = {}
        for organism in self.organisms.values():
            if not organism.alive:
                continue
            name = organism.genome.species_name
            if not name:
                self._ensure_species_identity(organism.genome, origin="wild")
                name = organism.genome.species_name
            counts[name] = counts.get(name, 0) + 1
            gens[name] = max(gens.get(name, 0), organism.genome.generation)
        for name, record in self.species_records.items():
            current = counts.get(name, 0)
            record["current_population"] = current
            record["peak_population"] = max(record.get("peak_population", 0), current)
            record["max_generation"] = max(record.get("max_generation", 0), gens.get(name, 0))
            if record.get("alive", True) and current == 0:
                record["alive"] = False
                record["extinct_at"] = round(self.elapsed, 2)
                record["extinctions"] = int(record.get("extinctions", 0)) + 1
                self.extinctions += 1

    def species_report(self) -> list[dict]:
        self._update_species_status()
        records = [dict(record) for record in self.species_records.values()]
        records.sort(key=lambda item: (not item.get("alive", False), item.get("name", "")))
        return records

    def _record_history(self, dt: float, force: bool = False) -> None:
        self._history_accumulator += dt
        if not force and self._history_accumulator < HISTORY_INTERVAL:
            return
        self._history_accumulator = 0.0
        herbivores = sum(
            organism.genome.diet == "herbivore" for organism in self.organisms.values()
        )
        carnivores = sum(
            organism.genome.diet == "carnivore" for organism in self.organisms.values()
        )
        self.history["plants"].append(self.plant_count)
        self.history["organisms"].append(len(self.organisms))
        self.history["tierra"].append(self.tierra.population)
        self.history["avida"].append(self.avida.population)
        self.history["tasks"].append(len(self.avida.tasks_seen))
        self.history["particles"].append(self.particles.count)
        self.history["boids"].append(self.boids.count)
        self.history["lenia"].append(round(self.lenia.mean_density, 4))
        if herbivores < 0 or carnivores < 0:  # pragma: no cover - defensive
            pass

    def summary(self) -> dict:
        """Return a JSON-friendly snapshot of every subsystem."""
        herbivores = sum(
            organism.genome.diet == "herbivore" for organism in self.organisms.values()
        )
        carnivores = sum(
            organism.genome.diet == "carnivore" for organism in self.organisms.values()
        )
        omnivores = len(self.organisms) - herbivores - carnivores
        dormant = sum(organism.dormant for organism in self.organisms.values())
        sun_users = sum(
            organism.genome.photosynthesis >= 0.65 for organism in self.organisms.values()
        )
        living_species = sum(
            record.get("alive", False) for record in self.species_records.values()
        )
        return {
            "time": round(self.elapsed, 2),
            "daylight": self.daylight,
            "systems": dict(self.systems),
            "lenia": self.lenia.stats(),
            "tierra": self.tierra.stats(),
            "avida": self.avida.stats(),
            "particles": self.particles.stats(),
            "boids": self.boids.stats(),
            "ecosystem": {
                "organisms": len(self.organisms),
                "plants": self.plant_count,
                "animal_cells": self.animal_cell_count,
                "herbivores": herbivores,
                "carnivores": carnivores,
                "omnivores": omnivores,
                "dormant": dormant,
                "sun_users": sun_users,
                "births": self.births,
                "deaths": self.deaths,
                "highest_generation": self.highest_generation,
                "pollinated": self.pollinated,
                "living_species": living_species,
                "extinct_species": self.extinctions,
            },
            "digital_flux_total": self.digital_flux_total,
        }
