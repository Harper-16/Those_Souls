"""Cell-grid world with local growth rules and connected organisms."""

from bisect import bisect_left
from collections import Counter, deque
import heapq
import math
import random
import secrets
from typing import NamedTuple

import numpy as np

try:
    import warnings as _warnings

    with _warnings.catch_warnings():
        _warnings.simplefilter("ignore")
        from scipy import ndimage as _ndimage
except Exception:  # pragma: no cover - optional acceleration
    _ndimage = None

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
    CELL_ENERGY_CAPACITY,
    CELL_GROWTH_COST,
    CELL_MAINTENANCE,
    CELL_MOVEMENT_COST,
    CREATURE_MAX_ENERGY,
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
    LENIA_GRAZE_AMOUNT,
    LENIA_GRAZE_ENERGY,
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
NEIGHBOR_OFFSETS = (
    (-1, -1), (0, -1), (1, -1),
    (-1, 0),           (1, 0),
    (-1, 1),  (0, 1),  (1, 1),
)
PREDATION_OFFSETS = tuple(
    (dx, dy)
    for dy in range(-PREDATION_RANGE, PREDATION_RANGE + 1)
    for dx in range(-PREDATION_RANGE, PREDATION_RANGE + 1)
    if (dx != 0 or dy != 0)
    and dx * dx + dy * dy <= PREDATION_RANGE * PREDATION_RANGE
)


def _build_neighbor_connected_table() -> bytes:
    """Lookup table: are a cell's present 8-neighbours locally connected?"""
    adjacency = [0] * 8
    for index, (dx1, dy1) in enumerate(NEIGHBOR_OFFSETS):
        mask = 0
        for other, (dx2, dy2) in enumerate(NEIGHBOR_OFFSETS):
            if index != other and abs(dx1 - dx2) <= 1 and abs(dy1 - dy2) <= 1:
                mask |= 1 << other
        adjacency[index] = mask
    table = bytearray(256)
    table[0] = 1
    for mask in range(1, 256):
        seen = mask & -mask
        frontier = seen
        while frontier:
            bits = frontier
            expanded = 0
            while bits:
                lowest = bits & -bits
                expanded |= adjacency[lowest.bit_length() - 1]
                bits -= lowest
            frontier = expanded & mask & ~seen
            seen |= frontier
        table[mask] = 1 if seen == mask else 0
    return bytes(table)


_NEIGHBOR_CONNECTED = _build_neighbor_connected_table()
_DEFAULT_ACTIONS = interpret([0.0] * 8)


def _morphology_scores_vectorized(
    genes: np.ndarray, dx: np.ndarray, dy: np.ndarray
) -> np.ndarray:
    """Compute morphology membership scores for a batch of cells."""
    radius = np.hypot(dx, dy)
    angle = np.arctan2(dy, dx)
    arms = 2 + np.round(np.abs(genes[:, 2]) * 4)
    phase = genes[:, 3] * math.pi
    style = genes[:, 0]
    twist_gene = genes[:, 4]
    arg = arms * angle + phase
    wave_mask = style < -0.5
    if np.any(wave_mask):
        arg[wave_mask] += radius[wave_mask] * twist_gene[wave_mask] * 0.18
    spiral_mask = (style >= -0.5) & (style < 0.0)
    if np.any(spiral_mask):
        twist = 0.35 + np.abs(twist_gene[spiral_mask]) * 0.3
        arg[spiral_mask] -= arms[spiral_mask] * radius[spiral_mask] * twist
    scores = 0.5 + 0.5 * np.cos(arg)
    ring_mask = style >= 0.5
    if np.any(ring_mask):
        ring_radius = 4.0 + np.abs(twist_gene[ring_mask]) * 3.0
        ring_width = 1.0 + np.abs(genes[ring_mask, 5]) * 0.8
        ring = np.exp(-((radius[ring_mask] - ring_radius) / ring_width) ** 2)
        core = 0.8 * np.exp(-(radius[ring_mask] / 1.7) ** 2)
        spokes = 0.7 * scores[ring_mask]
        scores[ring_mask] = np.maximum(ring, np.maximum(core, spokes))
    scores[radius < 1.5] = 1.0
    return scores


def _morphology_score_scalar(
    genes: tuple[float, ...], dx: float, dy: float
) -> float:
    """Scalar morphology score for small batches of cells.

    Follows the same operation order as ``_morphology_scores_vectorized``;
    callers re-check borderline values with the vectorized path.
    """
    radius = math.hypot(dx, dy)
    if radius < 1.5:
        return 1.0
    angle = math.atan2(dy, dx)
    arms = 2 + round(abs(genes[2]) * 4)
    phase = genes[3] * math.pi
    style = genes[0]
    twist_gene = genes[4]
    arg = arms * angle + phase
    if style < -0.5:
        arg += radius * twist_gene * 0.18
    elif style < 0.0:
        twist = 0.35 + abs(twist_gene) * 0.3
        arg -= arms * radius * twist
    score = 0.5 + 0.5 * math.cos(arg)
    if style >= 0.5:
        ring_radius = 4.0 + abs(twist_gene) * 3.0
        ring_width = 1.0 + abs(genes[5]) * 0.8
        ring = math.exp(-((radius - ring_radius) / ring_width) ** 2)
        core = 0.8 * math.exp(-(radius / 1.7) ** 2)
        spokes = 0.7 * score
        return max(ring, max(core, spokes))
    return score


class GridTarget(NamedTuple):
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
        pad_radius = PREDATION_RANGE
        self._id_pad = np.zeros(
            (height + 2 * pad_radius, width + 2 * pad_radius),
            dtype=self.organism_ids.dtype,
        )
        self._id_pad_radius = pad_radius
        self._id_pad_width = width + 2 * pad_radius
        self._id_pad_interior = self._id_pad[
            pad_radius : pad_radius + height,
            pad_radius : pad_radius + width,
        ]
        self._id_pad_flat = self._id_pad.ravel()
        pad_width = width + 2 * pad_radius
        self._predation_strides = tuple(
            dy * pad_width + dx for dx, dy in PREDATION_OFFSETS
        )
        self._mask_pad = np.zeros((height + 2, width + 2), dtype=np.uint8)
        self._cardinal_buf = np.empty((height, width), dtype=np.uint8)
        self._diagonal_buf = np.empty((height, width), dtype=np.uint8)
        self._neighbors_buf = np.empty((height, width), dtype=np.uint8)
        self._count_buf = np.empty((height, width), dtype=np.uint8)
        self._weighted_buf = np.empty((height, width), dtype=np.float32)
        self._potential_buf = np.zeros((height, width), dtype=np.float32)
        # The Lenia potential depends only on the 3x3 cardinal/diagonal
        # neighbour counts, so precompute the exact float32 mapping once.
        pot_card = np.repeat(np.arange(9, dtype=np.uint8), 9)
        pot_diag = np.tile(np.arange(9, dtype=np.uint8), 9)
        pot_lut = pot_diag.astype(np.float32)
        pot_lut *= np.float32(LENIA_DIAGONAL_WEIGHT)
        pot_lut += pot_card
        pot_lut -= np.float32(2.8)
        pot_lut *= np.float32(1.0 / 1.8)
        np.square(pot_lut, out=pot_lut)
        np.negative(pot_lut, out=pot_lut)
        np.exp(pot_lut, out=pot_lut)
        self._potential_lut = pot_lut.reshape(9, 9)
        self._id_lookup_capacity = 0
        self._id_lookup_gen = 0
        self._id_lookup_stamp = np.zeros(0, dtype=np.int64)
        self._id_lookup_row = np.zeros(0, dtype=np.intp)
        self._neighbor_padded_offsets = tuple(
            dy * (width + 2) + dx for dx, dy in NEIGHBOR_OFFSETS
        )
        self._neighbor_padded_bits = tuple(
            (offset, 1 << bit)
            for bit, offset in enumerate(self._neighbor_padded_offsets)
        )
        self._plant_pad_offsets = tuple(
            dy * (width + 2) + dx for dx, dy in NEIGHBOR_OFFSETS
        )
        self._plant_pad_strides = np.asarray(
            self._plant_pad_offsets, dtype=np.intp
        )
        pad_width = width + 2 * pad_radius
        self._evolve_neighbor_strides = np.asarray(
            [dy * pad_width + dx for dx, dy in NEIGHBOR_OFFSETS],
            dtype=np.intp,
        )
        self._neighbor_bits = tuple(1 << bit for bit in range(8))
        self._predation_strides_arr = np.asarray(
            self._predation_strides, dtype=np.intp
        )
        self._plant_pad_buf = np.zeros(
            (height + 2, width + 2), dtype=np.uint8
        )
        self._coarse_expand_buf: np.ndarray | None = None
        self._coarse_expand_patterns: list[tuple[int, int]] = []
        self._label_structure = np.ones((3, 3), dtype=bool)
        self._label_buf = (
            np.empty((height, width), dtype=np.int32)
            if _ndimage is not None
            else None
        )
        self._visit_marks = [0] * ((height + 2) * (width + 2))
        self._visit_generation = 0
        self._shed_removed_cell: tuple[int, int] | None = None
        self._sync_full_needed = False
        self._death_removed_orgs: set[int] | None = None
        self._animal_buf = np.empty((height, width), dtype=np.bool_)
        self._shape_support_buf = np.empty((height, width), dtype=np.bool_)
        self._plant_mask_buf = np.empty((height, width), dtype=np.bool_)
        self._grow_mask_buf = np.empty((height, width), dtype=np.bool_)
        self._grow_tmp_buf = np.empty((height, width), dtype=np.bool_)
        self._mask_vertical = np.empty((height, width + 2), dtype=np.uint8)
        flat_indices = np.arange(width * height, dtype=np.intp)
        flat_y = flat_indices // width
        self._flat_row_lut = flat_y
        self._flat_col_lut = flat_indices % width
        self._padded_code_lut = (
            flat_indices + (flat_y << 1) + (width + 3)
        )
        self._id_pad_code_lut = (
            flat_indices
            + flat_y * (pad_width - width)
            + pad_radius * pad_width
            + pad_radius
        )
        self.chemistry = Chemistry(width, height)
        self._plant_pad: np.ndarray | None = None
        self._plant_near: np.ndarray | None = None
        self._plant_near_counts: np.ndarray | None = None
        self._nearby_plant_d2 = np.empty((0, 0), dtype=np.float32)
        self._nearby_plant_dy = np.empty((0, 0), dtype=np.float32)
        candidate_capacity = width * height
        self._evolve_candidate_ids = np.empty(
            candidate_capacity, dtype=self.organism_ids.dtype
        )
        self._evolve_candidate_total = np.empty(candidate_capacity, dtype=np.int32)
        self._evolve_candidate_count = np.empty(candidate_capacity, dtype=np.int32)
        self._evolve_candidate_column = np.empty(
            candidate_capacity, dtype=self.organism_ids.dtype
        )
        self._evolve_candidate_nonzero = np.empty(candidate_capacity, dtype=np.bool_)
        self._evolve_candidate_index = np.empty(candidate_capacity, dtype=np.intp)
        self._evolve_neighbor_indices = np.empty(
            (8, candidate_capacity), dtype=np.intp
        )
        self._evolve_neighbor_columns = np.empty(
            (8, candidate_capacity), dtype=self.organism_ids.dtype
        )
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
        self._lenia_max_x = max(0, (width + LENIA_SCALE - 1) // LENIA_SCALE - 1)
        self._lenia_max_y = max(0, (height + LENIA_SCALE - 1) // LENIA_SCALE - 1)
        self._lenia_x_lut = np.clip(
            np.arange(width, dtype=np.intp) // LENIA_SCALE,
            0,
            self._lenia_max_x,
        )
        self._lenia_y_lut = np.clip(
            np.arange(height, dtype=np.intp) // LENIA_SCALE,
            0,
            self._lenia_max_y,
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
        scale = self.lenia.scale
        return field[::scale, ::scale].astype(np.float32)

    def _coarse_expanded(self, delta: np.ndarray) -> np.ndarray | None:
        scale = LENIA_SCALE
        sh, sw = delta.shape
        if sh * scale != self.height or sw * scale != self.width:
            return None
        buf = self._coarse_expand_buf
        if buf is None or buf.shape != delta.repeat(scale, axis=0).repeat(scale, axis=1).shape:
            buf = np.empty((sh * scale, sw * scale), dtype=np.float32)
            self._coarse_expand_buf = buf
            self._coarse_expand_patterns = [
                (oy, ox) for oy in range(scale) for ox in range(scale)
            ]
        for oy, ox in self._coarse_expand_patterns:
            buf[oy::scale, ox::scale] = delta
        return buf

    def _apply_coarse_delta(self, field: np.ndarray, delta: np.ndarray) -> None:
        expanded = self._coarse_expanded(delta)
        if expanded is not None:
            field += expanded
            return
        expanded = np.repeat(delta, LENIA_SCALE, axis=0)
        expanded = np.repeat(expanded, LENIA_SCALE, axis=1)
        field += expanded[: self.height, : self.width]

    def _apply_coarse_delta_pair(
        self, first: np.ndarray, second: np.ndarray, delta: np.ndarray
    ) -> None:
        expanded = self._coarse_expanded(delta)
        if expanded is not None:
            first -= expanded
            second += expanded
            return
        expanded = np.repeat(delta, LENIA_SCALE, axis=0)
        expanded = np.repeat(expanded, LENIA_SCALE, axis=1)
        expanded = expanded[: self.height, : self.width]
        first -= expanded
        second += expanded

    def _step_lenia(self, dt: float) -> None:
        coarse_nutrients = self._coarse_field(self.chemistry.nutrients)
        coarse_co2 = self._coarse_field(self.chemistry.carbon_dioxide)
        self.lenia.advance(dt, resource=coarse_nutrients)
        consumed = self.lenia.consume_resources(coarse_nutrients, dt)
        uptake = self.lenia.gas_exchange(coarse_co2, self.daylight, dt)
        if np.any(consumed):
            self._apply_coarse_delta(self.chemistry.nutrients, -consumed)
        if np.any(uptake):
            self._apply_coarse_delta_pair(
                self.chemistry.carbon_dioxide, self.chemistry.oxygen, uptake
            )
        nutrients = self.chemistry.nutrients
        if nutrients.min() < 0.0:
            np.clip(nutrients, 0.0, None, out=nutrients)
        oxygen = self.chemistry.oxygen
        if oxygen.min() < 0.0:
            np.clip(oxygen, 0.0, None, out=oxygen)
        carbon_dioxide = self.chemistry.carbon_dioxide
        if carbon_dioxide.min() < 0.0:
            np.clip(carbon_dioxide, 0.0, None, out=carbon_dioxide)

    def _step_boids(self, dt: float) -> None:
        threats = None
        if self.systems["ecosystem"] and self.organisms:
            threats = [
                (organism.x, organism.y)
                for organism in self.organisms.values()
                if organism.alive and organism.hunts and organism.is_carnivore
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
        rng = self.rng
        width = self.width
        height = self.height
        rate = BOID_POLLINATION_RATE * dt
        waste = self.chemistry.waste
        nutrients = self.chemistry.nutrients
        grid = self.grid
        plant_energy = self.plant_energy
        for bx, by in self.boids.positions.tolist():
            if rng.random() >= rate:
                continue
            px = int(bx) % width
            py = int(by) % height
            # A small nutrient dropping from passing pollinators.
            guano = waste[py, px] + BOID_GUANO_RATE
            waste[py, px] = 1.5 if guano > 1.5 else guano
            if rng.random() >= BOID_POLLINATION_CHANCE:
                continue
            if grid[py, px] != EMPTY:
                continue
            if nutrients[py, px] < PLANT_NUTRIENT_COST * 1.5:
                continue
            if plant_count >= plant_limit:
                break
            grid[py, px] = PLANT
            plant_energy[py, px] = PLANT_CELL_ENERGY * 0.5
            nutrients[py, px] -= PLANT_NUTRIENT_COST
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
        self._id_pad_interior[:] = self.organism_ids
        self.trail *= math.exp(-TRAIL_FADE_RATE * dt)
        animal_mask = self._animal_buf
        np.equal(self.grid, ANIMAL, out=animal_mask)
        animal_cells = np.flatnonzero(animal_mask.ravel())
        self.cell_age.ravel()[animal_cells] += dt
        organisms = list(self.organisms.values())
        organism_count = len(organisms)
        plant_mask = self._plant_mask_buf
        np.equal(self.grid, PLANT, out=plant_mask)
        plant_flat = np.flatnonzero(plant_mask.ravel())
        plant_y = self._flat_row_lut[plant_flat]
        plant_x = self._flat_col_lut[plant_flat]
        plant_energy_values = self.plant_energy.ravel()[plant_flat]
        plant_pad = self._plant_pad_buf
        plant_pad[1:-1, 1:-1] = plant_mask
        self._plant_pad = plant_pad
        height = self.height
        width = self.width
        near_counts = self._count_buf
        vertical = self._mask_vertical
        np.add(plant_pad[0:height, :], plant_pad[1 : height + 1, :], out=vertical)
        vertical += plant_pad[2 : height + 2, :]
        np.add(vertical[:, 0:width], vertical[:, 1 : width + 1], out=near_counts)
        near_counts += vertical[:, 2 : width + 2]
        self._plant_near_counts = near_counts.ravel()
        nearby_plants_all = self._nearby_plants_batch(
            organisms, plant_x, plant_y, plant_energy_values
        )
        nearby_index_lists = self._nearby_organism_indices(organisms)
        actions_by_id: dict[int, Actions] = {}
        energy_before = [0.0] * organism_count
        cells_before = [0] * organism_count

        # Respiration for every living organism with cells in one batch.
        respire_indices: list[int] = []
        respire_flat_parts: list[np.ndarray] = []
        respire_activities: list[float] = []
        respire_counts: list[int] = []
        for org_index, organism in enumerate(organisms):
            if not organism.alive:
                continue
            xs = organism.cell_xs
            if xs.size == 0:
                continue
            respire_indices.append(org_index)
            respire_flat_parts.append(organism._flat_cells)
            respire_activities.append(0.15 if organism.dormant else 1.0)
            respire_counts.append(int(xs.size))
        respire_availability = [1.0] * organism_count
        if respire_indices:
            respire_values = self.chemistry.respire_many_flat(
                np.concatenate(respire_flat_parts),
                dt,
                np.asarray(respire_activities, dtype=np.float64),
                np.asarray(respire_counts, dtype=np.intp),
            )
            for org_index, value in zip(respire_indices, respire_values):
                respire_availability[org_index] = float(value)

        # Measure photosynthesis up front for active photosynthesizers.  The
        # chemistry scatter itself is applied after the loop only for the
        # organisms that actually reach photosynthesis, so hibernation and
        # predation mid-tick stay faithful to the original ordering.
        photo_candidates: list[Organism] = []
        photo_flat_parts: list[np.ndarray] = []
        photo_efficiencies: list[float] = []
        photo_counts_list: list[int] = []
        photo_index_by_index = [-1] * organism_count
        for org_index, organism in enumerate(organisms):
            if (
                not organism.alive
                or organism.dormant
                or organism.genome.photosynthesis <= 0.0
            ):
                continue
            xs = organism.cell_xs
            if xs.size == 0:
                continue
            photo_index_by_index[org_index] = len(photo_candidates)
            photo_candidates.append(organism)
            photo_flat_parts.append(organism._flat_cells)
            photo_efficiencies.append(organism.genome.photosynthesis)
            photo_counts_list.append(int(xs.size))
        photo_actual = np.zeros(len(photo_candidates), dtype=np.bool_)
        photo_means: np.ndarray | None = None
        photo_uptake: np.ndarray | None = None
        photo_flat: np.ndarray | None = None
        photo_counts: np.ndarray | None = None
        if photo_candidates:
            photo_flat = np.concatenate(photo_flat_parts)
            photo_counts = np.asarray(photo_counts_list, dtype=np.intp)
            photo_means, photo_uptake = (
                self.chemistry.photosynthesis_uptake_many_flat(
                    photo_flat,
                    self.daylight,
                    dt,
                    np.asarray(photo_efficiencies, dtype=np.float64),
                    photo_counts,
                )
            )

        steer = self._steer
        feed = self._feed
        photosynthesize = self._photosynthesize
        food_within_reach = self._food_within_reach
        hibernate = self._hibernate
        remove_organism = self._remove_organism
        default_actions = _DEFAULT_ACTIONS
        for org_index, organism in enumerate(organisms):
            if not organism.alive:
                continue
            organism_id = organism.organism_id
            energy_before[org_index] = organism.energy
            cells_before[org_index] = len(organism.cells)
            organism.age += dt
            oxygen_availability = respire_availability[org_index]
            if oxygen_availability < 0.2:
                health = organism.health - (0.2 - oxygen_availability) * dt
                organism.health = 0.0 if health < 0.0 else health
            if organism.growth_cooldown > 0.0:
                cooldown = organism.growth_cooldown - dt
                organism.growth_cooldown = 0.0 if cooldown < 0.0 else cooldown
            if organism.movement_cooldown > 0.0:
                cooldown = organism.movement_cooldown - dt
                organism.movement_cooldown = 0.0 if cooldown < 0.0 else cooldown
            if organism.reproduction_cooldown > 0.0:
                cooldown = organism.reproduction_cooldown - dt
                organism.reproduction_cooldown = 0.0 if cooldown < 0.0 else cooldown
            if organism.predation_cooldown > 0.0:
                cooldown = organism.predation_cooldown - dt
                organism.predation_cooldown = 0.0 if cooldown < 0.0 else cooldown
            nearby_plants = nearby_plants_all[org_index]
            nearby_indices = nearby_index_lists[org_index]
            if nearby_indices:
                nearby_organisms = [
                    organisms[index]
                    for index in nearby_indices
                    if organisms[index].alive
                ]
            else:
                nearby_organisms = []
            genome = organism.genome
            hibernation_threshold = organism.max_energy * (
                HIBERNATION_ENERGY_FRACTION + 0.12 * genome.dormancy
            )
            can_hibernate = organism.can_hibernate
            has_food = (
                food_within_reach(organism)
                if organism.dormant or organism.energy <= hibernation_threshold
                else False
            )
            if organism.dormant:
                if (
                    organism.energy >= organism.max_energy * HIBERNATION_WAKE_ENERGY_FRACTION
                    or has_food
                ):
                    organism.dormant = False
                else:
                    hibernate(organism, dt)
                    if organism.health <= 0:
                        remove_organism(organism)
                    continue
            elif (
                can_hibernate
                and organism.energy <= hibernation_threshold
                and not has_food
            ):
                organism.dormant = True
                hibernate(organism, dt)
                continue
            if organism.brain is not None:
                actions = organism.brain.think(
                    organism, nearby_plants, nearby_organisms
                )
            else:
                actions = default_actions
            target = None
            if organism.energy < organism.max_energy * 0.9:
                best_distance = math.inf
                organism_x = organism.x
                organism_y = organism.y
                if organism.eats_plants and nearby_plants:
                    candidate = nearby_plants[0]
                    dx = organism_x - candidate.x
                    dy = organism_y - candidate.y
                    target = candidate
                    best_distance = dx * dx + dy * dy
                if organism.hunts:
                    carnivore = organism.is_carnivore
                    for other in nearby_organisms:
                        if (
                            other.is_herbivore
                            if carnivore
                            else not other.is_carnivore
                        ):
                            dx = organism_x - other.x
                            dy = organism_y - other.y
                            distance = dx * dx + dy * dy
                            if distance < best_distance:
                                best_distance = distance
                                target = other
            steer(organism, actions, target, nearby_organisms)
            actions_by_id[organism_id] = actions
            feed(organism, actions)
            photosynthesis = genome.photosynthesis
            if photosynthesis > 0.0:
                photo_index = photo_index_by_index[org_index]
                if photo_index >= 0 and photo_means is not None:
                    energy_gain = (
                        photosynthesis
                        * len(organism.cells)
                        * PHOTOSYNTHESIS_ENERGY_PER_CELL
                        * self.daylight
                        * dt
                        * float(photo_means[photo_index])
                    )
                    energy = organism.energy + energy_gain
                    organism.energy = (
                        organism.max_energy if energy > organism.max_energy else energy
                    )
                    photo_actual[photo_index] = True
                else:
                    photosynthesize(organism, dt)
            organism.energy -= (
                genome.metabolism + len(organism.cells) * CELL_MAINTENANCE
            ) * dt
            if organism.energy <= 0:
                health = organism.health - 0.8 * dt
                organism.health = 0.0 if health < 0.0 else health
            if organism.health <= 0:
                remove_organism(organism)

        if (
            photo_candidates
            and photo_means is not None
            and photo_uptake is not None
            and photo_flat is not None
            and photo_counts is not None
        ):
            if photo_actual.all():
                sel_flat = photo_flat
                sel_uptake = photo_uptake
            elif photo_actual.any():
                active_cells = np.repeat(photo_actual, photo_counts)
                sel_flat = photo_flat[active_cells]
                sel_uptake = photo_uptake[active_cells]
            else:
                sel_flat = None
            if sel_flat is not None and sel_flat.size:
                carbon_dioxide = self.chemistry.carbon_dioxide.ravel()
                oxygen = self.chemistry.oxygen.ravel()
                carbon_dioxide[sel_flat] -= sel_uptake
                oxygen[sel_flat] += sel_uptake
        self._plant_pad = None
        self._plant_near = None
        self._plant_near_counts = None
        move = self._move_organism
        for organism in organisms:
            if (
                organism.alive
                and not organism.dormant
                and organism.movement_cooldown <= 0
                and organism.cells
            ):
                move(organism)
        self._evolve_animal_cells(actions_by_id)
        self._grow_plants(dt)
        self._synchronize_organisms_fast()

        for org_index, organism in enumerate(organisms):
            if not organism.alive:
                continue
            brain = organism.brain
            if brain is not None and brain.has_thought:
                cell_count = len(organism.cells)
                energy_change = organism.energy - energy_before[org_index]
                growth = cell_count - cells_before[org_index]
                reward = energy_change / max(organism.max_energy, 1.0)
                reward += growth * 0.02
                brain.learn(reward)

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
        grid = self.grid
        ids = self.organism_ids
        cell_age = self.cell_age
        pad = self._id_pad
        pad_radius = self._id_pad_radius
        for x, y in cells:
            grid[y, x] = state
            ids[y, x] = organism_id
            cell_age[y, x] = 0.0
            pad[y + pad_radius, x + pad_radius] = organism_id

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
        genome = organism.genome
        heading = organism.heading
        organism_y = organism.y
        if target is not None:
            target_heading = math.atan2(
                target.y - organism_y, target.x - organism.x
            )
            difference = math.atan2(
                math.sin(target_heading - heading),
                math.cos(target_heading - heading),
            )
            attraction = 1.0 - 0.8 * genome.exploration
            turn += max(-0.08, min(0.08, difference * 0.08)) * attraction
        gregariousness = genome.gregariousness
        if gregariousness and nearby_organisms:
            diet = organism.diet
            peer_x = 0.0
            peer_y = 0.0
            peer_count = 0
            for other in nearby_organisms:
                if other.diet == diet and other.alive:
                    peer_x += other.x
                    peer_y += other.y
                    peer_count += 1
            if peer_count:
                peer_x /= peer_count
                peer_y /= peer_count
                social_heading = math.atan2(
                    peer_y - organism_y, peer_x - organism.x
                )
                social_difference = math.atan2(
                    math.sin(social_heading - heading),
                    math.cos(social_heading - heading),
                )
                turn += (
                    max(-0.05, min(0.05, social_difference * 0.05))
                    * gregariousness
                )
        organism.heading = (heading + turn) % math.tau

    def _build_plant_pad(self) -> np.ndarray:
        pad = np.zeros((self.height + 2, self.width + 2), dtype=np.uint8)
        pad[1:-1, 1:-1] = self.grid == PLANT
        return pad

    def _nearby_plants_batch(
        self,
        organisms: list[Organism],
        plant_x: np.ndarray,
        plant_y: np.ndarray,
        plant_energy_values: np.ndarray,
    ) -> list[list[GridTarget]]:
        results: list[list[GridTarget]] = [[] for _ in organisms]
        if plant_x.size == 0 or not organisms:
            return results
        active = [
            index
            for index, organism in enumerate(organisms)
            if organism.alive
            and organism.eats_plants
            and organism.vision_radius > 0
        ]
        if not active:
            return results
        px = plant_x.astype(np.float32)
        py = plant_y.astype(np.float32)
        ox = np.fromiter(
            (organisms[i].x for i in active), dtype=np.float32, count=len(active)
        )
        oy = np.fromiter(
            (organisms[i].y for i in active), dtype=np.float32, count=len(active)
        )
        radius2 = np.fromiter(
            (organisms[i].vision_radius**2 for i in active),
            dtype=np.float32,
            count=len(active),
        )
        active_count = len(active)
        plant_count = px.size
        if (
            self._nearby_plant_d2.shape[0] < active_count
            or self._nearby_plant_d2.shape[1] < plant_count
        ):
            self._nearby_plant_d2 = np.empty(
                (max(active_count, 32), max(plant_count, 128)),
                dtype=np.float32,
            )
            self._nearby_plant_dy = np.empty_like(self._nearby_plant_d2)
        distance2 = self._nearby_plant_d2[:active_count, :plant_count]
        dy = self._nearby_plant_dy[:active_count, :plant_count]
        np.subtract(ox[:, None], px[None, :], out=distance2)
        np.square(distance2, out=distance2)
        np.subtract(oy[:, None], py[None, :], out=dy)
        np.square(dy, out=dy)
        distance2 += dy
        nearest = np.argmin(distance2, axis=1)
        rows = np.arange(active_count)
        best_distance = distance2[rows, nearest]
        for row, org_index in enumerate(active):
            if best_distance[row] <= radius2[row]:
                plant_index = int(nearest[row])
                results[org_index] = [
                    GridTarget(
                        float(plant_x[plant_index]),
                        float(plant_y[plant_index]),
                        float(plant_energy_values[plant_index]),
                    )
                ]
        return results

    def _nearby_organism_indices(
        self, organisms: list[Organism]
    ) -> list[list[int]]:
        count = len(organisms)
        if count == 0:
            return []
        xs = [organism.x for organism in organisms]
        ys = [organism.y for organism in organisms]
        radii = [organism.vision_radius**2 for organism in organisms]
        alive = [organism.alive for organism in organisms]
        results: list[list[int]] = []
        for i in range(count):
            xi = xs[i]
            yi = ys[i]
            radius2 = radii[i]
            row: list[int] = []
            for j in range(count):
                if j != i and alive[j]:
                    dx = xs[j] - xi
                    dy = ys[j] - yi
                    if dx * dx + dy * dy <= radius2:
                        row.append(j)
            results.append(row)
        return results

    def _adjacent_plant(self, organism: Organism) -> tuple[int, int] | None:
        xs = organism.cell_xs
        if xs.size == 0:
            return None
        ys = organism.cell_ys
        pad = self._plant_pad
        if pad is not None:
            near_counts = self._plant_near_counts
            flat_cells = organism._flat_cells
            if (
                near_counts is not None
                and flat_cells is not None
                and flat_cells.size
                and not near_counts[flat_cells].any()
            ):
                return None
            codes = organism._padded_codes
            if codes is None or codes.size == 0:
                return None
            pad_flat = pad.ravel()
            for offset_index, offset in enumerate(self._plant_pad_offsets):
                column = pad_flat[codes + offset]
                if column.any():
                    cell_index = int(column.argmax())
                    dx, dy = NEIGHBOR_OFFSETS[offset_index]
                    return (
                        int(xs[cell_index]) + dx,
                        int(ys[cell_index]) + dy,
                    )
            return None
        grid = self.grid
        height, width = self.height, self.width
        for dx, dy in NEIGHBOR_OFFSETS:
            nx = xs + dx
            ny = ys + dy
            valid = (nx >= 0) & (nx < width) & (ny >= 0) & (ny < height)
            if not np.any(valid):
                continue
            valid_indices = np.flatnonzero(valid)
            vx = nx[valid_indices]
            vy = ny[valid_indices]
            hits = grid[vy, vx] == PLANT
            if np.any(hits):
                index = int(valid_indices[np.flatnonzero(hits)[0]])
                return int(nx[index]), int(ny[index])
        return None

    def _lenia_present(self, organism: Organism) -> bool:
        if not self.systems.get("lenia", False):
            return False
        field = self.lenia.field
        if (
            self.lenia.scale == LENIA_SCALE
            and organism._lenia_x.size == organism.cell_xs.size
        ):
            lx = organism._lenia_x
            ly = organism._lenia_y
        else:
            lx = np.clip(
                organism.cell_xs // self.lenia.scale,
                0,
                self.lenia.width - 1,
            )
            ly = np.clip(
                organism.cell_ys // self.lenia.scale,
                0,
                self.lenia.height - 1,
            )
        if lx.size == 0:
            return False
        return bool(np.any(field[ly, lx] > LENIA_GRAZE_THRESHOLD))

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
            0.35 if organism.is_herbivore else PREDATION_ACTION_THRESHOLD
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
        if organism.eats_plants:
            plant_cell = self._adjacent_plant(organism)
            if plant_cell is not None:
                plant_x, plant_y = plant_cell
                self.grid[plant_y, plant_x] = EMPTY
                self.plant_energy[plant_y, plant_x] = 0.0
                if self._plant_pad is not None:
                    self._plant_pad[plant_y + 1, plant_x + 1] = 0
                organism.energy = min(
                    organism.max_energy,
                    organism.energy + PLANT_CELL_ENERGY,
                )
                return
            # No plant in reach: filter-feed on Lenia microbial mist.
            if self.systems.get("lenia", False):
                field = self.lenia.field
                if (
                    self.lenia.scale == LENIA_SCALE
                    and organism._lenia_x.size == organism.cell_xs.size
                ):
                    lx = organism._lenia_x
                    ly = organism._lenia_y
                else:
                    lx = np.clip(
                        organism.cell_xs // self.lenia.scale,
                        0,
                        self.lenia.width - 1,
                    )
                    ly = np.clip(
                        organism.cell_ys // self.lenia.scale,
                        0,
                        self.lenia.height - 1,
                    )
                if lx.size:
                    densities = field[ly, lx]
                    above = densities > LENIA_GRAZE_THRESHOLD
                    if above.any():
                        index = int(above.argmax())
                        density = float(densities[index])
                        eaten = (
                            density
                            if density < LENIA_GRAZE_AMOUNT
                            else LENIA_GRAZE_AMOUNT
                        )
                        grazed_energy = eaten * LENIA_GRAZE_ENERGY
                        if grazed_energy > 0.0:
                            field[ly[index], lx[index]] = np.float32(
                                density - eaten
                            )
                            organism.energy = min(
                                organism.max_energy,
                                organism.energy + grazed_energy,
                            )
                            if not organism.hunts:
                                return
        if not organism.hunts or organism.predation_cooldown > 0:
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
        if not hunter.hunts or hunter.cell_xs.size == 0:
            return []
        hunter_id = hunter.organism_id
        pad_radius = self._id_pad_radius
        flat = self._id_pad_flat
        base = (hunter.cell_ys + pad_radius) * self._id_pad_width + (
            hunter.cell_xs + pad_radius
        )
        near_ids = flat[
            base[:, None] + self._predation_strides_arr[None, :]
        ]
        valid = near_ids[(near_ids != 0) & (near_ids != hunter_id)]
        if valid.size == 0:
            return []
        prey = []
        carnivore = hunter.is_carnivore
        for prey_id in sorted(set(valid.tolist())):
            organism = self.organisms.get(prey_id)
            if (
                organism is not None
                and organism.alive
                and (
                    organism.is_herbivore
                    if carnivore
                    else not organism.is_carnivore
                )
            ):
                prey.append(organism)
        return prey

    def _food_within_reach(self, organism: Organism) -> bool:
        if organism.eats_plants and self._adjacent_plant(organism) is not None:
            return True
        if organism.eats_plants and self._lenia_present(organism):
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
        if organism.genome.photosynthesis <= 0.0:
            return
        co2_availability = self.chemistry.photosynthesize(
            organism.cell_xs,
            organism.cell_ys,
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
        self._id_pad_interior[mask] = 0
        self.cell_age[mask] = 0.0
        self.trail[mask] = 1.0
        organism.alive = False
        self.organisms.pop(organism.organism_id, None)
        if count_death:
            self.deaths += 1

    def _apply_organism_cell_edits(
        self,
        removed_by_org: dict[int, list[tuple[int, int]]],
        added_by_org: dict[int, list[tuple[int, int]]],
    ) -> None:
        width = self.width
        lenia_x_lut = self._lenia_x_lut
        lenia_y_lut = self._lenia_y_lut
        pending_support: list[tuple[Organism, int, int, int, np.ndarray]] = []
        for organism_id in set(removed_by_org) | set(added_by_org):
            organism = self.organisms.get(organism_id)
            if organism is None:
                continue
            removed = removed_by_org.get(organism_id)
            added = added_by_org.get(organism_id)
            cells = organism.cells
            old_flat = organism._flat_cells
            support = organism._shape_support
            cache_key = None
            support_valid = False
            if (
                support is not None
                and old_flat is not None
                and support.size == old_flat.size
            ):
                cache_key = (
                    organism.morphology_center,
                    organism.shape_genes_tuple,
                )
                support_valid = organism._shape_support_key == cache_key
            if old_flat is None or old_flat.size == 0:
                flat_list: list[int] = []
                support_list: list[bool] | None = [] if support_valid else None
            else:
                flat_list = old_flat.tolist()
                if support_valid:
                    support_list = support.tolist()
                    if not organism._flat_sorted:
                        pairs = sorted(zip(flat_list, support_list))
                        flat_list = [item[0] for item in pairs]
                        support_list = [item[1] for item in pairs]
                else:
                    support_list = None
                    if not organism._flat_sorted:
                        flat_list.sort()
                        support_valid = False
            if removed:
                for cell_x, cell_y in removed:
                    cells.discard((cell_x, cell_y))
                    if flat_list:
                        flat_remove = cell_y * width + cell_x
                        pos = bisect_left(flat_list, flat_remove)
                        if pos < len(flat_list) and flat_list[pos] == flat_remove:
                            flat_list.pop(pos)
                            if support_list is not None:
                                support_list.pop(pos)
            added_positions: list[tuple[int, int, int]] = []
            if added:
                for cell_x, cell_y in added:
                    cells.add((cell_x, cell_y))
                    flat_add = cell_y * width + cell_x
                    pos = bisect_left(flat_list, flat_add)
                    if pos < len(flat_list) and flat_list[pos] == flat_add:
                        continue
                    flat_list.insert(pos, flat_add)
                    if support_list is not None:
                        support_list.insert(pos, False)
                        added_positions.append((pos, cell_x, cell_y))
            count = len(flat_list)
            if count:
                flat_arr = np.array(flat_list, dtype=np.intp)
                xs_arr = self._flat_col_lut[flat_arr]
                ys_arr = self._flat_row_lut[flat_arr]
                organism.cell_xs = xs_arr
                organism.cell_ys = ys_arr
                organism.x = float(xs_arr.sum()) / count
                organism.y = float(ys_arr.sum()) / count
                organism._flat_cells = flat_arr
                organism._padded_codes = self._padded_code_lut[flat_arr]
                organism._lenia_x = lenia_x_lut[xs_arr]
                organism._lenia_y = lenia_y_lut[ys_arr]
                if support_list is not None:
                    support_arr = np.array(support_list, dtype=np.bool_)
                    organism._shape_support = support_arr
                    organism._shape_support_key = cache_key
                    for pos, cell_x, cell_y in added_positions:
                        pending_support.append(
                            (organism, pos, cell_x, cell_y, support_arr)
                        )
                else:
                    organism._shape_support = None
                    organism._shape_support_key = None
            else:
                organism.cell_xs = np.empty(0, dtype=np.intp)
                organism.cell_ys = np.empty(0, dtype=np.intp)
                organism.x = 0.0
                organism.y = 0.0
                organism._flat_cells = np.empty(0, dtype=np.intp)
                organism._padded_codes = np.empty(0, dtype=np.intp)
                organism._lenia_x = np.empty(0, dtype=np.intp)
                organism._lenia_y = np.empty(0, dtype=np.intp)
                organism._shape_support = None
                organism._shape_support_key = None
            if count == 0:
                if organism.alive:
                    organism.alive = False
                    self.deaths += 1
                self.organisms.pop(organism_id, None)
            else:
                death_orgs = self._death_removed_orgs
                if death_orgs and organism_id in death_orgs:
                    start = next(iter(cells))
                    stack = [start]
                    seen = {start}
                    while stack:
                        cell_x, cell_y = stack.pop()
                        for dx, dy in NEIGHBOR_OFFSETS:
                            neighbor = (cell_x + dx, cell_y + dy)
                            if neighbor in cells and neighbor not in seen:
                                seen.add(neighbor)
                                stack.append(neighbor)
                    if len(seen) != count:
                        self._sync_full_needed = True
            organism._flat_sorted = True
            organism.max_energy = max(
                CREATURE_MAX_ENERGY, count * CELL_ENERGY_CAPACITY
            )
            if organism.energy > organism.max_energy:
                organism.energy = organism.max_energy
            organism.vision_radius = organism.genome.vision_radius
        if self._death_removed_orgs is not None and not self._sync_full_needed:
            self._death_removed_orgs = None
        if pending_support:
            count = len(pending_support)
            values = np.empty(count, dtype=np.bool_)
            borderline: list[int] = []
            for index, (organism, _pos, cell_x, cell_y, _buf) in enumerate(
                pending_support
            ):
                center_x, center_y = organism.morphology_center
                score = _morphology_score_scalar(
                    organism.shape_genes_tuple,
                    cell_x - center_x,
                    cell_y - center_y,
                )
                if abs(score - 0.18) < 1e-4:
                    borderline.append(index)
                values[index] = score >= 0.18
            if borderline:
                exact_count = len(borderline)
                dx = np.empty(exact_count, dtype=np.float32)
                dy = np.empty(exact_count, dtype=np.float32)
                genes = np.empty((exact_count, 8), dtype=np.float64)
                for index, source in enumerate(borderline):
                    organism, _pos, cell_x, cell_y, _buf = pending_support[
                        source
                    ]
                    center_x, center_y = organism.morphology_center
                    dx[index] = np.float32(cell_x) - np.float32(center_x)
                    dy[index] = np.float32(cell_y) - np.float32(center_y)
                    genes[index] = organism.shape_genes_array
                exact_values = _morphology_scores_vectorized(genes, dx, dy) >= 0.18
                for index, source in enumerate(borderline):
                    values[source] = exact_values[index]
            for (_organism, pos, _x, _y, buf), value in zip(
                pending_support, values.tolist()
            ):
                buf[pos] = value

    def _evolve_animal_cells(self, actions_by_id: dict[int, Actions]) -> None:
        width = self.width
        height = self.height
        grid = self.grid
        self._death_removed_orgs = None
        animals = self._animal_buf
        np.equal(grid, ANIMAL, out=animals)
        cardinal, diagonal, neighbors = self._neighbor_components(animals)
        shape_support = self._shape_support_buf
        shape_support.fill(False)
        shape_support_flat = shape_support.ravel()
        shape_organisms: list[Organism] = []
        shape_keys: list[tuple] = []
        shape_cacheable: list[bool] = []
        xs_parts: list[np.ndarray] = []
        ys_parts: list[np.ndarray] = []
        counts: list[int] = []
        for organism in self.organisms.values():
            xs = organism.cell_xs
            ys = organism.cell_ys
            if xs.size == 0:
                continue
            cached = organism._shape_support
            center = organism.morphology_center
            shape_genes = organism.shape_genes_tuple
            cached_key = organism._shape_support_key
            if (
                cached is not None
                and cached.size == xs.size
                and cached_key is not None
                and cached_key[0] == center
                and cached_key[1] == shape_genes
            ):
                shape_support_flat[organism._flat_cells] = cached
                continue
            cache_key = (center, shape_genes)
            cacheable = True
            if (
                xs.min() < 0
                or xs.max() >= width
                or ys.min() < 0
                or ys.max() >= height
            ):
                valid = (
                    (xs >= 0)
                    & (xs < width)
                    & (ys >= 0)
                    & (ys < height)
                )
                xs = xs[valid]
                ys = ys[valid]
                cacheable = False
                if xs.size == 0:
                    continue
            shape_organisms.append(organism)
            shape_keys.append(cache_key)
            shape_cacheable.append(cacheable)
            xs_parts.append(xs)
            ys_parts.append(ys)
            counts.append(xs.size)
        if shape_organisms:
            miss_xs = np.concatenate(xs_parts)
            miss_ys = np.concatenate(ys_parts)
            org_index = np.repeat(
                np.arange(len(shape_organisms), dtype=np.intp), counts
            )
            centers_x = np.asarray(
                [item.morphology_center[0] for item in shape_organisms],
                dtype=np.float32,
            )[org_index]
            centers_y = np.asarray(
                [item.morphology_center[1] for item in shape_organisms],
                dtype=np.float32,
            )[org_index]
            genes = np.asarray(
                [item.shape_genes_array for item in shape_organisms],
                dtype=np.float64,
            )[org_index]
            dx = miss_xs.astype(np.float32) - centers_x
            dy = miss_ys.astype(np.float32) - centers_y
            support_values = (
                _morphology_scores_vectorized(genes, dx, dy) >= 0.18
            )
            shape_support_flat[miss_ys * width + miss_xs] = support_values
            start = 0
            for position, organism in enumerate(shape_organisms):
                end = start + counts[position]
                if shape_cacheable[position]:
                    organism._shape_support = support_values[start:end].copy()
                    organism._shape_support_key = shape_keys[position]
                start = end

        animal_flat = np.flatnonzero(animals.ravel())
        animal_nbr = neighbors.ravel()[animal_flat]
        support_flat = shape_support.ravel()[animal_flat]
        survives = support_flat & (
            (animal_nbr == 2) | (animal_nbr == 3)
        )
        potential_mask = support_flat & (
            (animal_nbr == 1)
            | ((animal_nbr >= 4) & (animal_nbr <= 6))
        )
        potential_animal_flat = animal_flat[potential_mask]
        if potential_animal_flat.size:
            survives[potential_mask] = (
                self._potential_flat(potential_animal_flat) >= 0.15
            )
        dormant_ids = [
            organism_id
            for organism_id, organism in self.organisms.items()
            if organism.dormant
        ]
        if dormant_ids:
            animal_ids = self.organism_ids.ravel()[animal_flat]
            if len(dormant_ids) == 1:
                survives |= animal_ids == dormant_ids[0]
            else:
                survives |= np.isin(animal_ids, dormant_ids)
        died_flat = animal_flat[~survives]
        dead_cell_count = int(died_flat.size)
        removed_by_org: dict[int, list[tuple[int, int]]] = {}
        if dead_cell_count:
            died_x = self._flat_col_lut[died_flat]
            died_y = self._flat_row_lut[died_flat]
            died_ids_arr = self.organism_ids.ravel()[died_flat]
            for oid_value, dx_value, dy_value in zip(
                died_ids_arr.tolist(),
                died_x.tolist(),
                died_y.tolist(),
            ):
                if oid_value:
                    removed_by_org.setdefault(int(oid_value), []).append(
                        (dx_value, dy_value)
                    )
            self._death_removed_orgs = set(removed_by_org)
            grid.ravel()[died_flat] = EMPTY
            self.organism_ids.ravel()[died_flat] = 0
            self._id_pad_flat[self._id_pad_code_lut[died_flat]] = 0
            self.cell_age.ravel()[died_flat] = 0.0
            self.chemistry.waste.ravel()[died_flat] += 0.04
            self.cell_deaths += dead_cell_count

        valid_map: dict[int, Organism] = {}
        for organism_id, organism in self.organisms.items():
            if (
                organism.alive
                and not organism.dormant
                and organism.growth_cooldown <= 0.0
                and organism.energy >= CELL_GROWTH_COST
            ):
                valid_map[organism_id] = organism
        if not valid_map:
            return

        temp = self._grow_tmp_buf
        np.equal(grid, EMPTY, out=temp)
        np.greater_equal(neighbors, np.uint8(2), out=self._grow_mask_buf)
        np.logical_and(temp, self._grow_mask_buf, out=temp)
        sites = np.flatnonzero(temp.ravel())
        if sites.size == 0:
            return
        site_neighbors = neighbors.ravel()[sites]
        conway_mask = site_neighbors == 3
        nonconway_sites = sites[~conway_mask]
        potential_flat = self._potential_buf.ravel()
        if nonconway_sites.size:
            site_potential = self._potential_flat(nonconway_sites)
            potential_flat[nonconway_sites] = site_potential
            keep = conway_mask.copy()
            keep[~conway_mask] = site_potential >= (
                LENIA_GROWTH_THRESHOLD - 0.15
            )
            cand_flat = sites[keep]
        else:
            cand_flat = sites
        if cand_flat.size == 0:
            return
        flat_ids = self._id_pad_flat
        base = self._id_pad_code_lut[cand_flat]
        candidate_count = base.size
        idx_rows = self._evolve_neighbor_indices[:, :candidate_count]
        col_rows = self._evolve_neighbor_columns[:, :candidate_count]
        np.add(
            base[None, :],
            self._evolve_neighbor_strides[:, None],
            out=idx_rows,
        )
        np.take(flat_ids, idx_rows, out=col_rows)
        chosen_ids = col_rows.max(axis=0)
        total_ids = col_rows.sum(axis=0)
        neighbor_counts = np.count_nonzero(col_rows, axis=0)
        eligible = (chosen_ids != 0) & (
            total_ids == neighbor_counts * chosen_ids
        )
        if not np.any(eligible):
            return
        cand_flat = cand_flat[eligible]
        cand_ids = chosen_ids[eligible]

        sorted_ids = sorted(valid_map)
        needed = max(sorted_ids[-1] + 1, int(cand_ids.max()) + 1)
        if needed > self._id_lookup_capacity:
            new_capacity = max(needed, 256)
            self._id_lookup_stamp = np.zeros(new_capacity, dtype=np.int64)
            self._id_lookup_row = np.zeros(new_capacity, dtype=np.intp)
            self._id_lookup_capacity = new_capacity
            self._id_lookup_gen = 0
        self._id_lookup_gen += 1
        generation = self._id_lookup_gen
        lookup_stamp = self._id_lookup_stamp
        lookup_row = self._id_lookup_row
        for row_index, oid in enumerate(sorted_ids):
            lookup_stamp[oid] = generation
            lookup_row[oid] = row_index
        valid_mask = lookup_stamp[cand_ids] == generation
        if not np.all(valid_mask):
            if not np.any(valid_mask):
                return
            cand_flat = cand_flat[valid_mask]
            cand_ids = cand_ids[valid_mask]
        if cand_flat.size == 0:
            return
        index = lookup_row[cand_ids]
        cand_x = self._flat_col_lut[cand_flat]
        cand_y = self._flat_row_lut[cand_flat]
        organisms = [valid_map[oid] for oid in sorted_ids]
        org_count = len(organisms)
        org_x = np.fromiter(
            (item.x for item in organisms), dtype=np.float64, count=org_count
        )
        org_y = np.fromiter(
            (item.y for item in organisms), dtype=np.float64, count=org_count
        )
        headings_org = np.fromiter(
            (item.heading for item in organisms),
            dtype=np.float64,
            count=org_count,
        )
        center_x_org = np.fromiter(
            (item.morphology_center[0] for item in organisms),
            dtype=np.float64,
            count=org_count,
        )
        center_y_org = np.fromiter(
            (item.morphology_center[1] for item in organisms),
            dtype=np.float64,
            count=org_count,
        )
        forward_org = np.empty(org_count, dtype=np.float64)
        for position, oid in enumerate(sorted_ids):
            action = actions_by_id.get(oid)
            forward_org[position] = action.forward if action is not None else 0.5
        genes_org = np.asarray(
            [item.shape_genes_array for item in organisms], dtype=np.float64
        )
        cos_h_org = np.cos(headings_org)
        sin_h_org = np.sin(headings_org)

        cell_dx = cand_x - org_x[index]
        cell_dy = cand_y - org_y[index]
        distance = np.maximum(1.0, np.hypot(cell_dx, cell_dy))
        forwards = forward_org[index]
        facing = (
            cell_dx * cos_h_org[index] + cell_dy * sin_h_org[index]
        ) / distance
        direction_bias = (
            0.1
            + 0.9 * np.maximum(0.0, facing) * (0.35 + 0.65 * forwards)
        )
        is_conway_birth = neighbors.ravel()[cand_flat] == 3
        cand_potential = potential_flat[cand_flat]
        lenia_threshold = np.minimum(
            0.75,
            np.maximum(
                0.35,
                LENIA_GROWTH_THRESHOLD + genes_org[index, 0] * 0.08,
            ),
        )
        potential_ok = is_conway_birth | (
            cand_potential >= lenia_threshold
        )
        rolls = self._field_rng.random(cand_x.size)
        max_chance = np.where(
            is_conway_birth, direction_bias, direction_bias * 0.35
        )
        possible = potential_ok & (rolls <= max_chance + 1e-12)
        if not np.any(possible):
            return
        possible_indices = np.flatnonzero(possible)
        sub_index = index[possible_indices]
        genes = genes_org[sub_index]
        dx = cand_x[possible_indices].astype(np.float64) - center_x_org[
            sub_index
        ]
        dy = cand_y[possible_indices].astype(np.float64) - center_y_org[
            sub_index
        ]
        scores = _morphology_scores_vectorized(genes, dx, dy)

        chance = direction_bias[possible_indices] * (0.25 + 0.75 * scores)
        conway_sub = is_conway_birth[possible_indices]
        chance = np.where(conway_sub, chance, chance * 0.35)
        passing_local = np.flatnonzero(
            (scores >= 0.18)
            & potential_ok[possible_indices]
            & (rolls[possible_indices] <= chance)
        )
        if passing_local.size == 0:
            return
        passing = possible_indices[passing_local]
        order = self._field_rng.permutation(passing)
        divided: set[int] = set()
        added_by_org: dict[int, list[tuple[int, int]]] = {}
        cell_count = int(animal_flat.size) - dead_cell_count
        self_grid_flat = grid.ravel()
        self_ids_flat = self.organism_ids.ravel()
        cell_age_flat = self.cell_age.ravel()
        cand_pad_codes = self._id_pad_code_lut[cand_flat]
        for index_value in order:
            if cell_count >= MAX_CELL_COUNT:
                break
            x = int(cand_x[index_value])
            y = int(cand_y[index_value])
            flat_cell = int(cand_flat[index_value])
            organism_id = int(cand_ids[index_value])
            if organism_id in divided:
                continue
            organism = valid_map[organism_id]
            if self_grid_flat[flat_cell] != EMPTY:
                continue
            self_grid_flat[flat_cell] = ANIMAL
            self_ids_flat[flat_cell] = organism_id
            flat_ids[cand_pad_codes[index_value]] = organism_id
            cell_age_flat[flat_cell] = 0.0
            cell_count += 1
            organism.energy -= CELL_GROWTH_COST
            organism.migration_counter += 1
            added_by_org.setdefault(organism_id, []).append((x, y))
            if organism.migration_counter >= CELL_CRAWL_DIVISIONS:
                if self._shed_trailing_cell(organism, (x, y)):
                    cell_count -= 1
                    organism.migration_counter = 0
                    removed_cell = self._shed_removed_cell
                    if removed_cell is not None:
                        removed_by_org.setdefault(organism_id, []).append(
                            removed_cell
                        )
            organism.growth_cooldown = CELL_DIVISION_INTERVAL * max(
                0.5, 1.0 + organism.shape_genes_array[1] * 0.35
            )
            divided.add(organism_id)
        if added_by_org or removed_by_org:
            self._apply_organism_cell_edits(removed_by_org, added_by_org)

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
        old_xs = organism.cell_xs
        old_ys = organism.cell_ys
        if old_xs.size == 0:
            return False
        new_xs = old_xs + dx
        new_ys = old_ys + dy
        width = self.width
        if (
            int(new_xs.min()) < 0
            or int(new_xs.max()) >= width
            or int(new_ys.min()) < 0
            or int(new_ys.max()) >= self.height
        ):
            if dx:
                organism.heading = (math.pi - organism.heading) % math.tau
            if dy:
                organism.heading = (-organism.heading) % math.tau
            organism.movement_cooldown = organism.movement_interval
            return False
        grid = self.grid
        ids = self.organism_ids
        oid = organism.organism_id
        pad_radius = self._id_pad_radius
        pad_width = self._id_pad_width
        pad_flat = self._id_pad_flat
        old_pad = (old_ys + pad_radius) * pad_width + old_xs + pad_radius
        new_pad = (new_ys + pad_radius) * pad_width + new_xs + pad_radius
        # Temporarily clear our own padding so any remaining id means another
        # organism is occupying a destination cell or its 8-neighbourhood.
        pad_flat[old_pad] = 0
        if bool(
            pad_flat[
                new_pad[:, None] + self._evolve_neighbor_strides[None, :]
            ].any()
        ):
            pad_flat[old_pad] = oid
            organism.heading = (
                organism.heading + self.rng.choice((-1, 1)) * math.pi / 2
            ) % math.tau
            organism.movement_cooldown = organism.movement_interval
            return False

        support = organism._shape_support
        support_key = organism._shape_support_key
        old_center = organism.morphology_center
        old_shape = organism.shape_genes_tuple
        old_flat = organism._flat_cells
        new_flat = new_ys * width + new_xs
        grid_flat = grid.ravel()
        ids_flat = ids.ravel()
        age_flat = self.cell_age.ravel()
        trail_flat = self.trail.ravel()
        plant_energy_flat = self.plant_energy.ravel()
        new_ages = age_flat[old_flat]
        plants_touched = int(
            np.count_nonzero(grid_flat[new_flat] == PLANT)
        )
        grid_flat[old_flat] = EMPTY
        ids_flat[old_flat] = 0
        age_flat[old_flat] = 0.0
        grid_flat[new_flat] = ANIMAL
        ids_flat[new_flat] = oid
        pad_flat[new_pad] = oid
        plant_energy_flat[new_flat] = 0.0
        age_flat[new_flat] = new_ages
        stale = grid_flat[old_flat] != ANIMAL
        trail_flat[old_flat[stale]] = 1.0

        new_cells = set(zip(new_xs.tolist(), new_ys.tolist()))
        organism.cells = new_cells
        organism.cell_xs = new_xs
        organism.cell_ys = new_ys
        organism.x += dx
        organism.y += dy
        organism._flat_cells = new_flat
        organism._padded_codes = new_flat + (new_ys << 1) + (width + 3)
        organism._lenia_x = self._lenia_x_lut[new_xs]
        organism._lenia_y = self._lenia_y_lut[new_ys]
        new_center = (old_center[0] + dx, old_center[1] + dy)
        organism.morphology_center = new_center
        if (
            support is not None
            and support.size == new_xs.size
            and support_key == (old_center, old_shape)
        ):
            organism._shape_support = support
            organism._shape_support_key = (new_center, old_shape)
        else:
            organism._shape_support = None
            organism._shape_support_key = None
        if organism.eats_plants and plants_touched:
            energy = organism.energy + plants_touched * PLANT_CELL_ENERGY * 0.65
            organism.energy = (
                organism.max_energy if energy > organism.max_energy else energy
            )
        organism.energy -= new_cells.__len__() * CELL_MOVEMENT_COST
        organism.movement_cooldown = organism.movement_interval
        return True

    def _grow_plants(self, dt: float) -> None:
        width = self.width
        plants = self._plant_mask_buf
        np.equal(self.grid, PLANT, out=plants)
        seasonal_growth = 0.25 + 0.75 * self.daylight
        plant_flat = np.flatnonzero(plants.ravel())
        if plant_flat.size:
            photo_efficiency = self.chemistry.photosynthesize_flat(
                plant_flat, self.daylight, dt
            )
            nutrients = self.chemistry.nutrients.ravel()
            waste = self.chemistry.waste.ravel()
            plant_energy = self.plant_energy.ravel()
            nutrient_factor = np.clip(
                nutrients[plant_flat] / 0.4, 0.0, 1.0
            )
            waste_factor = np.exp(-waste[plant_flat])
            growth = (
                PLANT_GROWTH_RATE
                * self.daylight
                * dt
                * photo_efficiency
                * nutrient_factor
                * waste_factor
            )
            plant_energy[plant_flat] = np.minimum(
                PLANT_CELL_ENERGY,
                plant_energy[plant_flat] + growth,
            )
        plant_count = int(plant_flat.size)
        plant_limit = max(
            1, int(width * self.height * PLANT_COVERAGE_CAPACITY)
        )
        growth_budget = min(
            MAX_PLANT_GROWTH_PER_STEP, plant_limit - plant_count
        )
        if growth_budget <= 0:
            return
        neighbors = self._neighbor_count(plants)
        candidates = self._grow_mask_buf
        temp = self._grow_tmp_buf
        np.equal(self.grid, EMPTY, out=candidates)
        # neighbors in {1, 2, 3} is equivalent to (neighbors - 1) <= 2
        # with uint8 wrap-around for zero.
        np.subtract(neighbors, np.uint8(1), out=neighbors)
        np.less_equal(neighbors, np.uint8(2), out=temp)
        np.logical_and(candidates, temp, out=candidates)
        np.greater_equal(
            self.chemistry.nutrients,
            PLANT_NUTRIENT_COST,
            out=temp,
        )
        np.logical_and(candidates, temp, out=candidates)
        cand_flat = np.flatnonzero(candidates.ravel())
        if cand_flat.size == 0:
            return
        growth_chance = min(
            1.0,
            PLANT_GROWTH_RATE
            * seasonal_growth
            * dt
            * PLANT_SPREAD_FACTOR
            * (1.0 - plant_count / plant_limit),
        )
        order = self._field_rng.permutation(cand_flat.size)
        rolls = self._field_rng.random(cand_flat.size)
        selected = order[rolls[order] < growth_chance][:growth_budget]
        grid_flat = self.grid.ravel()
        plant_energy = self.plant_energy.ravel()
        nutrients = self.chemistry.nutrients.ravel()
        for index in selected:
            flat_cell = int(cand_flat[index])
            grid_flat[flat_cell] = PLANT
            plant_energy[flat_cell] = PLANT_CELL_ENERGY * 0.5
            nutrients[flat_cell] -= PLANT_NUTRIENT_COST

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
        self._shed_removed_cell = None
        codes = organism._padded_codes
        if codes is None or codes.size == 0:
            return False
        oid = organism.organism_id
        flat = organism._flat_cells
        grid_flat = self.grid.ravel()
        ids_flat = self.organism_ids.ravel()
        death_orgs = self._death_removed_orgs
        if death_orgs is not None and oid in death_orgs:
            valid = (grid_flat[flat] == ANIMAL) & (ids_flat[flat] == oid)
            valid_mask = np.flatnonzero(valid)
            if valid_mask.size == 0:
                return False
            xs = organism.cell_xs[valid_mask]
            ys = organism.cell_ys[valid_mask]
            codes = codes[valid_mask]
            flat = flat[valid_mask]
        else:
            xs = organism.cell_xs
            ys = organism.cell_ys

        cos_h = math.cos(organism.heading)
        sin_h = math.sin(organism.heading)
        ox = organism.x
        oy = organism.y
        projections = (xs - ox) * cos_h + (ys - oy) * sin_h
        first_index = int(projections.argmin())
        min_projection = float(projections[first_index])
        if min_projection > -0.5:
            return False
        if int(np.count_nonzero(projections == min_projection)) > 1:
            tied = np.flatnonzero(projections == min_projection)
            tie_order = np.lexsort((ys[tied], xs[tied]))
            first_index = int(tied[tie_order[0]])

        total_cells = codes.size + 1
        if total_cells <= 8:
            return False

        pad_flat = self._id_pad_flat
        pad_radius = self._id_pad_radius
        pad_width = self._id_pad_width
        cell_age_flat = self.cell_age.ravel()

        first_x = int(xs[first_index])
        first_y = int(ys[first_index])
        base_pad = (first_y + pad_radius) * pad_width + first_x + pad_radius
        row_step = pad_width
        neighbor_mask = 0
        if pad_flat[base_pad - row_step - 1] == oid:
            neighbor_mask |= 1
        if pad_flat[base_pad - row_step] == oid:
            neighbor_mask |= 2
        if pad_flat[base_pad - row_step + 1] == oid:
            neighbor_mask |= 4
        if pad_flat[base_pad - 1] == oid:
            neighbor_mask |= 8
        if pad_flat[base_pad + 1] == oid:
            neighbor_mask |= 16
        if pad_flat[base_pad + row_step - 1] == oid:
            neighbor_mask |= 32
        if pad_flat[base_pad + row_step] == oid:
            neighbor_mask |= 64
        if pad_flat[base_pad + row_step + 1] == oid:
            neighbor_mask |= 128
        if _NEIGHBOR_CONNECTED[neighbor_mask]:
            flat_index = int(flat[first_index])
            grid_flat[flat_index] = EMPTY
            ids_flat[flat_index] = 0
            cell_age_flat[flat_index] = 0.0
            pad_flat[base_pad] = 0
            self._shed_removed_cell = (first_x, first_y)
            return True

        stride = self.width + 2
        code_list = codes.tolist()
        code_set = set(code_list)
        newborn_code = (newborn[1] + 1) * stride + newborn[0] + 1
        if newborn_code not in code_set:
            code_set.add(newborn_code)
        offset_bits = self._neighbor_padded_bits
        offsets = self._neighbor_padded_offsets
        full_check = death_orgs is not None and oid in death_orgs

        def attempt(index: int) -> bool:
            removed = code_list[index]
            neighbor_mask = 0
            neighbor_codes: list[int] = []
            for delta, bit in offset_bits:
                neighbor_code = removed + delta
                if neighbor_code in code_set:
                    neighbor_mask |= bit
                    neighbor_codes.append(neighbor_code)
            if not _NEIGHBOR_CONNECTED[neighbor_mask]:
                if full_check:
                    start = neighbor_codes[0]
                    seen = {start}
                    stack = [start]
                    remaining = total_cells - 1
                    while stack:
                        current = stack.pop()
                        for delta in offsets:
                            neighbor = current + delta
                            if neighbor in code_set and neighbor != removed and neighbor not in seen:
                                seen.add(neighbor)
                                stack.append(neighbor)
                    if len(seen) != remaining:
                        return False
                else:
                    pending = set(neighbor_codes[1:])
                    seen = {neighbor_codes[0]}
                    stack = [neighbor_codes[0]]
                    while stack and pending:
                        current = stack.pop()
                        for delta in offsets:
                            neighbor = current + delta
                            if neighbor in code_set and neighbor != removed and neighbor not in seen:
                                seen.add(neighbor)
                                pending.discard(neighbor)
                                stack.append(neighbor)
                    if pending:
                        return False
            x = int(xs[index])
            y = int(ys[index])
            flat_index = int(flat[index])
            grid_flat[flat_index] = EMPTY
            ids_flat[flat_index] = 0
            cell_age_flat[flat_index] = 0.0
            pad_flat[(y + pad_radius) * pad_width + x + pad_radius] = 0
            self._shed_removed_cell = (x, y)
            return True

        if attempt(first_index):
            return True
        projections_ok = projections <= -0.5
        candidate_indices = np.flatnonzero(projections_ok)
        if candidate_indices.size > 1:
            order = np.lexsort(
                (
                    ys[candidate_indices],
                    xs[candidate_indices],
                    projections[candidate_indices],
                )
            )
            for index in candidate_indices[order].tolist():
                if index == first_index:
                    continue
                if attempt(index):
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

    def _component_parts(self):
        """Label animal components once, returning flat-index metadata."""
        if _ndimage is None:
            return None
        animal_mask = self.grid == ANIMAL
        animal_flat = animal_mask.ravel()
        labels = self._label_buf
        count = _ndimage.label(
            animal_mask,
            structure=self._label_structure,
            output=labels,
        )
        if count == 0:
            return animal_flat, None, None, None, None
        flat = np.flatnonzero(animal_flat)
        if flat.size == 0:
            return animal_flat, None, None, None, None
        cell_labels = labels.ravel()[flat]
        order = np.argsort(cell_labels, kind="stable")
        sorted_cells = flat[order]
        sorted_labels = cell_labels[order]
        changes = (
            np.flatnonzero(sorted_labels[1:] != sorted_labels[:-1]) + 1
        )
        starts = np.empty(changes.size + 1, dtype=np.intp)
        starts[0] = 0
        starts[1:] = changes
        ends = np.empty_like(starts)
        ends[:-1] = changes
        ends[-1] = sorted_cells.size
        return animal_flat, starts, ends, sorted_cells, sorted_labels

    def _connected_components_flat(self) -> list[np.ndarray]:
        parts = self._component_parts()
        if parts is not None:
            _, starts, ends, sorted_cells, _ = parts
            if sorted_cells is None:
                return []
            return [
                sorted_cells[start:end]
                for start, end in zip(starts.tolist(), ends.tolist())
            ]
        width = self.width
        flat = np.flatnonzero((self.grid == ANIMAL).ravel())
        if flat.size == 0:
            return []
        ys, xs = np.divmod(flat, width)
        breaks = (
            np.flatnonzero(
                (ys[1:] != ys[:-1]) | (xs[1:] != xs[:-1] + 1)
            )
            + 1
        )
        starts = np.empty(breaks.size + 1, dtype=np.intp)
        starts[0] = 0
        starts[1:] = breaks
        ends = np.empty_like(starts)
        ends[:-1] = breaks
        ends[-1] = xs.size
        run_y = ys[starts]
        run_x0 = xs[starts]
        run_x1 = xs[ends - 1]
        ry = run_y.tolist()
        rx0 = run_x0.tolist()
        rx1 = run_x1.tolist()
        run_count = len(ry)
        parent = list(range(run_count))
        prev_lo = -1
        prev_hi = -1
        row_lo = 0
        while row_lo < run_count:
            y = ry[row_lo]
            row_hi = row_lo + 1
            while row_hi < run_count and ry[row_hi] == y:
                row_hi += 1
            if prev_hi > prev_lo and ry[prev_lo] == y - 1:
                j = prev_lo
                for i in range(row_lo, row_hi):
                    a0 = rx0[i] - 1
                    a1 = rx1[i] + 1
                    while j < prev_hi and rx1[j] < a0:
                        j += 1
                    k = j
                    while k < prev_hi and rx0[k] <= a1:
                        rk = k
                        pk = parent[rk]
                        if pk != rk:
                            while parent[pk] != pk:
                                pk = parent[pk]
                            parent[rk] = pk
                            rk = pk
                        if i != rk:
                            parent[rk] = i
                        k += 1
            prev_lo, prev_hi = row_lo, row_hi
            row_lo = row_hi
        parent_np = np.asarray(parent, dtype=np.int32)
        while True:
            jumped = parent_np[parent_np]
            if np.array_equal(jumped, parent_np):
                break
            parent_np = jumped
        roots_np = parent_np
        lengths = (run_x1 - run_x0 + 1).astype(np.int64)
        total = int(lengths.sum())
        starts_flat = run_y.astype(np.int64) * width + run_x0
        cumulative = np.cumsum(lengths)
        offsets = np.repeat(starts_flat, lengths)
        within = np.arange(total, dtype=np.int64) - np.repeat(
            cumulative - lengths, lengths
        )
        cell_flat = offsets + within
        cell_roots = np.repeat(roots_np, lengths)
        order = np.argsort(cell_roots, kind="stable")
        sorted_roots = cell_roots[order]
        sorted_cells = cell_flat[order]
        changes = np.flatnonzero(sorted_roots[1:] != sorted_roots[:-1]) + 1
        component_starts = np.empty(changes.size + 1, dtype=np.intp)
        component_starts[0] = 0
        component_starts[1:] = changes
        component_ends = np.empty_like(component_starts)
        component_ends[:-1] = changes
        component_ends[-1] = total
        return [
            sorted_cells[start:end]
            for start, end in zip(
                component_starts.tolist(), component_ends.tolist()
            )
        ]

    def _synchronize_organisms_fast(self) -> None:
        if self._sync_full_needed or self._death_removed_orgs:
            self._sync_full_needed = False
            self._death_removed_orgs = None
            self._synchronize_organisms()
            return
        organism_dict = self.organisms
        animal_mask = self._animal_buf
        np.equal(self.grid, ANIMAL, out=animal_mask)
        animal_flat = animal_mask.ravel()
        ids_flat = self.organism_ids.ravel()
        total_cells = int(np.count_nonzero(animal_mask))
        seen_cells = 0
        needs_refresh: list[Organism] = []
        for organism_id, organism in organism_dict.items():
            if not organism.alive:
                self._synchronize_organisms()
                return
            flat = organism._flat_cells
            if flat is None or flat.size == 0:
                self._synchronize_organisms()
                return
            seen_cells += int(flat.size)
            if ids_flat[flat].tobytes() != organism._id_bytes * flat.size:
                self._synchronize_organisms()
                return
            if not organism._flat_sorted:
                needs_refresh.append(organism)
        if (
            seen_cells != total_cells
            or not np.array_equal(ids_flat != 0, animal_flat)
        ):
            self._synchronize_organisms()
            return
        width = self.width
        for organism in needs_refresh:
            flat = organism._flat_cells
            ys_arr, xs_arr = np.divmod(flat, width)
            cells = set(zip(xs_arr.tolist(), ys_arr.tolist()))
            organism.refresh_cells(cells, xs_arr, ys_arr, copy_cells=False)
        if len(organism_dict) > 1:
            sorted_order = True
            previous_key = None
            for organism in organism_dict.values():
                flat = organism._flat_cells
                key = (-flat.size, int(flat[0]))
                if previous_key is not None and key < previous_key:
                    sorted_order = False
                    break
                previous_key = key
            if not sorted_order:
                ordered = sorted(
                    organism_dict.items(),
                    key=lambda item: (
                        -item[1]._flat_cells.size,
                        int(item[1]._flat_cells[0]),
                    ),
                )
                self.organisms = {oid: org for oid, org in ordered}

    def _synchronize_organisms(self) -> None:
        self._sync_full_needed = False
        self._death_removed_orgs = None
        width, height = self.width, self.height
        ids_flat = self.organism_ids.ravel()

        parts = self._component_parts()
        fast_entries: list[tuple[int, int, Organism]] = []
        used_ids: set[int] = set()
        fast = False
        if parts is not None:
            animal_flat, starts, ends, sorted_cells, sorted_labels = parts
            if sorted_cells is None:
                components = []
                fast = True
            else:
                components = None
                counts = ends - starts
                animal_ids = ids_flat[sorted_cells]
                first_ids = animal_ids[starts]
                homogeneous = True
                if animal_ids.size > 1:
                    id_changes = animal_ids[1:] != animal_ids[:-1]
                    if id_changes.any():
                        label_changes = (
                            sorted_labels[1:] != sorted_labels[:-1]
                        )
                        if np.any(id_changes & ~label_changes):
                            homogeneous = False
                if homogeneous:
                    fast = True
                    order_indices = sorted(
                        range(first_ids.size),
                        key=lambda idx: int(counts[idx]),
                        reverse=True,
                    )
                    old_organisms = self.organisms
                    for idx in order_indices:
                        organism_id = int(first_ids[idx])
                        if organism_id <= 0:
                            fast = False
                            break
                        organism = old_organisms.get(organism_id)
                        if organism is None:
                            fast = False
                            break
                        if organism_id in used_ids:
                            fast = False
                            break
                        if (
                            organism.brain is None
                            and counts[idx] >= BRAIN_FORMATION_CELLS
                        ):
                            fast = False
                            break
                        used_ids.add(organism_id)
                        fast_entries.append((idx, organism_id, organism))
            old_organisms = self.organisms
            if fast:
                for organism_id, organism in old_organisms.items():
                    if organism_id not in used_ids and organism.alive:
                        organism.alive = False
                        self.deaths += 1
                next_organisms: dict[int, Organism] = {}
                for idx, organism_id, organism in fast_entries:
                    start = int(starts[idx])
                    end = int(ends[idx])
                    if start == 0 and end == sorted_cells.size:
                        component_arr = sorted_cells
                    else:
                        component_arr = sorted_cells[start:end]
                    cached_flat = organism._flat_cells
                    if (
                        cached_flat is not None
                        and cached_flat.size == component_arr.size
                        and np.array_equal(component_arr, cached_flat)
                    ):
                        next_organisms[organism_id] = organism
                        continue
                    ys_arr, xs_arr = np.divmod(component_arr, width)
                    cells = set(zip(xs_arr.tolist(), ys_arr.tolist()))
                    organism.refresh_cells(
                        cells, xs_arr, ys_arr, copy_cells=False
                    )
                    next_organisms[organism_id] = organism
                self.organisms = next_organisms
                stale = np.flatnonzero(~animal_flat & (ids_flat != 0))
                if stale.size:
                    ids_flat[stale] = 0
                    stale_y, stale_x = np.divmod(stale, width)
                    pad_radius = self._id_pad_radius
                    self._id_pad_flat[
                        (stale_y + pad_radius) * self._id_pad_width
                        + stale_x
                        + pad_radius
                    ] = 0
                return
            if components is None:
                components = [
                    sorted_cells[start:end]
                    for start, end in zip(starts.tolist(), ends.tolist())
                ]
                components.sort(key=len, reverse=True)
        else:
            animal_flat = self.grid.ravel() == ANIMAL
            components = sorted(
                self._connected_components_flat(), key=len, reverse=True
            )

        old_organisms = self.organisms
        observed_ids = {
            int(value) for value in np.unique(ids_flat[animal_flat]) if value > 0
        }
        for organism_id, organism in old_organisms.items():
            if organism_id not in observed_ids and organism.alive:
                organism.alive = False
                self.deaths += 1

        next_organisms: dict[int, Organism] = {}
        updated_flat = np.zeros(width * height, dtype=self.organism_ids.dtype)
        used_ids = set()
        consumed_energy_ids: set[int] = set()
        for component in components:
            component_arr = component
            ys_arr, xs_arr = np.divmod(component_arr, width)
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
            xs_list = xs_arr.tolist()
            ys_list = ys_arr.tolist()
            cells = set(zip(xs_list, ys_list))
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

            organism.refresh_cells(cells, xs_arr, ys_arr)
            if merged_energy is not None:
                organism.energy = min(organism.max_energy, merged_energy)
            if organism.brain is None and len(cells) >= BRAIN_FORMATION_CELLS:
                organism.brain = Brain(organism.visual_seed, organism.genome)
            next_organisms[organism_id] = organism
            updated_flat[component_arr] = organism_id

        self.organisms = next_organisms
        self.organism_ids = updated_flat.reshape(height, width)
        self._id_pad_interior[:] = self.organism_ids

    def _connected_components(self) -> list[set[tuple[int, int]]]:
        width = self.width
        return [
            {(int(index % width), int(index // width)) for index in component}
            for component in self._connected_components_flat()
        ]

    def _neighbor_count(self, mask: np.ndarray) -> np.ndarray:
        height, width = self.height, self.width
        if mask.shape == (height, width):
            padded = self._mask_pad
            padded[1:-1, 1:-1] = mask
            out = self._count_buf
            vertical = self._mask_vertical
        else:
            padded = np.zeros((height + 2, width + 2), dtype=np.uint8)
            padded[1:-1, 1:-1] = mask
            out = np.empty((height, width), dtype=np.uint8)
            vertical = np.empty((height, width + 2), dtype=np.uint8)
        # Separable 3x3 box sum: vertical first, then horizontal.
        np.add(padded[0:height, :], padded[1 : height + 1, :], out=vertical)
        vertical += padded[2 : height + 2, :]
        np.add(
            vertical[:, 0:width],
            vertical[:, 1 : width + 1],
            out=out,
        )
        out += vertical[:, 2 : width + 2]
        return out

    def _neighbor_components(
        self, mask: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        height, width = self.height, self.width
        if mask.shape == (height, width):
            padded = self._mask_pad
            padded[1:-1, 1:-1] = mask
            cardinal = self._cardinal_buf
            diagonal = self._diagonal_buf
            neighbors = self._neighbors_buf
        else:
            padded = np.zeros((height + 2, width + 2), dtype=np.uint8)
            padded[1:-1, 1:-1] = mask
            cardinal = np.empty((height, width), dtype=np.uint8)
            diagonal = np.empty((height, width), dtype=np.uint8)
            neighbors = np.empty((height, width), dtype=np.uint8)
        np.add(padded[0:height, 1 : width + 1], padded[1 : height + 1, 0:width], out=cardinal)
        cardinal += padded[1 : height + 1, 2 : width + 2]
        cardinal += padded[2 : height + 2, 1 : width + 1]
        np.add(padded[0:height, 0:width], padded[0:height, 2 : width + 2], out=diagonal)
        diagonal += padded[2 : height + 2, 0:width]
        diagonal += padded[2 : height + 2, 2 : width + 2]
        np.add(cardinal, diagonal, out=neighbors)
        return cardinal, diagonal, neighbors

    def _potential_flat(self, flat_indices: np.ndarray) -> np.ndarray:
        """Evaluate the Lenia potential only for selected flat grid indices."""
        return self._potential_lut[
            self._cardinal_buf.ravel()[flat_indices],
            self._diagonal_buf.ravel()[flat_indices],
        ]

    def _neighborhood(self, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        height, width = self.height, self.width
        if mask.shape == (height, width):
            padded = self._mask_pad
            padded[1:-1, 1:-1] = mask
            cardinal = self._cardinal_buf
            diagonal = self._diagonal_buf
            neighbors = self._neighbors_buf
            weighted = self._weighted_buf
        else:
            padded = np.zeros((height + 2, width + 2), dtype=np.uint8)
            padded[1:-1, 1:-1] = mask
            cardinal = np.empty((height, width), dtype=np.uint8)
            diagonal = np.empty((height, width), dtype=np.uint8)
            neighbors = np.empty((height, width), dtype=np.uint8)
            weighted = np.empty((height, width), dtype=np.float32)
        np.add(padded[0:height, 1 : width + 1], padded[1 : height + 1, 0:width], out=cardinal)
        cardinal += padded[1 : height + 1, 2 : width + 2]
        cardinal += padded[2 : height + 2, 1 : width + 1]
        np.add(padded[0:height, 0:width], padded[0:height, 2 : width + 2], out=diagonal)
        diagonal += padded[2 : height + 2, 0:width]
        diagonal += padded[2 : height + 2, 2 : width + 2]
        np.add(cardinal, diagonal, out=neighbors)
        np.multiply(diagonal, np.float32(LENIA_DIAGONAL_WEIGHT), out=weighted)
        weighted += cardinal
        weighted -= np.float32(2.8)
        weighted *= np.float32(1.0 / 1.8)
        np.square(weighted, out=weighted)
        np.negative(weighted, out=weighted)
        np.exp(weighted, out=weighted)
        return neighbors, weighted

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
            self._sync_full_needed = True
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
