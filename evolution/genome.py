"""Heritable neural and body characteristics with bounded mutation."""

import copy
import random
from dataclasses import dataclass, field
from typing import Literal

from config import (
    CREATURE_MAX_SPEED,
    CREATURE_METABOLISM,
    CREATURE_MUTATION_RATE,
    CREATURE_RADIUS,
    CREATURE_VISION_RADIUS,
    DIET_MUTATION_CHANCE,
    INITIAL_HERBIVORE_FRACTION,
    INITIAL_OMNIVORE_FRACTION,
    MORPHOLOGY_MUTATION_RATE,
    MORPHOLOGY_MUTATION_STRENGTH,
    MUTATION_WEIGHT_STRENGTH,
)
from brain.neural_network import Matrix

Diet = Literal["herbivore", "carnivore", "omnivore"]


@dataclass
class Genome:
    encoder_weights: Matrix
    encoder_biases: list[float]
    memory_input_weights: Matrix
    memory_recurrent_weights: Matrix
    memory_biases: list[float]
    decision_weights: Matrix
    decision_biases: list[float]
    output_weights: Matrix
    output_biases: list[float]
    shape_genes: list[float]
    diet: Diet
    vision_radius: float = CREATURE_VISION_RADIUS
    max_speed: float = CREATURE_MAX_SPEED
    body_size: float = CREATURE_RADIUS
    metabolism: float = CREATURE_METABOLISM
    mutation_rate: float = CREATURE_MUTATION_RATE
    photosynthesis: float = 0.0
    armor: float = 0.0
    aggression: float = 0.0
    gregariousness: float = 0.0
    exploration: float = 0.5
    pigment_hue: float = 0.0
    pigment_saturation: float = 0.8
    dormancy: float = 0.0
    generation: int = 0
    # Community / Creature Forge metadata and author-defined constraints.
    species_name: str = ""
    author: str = "nature"
    description: str = ""
    pigment_pattern: str = "solid"
    abilities: dict[str, bool] = field(default_factory=dict)
    locked_traits: list[str] = field(default_factory=list)
    trait_limits: dict[str, list[float]] = field(default_factory=dict)

    @property
    def eats_plants(self) -> bool:
        return self.abilities.get("graze", True) and self.diet in ("herbivore", "omnivore")

    @property
    def hunts(self) -> bool:
        return self.abilities.get("hunt", True) and self.diet in ("carnivore", "omnivore")

    @property
    def can_reproduce(self) -> bool:
        return self.abilities.get("reproduce", True)

    def trait_range(self, name: str, default_min: float, default_max: float) -> tuple[float, float]:
        bounds = self.trait_limits.get(name)
        if not bounds or len(bounds) != 2:
            return default_min, default_max
        low = max(default_min, float(bounds[0]))
        high = min(default_max, float(bounds[1]))
        if low > high:
            return default_min, default_max
        return low, high

    @classmethod
    def from_brain(cls, brain, seed: int | None = None) -> "Genome":
        rng = random.Random(seed)
        diet_roll = rng.random()
        if diet_roll < INITIAL_HERBIVORE_FRACTION:
            diet: Diet = "herbivore"
        elif diet_roll < INITIAL_HERBIVORE_FRACTION + INITIAL_OMNIVORE_FRACTION:
            diet = "omnivore"
        else:
            diet = "carnivore"
        return cls(
            encoder_weights=brain.encoder_weights.tolist(),
            encoder_biases=brain.encoder_biases.tolist(),
            memory_input_weights=brain.memory.input_weights.tolist(),
            memory_recurrent_weights=brain.memory.memory_weights.tolist(),
            memory_biases=brain.memory.biases.tolist(),
            decision_weights=brain.decision_weights.tolist(),
            decision_biases=brain.decision_biases.tolist(),
            output_weights=brain.output_weights.tolist(),
            output_biases=brain.output_biases.tolist(),
            shape_genes=[rng.uniform(-1.0, 1.0) for _ in range(8)],
            diet=diet,
            vision_radius=rng.uniform(16.0, 52.0),
            max_speed=rng.uniform(36.0, 108.0),
            body_size=rng.uniform(3.0, 8.0),
            metabolism=rng.uniform(0.25, 0.9),
            photosynthesis=rng.random(),
            armor=rng.random(),
            aggression=rng.random(),
            gregariousness=rng.uniform(-1.0, 1.0),
            exploration=rng.random(),
            pigment_hue=rng.random(),
            pigment_saturation=rng.uniform(0.65, 0.95),
            dormancy=rng.random(),
        )

    def mutated(self, rng: random.Random) -> "Genome":
        child = copy.deepcopy(self)
        locked = set(child.locked_traits)
        rate = max(0.0, self.mutation_rate)
        if rate <= 0.0:
            return child
        if "brain" not in locked:
            for matrix in (
                child.encoder_weights,
                child.memory_input_weights,
                child.memory_recurrent_weights,
                child.decision_weights,
                child.output_weights,
            ):
                _mutate_matrix(matrix, rate, rng)
            for vector in (
                child.encoder_biases,
                child.memory_biases,
                child.decision_biases,
                child.output_biases,
            ):
                _mutate_vector(vector, rate, rng)
        if "shape" not in locked:
            _mutate_shape(child.shape_genes, rng)
        if (
            "diet" not in locked
            and rng.random() < DIET_MUTATION_CHANCE
        ):
            diets: tuple[Diet, ...] = ("herbivore", "carnivore", "omnivore")
            allowed = [
                diet
                for diet in diets
                if diet != self.diet
                and (self.abilities.get("graze", True) or diet not in ("herbivore", "omnivore"))
                and (self.abilities.get("hunt", True) or diet not in ("carnivore", "omnivore"))
            ]
            if allowed:
                child.diet = rng.choice(allowed)

        def mutate(name: str, value: float, strength: float, low: float, high: float) -> float:
            if name in locked:
                return value
            lo, hi = self.trait_range(name, low, high)
            return _mutate_trait(value, rate, strength, lo, hi, rng)

        child.vision_radius = mutate("vision_radius", self.vision_radius, 5.0, 10.0, 85.0)
        child.max_speed = mutate("max_speed", self.max_speed, 8.0, 20.0, 125.0)
        child.body_size = mutate("body_size", self.body_size, 0.7, 3.0, 11.0)
        child.metabolism = mutate("metabolism", self.metabolism, 0.1, 0.2, 1.5)
        child.photosynthesis = mutate("photosynthesis", self.photosynthesis, 0.12, 0.0, 1.0)
        child.armor = mutate("armor", self.armor, 0.12, 0.0, 1.0)
        child.aggression = mutate("aggression", self.aggression, 0.12, 0.0, 1.0)
        child.gregariousness = mutate("gregariousness", self.gregariousness, 0.15, -1.0, 1.0)
        child.exploration = mutate("exploration", self.exploration, 0.12, 0.0, 1.0)
        child.pigment_hue = mutate("pigment_hue", self.pigment_hue, 0.04, 0.0, 1.0)
        child.pigment_saturation = mutate(
            "pigment_saturation", self.pigment_saturation, 0.06, 0.45, 1.0
        )
        child.dormancy = mutate("dormancy", self.dormancy, 0.12, 0.0, 1.0)
        if (
            "pattern" not in locked
            and "pigment_pattern" not in locked
            and rng.random() < rate * 2.0
        ):
            patterns = ["solid", "banded", "spotted", "gradient"]
            choices = [pattern for pattern in patterns if pattern != child.pigment_pattern]
            if choices:
                child.pigment_pattern = rng.choice(choices)
        if (
            "mutation_rate" not in locked
            and rng.random() < rate
        ):
            lo, hi = self.trait_range("mutation_rate", 0.0, 0.12)
            child.mutation_rate = _clamp(
                self.mutation_rate + rng.gauss(0.0, 0.005), lo, hi
            )
        return child


def _mutate_matrix(matrix: Matrix, rate: float, rng: random.Random) -> None:
    for row in matrix:
        _mutate_vector(row, rate, rng)


def _mutate_vector(values: list[float], rate: float, rng: random.Random) -> None:
    for index, value in enumerate(values):
        if rng.random() < rate:
            values[index] = value + rng.gauss(0.0, MUTATION_WEIGHT_STRENGTH)


def _mutate_shape(genes: list[float], rng: random.Random) -> None:
    for index, value in enumerate(genes):
        if rng.random() < MORPHOLOGY_MUTATION_RATE:
            genes[index] = _clamp(
                value + rng.gauss(0.0, MORPHOLOGY_MUTATION_STRENGTH), -1.0, 1.0
            )


def _mutate_trait(
    value: float,
    rate: float,
    strength: float,
    minimum: float,
    maximum: float,
    rng: random.Random,
) -> float:
    if rng.random() < rate:
        value += rng.gauss(0.0, strength)
    return _clamp(value, minimum, maximum)


def _clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(maximum, value))
