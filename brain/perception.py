"""Convert edible targets, nearby threats, walls, and body state into sensors."""

import math

from utils.math_utils import clamp, to_local

SENSOR_COUNT = 12


def perceive(creature, nearby_plants: list, nearby_creatures: list) -> list[float]:
    vision = creature.vision_radius
    living_nearby = [
        other
        for other in nearby_creatures
        if other is not creature and other.alive
    ]
    food_targets = []
    if creature.genome.eats_plants:
        food_targets.extend(plant for plant in nearby_plants if plant.energy > 0)
    if creature.genome.hunts:
        food_targets.extend(
            other
            for other in living_nearby
            if (
                other.genome.diet == "herbivore"
                if creature.genome.diet == "carnivore"
                else other.genome.diet != "carnivore"
            )
        )
    nearest_food = _nearest(creature, food_targets, vision)

    if creature.genome.diet == "carnivore":
        nearest_creature = nearest_food
    else:
        nearest_creature = _nearest(
            creature,
            (other for other in living_nearby if other.genome.diet == "carnivore"),
            vision,
        )

    if nearest_food is None:
        target_signals = [0.0, 0.0, 1.0]
    else:
        target_signals = _relative_signals(creature, nearest_food, vision)

    if nearest_creature is None:
        creature_signals = [0.0, 0.0, 1.0]
    else:
        creature_signals = _relative_signals(creature, nearest_creature, vision)

    wall_signals = [
        _wall_distance(creature, creature.heading, vision),
        _wall_distance(creature, creature.heading - math.pi / 2, vision),
        _wall_distance(creature, creature.heading + math.pi / 2, vision),
    ]
    energy = clamp(creature.energy / creature.max_energy, 0.0, 1.0)
    health = clamp(creature.health / creature.max_health, 0.0, 1.0)
    hunger = 1.0 - energy
    return target_signals + creature_signals + wall_signals + [energy, health, hunger]


def _nearest(creature, candidates, radius: float):
    closest = None
    closest_distance = radius * radius
    for candidate in candidates:
        dx = candidate.x - creature.x
        dy = candidate.y - creature.y
        distance = dx * dx + dy * dy
        if distance < closest_distance:
            closest = candidate
            closest_distance = distance
    return closest


def _relative_signals(creature, target, vision: float) -> list[float]:
    dx = target.x - creature.x
    dy = target.y - creature.y
    forward, sideways = to_local(dx, dy, creature.heading)
    distance = math.hypot(dx, dy)
    return [
        clamp(forward / vision, -1.0, 1.0),
        clamp(sideways / vision, -1.0, 1.0),
        clamp(distance / vision, 0.0, 1.0),
    ]


def _wall_distance(creature, angle: float, vision: float) -> float:
    dx = math.cos(angle)
    dy = math.sin(angle)
    distances = []
    if dx > 0:
        distances.append((creature.world_width - creature.x) / dx)
    elif dx < 0:
        distances.append(-creature.x / dx)
    if dy > 0:
        distances.append((creature.world_height - creature.y) / dy)
    elif dy < 0:
        distances.append(-creature.y / dy)
    distance = min((value for value in distances if value >= 0), default=vision)
    return clamp(distance / vision, 0.0, 1.0)
