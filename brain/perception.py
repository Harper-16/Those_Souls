"""Convert edible targets, nearby threats, walls, and body state into sensors."""

import math

from utils.math_utils import clamp, to_local

SENSOR_COUNT = 12


def perceive_into(
    creature, nearby_plants: list, nearby_creatures: list, out
) -> None:
    vision = creature.vision_radius
    creature_x = creature.x
    creature_y = creature.y
    vision_sq = vision * vision
    nearest_food = None
    nearest_threat = None
    food_distance = vision_sq
    threat_distance = vision_sq
    eats_plants = creature.eats_plants
    hunts = creature.hunts
    carnivore = creature.is_carnivore

    if eats_plants:
        for plant in nearby_plants:
            if plant.energy > 0:
                dx = plant.x - creature_x
                dy = plant.y - creature_y
                distance = dx * dx + dy * dy
                if distance < food_distance:
                    nearest_food = plant
                    food_distance = distance

    if hunts or not carnivore:
        for other in nearby_creatures:
            if other is creature or not other.alive:
                continue
            want_food = False
            if hunts:
                if carnivore:
                    want_food = other.is_herbivore
                else:
                    want_food = not other.is_carnivore
            want_threat = (not carnivore) and other.is_carnivore
            if want_food or want_threat:
                dx = other.x - creature_x
                dy = other.y - creature_y
                distance = dx * dx + dy * dy
                if want_food and distance < food_distance:
                    nearest_food = other
                    food_distance = distance
                if want_threat and distance < threat_distance:
                    nearest_threat = other
                    threat_distance = distance

    if carnivore:
        nearest_creature = nearest_food
    else:
        nearest_creature = nearest_threat

    heading = creature.heading
    cosine = math.cos(heading)
    sine = math.sin(heading)
    if nearest_food is None:
        out[0] = 0.0
        out[1] = 0.0
        out[2] = 1.0
    else:
        dx = nearest_food.x - creature_x
        dy = nearest_food.y - creature_y
        forward = (dx * cosine + dy * sine) / vision
        if forward < -1.0:
            forward = -1.0
        elif forward > 1.0:
            forward = 1.0
        sideways = (-dx * sine + dy * cosine) / vision
        if sideways < -1.0:
            sideways = -1.0
        elif sideways > 1.0:
            sideways = 1.0
        distance = math.hypot(dx, dy) / vision
        if distance < 0.0:
            distance = 0.0
        elif distance > 1.0:
            distance = 1.0
        out[0] = forward
        out[1] = sideways
        out[2] = distance

    if nearest_creature is None:
        out[3] = 0.0
        out[4] = 0.0
        out[5] = 1.0
    else:
        dx = nearest_creature.x - creature_x
        dy = nearest_creature.y - creature_y
        forward = (dx * cosine + dy * sine) / vision
        if forward < -1.0:
            forward = -1.0
        elif forward > 1.0:
            forward = 1.0
        sideways = (-dx * sine + dy * cosine) / vision
        if sideways < -1.0:
            sideways = -1.0
        elif sideways > 1.0:
            sideways = 1.0
        distance = math.hypot(dx, dy) / vision
        if distance < 0.0:
            distance = 0.0
        elif distance > 1.0:
            distance = 1.0
        out[3] = forward
        out[4] = sideways
        out[5] = distance

    world_width = creature.world_width
    world_height = creature.world_height
    out[6] = _wall_ray(
        creature_x, creature_y, world_width, world_height, cosine, sine, vision
    )
    out[7] = _wall_ray(
        creature_x, creature_y, world_width, world_height, sine, -cosine, vision
    )
    out[8] = _wall_ray(
        creature_x, creature_y, world_width, world_height, -sine, cosine, vision
    )
    energy = creature.energy / creature.max_energy
    if energy < 0.0:
        energy = 0.0
    elif energy > 1.0:
        energy = 1.0
    health = creature.health / creature.max_health
    if health < 0.0:
        health = 0.0
    elif health > 1.0:
        health = 1.0
    hunger = 1.0 - energy
    out[9] = energy
    out[10] = health
    out[11] = hunger


def perceive(creature, nearby_plants: list, nearby_creatures: list) -> list[float]:
    out = [0.0] * SENSOR_COUNT
    perceive_into(creature, nearby_plants, nearby_creatures, out)
    return out

def _relative_signals_axes(
    dx: float, dy: float, cosine: float, sine: float, vision: float
) -> list[float]:
    forward = (dx * cosine + dy * sine) / vision
    if forward < -1.0:
        forward = -1.0
    elif forward > 1.0:
        forward = 1.0
    sideways = (-dx * sine + dy * cosine) / vision
    if sideways < -1.0:
        sideways = -1.0
    elif sideways > 1.0:
        sideways = 1.0
    distance = math.hypot(dx, dy) / vision
    if distance < 0.0:
        distance = 0.0
    elif distance > 1.0:
        distance = 1.0
    return [forward, sideways, distance]


def _wall_ray(
    x: float,
    y: float,
    world_width: int,
    world_height: int,
    dx: float,
    dy: float,
    vision: float,
) -> float:
    distance = vision
    if dx > 0:
        candidate = (world_width - x) / dx
        if candidate < distance:
            distance = candidate
    elif dx < 0:
        candidate = -x / dx
        if candidate < distance:
            distance = candidate
    if dy > 0:
        candidate = (world_height - y) / dy
        if candidate < distance:
            distance = candidate
    elif dy < 0:
        candidate = -y / dy
        if candidate < distance:
            distance = candidate
    distance /= vision
    if distance < 0.0:
        return 0.0
    if distance > 1.0:
        return 1.0
    return distance


def _nearest(creature, candidates, radius: float):
    closest = None
    closest_distance = radius * radius
    creature_x = creature.x
    creature_y = creature.y
    for candidate in candidates:
        dx = candidate.x - creature_x
        dy = candidate.y - creature_y
        distance = dx * dx + dy * dy
        if distance < closest_distance:
            closest = candidate
            closest_distance = distance
    return closest


def _relative_signals(creature, target, vision: float) -> list[float]:
    heading = creature.heading
    return _relative_signals_axes(
        target.x - creature.x,
        target.y - creature.y,
        math.cos(heading),
        math.sin(heading),
        vision,
    )


def _wall_distance(creature, angle: float, vision: float) -> float:
    dx = math.cos(angle)
    dy = math.sin(angle)
    distance = vision
    if dx > 0:
        candidate = (creature.world_width - creature.x) / dx
        if candidate < distance:
            distance = candidate
    elif dx < 0:
        candidate = -creature.x / dx
        if candidate < distance:
            distance = candidate
    if dy > 0:
        candidate = (creature.world_height - creature.y) / dy
        if candidate < distance:
            distance = candidate
    elif dy < 0:
        candidate = -creature.y / dy
        if candidate < distance:
            distance = candidate
    distance /= vision
    if distance < 0.0:
        return 0.0
    if distance > 1.0:
        return 1.0
    return distance
