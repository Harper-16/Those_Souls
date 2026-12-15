"""Creature DNA schema for the community Creature Forge.

A :class:`CreatureTemplate` is the portable, human-editable description of a
community creature.  It captures appearance, physiology, starting conditions,
abilities and the hard limits inside which evolution is allowed to explore.
At runtime the simulation turns it into an ordinary heritable
:class:`evolution.genome.Genome`; after release nobody steers the organism.
"""

from __future__ import annotations

import base64
import copy
from dataclasses import dataclass, field
import json
import math
import random
import secrets
import zlib

from brain import Brain
from config import (
    CREATURE_MAX_SPEED,
    CREATURE_METABOLISM,
    CREATURE_MUTATION_RATE,
    CREATURE_RADIUS,
    CREATURE_VISION_RADIUS,
)
from evolution.genome import Genome

CREATURE_FORMAT = "those-souls-creature-v1"
SHARE_PREFIX = "SOUL1:"

DIET_OPTIONS = ("herbivore", "carnivore", "omnivore")
SHAPE_OPTIONS = ("branch", "spiral", "radial", "ring")
PATTERN_OPTIONS = ("solid", "banded", "spotted", "gradient")
ABILITY_KEYS = ("hunt", "graze", "photosynthesize", "hibernate", "reproduce")
ABILITY_LABELS = {
    "hunt": "Hunt",
    "graze": "Graze",
    "photosynthesize": "Photosynthesize",
    "hibernate": "Hibernate",
    "reproduce": "Reproduce",
}
LOCKABLE_TRAITS = (
    "diet",
    "shape",
    "pattern",
    "pigment_pattern",
    "brain",
    "vision_radius",
    "max_speed",
    "body_size",
    "metabolism",
    "photosynthesis",
    "armor",
    "aggression",
    "gregariousness",
    "exploration",
    "dormancy",
    "pigment_hue",
    "pigment_saturation",
    "mutation_rate",
)

# Base hard limits for every heritable numeric trait.
BASE_TRAIT_LIMITS: dict[str, tuple[float, float]] = {
    "vision_radius": (10.0, 85.0),
    "max_speed": (20.0, 125.0),
    "body_size": (3.0, 11.0),
    "metabolism": (0.2, 1.5),
    "photosynthesis": (0.0, 1.0),
    "armor": (0.0, 1.0),
    "aggression": (0.0, 1.0),
    "gregariousness": (-1.0, 1.0),
    "exploration": (0.0, 1.0),
    "dormancy": (0.0, 1.0),
    "pigment_hue": (0.0, 1.0),
    "pigment_saturation": (0.45, 1.0),
    "mutation_rate": (0.0, 0.12),
}
DEFAULT_TRAIT_LIMITS = {name: [low, high] for name, (low, high) in BASE_TRAIT_LIMITS.items()}

_SHAPE_STYLES = {"branch": -0.85, "spiral": -0.3, "radial": 0.3, "ring": 0.85}
_NAME_A = ("Ember", "Glass", "Thorn", "Moss", "Static", "Sun", "Dusk", "Frost", "Coral", "Void", "Amber", "Echo", "Iron", "Bloom")
_NAME_B = ("Grazer", "Drifter", "Stalker", "Back", "Wisp", "Mote", "Lurker", "Crawler", "Weaver", "Hermit", "Dancer", "Singer", "Seeker", "Bloom")
_GENERA = ("Soulia", "Lenia", "Avidia", "Tierria", "Boida", "Gaiana", "Minima", "Noctua")


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _clean_text(value: object, limit: int = 48, default: str = "") -> str:
    text = str(value if value is not None else default).replace("\n", " ").replace("\r", " ")
    text = "".join(ch for ch in text if ch.isprintable())
    text = " ".join(text.split())
    return text[:limit] if text else default


def _clean_number(value: object, low: float, high: float, default: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = default
    if not math.isfinite(number):
        number = default
    return _clamp(number, low, high)


@dataclass
class CreatureTemplate:
    name: str = "New Creature"
    species: str = "Novus creatura"
    author: str = "community"
    description: str = ""
    diet: str = "herbivore"
    shape: str = "spiral"
    arms: int = 3
    twist: float = 0.0
    pigment_hue: float = 0.52
    pigment_saturation: float = 0.82
    pigment_pattern: str = "solid"
    body_size: float = 5.0
    max_speed: float = 72.0
    vision_radius: float = 32.0
    metabolism: float = CREATURE_METABOLISM
    photosynthesis: float = 0.0
    armor: float = 0.15
    aggression: float = 0.25
    gregariousness: float = 0.2
    exploration: float = 0.5
    dormancy: float = 0.1
    mutation_rate: float = CREATURE_MUTATION_RATE
    starting_energy: float = 240.0
    brain_seed: int = 1
    abilities: dict[str, bool] = field(
        default_factory=lambda: {key: True for key in ABILITY_KEYS}
    )
    locked_traits: list[str] = field(default_factory=list)
    trait_limits: dict[str, list[float]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.normalize()

    # -------------------------------------------------------------- validation
    def normalize(self) -> None:
        self.name = _clean_text(self.name, 40, "New Creature")
        self.species = _clean_text(self.species, 48, "Novus creatura")
        self.author = _clean_text(self.author, 32, "community")
        self.description = _clean_text(self.description, 400, "")
        if self.diet not in DIET_OPTIONS:
            self.diet = "herbivore"
        if self.shape not in SHAPE_OPTIONS:
            self.shape = "spiral"
        if self.pigment_pattern not in PATTERN_OPTIONS:
            self.pigment_pattern = "solid"
        try:
            self.arms = int(round(float(self.arms)))
        except (TypeError, ValueError):
            self.arms = 3
        self.arms = int(_clamp(self.arms, 2, 6))
        self.twist = _clean_number(self.twist, -1.0, 1.0, 0.0)
        self.pigment_hue = _clean_number(self.pigment_hue, 0.0, 1.0, 0.52)
        self.pigment_saturation = _clean_number(self.pigment_saturation, 0.45, 1.0, 0.82)
        self.vision_radius = _clean_number(
            self.vision_radius, *BASE_TRAIT_LIMITS["vision_radius"], CREATURE_VISION_RADIUS
        )
        self.max_speed = _clean_number(
            self.max_speed, *BASE_TRAIT_LIMITS["max_speed"], CREATURE_MAX_SPEED
        )
        self.body_size = _clean_number(
            self.body_size, *BASE_TRAIT_LIMITS["body_size"], CREATURE_RADIUS
        )
        self.metabolism = _clean_number(
            self.metabolism, *BASE_TRAIT_LIMITS["metabolism"], CREATURE_METABOLISM
        )
        self.photosynthesis = _clean_number(
            self.photosynthesis, *BASE_TRAIT_LIMITS["photosynthesis"], 0.0
        )
        self.armor = _clean_number(self.armor, *BASE_TRAIT_LIMITS["armor"], 0.15)
        self.aggression = _clean_number(self.aggression, *BASE_TRAIT_LIMITS["aggression"], 0.25)
        self.gregariousness = _clean_number(
            self.gregariousness, *BASE_TRAIT_LIMITS["gregariousness"], 0.2
        )
        self.exploration = _clean_number(
            self.exploration, *BASE_TRAIT_LIMITS["exploration"], 0.5
        )
        self.dormancy = _clean_number(self.dormancy, *BASE_TRAIT_LIMITS["dormancy"], 0.1)
        self.mutation_rate = _clean_number(
            self.mutation_rate, 0.0, 0.12, CREATURE_MUTATION_RATE
        )
        self.starting_energy = _clean_number(self.starting_energy, 60.0, 360.0, 240.0)
        try:
            self.brain_seed = int(self.brain_seed) % (2**31)
        except (TypeError, ValueError):
            self.brain_seed = 1

        abilities = self.abilities if isinstance(self.abilities, dict) else {}
        self.abilities = {
            key: bool(abilities.get(key, True)) for key in ABILITY_KEYS
        }

        locks = self.locked_traits if isinstance(self.locked_traits, (list, tuple, set)) else []
        self.locked_traits = sorted(
            {str(item) for item in locks if str(item) in LOCKABLE_TRAITS}
        )

        limits: dict[str, list[float]] = {}
        raw_limits = self.trait_limits if isinstance(self.trait_limits, dict) else {}
        for key, pair in raw_limits.items():
            if key not in BASE_TRAIT_LIMITS:
                continue
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                continue
            low, high = BASE_TRAIT_LIMITS[key]
            try:
                lo = _clamp(float(pair[0]), low, high)
                hi = _clamp(float(pair[1]), low, high)
            except (TypeError, ValueError):
                continue
            if math.isfinite(lo) and math.isfinite(hi) and lo <= hi:
                limits[key] = [lo, hi]
        self.trait_limits = limits

        # An author can forbid a capability outright.  The value is zeroed here
        # and effective_trait_limits()/effective_locks() pin it to a hard zero
        # for the released genome without destroying any custom bounds.
        if not self.abilities["photosynthesize"]:
            self.photosynthesis = 0.0
        if not self.abilities["hibernate"]:
            self.dormancy = 0.0

    # ----------------------------------------------------------- serialization
    def to_dict(self) -> dict:
        return {
            "format": CREATURE_FORMAT,
            "name": self.name,
            "species": self.species,
            "author": self.author,
            "description": self.description,
            "diet": self.diet,
            "shape": self.shape,
            "arms": self.arms,
            "twist": self.twist,
            "pigment_hue": self.pigment_hue,
            "pigment_saturation": self.pigment_saturation,
            "pigment_pattern": self.pigment_pattern,
            "body_size": self.body_size,
            "max_speed": self.max_speed,
            "vision_radius": self.vision_radius,
            "metabolism": self.metabolism,
            "photosynthesis": self.photosynthesis,
            "armor": self.armor,
            "aggression": self.aggression,
            "gregariousness": self.gregariousness,
            "exploration": self.exploration,
            "dormancy": self.dormancy,
            "mutation_rate": self.mutation_rate,
            "starting_energy": self.starting_energy,
            "brain_seed": self.brain_seed,
            "abilities": dict(self.abilities),
            "locked_traits": list(self.locked_traits),
            "trait_limits": copy.deepcopy(self.trait_limits),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "CreatureTemplate":
        if not isinstance(data, dict):
            raise ValueError("creature data must be a JSON object")
        allowed = set(cls.__dataclass_fields__)
        values = {key: copy.deepcopy(value) for key, value in data.items() if key in allowed}
        return cls(**values)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=False)

    @classmethod
    def from_json(cls, text: str) -> "CreatureTemplate":
        try:
            data = json.loads(text)
        except json.JSONDecodeError as error:
            raise ValueError(f"invalid creature JSON: {error}") from error
        return cls.from_dict(data)

    def to_share_code(self) -> str:
        raw = json.dumps(self.to_dict(), separators=(",", ":"), sort_keys=True).encode("utf-8")
        encoded = base64.urlsafe_b64encode(zlib.compress(raw, 9)).decode("ascii").rstrip("=")
        return SHARE_PREFIX + encoded

    @classmethod
    def from_share_code(cls, code: str) -> "CreatureTemplate":
        text = code.strip()
        if not text.startswith(SHARE_PREFIX):
            raise ValueError(f"share code must start with {SHARE_PREFIX}")
        payload = text[len(SHARE_PREFIX):]
        padding = "=" * (-len(payload) % 4)
        try:
            raw = zlib.decompress(base64.urlsafe_b64decode(payload + padding))
            data = json.loads(raw.decode("utf-8"))
        except Exception as error:  # noqa: BLE001 - malformed user input
            raise ValueError("invalid creature share code") from error
        return cls.from_dict(data)

    def copy(self) -> "CreatureTemplate":
        return CreatureTemplate.from_dict(self.to_dict())

    # -------------------------------------------------------------- DNA build
    def shape_genes(self) -> list[float]:
        style = _SHAPE_STYLES[self.shape]
        rng = random.Random(self.brain_seed ^ 0x5A5A5A)
        arms_norm = _clamp((self.arms - 2) / 4.0, 0.0, 1.0)
        phase = _clamp(((self.brain_seed % 199) / 199.0) * 2.0 - 1.0, -1.0, 1.0)
        ring_width = 0.15 + 0.25 * abs(rng.random())
        return [
            style,
            self.twist * 0.45,
            arms_norm,
            phase,
            self.twist,
            ring_width,
            rng.uniform(-0.5, 0.5),
            rng.uniform(-0.5, 0.5),
        ]

    def effective_locks(self) -> list[str]:
        locks = set(self.locked_traits)
        if not self.abilities["photosynthesize"]:
            locks.add("photosynthesis")
        if not self.abilities["hibernate"]:
            locks.add("dormancy")
        return sorted(locks)

    def effective_trait_limits(self) -> dict[str, list[float]]:
        limits = {key: list(value) for key, value in self.trait_limits.items()}
        if not self.abilities["photosynthesize"]:
            limits["photosynthesis"] = [0.0, 0.0]
        if not self.abilities["hibernate"]:
            limits["dormancy"] = [0.0, 0.0]
        return limits

    def build_genome(self) -> Genome:
        """Create a ready-to-release heritable genome from this template."""
        brain = Brain(self.brain_seed)
        genome = Genome.from_brain(brain, self.brain_seed)
        genome.species_name = self.name
        genome.author = self.author
        genome.description = self.description
        genome.diet = self.diet
        genome.shape_genes = self.shape_genes()
        genome.pigment_hue = self.pigment_hue
        genome.pigment_saturation = self.pigment_saturation
        genome.pigment_pattern = self.pigment_pattern
        genome.body_size = self.body_size
        genome.max_speed = self.max_speed
        genome.vision_radius = self.vision_radius
        genome.metabolism = self.metabolism
        genome.photosynthesis = (
            self.photosynthesis if self.abilities["photosynthesize"] else 0.0
        )
        genome.armor = self.armor
        genome.aggression = self.aggression
        genome.gregariousness = self.gregariousness
        genome.exploration = self.exploration
        genome.dormancy = self.dormancy if self.abilities["hibernate"] else 0.0
        genome.mutation_rate = self.mutation_rate
        genome.abilities = dict(self.abilities)
        genome.locked_traits = self.effective_locks()
        genome.trait_limits = self.effective_trait_limits()
        genome.generation = 0
        return genome

    # ----------------------------------------------------------------- presets
    @classmethod
    def random(cls, seed: int | None = None) -> "CreatureTemplate":
        if seed is None:
            seed = secrets.randbits(32)
        rng = random.Random(seed)
        diet = rng.choice(DIET_OPTIONS)
        abilities = {key: True for key in ABILITY_KEYS}
        # Occasional deliberate limitations make random creatures interesting.
        if rng.random() < 0.18:
            abilities["photosynthesize"] = False
        if rng.random() < 0.12:
            abilities["hibernate"] = False
        if rng.random() < 0.08:
            abilities["reproduce"] = False
        if diet == "herbivore":
            abilities["hunt"] = False if rng.random() < 0.8 else True
        elif diet == "carnivore":
            abilities["graze"] = False if rng.random() < 0.8 else True
        template = cls(
            name=f"{rng.choice(_NAME_A)} {rng.choice(_NAME_B)}",
            species=f"{rng.choice(_GENERA)} {rng.choice(('minor', 'lucidus', 'ferox', 'solaris', 'fragilis', 'noctis'))}",
            author="community",
            diet=diet,
            shape=rng.choice(SHAPE_OPTIONS),
            arms=rng.randint(2, 6),
            twist=rng.uniform(-0.8, 0.8),
            pigment_hue=rng.random(),
            pigment_saturation=rng.uniform(0.65, 1.0),
            pigment_pattern=rng.choice(PATTERN_OPTIONS),
            body_size=rng.uniform(3.5, 8.5),
            max_speed=rng.uniform(35.0, 110.0),
            vision_radius=rng.uniform(18.0, 65.0),
            metabolism=rng.uniform(0.3, 0.9),
            photosynthesis=rng.uniform(0.0, 1.0) if abilities["photosynthesize"] else 0.0,
            armor=rng.uniform(0.0, 0.8),
            aggression=rng.uniform(0.0, 0.9),
            gregariousness=rng.uniform(-0.8, 0.9),
            exploration=rng.uniform(0.0, 1.0),
            dormancy=rng.uniform(0.0, 0.8) if abilities["hibernate"] else 0.0,
            mutation_rate=rng.uniform(0.005, 0.06),
            starting_energy=rng.uniform(180.0, 300.0),
            brain_seed=rng.randrange(1, 2**31),
            abilities=abilities,
            locked_traits=[],
        )
        return template
