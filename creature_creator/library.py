"""Community creature library: JSON files plus built-in starter examples."""

from __future__ import annotations

import json
from pathlib import Path
import re

from creature_creator.schema import CreatureTemplate

DEFAULT_LIBRARY_DIR = Path(__file__).resolve().parent.parent / "community_creatures"

BUILTIN_EXAMPLES: list[dict] = [
    {
        "format": "those-souls-creature-v1",
        "name": "Ember Grazer",
        "species": "Soulia spiralis",
        "author": "those-souls",
        "description": "A social spiral grazer that follows herd-mates and crops plants and Lenia mist.",
        "diet": "herbivore",
        "shape": "spiral",
        "arms": 3,
        "twist": 0.35,
        "pigment_hue": 0.055,
        "pigment_saturation": 0.92,
        "pigment_pattern": "banded",
        "body_size": 5.2,
        "max_speed": 78.0,
        "vision_radius": 40.0,
        "metabolism": 0.52,
        "photosynthesis": 0.12,
        "armor": 0.18,
        "aggression": 0.08,
        "gregariousness": 0.72,
        "exploration": 0.35,
        "dormancy": 0.55,
        "mutation_rate": 0.025,
        "starting_energy": 245.0,
        "brain_seed": 1101,
        "abilities": {"hunt": False, "graze": True, "photosynthesize": True, "hibernate": True, "reproduce": True},
        "locked_traits": ["diet"],
        "trait_limits": {"max_speed": [45.0, 105.0], "armor": [0.0, 0.45]},
    },
    {
        "format": "those-souls-creature-v1",
        "name": "Thorn Stalker",
        "species": "Soulia ferox",
        "author": "those-souls",
        "description": "Armoured pack hunter. Cannot photosynthesize or rest through famine; must keep hunting.",
        "diet": "carnivore",
        "shape": "branch",
        "arms": 5,
        "twist": -0.45,
        "pigment_hue": 0.965,
        "pigment_saturation": 0.9,
        "pigment_pattern": "spotted",
        "body_size": 6.0,
        "max_speed": 96.0,
        "vision_radius": 48.0,
        "metabolism": 0.72,
        "photosynthesis": 0.0,
        "armor": 0.42,
        "aggression": 0.88,
        "gregariousness": 0.35,
        "exploration": 0.4,
        "dormancy": 0.0,
        "mutation_rate": 0.02,
        "starting_energy": 270.0,
        "brain_seed": 2207,
        "abilities": {"hunt": True, "graze": False, "photosynthesize": False, "hibernate": False, "reproduce": True},
        "locked_traits": ["diet", "photosynthesis"],
        "trait_limits": {"aggression": [0.65, 1.0], "armor": [0.2, 0.75]},
    },
    {
        "format": "those-souls-creature-v1",
        "name": "Mossback",
        "species": "Gaiana fragilis",
        "author": "those-souls",
        "description": "Slow, patient ring grazer with strong armor and hibernation. Relies on sunlight and patience.",
        "diet": "herbivore",
        "shape": "ring",
        "arms": 4,
        "twist": 0.15,
        "pigment_hue": 0.31,
        "pigment_saturation": 0.78,
        "pigment_pattern": "solid",
        "body_size": 6.8,
        "max_speed": 46.0,
        "vision_radius": 28.0,
        "metabolism": 0.34,
        "photosynthesis": 0.55,
        "armor": 0.55,
        "aggression": 0.02,
        "gregariousness": -0.1,
        "exploration": 0.15,
        "dormancy": 0.85,
        "mutation_rate": 0.014,
        "starting_energy": 290.0,
        "brain_seed": 3313,
        "abilities": {"hunt": False, "graze": True, "photosynthesize": True, "hibernate": True, "reproduce": True},
        "locked_traits": ["diet"],
        "trait_limits": {"body_size": [4.0, 9.0], "max_speed": [25.0, 70.0]},
    },
    {
        "format": "those-souls-creature-v1",
        "name": "Glass Drifter",
        "species": "Lenia lucidus",
        "author": "those-souls",
        "description": "Fragile omnivore that photosynthesizes and explores widely. Low armor, fast mutation.",
        "diet": "omnivore",
        "shape": "radial",
        "arms": 4,
        "twist": 0.1,
        "pigment_hue": 0.52,
        "pigment_saturation": 0.9,
        "pigment_pattern": "gradient",
        "body_size": 4.3,
        "max_speed": 88.0,
        "vision_radius": 56.0,
        "metabolism": 0.46,
        "photosynthesis": 0.42,
        "armor": 0.06,
        "aggression": 0.32,
        "gregariousness": -0.25,
        "exploration": 0.85,
        "dormancy": 0.2,
        "mutation_rate": 0.055,
        "starting_energy": 215.0,
        "brain_seed": 4421,
        "abilities": {"hunt": True, "graze": True, "photosynthesize": True, "hibernate": True, "reproduce": True},
        "locked_traits": [],
        "trait_limits": {"armor": [0.0, 0.2], "metabolism": [0.3, 0.7]},
    },
    {
        "format": "those-souls-creature-v1",
        "name": "Sunmote",
        "species": "Lenia solaris",
        "author": "those-souls",
        "description": "Pure solar autotroph lineage. Cannot hunt, cannot eat plants and cannot hibernate.",
        "diet": "herbivore",
        "shape": "radial",
        "arms": 6,
        "twist": 0.0,
        "pigment_hue": 0.14,
        "pigment_saturation": 0.98,
        "pigment_pattern": "gradient",
        "body_size": 4.6,
        "max_speed": 44.0,
        "vision_radius": 34.0,
        "metabolism": 0.33,
        "photosynthesis": 1.0,
        "armor": 0.1,
        "aggression": 0.0,
        "gregariousness": 0.25,
        "exploration": 0.5,
        "dormancy": 0.0,
        "mutation_rate": 0.03,
        "starting_energy": 230.0,
        "brain_seed": 5531,
        "abilities": {"hunt": False, "graze": False, "photosynthesize": True, "hibernate": False, "reproduce": True},
        "locked_traits": ["diet", "photosynthesis", "dormancy"],
        "trait_limits": {"photosynthesis": [1.0, 1.0], "dormancy": [0.0, 0.0]},
    },
    {
        "format": "those-souls-creature-v1",
        "name": "Static Wisp",
        "species": "Tierria noctis",
        "author": "those-souls",
        "description": "Fast, erratic explorer with strong mutation. May radiate into strange forms or vanish.",
        "diet": "carnivore",
        "shape": "branch",
        "arms": 2,
        "twist": 0.65,
        "pigment_hue": 0.76,
        "pigment_saturation": 0.85,
        "pigment_pattern": "spotted",
        "body_size": 3.9,
        "max_speed": 112.0,
        "vision_radius": 62.0,
        "metabolism": 0.66,
        "photosynthesis": 0.05,
        "armor": 0.12,
        "aggression": 0.7,
        "gregariousness": 0.1,
        "exploration": 0.95,
        "dormancy": 0.1,
        "mutation_rate": 0.075,
        "starting_energy": 205.0,
        "brain_seed": 6647,
        "abilities": {"hunt": True, "graze": False, "photosynthesize": True, "hibernate": True, "reproduce": True},
        "locked_traits": ["diet"],
        "trait_limits": {"vision_radius": [30.0, 85.0], "max_speed": [60.0, 125.0]},
    },
]


def slugify(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", name.strip().lower()).strip("-")
    return slug or "creature"


def ensure_example_library(
    directory: Path | str = DEFAULT_LIBRARY_DIR, overwrite: bool = False
) -> list[Path]:
    """Write any missing built-in starter creatures into the library folder."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for data in BUILTIN_EXAMPLES:
        template = CreatureTemplate.from_dict(data)
        path = directory / f"{slugify(template.name)}.json"
        if overwrite or not path.exists():
            path.write_text(template.to_json() + "\n", encoding="utf-8")
        paths.append(path)
    return paths


def save_creature(
    template: CreatureTemplate,
    directory: Path | str = DEFAULT_LIBRARY_DIR,
    filename: str | None = None,
) -> Path:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if filename is None:
        filename = f"{slugify(template.name)}.json"
    if not filename.endswith(".json"):
        filename += ".json"
    path = directory / Path(filename).name
    path.write_text(template.to_json() + "\n", encoding="utf-8")
    return path


def load_creature_file(path: Path | str) -> CreatureTemplate:
    return CreatureTemplate.from_json(Path(path).read_text(encoding="utf-8"))


def list_creature_files(directory: Path | str = DEFAULT_LIBRARY_DIR) -> list[Path]:
    directory = Path(directory)
    if not directory.exists():
        return []
    return sorted(directory.glob("*.json"))


def load_library(
    directory: Path | str = DEFAULT_LIBRARY_DIR,
    include_builtin_if_empty: bool = True,
) -> list[CreatureTemplate]:
    directory = Path(directory)
    files = list_creature_files(directory)
    templates: list[CreatureTemplate] = []
    for path in files:
        try:
            templates.append(load_creature_file(path))
        except (OSError, ValueError, KeyError, json.JSONDecodeError):
            continue
    if not templates and include_builtin_if_empty:
        templates = [CreatureTemplate.from_dict(data) for data in BUILTIN_EXAMPLES]
    templates.sort(key=lambda item: (item.name.lower(), item.author.lower()))
    return templates


def delete_creature_file(
    template_or_name: CreatureTemplate | str, directory: Path | str = DEFAULT_LIBRARY_DIR
) -> bool:
    directory = Path(directory)
    name = template_or_name.name if isinstance(template_or_name, CreatureTemplate) else template_or_name
    path = directory / f"{slugify(name)}.json"
    if path.exists():
        path.unlink()
        return True
    return False
