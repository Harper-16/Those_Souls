import json
from pathlib import Path
import random
import tempfile
import unittest

from creature_creator import (
    ABILITY_KEYS,
    BUILTIN_EXAMPLES,
    CreatureTemplate,
    DEFAULT_LIBRARY_DIR,
    delete_creature_file,
    ensure_example_library,
    list_creature_files,
    load_creature_file,
    load_library,
    save_creature,
    slugify,
)
from creature_creator.schema import LOCKABLE_TRAITS


class CreatureSchemaTests(unittest.TestCase):
    def test_defaults_and_normalization_clamp_invalid_values(self):
        template = CreatureTemplate(
            name="  Test\nName  ",
            species="x" * 100,
            author="   ",
            description="line one\nline two",
            diet="invalid",
            shape="invalid",
            pigment_pattern="invalid",
            arms=99,
            twist=9.0,
            pigment_hue=-3.0,
            pigment_saturation=0.0,
            vision_radius=-5.0,
            max_speed=9999.0,
            metabolism=99.0,
            photosynthesis=5.0,
            armor=-1.0,
            aggression=2.0,
            gregariousness=-9.0,
            exploration=9.0,
            dormancy=9.0,
            mutation_rate=5.0,
            starting_energy=9999.0,
            brain_seed=-5,
            locked_traits=["diet", "nonsense", "diet"],
            trait_limits={"not_a_trait": [0, 1]},
        )
        self.assertEqual(template.name, "Test Name")
        self.assertEqual(len(template.species), 48)
        self.assertEqual(template.author, "community")
        self.assertEqual(template.description, "line one line two")
        self.assertEqual(template.diet, "herbivore")
        self.assertEqual(template.shape, "spiral")
        self.assertEqual(template.pigment_pattern, "solid")
        self.assertEqual(template.arms, 6)
        self.assertEqual(template.twist, 1.0)
        self.assertEqual(template.pigment_hue, 0.0)
        self.assertEqual(template.pigment_saturation, 0.45)
        self.assertEqual(template.vision_radius, 10.0)
        self.assertEqual(template.max_speed, 125.0)
        self.assertEqual(template.metabolism, 1.5)
        self.assertEqual(template.photosynthesis, 1.0)
        self.assertEqual(template.armor, 0.0)
        self.assertEqual(template.aggression, 1.0)
        self.assertEqual(template.gregariousness, -1.0)
        self.assertEqual(template.exploration, 1.0)
        self.assertEqual(template.dormancy, 1.0)
        self.assertEqual(template.mutation_rate, 0.12)
        self.assertEqual(template.starting_energy, 360.0)
        self.assertGreaterEqual(template.brain_seed, 0)
        self.assertEqual(template.locked_traits, ["diet"])
        self.assertEqual(template.trait_limits, {})
        self.assertEqual(set(template.abilities), set(ABILITY_KEYS))
        self.assertTrue(all(template.abilities.values()))

    def test_trait_limits_are_clamped_and_invalid_entries_dropped(self):
        template = CreatureTemplate(
            trait_limits={
                "max_speed": [10.0, 999.0],
                "armor": [0.8, 0.2],
                "bogus": [0.0, 1.0],
                "vision_radius": "bad",
                "metabolism": [-5.0, 10.0],
            }
        )
        self.assertEqual(template.trait_limits["max_speed"], [20.0, 125.0])
        self.assertNotIn("armor", template.trait_limits)
        self.assertNotIn("bogus", template.trait_limits)
        self.assertNotIn("vision_radius", template.trait_limits)
        self.assertEqual(template.trait_limits["metabolism"], [0.2, 1.5])

    def test_abilities_create_hard_limits_that_survive_mutation(self):
        template = CreatureTemplate(
            name="Ascetic",
            species="Testus asceticus",
            author="tester",
            description="Cannot do much at all.",
            diet="omnivore",
            abilities={
                "hunt": False,
                "graze": False,
                "photosynthesize": False,
                "hibernate": False,
                "reproduce": False,
            },
            photosynthesis=1.0,
            dormancy=1.0,
            locked_traits=["diet", "pattern"],
            trait_limits={"max_speed": [30.0, 50.0], "aggression": [0.1, 0.3]},
            brain_seed=55,
        )
        self.assertEqual(template.photosynthesis, 0.0)
        self.assertEqual(template.dormancy, 0.0)
        self.assertEqual(template.effective_trait_limits()["photosynthesis"], [0.0, 0.0])
        self.assertEqual(template.effective_trait_limits()["dormancy"], [0.0, 0.0])
        self.assertIn("photosynthesis", template.effective_locks())
        self.assertIn("dormancy", template.effective_locks())

        genome = template.build_genome()
        self.assertEqual(genome.species_name, "Ascetic")
        self.assertEqual(genome.author, "tester")
        self.assertEqual(genome.description, "Cannot do much at all.")
        self.assertEqual(genome.generation, 0)
        self.assertFalse(genome.hunts)
        self.assertFalse(genome.eats_plants)
        self.assertFalse(genome.can_reproduce)
        self.assertEqual(genome.photosynthesis, 0.0)
        self.assertEqual(genome.dormancy, 0.0)
        self.assertEqual(genome.trait_limits["photosynthesis"], [0.0, 0.0])
        self.assertEqual(genome.trait_limits["dormancy"], [0.0, 0.0])

        rng = random.Random(7)
        current = genome
        for _ in range(120):
            current = current.mutated(rng)
            self.assertEqual(current.diet, "omnivore")
            self.assertEqual(current.pigment_pattern, "solid")
            self.assertEqual(current.photosynthesis, 0.0)
            self.assertEqual(current.dormancy, 0.0)
            self.assertFalse(current.hunts)
            self.assertFalse(current.eats_plants)
            self.assertFalse(current.can_reproduce)
            self.assertGreaterEqual(current.max_speed, 30.0)
            self.assertLessEqual(current.max_speed, 50.0)
            self.assertGreaterEqual(current.aggression, 0.1)
            self.assertLessEqual(current.aggression, 0.3)

    def test_toggling_photosynthesis_off_and_on_preserves_value(self):
        template = CreatureTemplate(photosynthesis=0.72, dormancy=0.44)
        template.abilities["photosynthesize"] = False
        template.abilities["hibernate"] = False
        # Simulate the Forge toggling the ability off then on again without
        # rebuilding the template from scratch.
        template.normalize()
        self.assertEqual(template.photosynthesis, 0.0)
        self.assertEqual(template.dormancy, 0.0)
        self.assertEqual(template.effective_trait_limits()["photosynthesis"], [0.0, 0.0])

        template.abilities["photosynthesize"] = True
        template.abilities["hibernate"] = True
        template.photosynthesis = 0.72
        template.dormancy = 0.44
        template.normalize()
        self.assertEqual(template.photosynthesis, 0.72)
        self.assertEqual(template.dormancy, 0.44)
        self.assertNotIn("photosynthesis", template.effective_trait_limits())
        self.assertNotIn("dormancy", template.effective_locks())
        genome = template.build_genome()
        self.assertEqual(genome.photosynthesis, 0.72)
        self.assertEqual(genome.dormancy, 0.44)

    def test_json_and_share_code_roundtrip(self):
        template = CreatureTemplate.random(seed=123)
        template.name = "Round Trip"
        data = template.to_dict()
        self.assertEqual(data["format"], "those-souls-creature-v1")
        self.assertEqual(CreatureTemplate.from_json(template.to_json()).to_dict(), data)
        self.assertEqual(CreatureTemplate.from_dict(data).to_dict(), data)

        code = template.to_share_code()
        self.assertTrue(code.startswith("SOUL1:"))
        decoded = CreatureTemplate.from_share_code(code)
        self.assertEqual(decoded.to_dict(), data)

        with self.assertRaises(ValueError):
            CreatureTemplate.from_share_code("not-a-code")
        with self.assertRaises(ValueError):
            CreatureTemplate.from_share_code("SOUL1:!!!not-valid!!!")
        with self.assertRaises(ValueError):
            CreatureTemplate.from_json("{broken")
        with self.assertRaises(ValueError):
            CreatureTemplate.from_dict(["not", "a", "dict"])

    def test_from_dict_ignores_unknown_keys_and_cleans_abilities(self):
        template = CreatureTemplate.from_dict(
            {
                "name": "Filtered",
                "unknown_field": 123,
                "abilities": {"hunt": False, "weird": True},
                "locked_traits": ["diet", "nonsense"],
            }
        )
        self.assertEqual(set(template.abilities), set(ABILITY_KEYS))
        self.assertFalse(template.abilities["hunt"])
        self.assertTrue(template.abilities["graze"])
        self.assertEqual(template.locked_traits, ["diet"])
        self.assertEqual(template.trait_limits, {})

    def test_random_presets_are_seeded_and_copy_is_independent(self):
        first = CreatureTemplate.random(seed=99)
        second = CreatureTemplate.random(seed=99)
        third = CreatureTemplate.random(seed=100)
        self.assertEqual(first.to_dict(), second.to_dict())
        self.assertNotEqual(first.to_dict(), third.to_dict())
        clone = first.copy()
        clone.name = "Changed"
        self.assertNotEqual(first.name, "Changed")
        self.assertNotEqual(clone.to_dict(), first.to_dict())
        self.assertTrue(set(first.abilities) == set(ABILITY_KEYS))

    def test_shape_and_metadata_reach_released_genome(self):
        styles = {"branch": -0.85, "spiral": -0.3, "radial": 0.3, "ring": 0.85}
        for shape, style in styles.items():
            template = CreatureTemplate(
                name=f"Shape {shape}",
                species="Testus formus",
                author="author",
                description="desc",
                diet="omnivore",
                shape=shape,
                arms=4,
                twist=0.2,
                pigment_hue=0.3,
                pigment_saturation=0.8,
                pigment_pattern="spotted",
                body_size=6.0,
                max_speed=80.0,
                vision_radius=44.0,
                metabolism=0.5,
                photosynthesis=0.25,
                armor=0.3,
                aggression=0.4,
                gregariousness=0.2,
                exploration=0.6,
                dormancy=0.3,
                mutation_rate=0.02,
                brain_seed=77,
            )
            genome = template.build_genome()
            self.assertAlmostEqual(genome.shape_genes[0], style)
            self.assertEqual(genome.species_name, template.name)
            self.assertEqual(genome.author, "author")
            self.assertEqual(genome.description, "desc")
            self.assertEqual(genome.diet, "omnivore")
            self.assertEqual(genome.pigment_pattern, "spotted")
            self.assertAlmostEqual(genome.pigment_hue, 0.3)
            self.assertAlmostEqual(genome.pigment_saturation, 0.8)
            self.assertAlmostEqual(genome.body_size, 6.0)
            self.assertAlmostEqual(genome.max_speed, 80.0)
            self.assertAlmostEqual(genome.vision_radius, 44.0)
            self.assertAlmostEqual(genome.photosynthesis, 0.25)
            self.assertEqual(genome.generation, 0)
            self.assertEqual(genome.abilities, template.abilities)

    def test_lockable_traits_cover_forge_controls(self):
        self.assertIn("diet", LOCKABLE_TRAITS)
        self.assertIn("shape", LOCKABLE_TRAITS)
        self.assertIn("brain", LOCKABLE_TRAITS)
        self.assertIn("mutation_rate", LOCKABLE_TRAITS)
        self.assertIn("pattern", LOCKABLE_TRAITS)


class CreatureLibraryTests(unittest.TestCase):
    def test_builtin_examples_are_valid_and_serializable(self):
        self.assertGreaterEqual(len(BUILTIN_EXAMPLES), 4)
        names = set()
        for data in BUILTIN_EXAMPLES:
            template = CreatureTemplate.from_dict(data)
            names.add(template.name)
            self.assertEqual(
                CreatureTemplate.from_json(template.to_json()).to_dict(),
                template.to_dict(),
            )
            genome = template.build_genome()
            self.assertEqual(genome.species_name, template.name)
        self.assertEqual(len(names), len(BUILTIN_EXAMPLES))

    def test_default_library_folder_contains_example_json_files(self):
        paths = list_creature_files(DEFAULT_LIBRARY_DIR)
        self.assertGreaterEqual(len(paths), len(BUILTIN_EXAMPLES))
        loaded = load_library()
        self.assertGreaterEqual(len(loaded), len(BUILTIN_EXAMPLES))
        self.assertEqual(
            [item.name.lower() for item in loaded],
            sorted(item.name.lower() for item in loaded),
        )
        names = {item.name for item in loaded}
        for data in BUILTIN_EXAMPLES:
            self.assertIn(data["name"], names)

    def test_temp_library_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "creatures"
            paths = ensure_example_library(root)
            self.assertEqual(len(paths), len(BUILTIN_EXAMPLES))
            self.assertTrue(all(path.exists() for path in paths))
            loaded = load_library(root)
            self.assertEqual(len(loaded), len(BUILTIN_EXAMPLES))

            custom = CreatureTemplate(
                name="My Unique Creature", author="alice", diet="carnivore"
            )
            saved = save_creature(custom, root)
            self.assertEqual(saved.name, "my-unique-creature.json")
            roundtrip = load_creature_file(saved)
            self.assertEqual(roundtrip.to_dict(), custom.to_dict())
            self.assertEqual(len(load_library(root)), len(BUILTIN_EXAMPLES) + 1)

            self.assertTrue(delete_creature_file("My Unique Creature", root))
            self.assertFalse(delete_creature_file("My Unique Creature", root))
            self.assertEqual(len(list_creature_files(root)), len(BUILTIN_EXAMPLES))

            # Re-running without overwrite leaves existing files untouched.
            ensure_example_library(root)
            ensure_example_library(root, overwrite=True)
            self.assertEqual(len(list_creature_files(root)), len(BUILTIN_EXAMPLES))

    def test_load_library_skips_corrupt_files_and_falls_back_to_builtins(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "broken.json").write_text("{not json", encoding="utf-8")
            loaded = load_library(root)
            self.assertEqual(len(loaded), len(BUILTIN_EXAMPLES))
            (root / "broken.json").unlink()
            (root / "empty.json").write_text(json.dumps({"name": "Only One"}), encoding="utf-8")
            loaded = load_library(root)
            self.assertEqual([item.name for item in loaded], ["Only One"])

    def test_slugify(self):
        self.assertEqual(slugify("Ember Grazer!"), "ember-grazer")
        self.assertEqual(slugify("   "), "creature")
        self.assertEqual(slugify("A/B  C"), "a-b-c")


if __name__ == "__main__":
    unittest.main()
