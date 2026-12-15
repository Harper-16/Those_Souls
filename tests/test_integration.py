import random
import unittest

import numpy as np

from brain import Brain
from brain.decision import Actions
from config import PLANT_CELL_ENERGY, SYSTEM_ORDER
from creature import Organism
from creature_creator import CreatureTemplate
from evolution.genome import Genome
from simulation import Simulation
from world import ANIMAL, EMPTY, PLANT, World


def make_small_world(seed=42, population=4, plants=60, width=80, height=60):
    return World(
        seed=seed,
        width=width,
        height=height,
        initial_population=population,
        initial_plants=plants,
    )


class UnifiedWorldIntegrationTests(unittest.TestCase):
    def test_world_runs_all_six_layers_by_default(self):
        world = World(seed=42)
        self.assertEqual(tuple(world.systems), SYSTEM_ORDER)
        self.assertTrue(all(world.systems.values()))
        lenia_before = world.lenia.field.copy()
        particles_before = world.particles.positions.copy()
        boids_before = world.boids.positions.copy()

        for _ in range(10):
            world.update(1 / 30)

        self.assertFalse(np.array_equal(world.lenia.field, lenia_before))
        self.assertFalse(
            np.array_equal(world.particles.positions, particles_before)
        )
        self.assertFalse(np.array_equal(world.boids.positions, boids_before))
        summary = world.summary()
        self.assertEqual(
            set(summary),
            {
                "time",
                "daylight",
                "systems",
                "lenia",
                "tierra",
                "avida",
                "particles",
                "boids",
                "ecosystem",
                "digital_flux_total",
            },
        )
        self.assertGreaterEqual(summary["tierra"]["last_cycles"], 0)
        self.assertGreater(summary["avida"]["last_cycles"], 0)
        self.assertGreater(summary["lenia"]["mean_density"], 0.01)
        self.assertEqual(summary["particles"]["population"], world.particles.count)
        self.assertEqual(summary["boids"]["population"], world.boids.count)
        self.assertGreaterEqual(summary["avida"]["tasks_seen"], 1)
        self.assertTrue(world.history["lenia"])
        self.assertGreater(world.history["plants"][-1], 0)

    def test_ecosystem_and_digital_layers_thrive_and_couple(self):
        world = make_small_world()
        for _ in range(30):
            world.update(1 / 30)
        summary = world.summary()
        self.assertGreater(summary["lenia"]["mean_density"], 0.03)
        self.assertGreater(summary["tierra"]["population"], 0)
        self.assertGreater(summary["tierra"]["births"], 0)
        self.assertGreaterEqual(summary["tierra"]["max_generation"], 1)
        self.assertGreater(summary["avida"]["population"], 0)
        self.assertGreaterEqual(summary["avida"]["tasks_seen"], 1)
        self.assertGreater(summary["avida"]["births"], 0)
        self.assertGreater(summary["ecosystem"]["organisms"], 0)
        self.assertGreater(summary["ecosystem"]["plants"], 0)
        self.assertGreater(summary["ecosystem"]["pollinated"], 0)
        self.assertGreater(summary["digital_flux_total"], 0.0)
        self.assertGreater(len(world.species_report()), 0)
        self.assertEqual(
            summary["ecosystem"]["living_species"],
            sum(record["alive"] for record in world.species_records.values()),
        )

    def test_digital_layer_flux_adds_nutrients(self):
        world = make_small_world(population=0, plants=0)
        world.systems["lenia"] = False
        world.systems["particles"] = False
        before_total = float(world.chemistry.nutrients.sum())
        before_flux = world.digital_flux_total
        world._add_digital_nutrients(1000)
        self.assertGreater(world.digital_flux_total, before_flux)
        self.assertGreater(float(world.chemistry.nutrients.sum()), before_total)
        # Non-positive events and disabled ecosystem are ignored.
        flux = world.digital_flux_total
        world._add_digital_nutrients(0)
        self.assertEqual(world.digital_flux_total, flux)
        world.systems["ecosystem"] = False
        world._add_digital_nutrients(1000)
        self.assertEqual(world.digital_flux_total, flux)

    def test_lenia_consumes_resources_and_exchanges_gases_with_chemistry(self):
        world = make_small_world(population=0, plants=0)
        nutrients_before = world.chemistry.nutrients.copy()
        carbon_before = world.chemistry.carbon_dioxide.copy()
        oxygen_before = world.chemistry.oxygen.copy()
        world.elapsed = 0.0
        world._step_lenia(0.5)
        self.assertGreater(
            float((nutrients_before - world.chemistry.nutrients).sum()), 0.0
        )
        self.assertGreater(
            float((carbon_before - world.chemistry.carbon_dioxide).sum()), 0.0
        )
        self.assertGreater(
            float((world.chemistry.oxygen - oxygen_before).sum()), 0.0
        )
        self.assertTrue(np.all(world.chemistry.oxygen >= 0.0))
        self.assertTrue(np.all(world.chemistry.carbon_dioxide >= 0.0))

    def test_herbivore_can_graze_lenia_microbial_mist(self):
        world = make_small_world(population=0, plants=0)
        genome = Genome.from_brain(Brain(41), 41)
        genome.diet = "herbivore"
        genome.abilities = {
            "hunt": False,
            "graze": True,
            "photosynthesize": False,
            "hibernate": True,
            "reproduce": True,
        }
        cells = {(10, 10), (11, 10)}
        organism = Organism(1, cells, genome, None, world.width, world.height, 20.0, 41)
        world.organisms[1] = organism
        world._write_cells(cells, ANIMAL, 1)
        lx, ly = 10 // world.lenia.scale, 10 // world.lenia.scale
        world.lenia.field[ly, lx] = 0.6
        energy_before = organism.energy

        world._feed(
            organism,
            Actions(0.5, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0),
        )

        self.assertGreater(organism.energy, energy_before)
        self.assertLess(float(world.lenia.density_at(10, 10)), 0.6)

    def test_particles_weather_nutrients_into_world_chemistry(self):
        world = make_small_world(population=0, plants=0)
        before = world.chemistry.nutrients.copy()
        deposited = world.particles.deposit_nutrients(
            world.chemistry.nutrients, rate=0.05, dt=1.0
        )
        self.assertGreater(deposited, 0.0)
        self.assertAlmostEqual(
            float((world.chemistry.nutrients - before).sum()),
            deposited,
            places=4,
        )

    def test_disabling_systems_freezes_their_state(self):
        world = make_small_world()
        for name in SYSTEM_ORDER:
            world.systems[name] = False
        lenia_before = world.lenia.field.copy()
        particles_before = world.particles.positions.copy()
        boids_before = world.boids.positions.copy()
        grid_before = world.grid.copy()
        tierra_cycles = world.tierra.last_cycles
        avida_cycles = world.avida.last_cycles
        tierra_population = world.tierra.population
        avida_population = world.avida.population
        elapsed_before = world.elapsed

        world.update(1 / 30)

        self.assertGreater(world.elapsed, elapsed_before)
        np.testing.assert_array_equal(world.lenia.field, lenia_before)
        np.testing.assert_array_equal(world.particles.positions, particles_before)
        np.testing.assert_array_equal(world.boids.positions, boids_before)
        np.testing.assert_array_equal(world.grid, grid_before)
        self.assertEqual(world.tierra.last_cycles, tierra_cycles)
        self.assertEqual(world.avida.last_cycles, avida_cycles)
        self.assertEqual(world.tierra.population, tierra_population)
        self.assertEqual(world.avida.population, avida_population)

        world.systems["lenia"] = True
        world.update(1 / 30)
        self.assertFalse(np.array_equal(world.lenia.field, lenia_before))

    def test_same_seed_is_deterministic_and_different_seed_differs(self):
        first = make_small_world(seed=42)
        second = make_small_world(seed=42)
        other = make_small_world(seed=43)
        for _ in range(20):
            first.update(1 / 30)
            second.update(1 / 30)
            other.update(1 / 30)
        self.assertEqual(first.summary(), second.summary())
        np.testing.assert_array_equal(first.lenia.field, second.lenia.field)
        np.testing.assert_array_equal(first.particles.positions, second.particles.positions)
        np.testing.assert_array_equal(first.boids.positions, second.boids.positions)
        np.testing.assert_array_equal(first.grid, second.grid)
        self.assertNotEqual(first.summary(), other.summary())

    def test_update_rejects_nonpositive_dt(self):
        world = make_small_world(population=0, plants=0)
        with self.assertRaises(ValueError):
            world.update(0.0)
        with self.assertRaises(ValueError):
            world.update(-0.5)


class SpawnAndExtinctionTests(unittest.TestCase):
    def test_spawn_creature_builds_constrained_lineage(self):
        world = World(
            seed=7,
            width=60,
            height=40,
            initial_population=0,
            initial_plants=0,
        )
        template = CreatureTemplate(
            name="Bound Tester",
            species="Testus boundus",
            author="tester",
            description="A carefully constrained community creature.",
            diet="omnivore",
            shape="ring",
            arms=4,
            twist=0.4,
            body_size=5.0,
            max_speed=45.0,
            vision_radius=25.0,
            metabolism=0.5,
            photosynthesis=0.8,
            armor=0.3,
            aggression=0.2,
            gregariousness=0.1,
            exploration=0.3,
            dormancy=0.2,
            mutation_rate=0.05,
            starting_energy=200.0,
            brain_seed=1234,
            abilities={
                "hunt": False,
                "graze": True,
                "photosynthesize": True,
                "hibernate": True,
                "reproduce": False,
            },
            locked_traits=["diet", "shape", "vision_radius"],
            trait_limits={
                "max_speed": [35.0, 55.0],
                "body_size": [4.0, 6.0],
                "armor": [0.0, 0.4],
            },
        )

        spawned = world.spawn_creature(template, copies=2)

        self.assertEqual(len(spawned), 2)
        self.assertEqual(spawned[0].genome.species_name, "Bound Tester")
        self.assertEqual(spawned[0].genome.author, "tester")
        self.assertEqual(spawned[0].genome.generation, 0)
        self.assertEqual(spawned[0].genome.abilities, template.abilities)
        self.assertFalse(spawned[0].genome.hunts)
        self.assertTrue(spawned[0].genome.eats_plants)
        self.assertFalse(spawned[0].genome.can_reproduce)
        self.assertAlmostEqual(spawned[0].genome.shape_genes[0], 0.85)
        record = world.species_records["Bound Tester"]
        self.assertEqual(record["origin"], "community")
        self.assertEqual(record["releases"], 2)
        self.assertEqual(record["current_population"], 2)
        self.assertEqual(record["peak_population"], 2)
        self.assertTrue(record["alive"])

        genome = spawned[0].genome
        rng = random.Random(123)
        for _ in range(120):
            genome = genome.mutated(rng)
            self.assertEqual(genome.diet, "omnivore")
            self.assertEqual(genome.shape_genes[0], 0.85)
            self.assertEqual(genome.vision_radius, 25.0)
            self.assertFalse(genome.hunts)
            self.assertFalse(genome.can_reproduce)
            self.assertGreaterEqual(genome.max_speed, 35.0)
            self.assertLessEqual(genome.max_speed, 55.0)
            self.assertGreaterEqual(genome.body_size, 4.0)
            self.assertLessEqual(genome.body_size, 6.0)
            self.assertGreaterEqual(genome.armor, 0.0)
            self.assertLessEqual(genome.armor, 0.4)

        parent = spawned[0]
        parent.age = 10.0
        parent.energy = parent.max_energy
        births_before = world.births
        self.assertFalse(world._try_reproduce(parent, 1.0))
        self.assertEqual(world.births, births_before)

        # A dict template is accepted too.
        spawned_dict = world.spawn_creature(template.to_dict(), copies=1)
        self.assertEqual(len(spawned_dict), 1)
        self.assertEqual(world.species_records["Bound Tester"]["releases"], 3)
        self.assertEqual(world.spawn_creature(template, copies=0), [])
        with self.assertRaises(TypeError):
            world.spawn_creature("not a template")

    def test_extinction_is_logged_and_requires_manual_release(self):
        world = World(
            seed=8,
            width=60,
            height=40,
            initial_population=0,
            initial_plants=0,
        )
        template = CreatureTemplate(
            name="Doomed Grazer",
            species="Testus mortis",
            author="tester",
            diet="herbivore",
            starting_energy=180.0,
            brain_seed=808,
        )
        spawned = world.spawn_creature(template, copies=2)
        self.assertEqual(len(spawned), 2)
        for organism in list(spawned):
            world._remove_organism(organism)

        world._update_species_status()
        record = next(
            item for item in world.species_report() if item["name"] == "Doomed Grazer"
        )
        self.assertFalse(record["alive"])
        self.assertIsNotNone(record["extinct_at"])
        self.assertEqual(record["extinctions"], 1)
        self.assertEqual(record["current_population"], 0)
        self.assertEqual(record["peak_population"], 2)
        self.assertEqual(world.extinctions, 1)
        self.assertEqual(world.summary()["ecosystem"]["extinct_species"], 1)

        # Normal world evolution never resurrects the lineage by itself.
        world.update(1 / 30)
        self.assertFalse(world.species_records["Doomed Grazer"]["alive"])
        self.assertEqual(world.extinctions, 1)

        # Manual re-release brings the authored species back, keeping history.
        re_released = world.spawn_creature(template, copies=1)
        self.assertEqual(len(re_released), 1)
        revived = next(
            item for item in world.species_report() if item["name"] == "Doomed Grazer"
        )
        self.assertTrue(revived["alive"])
        self.assertIsNone(revived["extinct_at"])
        self.assertEqual(revived["extinctions"], 1)
        self.assertEqual(revived["releases"], 3)
        self.assertEqual(revived["current_population"], 1)

    def test_spawn_respects_population_cap(self):
        world = World(
            seed=9,
            width=60,
            height=40,
            initial_population=0,
            initial_plants=0,
        )
        world.max_population = 2
        template = CreatureTemplate(name="Capped", brain_seed=5)
        spawned = world.spawn_creature(template, copies=5)
        self.assertEqual(len(spawned), 2)
        self.assertEqual(len(world.organisms), 2)
        self.assertEqual(world.spawn_creature(template, copies=1), [])


class SimulationControlTests(unittest.TestCase):
    def test_layer_toggles_pause_step_and_reset(self):
        simulation = Simulation(seed=42)
        self.assertEqual(simulation.enabled_systems(), list(SYSTEM_ORDER))

        self.assertFalse(simulation.toggle_system("lenia"))
        self.assertNotIn("lenia", simulation.enabled_systems())
        self.assertTrue(simulation.toggle_system("lenia"))
        self.assertEqual(simulation.enabled_systems(), list(SYSTEM_ORDER))
        with self.assertRaises(KeyError):
            simulation.toggle_system("nonsense")

        simulation.set_system("boids", False)
        self.assertNotIn("boids", simulation.enabled_systems())
        simulation.set_system("boids", True)
        with self.assertRaises(KeyError):
            simulation.set_system("nonsense", False)

        simulation.paused = True
        elapsed = simulation.world.elapsed
        simulation.update()
        self.assertEqual(simulation.world.elapsed, elapsed)
        simulation.step_once()
        self.assertGreater(simulation.world.elapsed, elapsed)

        spawned = simulation.world.spawn_creature(
            CreatureTemplate(name="Selection Probe", brain_seed=12)
        )
        simulation.selected_organism = spawned[0]
        simulation.paused = False
        simulation.speed_multiplier = 2
        elapsed = simulation.world.elapsed
        simulation.update()
        self.assertAlmostEqual(
            simulation.world.elapsed, elapsed + 2 * simulation.fixed_dt, places=6
        )

        simulation.reset()
        self.assertEqual(simulation.seed, 42)
        self.assertIsNone(simulation.selected_organism)
        self.assertEqual(simulation.world.elapsed, 0.0)
        self.assertEqual(simulation.enabled_systems(), list(SYSTEM_ORDER))


if __name__ == "__main__":
    unittest.main()
