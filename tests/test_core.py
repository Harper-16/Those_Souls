import math
import unittest

from brain import Brain
from brain.decision import Actions
from brain.perception import SENSOR_COUNT, perceive
from config import (
    DAY_CYCLE_SECONDS,
    INITIAL_SEED_MIN_CELLS,
    PHOTOSYNTHESIS_ENERGY_PER_CELL,
    PLANT_COVERAGE_CAPACITY,
    PLANT_CELL_ENERGY,
)
from creature import Organism
from evolution.genome import Genome
from world import ANIMAL, EMPTY, PLANT, GridTarget, World


class CellWorldTests(unittest.TestCase):
    def test_seeded_world_uses_connected_grid_cells(self):
        world = World(
            seed=2,
            width=50,
            height=40,
            initial_population=2,
            initial_plants=0,
        )

        self.assertEqual(len(world.organisms), 2)
        self.assertGreaterEqual(world.animal_cell_count, 2 * INITIAL_SEED_MIN_CELLS)
        self.assertTrue(
            all(
                len(item.cells) >= INITIAL_SEED_MIN_CELLS
                for item in world.organisms.values()
            )
        )
        self.assertTrue(all(world.grid[y, x] == ANIMAL for x, y in world.organisms[1].cells))

    def test_shape_genes_create_distinct_connected_morphologies(self):
        world = World(seed=2, width=80, height=60, initial_population=0, initial_plants=0)
        branch_genome = Genome.from_brain(Brain(20), 20)
        branch_genome.shape_genes[0] = -0.9
        ring_genome = Genome.from_brain(Brain(21), 21)
        ring_genome.shape_genes[0] = 0.9

        branch = world._build_morphology((40, 30), branch_genome, 60)
        ring = world._build_morphology((40, 30), ring_genome, 60)

        self.assertGreaterEqual(len(branch), 40)
        self.assertGreaterEqual(len(ring), 40)
        self.assertNotEqual(branch, ring)
        for morphology in (branch, ring):
            world._write_cells(morphology, ANIMAL, 1)
            components = world._connected_components()
            self.assertEqual(components, [morphology])
            world.grid.fill(EMPTY)
            world.organism_ids.fill(0)

    def test_seeded_genomes_cover_multiple_diets_and_solar_traits(self):
        genomes = [
            Genome.from_brain(Brain(seed), seed)
            for seed in range(50)
        ]

        self.assertEqual(
            {genome.diet for genome in genomes},
            {"herbivore", "carnivore", "omnivore"},
        )
        self.assertGreater(
            len({round(genome.photosynthesis, 2) for genome in genomes}), 10
        )
        self.assertGreater(
            len({round(genome.pigment_hue, 2) for genome in genomes}), 10
        )
        self.assertTrue(all(0.0 <= genome.dormancy <= 1.0 for genome in genomes))

    def test_photosynthesis_tracks_daylight(self):
        world = World(seed=2, width=40, height=30, initial_population=0, initial_plants=0)
        genome = Genome.from_brain(Brain(20), 20)
        genome.photosynthesis = 1.0
        cells = {(10, 10), (11, 10), (10, 11), (11, 11), (12, 11)}
        organism = Organism(1, cells, genome, None, 40, 30, 10.0, 20)
        world.elapsed = DAY_CYCLE_SECONDS / 4

        world._photosynthesize(organism, 1.0)

        self.assertAlmostEqual(
            organism.energy,
            10.0 + len(cells) * PHOTOSYNTHESIS_ENERGY_PER_CELL,
        )

    def test_omnivore_can_eat_plants_and_hunt(self):
        cells = {(10, 10), (11, 10), (10, 11), (11, 11), (12, 11)}
        omnivore_genome = Genome.from_brain(Brain(22), 22)
        omnivore_genome.diet = "omnivore"
        omnivore = Organism(1, cells, omnivore_genome, None, 40, 30, 20.0, 22)
        actions = Actions(0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0)

        grazing_world = World(
            seed=7, width=40, height=30, initial_population=0, initial_plants=0
        )
        grazing_world.organisms[1] = omnivore
        grazing_world._write_cells(cells, ANIMAL, 1)
        grazing_world.grid[11, 13] = PLANT
        grazing_world.plant_energy[11, 13] = PLANT_CELL_ENERGY
        grazing_world._feed(omnivore, actions)
        self.assertEqual(grazing_world.grid[11, 13], EMPTY)

        hunting_world = World(
            seed=7, width=40, height=30, initial_population=0, initial_plants=0
        )
        hunter_genome = Genome.from_brain(Brain(23), 23)
        hunter_genome.diet = "omnivore"
        hunter_genome.aggression = 1.0
        hunter = Organism(1, cells, hunter_genome, None, 40, 30, 20.0, 23)
        prey_genome = Genome.from_brain(Brain(24), 24)
        prey_genome.diet = "herbivore"
        prey_genome.armor = 0.0
        prey = Organism(2, {(14, 11)}, prey_genome, None, 40, 30, 20.0, 24)
        prey.health = 100.0
        hunting_world.organisms = {1: hunter, 2: prey}
        hunting_world._write_cells(cells, ANIMAL, 1)
        hunting_world._write_cells(prey.cells, ANIMAL, 2)

        hunting_world._feed(hunter, actions)

        self.assertEqual(prey.health, 65.0)
        self.assertEqual(hunter.predation_cooldown, 1.0)
        hunting_world._feed(hunter, actions)
        self.assertEqual(prey.health, 65.0)

        hunter.predation_cooldown = 0.0
        hunting_world._feed(hunter, actions)
        self.assertEqual(prey.health, 30.0)
        hunter.predation_cooldown = 0.0
        hunting_world._feed(hunter, actions)

        self.assertNotIn(2, hunting_world.organisms)
        self.assertEqual(hunting_world.predations, 1)

    def test_plants_stop_spreading_at_their_carrying_capacity(self):
        world = World(seed=2, width=40, height=30, initial_population=0, initial_plants=0)
        plant_limit = int(world.width * world.height * PLANT_COVERAGE_CAPACITY)
        cells = {
            (1 + index % (world.width - 2), 1 + index // (world.width - 2))
            for index in range(plant_limit)
        }
        world._write_cells(cells, PLANT)

        world._grow_plants(1.0)

        self.assertEqual(world.plant_count, plant_limit)

    def test_plant_spread_stops_where_soil_nutrients_are_depleted(self):
        world = World(seed=2, width=40, height=30, initial_population=0, initial_plants=0)
        world.grid[15, 20] = PLANT
        world.plant_energy[15, 20] = PLANT_CELL_ENERGY
        world.chemistry.nutrients.fill(0.0)

        world._grow_plants(1.0)

        self.assertEqual(world.plant_count, 1)

    def test_low_energy_organism_hibernates_and_wakes_for_food(self):
        world = World(seed=2, width=40, height=30, initial_population=0, initial_plants=0)
        genome = Genome.from_brain(Brain(25), 25)
        genome.diet = "herbivore"
        genome.dormancy = 1.0
        cells = {(10, 10), (11, 10), (10, 11), (11, 11), (12, 11)}
        organism = Organism(1, cells, genome, None, 40, 30, 1.0, 25)
        world.organisms[1] = organism
        world._write_cells(cells, ANIMAL, 1)

        world.update(1 / 30)

        self.assertTrue(world.organisms[1].dormant)
        self.assertEqual(len(world.organisms[1].cells), len(cells))

        world.grid[11, 13] = PLANT
        world.plant_energy[11, 13] = PLANT_CELL_ENERGY
        world.update(1 / 30)

        self.assertFalse(world.organisms[1].dormant)
        self.assertGreater(world.organisms[1].energy, 1.0)

    def test_brain_activates_when_connected_group_reaches_cell_threshold(self):
        world = World(seed=3, width=40, height=30, initial_population=0, initial_plants=0)
        genome_brain = Brain(8)
        genome = Genome.from_brain(genome_brain, 8)
        organism_id = 1
        cells = {(10, 10), (11, 10), (10, 11), (11, 11)}
        organism = Organism(
            organism_id, cells, genome, None, world.width, world.height, 60.0, 8
        )
        world.organisms[organism_id] = organism
        world._write_cells(cells, ANIMAL, organism_id)

        self.assertIsNone(organism.brain)
        world.grid[12, 11] = ANIMAL
        world.organism_ids[12, 11] = organism_id
        world._synchronize_organisms()

        self.assertIsNotNone(world.organisms[organism_id].brain)
        self.assertEqual(len(world.organisms[organism_id].cells), 5)

    def test_local_cell_rule_grows_a_conway_birth_site(self):
        world = World(seed=4, width=40, height=30, initial_population=0, initial_plants=0)
        genome_brain = Brain(9)
        genome = Genome.from_brain(genome_brain, 9)
        organism_id = 1
        cells = {(9, 10), (10, 9), (11, 10)}
        organism = Organism(
            organism_id, cells, genome, None, world.width, world.height, 60.0, 9
        )
        organism.x = 10.0
        organism.y = 9.0
        organism.heading = math.pi / 2
        world.organisms[organism_id] = organism
        world._write_cells(cells, ANIMAL, organism_id)
        actions = Actions(1.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0)

        world._evolve_animal_cells({organism_id: actions})

        self.assertEqual(world.grid[10, 10], ANIMAL)
        self.assertEqual(int(world.organism_ids[10, 10]), organism_id)

    def test_touching_cell_groups_merge_into_one_organism(self):
        world = World(seed=5, width=40, height=30, initial_population=0, initial_plants=0)
        first_brain = Brain(10)
        first_genome = Genome.from_brain(first_brain, 10)
        second_brain = Brain(11)
        second_genome = Genome.from_brain(second_brain, 11)
        first = Organism(1, {(10, 10)}, first_genome, None, 40, 30, 50.0, 10)
        second = Organism(2, {(12, 10)}, second_genome, None, 40, 30, 50.0, 11)
        world.organisms = {1: first, 2: second}
        world._write_cells(first.cells, ANIMAL, 1)
        world._write_cells(second.cells, ANIMAL, 2)
        world.grid[10, 11] = ANIMAL
        world.organism_ids[10, 11] = 2

        world._synchronize_organisms()

        self.assertEqual(len(world.organisms), 1)
        self.assertEqual(world.animal_cell_count, 3)
        self.assertEqual(len(set(world.organism_ids[world.grid == ANIMAL])), 1)

    def test_growth_can_shed_a_rear_cell_without_breaking_the_group(self):
        world = World(seed=6, width=40, height=30, initial_population=0, initial_plants=0)
        brain = Brain(12)
        genome = Genome.from_brain(brain, 12)
        cells = {(x, y) for x in range(10, 13) for y in range(10, 13)}
        organism = Organism(1, cells, genome, None, 40, 30, 50.0, 12)
        organism.heading = 0.0
        world.organisms[1] = organism
        world._write_cells(cells, ANIMAL, 1)
        newborn = (13, 11)
        world._write_cells({newborn}, ANIMAL, 1)

        self.assertTrue(world._shed_trailing_cell(organism, newborn))

        self.assertEqual(world.grid[10, 10], EMPTY)
        self.assertEqual(world.animal_cell_count, 9)

    def test_heading_steers_toward_a_food_target(self):
        world = World(seed=6, width=40, height=30, initial_population=0, initial_plants=0)
        brain = Brain(12)
        genome = Genome.from_brain(brain, 12)
        organism = Organism(1, {(10, 10)}, genome, None, 40, 30, 50.0, 12)

        world._steer(
            organism,
            Actions(0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0),
            GridTarget(10.0, 20.0, 20.0),
        )

        self.assertGreater(organism.heading, 0.0)

    def test_sociality_and_exploration_change_steering(self):
        peer_genome = Genome.from_brain(Brain(30), 30)
        peer_genome.diet = "herbivore"
        peer = Organism(2, {(10, 20)}, peer_genome, None, 40, 30, 50.0, 30)
        toward_genome = Genome.from_brain(Brain(31), 31)
        toward_genome.diet = "herbivore"
        toward_genome.gregariousness = 1.0
        toward = Organism(1, {(10, 10)}, toward_genome, None, 40, 30, 50.0, 31)
        away_genome = Genome.from_brain(Brain(32), 32)
        away_genome.diet = "herbivore"
        away_genome.gregariousness = -1.0
        away = Organism(3, {(10, 10)}, away_genome, None, 40, 30, 50.0, 32)
        actions = Actions(0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0)

        World._steer(toward, actions, None, [peer])
        World._steer(away, actions, None, [peer])
        self.assertGreater(toward.heading, 0.0)
        self.assertGreater(away.heading, math.pi)

        target = GridTarget(10.0, 20.0, 20.0)
        low_exploration_genome = Genome.from_brain(Brain(33), 33)
        low_exploration_genome.exploration = 0.0
        low_exploration = Organism(
            4, {(10, 10)}, low_exploration_genome, None, 40, 30, 50.0, 33
        )
        high_exploration_genome = Genome.from_brain(Brain(34), 34)
        high_exploration_genome.exploration = 1.0
        high_exploration = Organism(
            5, {(10, 10)}, high_exploration_genome, None, 40, 30, 50.0, 34
        )
        World._steer(low_exploration, actions, target)
        World._steer(high_exploration, actions, target)
        self.assertGreater(low_exploration.heading, high_exploration.heading)

    def test_organism_crawls_and_leaves_a_fading_trail(self):
        world = World(seed=6, width=40, height=30, initial_population=0, initial_plants=0)
        brain = Brain(12)
        genome = Genome.from_brain(brain, 12)
        cells = {(x, y) for x in range(10, 13) for y in range(10, 13)}
        organism = Organism(1, cells, genome, None, 40, 30, 50.0, 12)
        organism.heading = 0.0
        organism.movement_cooldown = 0.0
        world.organisms[1] = organism
        world._write_cells(cells, ANIMAL, 1)

        self.assertTrue(world._move_organism(organism))

        self.assertEqual(organism.x, 12.0)
        self.assertEqual(world.grid[10, 10], EMPTY)
        self.assertEqual(world.trail[10, 10], 1.0)

    def test_organism_stays_separated_from_other_groups_while_crawling(self):
        world = World(seed=6, width=40, height=30, initial_population=0, initial_plants=0)
        first_genome = Genome.from_brain(Brain(12), 12)
        second_genome = Genome.from_brain(Brain(13), 13)
        first = Organism(1, {(x, y) for x in range(10, 13) for y in range(10, 13)}, first_genome, None, 40, 30, 50.0, 12)
        second = Organism(2, {(14, 11)}, second_genome, None, 40, 30, 50.0, 13)
        first.heading = 0.0
        first.movement_cooldown = 0.0
        world.organisms = {1: first, 2: second}
        world._write_cells(first.cells, ANIMAL, 1)
        world._write_cells(second.cells, ANIMAL, 2)

        self.assertFalse(world._move_organism(first))
        self.assertEqual(first.cells, {(x, y) for x in range(10, 13) for y in range(10, 13)})

    def test_budding_inherits_mutated_genome_and_brain_starts_fresh(self):
        world = World(seed=6, width=60, height=40, initial_population=0, initial_plants=0)
        brain = Brain(12)
        genome = Genome.from_brain(brain, 12)
        cells = {(x, 20) for x in range(10, 50)}
        organism = Organism(1, cells, genome, brain, 60, 40, 110.0, 12)
        organism.age = 10.0
        world.organisms[1] = organism
        world._write_cells(cells, ANIMAL, 1)

        self.assertTrue(world._try_reproduce(organism, 1.0))

        self.assertEqual(world.births, 1)
        self.assertEqual(len(world.organisms), 2)
        child = world.organisms[2]
        self.assertEqual(child.genome.generation, 1)
        self.assertEqual(child.brain.memory.state.tolist(), [0.0] * len(child.brain.memory.state))
        self.assertNotEqual(child.genome.encoder_weights, genome.encoder_weights)
        self.assertFalse(child.cells & cells)
        self.assertTrue(0.0 <= child.genome.pigment_hue <= 1.0)

    def test_herbivore_eats_a_neighboring_plant_cell(self):
        world = World(seed=7, width=40, height=30, initial_population=0, initial_plants=0)
        brain = Brain(13)
        genome = Genome.from_brain(brain, 13)
        genome.diet = "herbivore"
        cells = {(10, 10), (11, 10), (10, 11), (11, 11), (12, 11)}
        organism = Organism(1, cells, genome, brain, 40, 30, 20.0, 13)
        world.organisms[1] = organism
        world._write_cells(cells, ANIMAL, 1)
        world.grid[11, 13] = PLANT
        world.plant_energy[11, 13] = PLANT_CELL_ENERGY

        world._feed(organism, Actions(0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0))

        self.assertEqual(world.grid[11, 13], EMPTY)
        self.assertEqual(organism.energy, 40.0)

    def test_brain_learns_and_perception_remains_normalized(self):
        world = World(seed=8, width=40, height=30, initial_population=1, initial_plants=0)
        organism = next(iter(world.organisms.values()))
        inputs = perceive(organism, [], [organism])
        self.assertEqual(len(inputs), SENSOR_COUNT)
        self.assertTrue(all(-1.0 <= value <= 1.0 for value in inputs))

        organism.brain.think(organism, [], [])
        before = organism.brain.output_weights.copy()
        organism.brain.learn(0.5)

        self.assertFalse((organism.brain.output_weights == before).all())
        self.assertEqual(organism.brain.last_reward, 0.5)


if __name__ == "__main__":
    unittest.main()
