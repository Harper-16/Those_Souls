import unittest

from digital.avida import (
    AVIDA_OP_COUNT,
    AvidaPopulation,
    LOGIC_TASKS,
    designed_genome,
)
from digital.tierra import (
    TIERRA_OP_COUNT,
    TierraOrganism,
    TierraPool,
    ancestor_genome,
)


class TierraTests(unittest.TestCase):
    def test_ancestor_genome_is_self_replicating(self):
        genome = ancestor_genome(6)
        self.assertEqual(len(genome), 10)
        organism = TierraOrganism(1, genome)
        self.assertTrue(organism.can_replicate)
        self.assertEqual(organism.copy_index, 1)
        self.assertFalse(TierraOrganism(2, [0, 0, 4]).can_replicate)

    def test_replication_produces_births_and_generations(self):
        pool = TierraPool(
            seed=1,
            initial_population=4,
            cycles_per_second=3600.0,
            mutation_rate=0.0,
            initial_junk=4,
        )
        for _ in range(25):
            pool.step(0.05)
        self.assertGreater(pool.births, 0)
        self.assertGreaterEqual(pool.max_generation, 1)
        self.assertGreater(pool.population, 0)
        self.assertLessEqual(pool.population, pool.max_population)
        stats = pool.stats()
        self.assertEqual(stats["population"], pool.population)
        self.assertEqual(stats["births"], pool.births)
        self.assertIn("replicator_fraction", stats)
        self.assertIn("last_cycles", stats)

    def test_mutation_changes_genomes_within_opcode_bounds(self):
        pool = TierraPool(seed=3, initial_population=0, mutation_rate=1.0)
        ancestor = ancestor_genome(2)
        variants = [pool.mutate_genome(ancestor) for _ in range(30)]
        self.assertTrue(any(variant != ancestor for variant in variants))
        for variant in variants:
            self.assertTrue(variant)
            self.assertLessEqual(len(variant), 64)
            self.assertTrue(all(0 <= op < TIERRA_OP_COUNT for op in variant))

    def test_population_and_memory_capacity_are_respected(self):
        pool = TierraPool(
            seed=2,
            initial_population=20,
            max_population=3,
            memory_capacity=18,
            cycles_per_second=3600.0,
            mutation_rate=0.0,
        )
        self.assertLessEqual(pool.population, 3)
        self.assertLessEqual(pool.memory_used, 18)
        for _ in range(40):
            pool.step(0.05)
        self.assertLessEqual(pool.population, 3)
        self.assertLessEqual(pool.memory_used, 18)

    def test_step_with_empty_pool_and_nonpositive_dt_is_safe(self):
        pool = TierraPool(seed=1, initial_population=0)
        pool.step(0.1)
        self.assertEqual(pool.population, 0)
        self.assertEqual(pool.last_cycles, 0)
        pool2 = TierraPool(seed=1, initial_population=2)
        for organism in pool2.organisms.values():
            self.assertTrue(organism.genome)
        pool2.step(0.0)
        self.assertEqual(pool2.last_cycles, 0)


class AvidaTests(unittest.TestCase):
    def test_seeded_populations_discover_logic_tasks(self):
        pool = AvidaPopulation(seed=1, initial_population=10)
        self.assertEqual(pool.population, 10)
        for _ in range(40):
            pool.step(0.1)
        self.assertGreater(pool.population, 0)
        self.assertGreater(len(pool.tasks_seen), 0)
        self.assertIn("NOT", pool.tasks_seen)
        self.assertGreater(sum(pool.task_counts.values()), 0)
        stats = pool.stats()
        self.assertEqual(stats["population"], pool.population)
        self.assertEqual(stats["total_tasks"], len(LOGIC_TASKS))
        self.assertEqual(stats["tasks_seen"], len(pool.tasks_seen))
        self.assertGreater(stats["highest_complexity"], 0)

    def test_task_reward_and_reproduction_make_heritable_lineages(self):
        pool = AvidaPopulation(
            seed=1,
            initial_population=0,
            mutation_rate=0.0,
            max_population=200,
            cycles_per_second=2400.0,
        )
        organism = pool.add_organism(designed_genome("AND"), energy=80.0)
        self.assertIsNotNone(organism)
        births_before = pool.births
        for _ in range(2):
            pool.step(0.1)
        self.assertGreater(pool.births, births_before)
        self.assertGreater(pool.max_generation, 0)
        self.assertGreater(pool.population, 1)
        self.assertIn("AND", pool.tasks_seen)
        child = next(
            item
            for item in pool.organisms.values()
            if item.parent_id == organism.organism_id
        )
        self.assertEqual(child.genome, designed_genome("AND"))
        self.assertEqual(child.generation, 1)

    def test_mutation_and_opcode_bounds(self):
        pool = AvidaPopulation(seed=4, initial_population=0, mutation_rate=1.0)
        base = designed_genome("XOR")
        variants = [pool.mutate_genome(base) for _ in range(30)]
        self.assertTrue(any(variant != base for variant in variants))
        for variant in variants:
            self.assertTrue(variant)
            self.assertLessEqual(len(variant), 64)
            self.assertTrue(all(0 <= op < AVIDA_OP_COUNT for op in variant))

    def test_extinction_reseeds_only_for_default_worlds(self):
        default_pool = AvidaPopulation(seed=1)
        self.assertGreater(default_pool.population, 0)
        default_pool.organisms.clear()
        default_pool.step(0.1)
        self.assertEqual(default_pool.reseed_count, 1)
        self.assertEqual(default_pool.population, 3)

        fixed_pool = AvidaPopulation(seed=1, initial_population=3)
        fixed_pool.organisms.clear()
        fixed_pool.step(0.1)
        self.assertEqual(fixed_pool.reseed_count, 0)
        self.assertEqual(fixed_pool.population, 0)
        stats = fixed_pool.stats()
        self.assertEqual(stats["population"], 0)
        self.assertEqual(stats["average_energy"], 0.0)
        self.assertEqual(stats["average_genome_length"], 0.0)


if __name__ == "__main__":
    unittest.main()
