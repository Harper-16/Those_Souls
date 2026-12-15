import unittest

import numpy as np

from particle_life import ParticleSystem


class ParticleLifeTests(unittest.TestCase):
    def test_same_seed_is_deterministic_and_species_are_populated(self):
        first = ParticleSystem(100, 80, seed=5, count=24)
        second = ParticleSystem(100, 80, seed=5, count=24)
        np.testing.assert_array_equal(first.positions, second.positions)
        np.testing.assert_array_equal(first.velocities, second.velocities)
        np.testing.assert_array_equal(first.interaction_matrix, second.interaction_matrix)
        np.testing.assert_array_equal(first.species, second.species)
        self.assertEqual(first.count, 24)
        self.assertEqual(first.species.shape, (24,))
        self.assertEqual(first.species_colors.shape, (first.species_count, 3))
        self.assertTrue(np.all(first.species >= 0))
        self.assertTrue(np.all(first.species < first.species_count))
        for _ in range(3):
            first.advance(1 / 30)
            second.advance(1 / 30)
        np.testing.assert_array_equal(first.positions, second.positions)
        np.testing.assert_array_equal(first.velocities, second.velocities)

    def test_motion_is_finite_bounded_and_speed_limited(self):
        system = ParticleSystem(80, 60, seed=9, count=30, r_max=12)
        for _ in range(12):
            system.advance(1 / 30)
        self.assertTrue(np.all(np.isfinite(system.positions)))
        self.assertTrue(np.all(np.isfinite(system.velocities)))
        self.assertTrue(np.all(system.positions[:, 0] >= 0.0))
        self.assertTrue(np.all(system.positions[:, 0] < system.width))
        self.assertTrue(np.all(system.positions[:, 1] >= 0.0))
        self.assertTrue(np.all(system.positions[:, 1] < system.height))
        self.assertLessEqual(system.mean_speed, 42.0 + 1e-4)
        self.assertGreaterEqual(system.mean_speed, 0.0)
        self.assertGreater(system.kinetic_energy, 0.0)
        stats = system.stats()
        self.assertEqual(stats["population"], 30)
        self.assertEqual(stats["species"], 6)
        self.assertIn("mean_speed", stats)
        self.assertIn("kinetic_energy", stats)

    def test_advance_ignores_nonpositive_dt(self):
        system = ParticleSystem(60, 40, seed=3, count=10)
        before = system.positions.copy()
        system.advance(0.0)
        system.advance(-1.0)
        np.testing.assert_array_equal(system.positions, before)
        self.assertEqual(system.time, 0.0)

    def test_deposit_nutrients_adds_to_grid_at_particle_cells(self):
        system = ParticleSystem(40, 30, seed=2, count=12)
        nutrients = np.zeros((30, 40), dtype=np.float32)
        deposited = system.deposit_nutrients(nutrients, rate=0.5, dt=1.0)
        self.assertAlmostEqual(deposited, 6.0, places=5)
        self.assertAlmostEqual(float(nutrients.sum()), 6.0, places=5)
        self.assertTrue(np.all(nutrients >= 0.0))
        self.assertEqual(system.deposit_nutrients(nutrients, rate=0.5, dt=0.0), 0.0)
        self.assertEqual(system.deposit_nutrients(nutrients, rate=0.0, dt=1.0), 0.0)

    def test_force_law_has_repulsive_core_and_affinity_shell(self):
        self.assertLess(float(ParticleSystem.force_law(0.0, 1.0)), 0.0)
        self.assertLess(float(ParticleSystem.force_law(0.0, -1.0)), 0.0)
        self.assertAlmostEqual(float(ParticleSystem.force_law(0.3, 1.0)), 0.0, places=5)
        # The affinity shell peaks halfway between beta and 1.
        self.assertAlmostEqual(float(ParticleSystem.force_law(0.65, 1.0)), 1.0, places=5)
        self.assertAlmostEqual(float(ParticleSystem.force_law(0.65, -1.0)), -1.0, places=5)
        self.assertGreater(float(ParticleSystem.force_law(0.5, 1.0)), 0.0)
        self.assertLess(float(ParticleSystem.force_law(0.5, -1.0)), 0.0)
        self.assertAlmostEqual(float(ParticleSystem.force_law(1.0, 1.0)), 0.0, places=5)

    def test_validation_rejects_invalid_inputs(self):
        with self.assertRaises(ValueError):
            ParticleSystem(0, 10, seed=1, count=4)
        with self.assertRaises(ValueError):
            ParticleSystem(10, 10, seed=1, count=0)
        with self.assertRaises(ValueError):
            ParticleSystem(10, 10, seed=1, count=4, species_count=0)
        with self.assertRaises(ValueError):
            ParticleSystem(
                10,
                10,
                seed=1,
                count=4,
                species_count=3,
                interaction_matrix=np.zeros((2, 2)),
            )

    def test_explicit_interaction_matrix_is_preserved(self):
        matrix = [[0.5, -1.0], [1.0, 0.25]]
        system = ParticleSystem(
            40, 30, seed=4, count=8, species_count=2, interaction_matrix=matrix
        )
        np.testing.assert_allclose(system.interaction_matrix, matrix)


if __name__ == "__main__":
    unittest.main()
