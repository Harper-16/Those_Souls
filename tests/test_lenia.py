import unittest

import numpy as np

from config import (
    LENIA_CO2_UPTAKE_RATE,
    LENIA_GRAZE_THRESHOLD,
    LENIA_NUTRIENT_USE_RATE,
)
from lenia import LeniaField


class LeniaTests(unittest.TestCase):
    def test_field_seeds_alive_and_stays_alive(self):
        field = LeniaField(width=64, height=44, seed=7)
        self.assertGreater(field.mean_density, 0.01)
        self.assertGreater(field.active_cells, 0)
        for _ in range(45):
            field.advance(1 / 30)
        self.assertGreater(field.mean_density, 0.02)
        stats = field.stats()
        self.assertEqual(
            set(stats), {"mean_density", "active_cells", "coverage"}
        )
        self.assertGreater(stats["coverage"], 0.0)

    def test_seeding_retries_until_viable_for_difficult_seeds(self):
        # Seed 3 produces a dying random layout on the first try; the
        # deterministic retry loop must still find a living configuration.
        for seed in (3, 6, 42):
            field = LeniaField(width=64, height=44, seed=seed)
            for _ in range(45):
                field.advance(1 / 30)
            self.assertGreater(
                field.mean_density, 0.01, f"seed {seed} died after seeding"
            )

    def test_same_seed_is_deterministic(self):
        first = LeniaField(width=48, height=36, seed=11)
        second = LeniaField(width=48, height=36, seed=11)
        np.testing.assert_array_equal(first.field, second.field)
        for _ in range(5):
            first.advance(1 / 30)
            second.advance(1 / 30)
        np.testing.assert_array_equal(first.field, second.field)

    def test_advance_validates_dt_and_resource_shape(self):
        field = LeniaField(width=40, height=30, seed=4)
        before = field.field.copy()
        self.assertAlmostEqual(
            field.advance(0.0), float(before.mean()), places=6
        )
        np.testing.assert_array_equal(field.field, before)
        with self.assertRaises(ValueError):
            field.advance(1 / 30, resource=np.zeros((3, 3), dtype=np.float32))

    def test_resource_factor_scales_growth(self):
        dry = LeniaField(width=48, height=36, seed=9)
        fed = LeniaField(width=48, height=36, seed=9)
        before = float(fed.field.mean())
        zeros = np.zeros(dry.field.shape, dtype=np.float32)
        full = np.ones(fed.field.shape, dtype=np.float32)
        dry.advance(0.2, resource=zeros)
        fed.advance(0.2, resource=full)
        self.assertNotAlmostEqual(dry.mean_density, fed.mean_density)
        self.assertGreater(
            abs(fed.mean_density - before),
            abs(dry.mean_density - before),
        )

    def test_consume_resources_and_gas_exchange_are_bounded(self):
        field = LeniaField(width=40, height=30, seed=5)
        resource = np.full(field.field.shape, 0.5, dtype=np.float32)
        used = field.consume_resources(resource, 1.0)
        expected = np.minimum(
            resource, field.field * LENIA_NUTRIENT_USE_RATE
        )
        np.testing.assert_allclose(used, expected, rtol=1e-5, atol=1e-6)
        self.assertTrue(np.all(used >= 0.0))
        self.assertTrue(np.all(used <= resource))

        carbon = np.full(field.field.shape, 0.8, dtype=np.float32)
        uptake = field.gas_exchange(carbon, daylight=1.0, dt=1.0)
        expected_uptake = np.minimum(
            carbon, field.field * LENIA_CO2_UPTAKE_RATE
        )
        np.testing.assert_allclose(uptake, expected_uptake, rtol=1e-5, atol=1e-6)
        self.assertFalse(np.any(field.gas_exchange(carbon, 0.0, 1.0)))
        self.assertFalse(np.any(field.gas_exchange(carbon, 1.0, 0.0)))

    def test_graze_density_mapping_and_clearing(self):
        field = LeniaField(width=40, height=30, seed=6, scale=2)
        ly, lx = 3, 4
        field.field[ly, lx] = 0.5
        world_x, world_y = lx * 2, ly * 2
        self.assertAlmostEqual(field.density_at(world_x + 1, world_y + 1), 0.5)
        energy = field.graze(world_x, world_y)
        self.assertGreater(energy, 0.0)
        self.assertLess(field.field[ly, lx], 0.5)
        field.field[ly, lx] = LENIA_GRAZE_THRESHOLD * 0.5
        self.assertEqual(field.graze(world_x, world_y), 0.0)

        field.field[ly, lx] = 0.4
        field.field[(ly + 1) % field.height, lx] = 0.4
        field.clear_around_world_cell(world_x, world_y, radius=1)
        self.assertEqual(field.field[ly, lx], 0.0)
        self.assertEqual(field.field[(ly + 1) % field.height, lx], 0.0)

    def test_upsample_expands_nearest_neighbour(self):
        field = LeniaField(width=10, height=8, seed=2, scale=2)
        upsampled = field.upsample(16, 20)
        self.assertEqual(upsampled.shape, (16, 20))
        self.assertAlmostEqual(
            float(upsampled[3, 5]), float(field.field[1, 2])
        )


if __name__ == "__main__":
    unittest.main()
