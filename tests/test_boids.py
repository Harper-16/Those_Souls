import unittest

import numpy as np

from boids import BoidFlock
from config import BOID_MAX_SPEED, BOID_MIN_SPEED


class BoidTests(unittest.TestCase):
    def test_same_seed_is_deterministic_and_bounded(self):
        first = BoidFlock(100, 80, seed=5, count=24)
        second = BoidFlock(100, 80, seed=5, count=24)
        np.testing.assert_array_equal(first.positions, second.positions)
        np.testing.assert_array_equal(first.velocities, second.velocities)
        self.assertEqual(first.count, 24)
        for _ in range(8):
            first.advance(1 / 30)
            second.advance(1 / 30)
        np.testing.assert_array_equal(first.positions, second.positions)
        np.testing.assert_array_equal(first.velocities, second.velocities)
        self.assertTrue(np.all(np.isfinite(first.positions)))
        self.assertTrue(np.all(first.positions[:, 0] >= 0.0))
        self.assertTrue(np.all(first.positions[:, 0] < first.width))
        self.assertTrue(np.all(first.positions[:, 1] >= 0.0))
        self.assertTrue(np.all(first.positions[:, 1] < first.height))
        speeds = np.hypot(first.velocities[:, 0], first.velocities[:, 1])
        self.assertTrue(np.all(speeds >= BOID_MIN_SPEED - 1e-3))
        self.assertTrue(np.all(speeds <= BOID_MAX_SPEED + 1e-3))

    def test_stats_and_order_parameter(self):
        flock = BoidFlock(80, 60, seed=7, count=18)
        stats = flock.stats()
        self.assertEqual(
            set(stats), {"population", "order_parameter", "mean_speed", "threatened"}
        )
        self.assertEqual(stats["population"], 18)
        self.assertGreaterEqual(stats["order_parameter"], 0.0)
        self.assertLessEqual(stats["order_parameter"], 1.0)
        self.assertGreaterEqual(stats["mean_speed"], BOID_MIN_SPEED - 1e-3)
        self.assertLessEqual(stats["mean_speed"], BOID_MAX_SPEED + 1e-3)

    def test_threats_trigger_fleeing_response(self):
        flock = BoidFlock(100, 100, seed=11, count=6)
        flock.positions[:] = np.array(
            [[50.0, 50.0], [52.0, 50.0], [54.0, 50.0], [56.0, 50.0], [58.0, 50.0], [60.0, 50.0]],
            dtype=np.float32,
        )
        flock.velocities[:] = np.tile(np.array([20.0, 0.0], dtype=np.float32), (6, 1))
        threat = [[51.0, 50.0]]
        flock.advance(1 / 30, threats=threat)
        self.assertGreater(flock.last_threat_count, 0)
        # Boids near the threat should be pushed away (negative x on the left side).
        self.assertLess(float(flock.velocities[0, 0]), 20.0)
        self.assertEqual(flock.stats()["threatened"], flock.last_threat_count)

    def test_single_boid_and_nonpositive_dt(self):
        flock = BoidFlock(60, 40, seed=1, count=1)
        before = flock.positions.copy()
        flock.advance(0.0)
        flock.advance(-0.5)
        np.testing.assert_array_equal(flock.positions, before)
        flock.advance(1 / 30)
        self.assertTrue(np.all(np.isfinite(flock.positions)))

    def test_validation_rejects_invalid_inputs(self):
        with self.assertRaises(ValueError):
            BoidFlock(0, 10, seed=1, count=4)
        with self.assertRaises(ValueError):
            BoidFlock(10, 10, seed=1, count=0)


if __name__ == "__main__":
    unittest.main()
