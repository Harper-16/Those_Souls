import unittest
from unittest.mock import patch

from simulation import Simulation


class SimulationSeedTests(unittest.TestCase):
    def test_default_reset_uses_a_fresh_seed(self):
        with patch("world.secrets.randbits", side_effect=(101, 202)):
            simulation = Simulation()
            self.assertEqual(simulation.seed, 101)

            simulation.reset()

        self.assertEqual(simulation.seed, 202)
        self.assertEqual(simulation.world.seed, 202)

    def test_explicit_seed_keeps_reset_reproducible(self):
        simulation = Simulation(seed=303)

        simulation.reset()

        self.assertEqual(simulation.seed, 303)
        self.assertEqual(simulation.world.seed, 303)


if __name__ == "__main__":
    unittest.main()
