import unittest

import numpy as np

from chemistry import Chemistry


class ChemistryTests(unittest.TestCase):
    def test_diffusion_conserves_field_mass_at_closed_boundaries(self):
        field = np.zeros((8, 10), dtype=np.float32)
        field[2, 3] = 4.0
        field[6, 8] = 2.0
        initial_mass = float(np.sum(field))

        Chemistry.diffuse_field(field, 0.5)

        self.assertAlmostEqual(float(np.sum(field)), initial_mass, places=5)
        self.assertGreater(np.count_nonzero(field), 2)

    def test_photosynthesis_exchanges_carbon_dioxide_for_oxygen(self):
        chemistry = Chemistry(8, 8)
        xs = np.array([3])
        ys = np.array([4])
        carbon_before = float(chemistry.carbon_dioxide[4, 3])
        oxygen_before = float(chemistry.oxygen[4, 3])

        efficiency = chemistry.photosynthesize(xs, ys, daylight=1.0, dt=1.0)

        self.assertAlmostEqual(float(efficiency[0]), 1.0)
        self.assertLess(float(chemistry.carbon_dioxide[4, 3]), carbon_before)
        self.assertAlmostEqual(
            float(chemistry.oxygen[4, 3]) - oxygen_before,
            carbon_before - float(chemistry.carbon_dioxide[4, 3]),
            places=6,
        )

    def test_respiration_is_limited_by_oxygen_and_emits_byproducts(self):
        chemistry = Chemistry(8, 8)
        cells = {(3, 4)}
        chemistry.oxygen[4, 3] = 0.0009
        carbon_before = float(chemistry.carbon_dioxide[4, 3])

        availability = chemistry.respire(cells, dt=1.0)

        self.assertAlmostEqual(availability, 0.5, places=5)
        self.assertEqual(float(chemistry.oxygen[4, 3]), 0.0)
        self.assertGreater(float(chemistry.carbon_dioxide[4, 3]), carbon_before)
        self.assertGreater(float(chemistry.waste[4, 3]), 0.0)

    def test_diffusion_recycling_and_weathering_preserve_accounted_minerals(self):
        chemistry = Chemistry(8, 8)
        chemistry.waste[3, 4] = 2.0
        initial_total = (
            float(np.sum(chemistry.nutrients))
            + float(np.sum(chemistry.waste))
            + chemistry.mineral_reserve
        )

        chemistry.advance(1.0)

        final_total = (
            float(np.sum(chemistry.nutrients))
            + float(np.sum(chemistry.waste))
            + chemistry.mineral_reserve
        )
        self.assertAlmostEqual(final_total, initial_total, places=4)
        self.assertLess(float(np.sum(chemistry.waste)), 2.0)


if __name__ == "__main__":
    unittest.main()
