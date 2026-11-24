import math
import unittest

from agent.engineering.beam import simply_supported_udl


class BeamAnalysisTests(unittest.TestCase):

    def setUp(self):
        self.result = simply_supported_udl(
            span_m=6.0,
            udl_n_per_m=10_000.0,
            elastic_modulus_pa=200e9,
            second_moment_area_m4=8e-5,
        )

    def test_total_load(self):
        self.assertAlmostEqual(self.result.total_load_n, 60_000.0)

    def test_left_reaction(self):
        self.assertAlmostEqual(self.result.left_reaction_n, 30_000.0)

    def test_right_reaction(self):
        self.assertAlmostEqual(self.result.right_reaction_n, 30_000.0)

    def test_vertical_equilibrium(self):
        total_reactions = (
            self.result.left_reaction_n + self.result.right_reaction_n
        )
        self.assertAlmostEqual(total_reactions, self.result.total_load_n)

    def test_maximum_shear(self):
        self.assertAlmostEqual(self.result.maximum_shear_n, 30_000.0)

    def test_maximum_bending_moment(self):
        self.assertAlmostEqual(self.result.maximum_moment_nm, 45_000.0)

    def test_maximum_deflection(self):
        expected = (
            5 * 10_000 * 6**4
            / (384 * 200e9 * 8e-5)
        )
        self.assertAlmostEqual(
            self.result.maximum_deflection_m, expected
        )

    def test_negative_udl_rejected(self):
        with self.assertRaises(ValueError):
            simply_supported_udl(6, -1000, 200e9, 8e-5)

    def test_zero_span_rejected(self):
        with self.assertRaises(ValueError):
            simply_supported_udl(0, 1000, 200e9, 8e-5)

    def test_boolean_input_rejected(self):
        with self.assertRaises(TypeError):
            simply_supported_udl(True, 1000, 200e9, 8e-5)

    def test_extremely_large_span_rejected(self):
        with self.assertRaises(ValueError):
            simply_supported_udl(
                span_m=10**10000,
                udl_n_per_m=1000.0,
                elastic_modulus_pa=200e9,
                second_moment_area_m4=8e-5,
            )

    def test_extremely_large_load_rejected(self):
        with self.assertRaises(ValueError):
            simply_supported_udl(
                span_m=6.0,
                udl_n_per_m=10**10000,
                elastic_modulus_pa=200e9,
                second_moment_area_m4=8e-5,
            )

    def test_infinite_load_rejected(self):
        with self.assertRaises(ValueError):
            simply_supported_udl(6, math.inf, 200e9, 8e-5)


if __name__ == "__main__":
    unittest.main()
