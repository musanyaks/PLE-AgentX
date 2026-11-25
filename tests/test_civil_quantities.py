"""Tests for deterministic civil engineering quantity calculations."""

import math
import unittest

from agent.engineering.civil_quantities import (
    DEFAULT_STEEL_DENSITY_KG_M3,
    cylindrical_concrete_volume,
    rectangular_beam_formwork_area,
    rectangular_concrete_volume,
    rectangular_excavation_volume,
    reinforcement_bar_mass,
)


class CivilQuantityTests(unittest.TestCase):

    def test_rectangular_concrete_volume(self):
        result = rectangular_concrete_volume(5.0, 0.3, 0.2)

        self.assertAlmostEqual(result.quantity, 0.3)
        self.assertEqual(result.unit, "m3")
        self.assertEqual(result.method, "rectangular_prism")
        self.assertTrue(result.assumptions)

    def test_cylindrical_concrete_volume(self):
        result = cylindrical_concrete_volume(2.0, 3.0)

        self.assertAlmostEqual(result.quantity, 3.0 * math.pi)
        self.assertEqual(result.unit, "m3")

    def test_rectangular_excavation_volume(self):
        result = rectangular_excavation_volume(10.0, 2.0, 1.5)

        self.assertAlmostEqual(result.quantity, 30.0)
        self.assertEqual(result.unit, "m3")
        self.assertIn(
            "No bulking, shrinkage, working-space, or slope allowance.",
            result.assumptions,
        )

    def test_rectangular_beam_formwork_area(self):
        result = rectangular_beam_formwork_area(6.0, 0.3, 0.6)

        self.assertAlmostEqual(result.quantity, 9.0)
        self.assertEqual(result.unit, "m2")
        self.assertIn("Beam ends are excluded.", result.assumptions)

    def test_reinforcement_bar_mass(self):
        result = reinforcement_bar_mass(0.016, 12.0)

        expected = (
            math.pi * 0.016 * 0.016 / 4.0
            * 12.0
            * DEFAULT_STEEL_DENSITY_KG_M3
        )
        self.assertAlmostEqual(result.quantity, expected)
        self.assertEqual(result.unit, "kg")

    def test_reinforcement_bar_mass_custom_density(self):
        result = reinforcement_bar_mass(
            0.01, 1.0, steel_density_kg_m3=8000.0
        )

        expected = math.pi * 0.01 * 0.01 / 4.0 * 8000.0
        self.assertAlmostEqual(result.quantity, expected)

    def test_all_calculations_reject_zero_dimensions(self):
        invalid_calls = (
            lambda: rectangular_concrete_volume(0, 1, 1),
            lambda: cylindrical_concrete_volume(1, 0),
            lambda: rectangular_excavation_volume(1, 0, 1),
            lambda: rectangular_beam_formwork_area(1, 1, 0),
            lambda: reinforcement_bar_mass(0, 1),
        )

        for calculation in invalid_calls:
            with self.subTest(calculation=calculation):
                with self.assertRaises(ValueError):
                    calculation()

    def test_all_calculations_reject_negative_dimensions(self):
        invalid_calls = (
            lambda: rectangular_concrete_volume(1, -1, 1),
            lambda: cylindrical_concrete_volume(-1, 1),
            lambda: rectangular_excavation_volume(1, 1, -1),
            lambda: rectangular_beam_formwork_area(-1, 1, 1),
            lambda: reinforcement_bar_mass(1, -1),
        )

        for calculation in invalid_calls:
            with self.subTest(calculation=calculation):
                with self.assertRaises(ValueError):
                    calculation()

    def test_boolean_inputs_are_rejected(self):
        with self.assertRaises(ValueError):
            rectangular_concrete_volume(True, 1, 1)

        with self.assertRaises(ValueError):
            reinforcement_bar_mass(0.01, False)

    def test_non_finite_inputs_are_rejected(self):
        for value in (math.nan, math.inf, -math.inf):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    rectangular_concrete_volume(value, 1, 1)

    def test_extremely_large_integer_input_is_rejected(self):
        with self.assertRaises(ValueError):
            rectangular_concrete_volume(10**10000, 1, 1)

    def test_overflowing_results_are_rejected(self):
        with self.assertRaises(ValueError):
            rectangular_concrete_volume(1e308, 1e308, 1e308)

        with self.assertRaises(ValueError):
            reinforcement_bar_mass(1e308, 1.0)

    def test_formwork_excludes_beam_ends(self):
        result = rectangular_beam_formwork_area(4.0, 0.2, 0.5)

        expected = 4.0 * (0.2 + 2.0 * 0.5)
        self.assertAlmostEqual(result.quantity, expected)

    def test_cylindrical_volume_scales_with_height(self):
        first = cylindrical_concrete_volume(1.0, 2.0)
        second = cylindrical_concrete_volume(1.0, 4.0)

        self.assertAlmostEqual(second.quantity, 2.0 * first.quantity)


if __name__ == "__main__":
    unittest.main()
