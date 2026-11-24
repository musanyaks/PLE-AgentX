"""Tests for engineering unit conversions."""

import unittest

from agent.engineering.units import convert, compatible_units


class UnitConversionTests(unittest.TestCase):

    def test_length_conversion(self):
        self.assertAlmostEqual(convert(1000, "mm", "m"), 1.0)

    def test_area_conversion(self):
        self.assertAlmostEqual(convert(1, "m2", "mm2"), 1_000_000)

    def test_force_conversion(self):
        self.assertAlmostEqual(convert(1, "kN", "N"), 1000)

    def test_pressure_conversion(self):
        self.assertAlmostEqual(convert(1, "MPa", "kPa"), 1000)

    def test_power_conversion(self):
        self.assertAlmostEqual(convert(1, "MW", "kW"), 1000)

    def test_temperature_conversion(self):
        self.assertAlmostEqual(convert(0, "C", "K"), 273.15)

    def test_reverse_temperature_conversion(self):
        self.assertAlmostEqual(convert(273.15, "K", "C"), 0)

    def test_compatible_units(self):
        self.assertTrue(compatible_units("kN", "N"))
        self.assertFalse(compatible_units("kN", "m"))

    def test_incompatible_conversion_rejected(self):
        with self.assertRaises(ValueError):
            convert(10, "kN", "m")

    def test_unknown_unit_rejected(self):
        with self.assertRaises(ValueError):
            convert(10, "unknown", "m")

    def test_non_finite_value_rejected(self):
        with self.assertRaises(ValueError):
            convert(float("nan"), "m", "mm")

    def test_boolean_rejected(self):
        with self.assertRaises(TypeError):
            convert(True, "m", "mm")


if __name__ == "__main__":
    unittest.main()
