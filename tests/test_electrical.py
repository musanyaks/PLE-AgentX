"""Tests for core electrical calculation functions."""

import math
import unittest

from agent.engineering.electrical import (
    calculate_dc_circuit,
    calculate_single_phase_ac_power,
    calculate_three_phase_ac_power,
)


class DCCircuitTests(unittest.TestCase):

    def test_dc_circuit_calculates_current_and_power(self):
        result = calculate_dc_circuit(12.0, 4.0)

        self.assertEqual(result.method, "dc_resistive_circuit")
        self.assertAlmostEqual(result.quantities["current_a"], 3.0)
        self.assertAlmostEqual(result.quantities["power_w"], 36.0)
        self.assertEqual(result.units["power_w"], "W")

    def test_dc_power_agrees_with_voltage_squared_over_resistance(self):
        result = calculate_dc_circuit(24.0, 8.0)

        expected = 24.0**2 / 8.0
        self.assertAlmostEqual(result.quantities["power_w"], expected)

    def test_dc_result_contains_assumptions(self):
        result = calculate_dc_circuit(12.0, 4.0)

        self.assertTrue(result.assumptions)
        self.assertIn("Ideal DC source.", result.assumptions)

    def test_dc_rejects_invalid_inputs(self):
        invalid_values = (
            0,
            -1,
            float("nan"),
            float("inf"),
            float("-inf"),
            True,
            None,
            "12",
            10**10000,
        )

        for value in invalid_values:
            with self.subTest(value_type=type(value).__name__):
                with self.assertRaises(ValueError):
                    calculate_dc_circuit(value, 4.0)

                with self.assertRaises(ValueError):
                    calculate_dc_circuit(12.0, value)

    def test_dc_rejects_overflowed_results(self):
        with self.assertRaises(ArithmeticError):
            calculate_dc_circuit(1e200, 1e-200)


class SinglePhaseACTests(unittest.TestCase):

    def test_single_phase_power_at_unity_power_factor(self):
        result = calculate_single_phase_ac_power(
            voltage_v=230.0,
            current_a=10.0,
            power_factor=1.0,
        )

        self.assertAlmostEqual(
            result.quantities["apparent_power_va"], 2300.0
        )
        self.assertAlmostEqual(
            result.quantities["real_power_w"], 2300.0
        )
        self.assertAlmostEqual(
            result.quantities["reactive_power_var"], 0.0
        )

    def test_single_phase_power_at_zero_power_factor(self):
        result = calculate_single_phase_ac_power(
            voltage_v=230.0,
            current_a=10.0,
            power_factor=0.0,
        )

        self.assertAlmostEqual(
            result.quantities["apparent_power_va"], 2300.0
        )
        self.assertAlmostEqual(
            result.quantities["real_power_w"], 0.0
        )
        self.assertAlmostEqual(
            result.quantities["reactive_power_var"], 2300.0
        )

    def test_single_phase_power_at_intermediate_power_factor(self):
        result = calculate_single_phase_ac_power(
            voltage_v=230.0,
            current_a=10.0,
            power_factor=0.8,
        )

        quantities = result.quantities

        self.assertAlmostEqual(quantities["apparent_power_va"], 2300.0)
        self.assertAlmostEqual(quantities["real_power_w"], 1840.0)
        self.assertAlmostEqual(quantities["reactive_power_var"], 1380.0)

        self.assertAlmostEqual(
            quantities["apparent_power_va"] ** 2,
            quantities["real_power_w"] ** 2
            + quantities["reactive_power_var"] ** 2,
        )

    def test_single_phase_rejects_invalid_power_factor(self):
        invalid_values = (
            -0.01,
            1.01,
            float("nan"),
            float("inf"),
            float("-inf"),
            True,
            None,
            "0.8",
        )

        for value in invalid_values:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    calculate_single_phase_ac_power(230.0, 10.0, value)

    def test_single_phase_rejects_invalid_voltage_and_current(self):
        for value in (0, -1, float("nan"), float("inf"), True, None):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    calculate_single_phase_ac_power(value, 10.0, 0.8)

                with self.assertRaises(ValueError):
                    calculate_single_phase_ac_power(230.0, value, 0.8)

    def test_single_phase_rejects_overflowed_results(self):
        with self.assertRaises(ArithmeticError):
            calculate_single_phase_ac_power(1e200, 1e200, 0.8)


class ThreePhaseACTests(unittest.TestCase):

    def test_three_phase_power(self):
        result = calculate_three_phase_ac_power(
            line_voltage_v=400.0,
            line_current_a=10.0,
            power_factor=0.8,
        )

        expected_apparent = math.sqrt(3.0) * 400.0 * 10.0

        self.assertAlmostEqual(
            result.quantities["apparent_power_va"],
            expected_apparent,
        )
        self.assertAlmostEqual(
            result.quantities["real_power_w"],
            expected_apparent * 0.8,
        )
        self.assertAlmostEqual(
            result.quantities["reactive_power_var"],
            expected_apparent * 0.6,
        )

    def test_three_phase_unity_power_factor(self):
        result = calculate_three_phase_ac_power(400.0, 10.0, 1.0)

        self.assertAlmostEqual(
            result.quantities["reactive_power_var"], 0.0
        )
        self.assertAlmostEqual(
            result.quantities["real_power_w"],
            result.quantities["apparent_power_va"],
        )

    def test_three_phase_zero_power_factor(self):
        result = calculate_three_phase_ac_power(400.0, 10.0, 0.0)

        self.assertAlmostEqual(
            result.quantities["real_power_w"], 0.0
        )
        self.assertAlmostEqual(
            result.quantities["reactive_power_var"],
            result.quantities["apparent_power_va"],
        )

    def test_three_phase_rejects_invalid_power_factor(self):
        for value in (-0.1, 1.1, float("nan"), True, None):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    calculate_three_phase_ac_power(400.0, 10.0, value)

    def test_three_phase_rejects_invalid_voltage_and_current(self):
        for value in (0, -1, float("inf"), float("nan"), True, None):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    calculate_three_phase_ac_power(value, 10.0, 0.8)

                with self.assertRaises(ValueError):
                    calculate_three_phase_ac_power(400.0, value, 0.8)

    def test_three_phase_rejects_overflowed_results(self):
        with self.assertRaises(ArithmeticError):
            calculate_three_phase_ac_power(1e200, 1e200, 0.8)


if __name__ == "__main__":
    unittest.main()
