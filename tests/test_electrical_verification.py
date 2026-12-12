"""Tests for independent electrical calculation verification."""

import json
import unittest
from dataclasses import asdict, replace

from agent.engineering.electrical import (
    calculate_dc_circuit,
    calculate_single_phase_ac_power,
    calculate_three_phase_ac_power,
)
from agent.verification.electrical_checks import (
    verify_electrical_calculation,
)


class ElectricalVerificationTests(unittest.TestCase):

    def test_valid_dc_result_passes(self):
        parameters = {
            "voltage_v": 12.0,
            "resistance_ohm": 4.0,
        }
        result = calculate_dc_circuit(**parameters)

        report = verify_electrical_calculation(
            "dc_resistive_circuit", parameters, result
        )

        self.assertTrue(report.passed)
        self.assertEqual(report.failed_checks, ())

    def test_valid_single_phase_result_passes(self):
        parameters = {
            "voltage_v": 230.0,
            "current_a": 10.0,
            "power_factor": 0.8,
        }
        result = calculate_single_phase_ac_power(**parameters)

        report = verify_electrical_calculation(
            "single_phase_ac_power", parameters, result
        )

        self.assertTrue(report.passed)

    def test_valid_three_phase_result_passes(self):
        parameters = {
            "line_voltage_v": 400.0,
            "line_current_a": 20.0,
            "power_factor": 0.85,
        }
        result = calculate_three_phase_ac_power(**parameters)

        report = verify_electrical_calculation(
            "balanced_three_phase_ac_power", parameters, result
        )

        self.assertTrue(report.passed)

    def test_tampered_dc_current_fails(self):
        parameters = {
            "voltage_v": 12.0,
            "resistance_ohm": 4.0,
        }
        result = calculate_dc_circuit(**parameters)
        quantities = dict(result.quantities)
        quantities["current_a"] = 99.0
        tampered = replace(result, quantities=quantities)

        report = verify_electrical_calculation(
            "dc_resistive_circuit", parameters, tampered
        )

        self.assertFalse(report.passed)
        self.assertIn("quantity:current_a", report.failed_checks)

    def test_tampered_dc_power_fails(self):
        parameters = {
            "voltage_v": 12.0,
            "resistance_ohm": 4.0,
        }
        result = calculate_dc_circuit(**parameters)
        quantities = dict(result.quantities)
        quantities["power_w"] = 999.0
        tampered = replace(result, quantities=quantities)

        report = verify_electrical_calculation(
            "dc_resistive_circuit", parameters, tampered
        )

        self.assertFalse(report.passed)
        self.assertIn("quantity:power_w", report.failed_checks)

    def test_tampered_ac_reactive_power_fails(self):
        parameters = {
            "voltage_v": 230.0,
            "current_a": 10.0,
            "power_factor": 0.8,
        }
        result = calculate_single_phase_ac_power(**parameters)
        quantities = dict(result.quantities)
        quantities["reactive_power_var"] = 1.0
        tampered = replace(result, quantities=quantities)

        report = verify_electrical_calculation(
            "single_phase_ac_power", parameters, tampered
        )

        self.assertFalse(report.passed)
        self.assertIn(
            "quantity:reactive_power_var",
            report.failed_checks,
        )

    def test_tampered_three_phase_real_power_fails(self):
        parameters = {
            "line_voltage_v": 400.0,
            "line_current_a": 20.0,
            "power_factor": 0.85,
        }
        result = calculate_three_phase_ac_power(**parameters)
        quantities = dict(result.quantities)
        quantities["real_power_w"] = 1.0
        tampered = replace(result, quantities=quantities)

        report = verify_electrical_calculation(
            "balanced_three_phase_ac_power", parameters, tampered
        )

        self.assertFalse(report.passed)
        self.assertIn("quantity:real_power_w", report.failed_checks)

    def test_tampered_input_quantity_fails(self):
        parameters = {
            "voltage_v": 12.0,
            "resistance_ohm": 4.0,
        }
        result = calculate_dc_circuit(**parameters)
        quantities = dict(result.quantities)
        quantities["voltage_v"] = 24.0
        tampered = replace(result, quantities=quantities)

        report = verify_electrical_calculation(
            "dc_resistive_circuit", parameters, tampered
        )

        self.assertFalse(report.passed)
        self.assertIn("quantity:voltage_v", report.failed_checks)

    def test_wrong_unit_fails(self):
        parameters = {
            "voltage_v": 12.0,
            "resistance_ohm": 4.0,
        }
        result = calculate_dc_circuit(**parameters)
        units = dict(result.units)
        units["power_w"] = "kW"
        tampered = replace(result, units=units)

        report = verify_electrical_calculation(
            "dc_resistive_circuit", parameters, tampered
        )

        self.assertFalse(report.passed)
        self.assertIn("unit:power_w", report.failed_checks)

    def test_wrong_method_fails(self):
        parameters = {
            "voltage_v": 12.0,
            "resistance_ohm": 4.0,
        }
        result = calculate_dc_circuit(**parameters)
        tampered = replace(result, method="incorrect_method")

        report = verify_electrical_calculation(
            "dc_resistive_circuit", parameters, tampered
        )

        self.assertFalse(report.passed)
        self.assertIn("method", report.failed_checks)

    def test_missing_quantity_fails(self):
        parameters = {
            "voltage_v": 12.0,
            "resistance_ohm": 4.0,
        }
        result = calculate_dc_circuit(**parameters)
        quantities = dict(result.quantities)
        del quantities["power_w"]
        tampered = replace(result, quantities=quantities)

        report = verify_electrical_calculation(
            "dc_resistive_circuit", parameters, tampered
        )

        self.assertFalse(report.passed)
        self.assertIn("quantity_names", report.failed_checks)

    def test_extra_quantity_fails(self):
        parameters = {
            "voltage_v": 12.0,
            "resistance_ohm": 4.0,
        }
        result = calculate_dc_circuit(**parameters)
        quantities = dict(result.quantities)
        quantities["unverified_value"] = 1.0
        tampered = replace(result, quantities=quantities)

        report = verify_electrical_calculation(
            "dc_resistive_circuit", parameters, tampered
        )

        self.assertFalse(report.passed)
        self.assertIn("quantity_names", report.failed_checks)

    def test_non_string_quantity_key_fails_safely(self):
        parameters = {
            "voltage_v": 12.0,
            "resistance_ohm": 4.0,
        }
        result = calculate_dc_circuit(**parameters)
        quantities = dict(result.quantities)
        quantities[123] = 1.0
        tampered = replace(result, quantities=quantities)

        report = verify_electrical_calculation(
            "dc_resistive_circuit", parameters, tampered
        )

        self.assertFalse(report.passed)
        self.assertIn("quantity_names", report.failed_checks)
        json.dumps(asdict(report), allow_nan=False)

    def test_non_string_unit_key_fails_safely(self):
        parameters = {
            "voltage_v": 12.0,
            "resistance_ohm": 4.0,
        }
        result = calculate_dc_circuit(**parameters)
        units = dict(result.units)
        units[123] = "invalid"
        tampered = replace(result, units=units)

        report = verify_electrical_calculation(
            "dc_resistive_circuit", parameters, tampered
        )

        self.assertFalse(report.passed)
        self.assertIn("unit_names", report.failed_checks)
        json.dumps(asdict(report), allow_nan=False)

    def test_missing_unit_fails(self):
        parameters = {
            "voltage_v": 12.0,
            "resistance_ohm": 4.0,
        }
        result = calculate_dc_circuit(**parameters)
        units = dict(result.units)
        del units["power_w"]
        tampered = replace(result, units=units)

        report = verify_electrical_calculation(
            "dc_resistive_circuit", parameters, tampered
        )

        self.assertFalse(report.passed)
        self.assertIn("unit_names", report.failed_checks)

    def test_non_finite_reported_value_fails(self):
        parameters = {
            "voltage_v": 12.0,
            "resistance_ohm": 4.0,
        }
        result = calculate_dc_circuit(**parameters)
        quantities = dict(result.quantities)
        quantities["current_a"] = float("nan")
        tampered = replace(result, quantities=quantities)

        report = verify_electrical_calculation(
            "dc_resistive_circuit", parameters, tampered
        )

        self.assertFalse(report.passed)
        self.assertIn("quantity:current_a", report.failed_checks)

    def test_caller_cannot_override_verification_tolerance(self):
        parameters = {
            "voltage_v": 12.0,
            "resistance_ohm": 4.0,
        }
        result = calculate_dc_circuit(**parameters)

        with self.assertRaises(TypeError):
            verify_electrical_calculation(
                "dc_resistive_circuit",
                parameters,
                result,
                tolerance=0.01,
            )

    def test_small_quantity_corruption_fails_verification(self):
        parameters = {
            "voltage_v": 12.0,
            "resistance_ohm": 4.0,
        }
        correct = calculate_dc_circuit(**parameters)
        quantities = dict(correct.quantities)
        quantities["current_a"] *= 1.005
        tampered = replace(correct, quantities=quantities)

        report = verify_electrical_calculation(
            "dc_resistive_circuit",
            parameters,
            tampered,
        )

        self.assertFalse(report.passed)
        self.assertIn("quantity:current_a", report.failed_checks)

    def test_unknown_method_rejected(self):
        result = calculate_dc_circuit(12.0, 4.0)

        with self.assertRaises(ValueError):
            verify_electrical_calculation(
                "unknown_method",
                {"voltage_v": 12.0, "resistance_ohm": 4.0},
                result,
            )

    def test_missing_or_extra_parameters_rejected(self):
        result = calculate_dc_circuit(12.0, 4.0)

        invalid_parameters = (
            {"voltage_v": 12.0},
            {
                "voltage_v": 12.0,
                "resistance_ohm": 4.0,
                "extra": 1.0,
            },
        )

        for parameters in invalid_parameters:
            with self.subTest(parameters=tuple(parameters)):
                with self.assertRaises(ValueError):
                    verify_electrical_calculation(
                        "dc_resistive_circuit",
                        parameters,
                        result,
                    )

    def test_invalid_parameters_rejected(self):
        result = calculate_dc_circuit(12.0, 4.0)

        for value in (0, -1, float("inf"), float("nan"), True, None):
            with self.subTest(value_type=type(value).__name__):
                with self.assertRaises(ValueError):
                    verify_electrical_calculation(
                        "dc_resistive_circuit",
                        {
                            "voltage_v": value,
                            "resistance_ohm": 4.0,
                        },
                        result,
                    )

    def test_invalid_result_type_rejected(self):
        with self.assertRaises(TypeError):
            verify_electrical_calculation(
                "dc_resistive_circuit",
                {"voltage_v": 12.0, "resistance_ohm": 4.0},
                {},
            )

    def test_verification_report_is_json_serializable(self):
        parameters = {
            "line_voltage_v": 400.0,
            "line_current_a": 20.0,
            "power_factor": 0.85,
        }
        result = calculate_three_phase_ac_power(**parameters)
        report = verify_electrical_calculation(
            "balanced_three_phase_ac_power", parameters, result
        )

        serialized = json.dumps(asdict(report), allow_nan=False)

        self.assertTrue(serialized)
        self.assertTrue(report.passed)


if __name__ == "__main__":
    unittest.main()
