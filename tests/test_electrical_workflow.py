"""Tests for the validated electrical calculation workflow."""

import json
import unittest
from dataclasses import asdict
from unittest.mock import patch

from agent.engineering.electrical_workflow import (
    calculate_electrical_quantity,
)


class ElectricalWorkflowTests(unittest.TestCase):

    def test_dc_workflow_passes(self):
        report = calculate_electrical_quantity(
            "dc_resistive_circuit",
            {"voltage_v": 12.0, "resistance_ohm": 4.0},
        )
        self.assertEqual(report.status, "PASS")
        self.assertTrue(report.passed)
        self.assertTrue(report.verification.passed)

    def test_single_phase_workflow_passes(self):
        report = calculate_electrical_quantity(
            "single_phase_ac_power",
            {
                "voltage_v": 230.0,
                "current_a": 10.0,
                "power_factor": 0.8,
            },
        )
        self.assertEqual(report.status, "PASS")
        self.assertAlmostEqual(
            report.result.quantities["real_power_w"], 1840.0
        )

    def test_three_phase_workflow_passes(self):
        report = calculate_electrical_quantity(
            "balanced_three_phase_ac_power",
            {
                "line_voltage_v": 400.0,
                "line_current_a": 20.0,
                "power_factor": 0.9,
            },
        )
        self.assertEqual(report.status, "PASS")
        self.assertTrue(report.verification.passed)

    def test_zero_power_factor_is_valid(self):
        report = calculate_electrical_quantity(
            "single_phase_ac_power",
            {
                "voltage_v": 230.0,
                "current_a": 10.0,
                "power_factor": 0.0,
            },
        )
        self.assertEqual(report.status, "PASS")
        self.assertEqual(report.result.quantities["real_power_w"], 0.0)

    def test_unity_power_factor_is_valid(self):
        report = calculate_electrical_quantity(
            "single_phase_ac_power",
            {
                "voltage_v": 230.0,
                "current_a": 10.0,
                "power_factor": 1.0,
            },
        )
        self.assertEqual(report.status, "PASS")
        self.assertEqual(report.result.quantities["reactive_power_var"], 0.0)

    def test_zero_voltage_is_rejected(self):
        report = calculate_electrical_quantity(
            "dc_resistive_circuit",
            {"voltage_v": 0.0, "resistance_ohm": 4.0},
        )
        self.assertEqual(report.status, "REJECTED")
        self.assertFalse(report.validation.valid)

    def test_negative_resistance_is_rejected(self):
        report = calculate_electrical_quantity(
            "dc_resistive_circuit",
            {"voltage_v": 12.0, "resistance_ohm": -4.0},
        )
        self.assertEqual(report.status, "REJECTED")

    def test_power_factor_outside_range_is_rejected(self):
        for power_factor in (-0.1, 1.01):
            with self.subTest(power_factor=power_factor):
                report = calculate_electrical_quantity(
                    "single_phase_ac_power",
                    {
                        "voltage_v": 230.0,
                        "current_a": 10.0,
                        "power_factor": power_factor,
                    },
                )
                self.assertEqual(report.status, "REJECTED")

    def test_missing_parameter_is_rejected(self):
        report = calculate_electrical_quantity(
            "single_phase_ac_power",
            {"voltage_v": 230.0, "current_a": 10.0},
        )
        self.assertEqual(report.status, "REJECTED")

    def test_unknown_parameter_is_rejected(self):
        report = calculate_electrical_quantity(
            "dc_resistive_circuit",
            {
                "voltage_v": 12.0,
                "resistance_ohm": 4.0,
                "unknown": 5.0,
            },
        )
        self.assertEqual(report.status, "REJECTED")

    def test_non_dictionary_parameters_are_rejected(self):
        report = calculate_electrical_quantity(
            "dc_resistive_circuit", [12.0, 4.0]
        )
        self.assertEqual(report.status, "REJECTED")

    def test_unsupported_method_is_rejected(self):
        report = calculate_electrical_quantity(
            "unsupported_method", {}
        )
        self.assertEqual(report.status, "REJECTED")

    def test_invalid_tolerances_are_rejected(self):
        parameters = {"voltage_v": 12.0, "resistance_ohm": 4.0}

        for tolerance in (0, -1, 0.010001, float("inf"), float("nan"), True):
            with self.subTest(tolerance=tolerance):
                report = calculate_electrical_quantity(
                    "dc_resistive_circuit",
                    parameters,
                    tolerance=tolerance,
                )
                self.assertEqual(report.status, "REJECTED")

    def test_maximum_tolerance_is_accepted(self):
        report = calculate_electrical_quantity(
            "dc_resistive_circuit",
            {"voltage_v": 12.0, "resistance_ohm": 4.0},
            tolerance=0.01,
        )
        self.assertEqual(report.status, "PASS")

    def test_calculation_exception_returns_failed(self):
        with patch(
            "agent.engineering.electrical_workflow.ELECTRICAL_CALCULATORS",
            {"dc_resistive_circuit": lambda **kwargs: (_ for _ in ()).throw(
                ArithmeticError("simulated calculation failure")
            )},
        ):
            report = calculate_electrical_quantity(
                "dc_resistive_circuit",
                {"voltage_v": 12.0, "resistance_ohm": 4.0},
            )

        self.assertEqual(report.status, "FAILED")
        self.assertIn("Calculation error", report.error)

    def test_verification_exception_returns_failed(self):
        with patch(
            "agent.engineering.electrical_workflow.verify_electrical_calculation",
            side_effect=ArithmeticError("simulated verification failure"),
        ):
            report = calculate_electrical_quantity(
                "dc_resistive_circuit",
                {"voltage_v": 12.0, "resistance_ohm": 4.0},
            )

        self.assertEqual(report.status, "FAILED")
        self.assertIsNotNone(report.result)
        self.assertIn("Verification error", report.error)

    def test_failed_verification_blocks_pass(self):
        class FailedVerification:
            passed = False
            failed_checks = ("quantity:current_a",)

        with patch(
            "agent.engineering.electrical_workflow.verify_electrical_calculation",
            return_value=FailedVerification(),
        ):
            report = calculate_electrical_quantity(
                "dc_resistive_circuit",
                {"voltage_v": 12.0, "resistance_ohm": 4.0},
            )

        self.assertEqual(report.status, "FAILED")
        self.assertFalse(report.passed)
        self.assertIn("current_a", report.error)

    def test_report_is_json_serializable(self):
        report = calculate_electrical_quantity(
            "balanced_three_phase_ac_power",
            {
                "line_voltage_v": 400.0,
                "line_current_a": 20.0,
                "power_factor": 0.9,
            },
        )
        encoded = json.dumps(asdict(report), allow_nan=False)
        self.assertIn('"PASS"', encoded)


if __name__ == "__main__":
    unittest.main()
