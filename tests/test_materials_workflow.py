"""Tests for the validated material-properties workflow."""

import json
import unittest
from dataclasses import asdict
from unittest.mock import patch

from agent.engineering.materials_workflow import (
    calculate_material_properties,
)


VALID = {
    "density_kg_m3": 7850,
    "youngs_modulus_pa": 200e9,
    "poissons_ratio": 0.3,
    "thermal_conductivity_w_m_k": 45,
    "specific_heat_capacity_j_kg_k": 490,
    "gravity_m_s2": 9.80665,
}


class MaterialsWorkflowTests(unittest.TestCase):

    def test_valid_input_passes_independent_verification(self):
        report = calculate_material_properties(VALID)

        self.assertEqual(report.status, "PASS")
        self.assertTrue(report.passed)
        self.assertTrue(report.validation.valid)
        self.assertIsNotNone(report.result)
        self.assertIsNotNone(report.verification)
        self.assertTrue(report.verification.passed)

    def test_report_is_strictly_json_serializable(self):
        report = calculate_material_properties(VALID)

        serialized = json.dumps(asdict(report), allow_nan=False)
        self.assertIn('"status": "PASS"', serialized)

    def test_non_dictionary_parameters_are_rejected(self):
        for parameters in (None, [], "invalid", 10):
            with self.subTest(parameters=parameters):
                report = calculate_material_properties(parameters)
                self.assertEqual(report.status, "REJECTED")
                self.assertIsNone(report.result)

    def test_missing_parameter_is_rejected(self):
        parameters = dict(VALID)
        del parameters["gravity_m_s2"]

        report = calculate_material_properties(parameters)

        self.assertEqual(report.status, "REJECTED")

    def test_unknown_parameter_is_rejected(self):
        report = calculate_material_properties(
            {**VALID, "unexpected": 1}
        )

        self.assertEqual(report.status, "REJECTED")

    def test_null_parameter_is_rejected(self):
        report = calculate_material_properties(
            {**VALID, "density_kg_m3": None}
        )

        self.assertEqual(report.status, "REJECTED")

    def test_boolean_parameter_is_rejected(self):
        report = calculate_material_properties(
            {**VALID, "youngs_modulus_pa": True}
        )

        self.assertEqual(report.status, "REJECTED")

    def test_non_finite_parameters_are_rejected(self):
        for value in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(value=value):
                report = calculate_material_properties(
                    {**VALID, "density_kg_m3": value}
                )
                self.assertEqual(report.status, "REJECTED")

    def test_strictly_positive_parameters_reject_zero_and_negative(self):
        names = (
            "density_kg_m3",
            "youngs_modulus_pa",
            "thermal_conductivity_w_m_k",
            "specific_heat_capacity_j_kg_k",
            "gravity_m_s2",
        )

        for name in names:
            for value in (0, -1):
                with self.subTest(parameter=name, value=value):
                    report = calculate_material_properties(
                        {**VALID, name: value}
                    )
                    self.assertEqual(report.status, "REJECTED")

    def test_poisson_ratio_requires_strict_stability_bounds(self):
        for value in (-1.0, 0.5, -1.1, 0.6):
            with self.subTest(value=value):
                report = calculate_material_properties(
                    {**VALID, "poissons_ratio": value}
                )
                self.assertEqual(report.status, "REJECTED")

    def test_rejected_input_does_not_call_calculator(self):
        with patch(
            "agent.engineering.materials_workflow.derive_material_properties"
        ) as calculator:
            report = calculate_material_properties(
                {**VALID, "density_kg_m3": 0}
            )

        self.assertEqual(report.status, "REJECTED")
        calculator.assert_not_called()

    def test_calculation_exception_returns_failed(self):
        with patch(
            "agent.engineering.materials_workflow.derive_material_properties",
            side_effect=ArithmeticError("calculation overflow"),
        ):
            report = calculate_material_properties(VALID)

        self.assertEqual(report.status, "FAILED")
        self.assertFalse(report.passed)
        self.assertIn("Calculation error", report.error)

    def test_verification_failure_blocks_pass(self):
        from types import SimpleNamespace

        with patch(
            "agent.engineering.materials_workflow.verify_material_properties",
            return_value=SimpleNamespace(
                passed=False,
                failed_checks=("shear_modulus_pa",),
            ),
        ):
            report = calculate_material_properties(VALID)

        self.assertEqual(report.status, "FAILED")
        self.assertFalse(report.passed)
        self.assertIn("shear_modulus_pa", report.error)

    def test_verification_exception_returns_failed(self):
        with patch(
            "agent.engineering.materials_workflow.verify_material_properties",
            side_effect=ArithmeticError("verification overflow"),
        ):
            report = calculate_material_properties(VALID)

        self.assertEqual(report.status, "FAILED")
        self.assertFalse(report.passed)
        self.assertIn("Verification error", report.error)

    def test_volumetric_heat_capacity_overflow_returns_failed(self):
        parameters = {
            **VALID,
            "density_kg_m3": 1e308,
            "specific_heat_capacity_j_kg_k": 1e308,
        }

        report = calculate_material_properties(parameters)

        self.assertEqual(report.status, "FAILED")
        self.assertFalse(report.passed)
        self.assertIn("Calculation error", report.error)


if __name__ == "__main__":
    unittest.main()
