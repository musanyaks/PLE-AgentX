"""Tests for the civil quantity quality-control workflow."""

import unittest
from dataclasses import replace

from agent.engineering import civil_workflow
from agent.engineering.civil_workflow import calculate_civil_quantity


class CivilWorkflowTests(unittest.TestCase):

    def test_rectangular_concrete_passes(self):
        report = calculate_civil_quantity(
            "rectangular_prism",
            {"length_m": 5.0, "width_m": 0.3, "depth_m": 0.2},
        )
        self.assertEqual(report.status, "PASS")
        self.assertTrue(report.passed)
        self.assertTrue(report.verification.passed)

    def test_cylinder_passes(self):
        report = calculate_civil_quantity(
            "right_circular_cylinder",
            {"diameter_m": 2.0, "height_m": 3.0},
        )
        self.assertEqual(report.status, "PASS")

    def test_excavation_passes(self):
        report = calculate_civil_quantity(
            "rectangular_excavation",
            {"length_m": 10.0, "width_m": 2.0, "depth_m": 1.5},
        )
        self.assertEqual(report.status, "PASS")

    def test_formwork_passes(self):
        report = calculate_civil_quantity(
            "rectangular_beam_soffit_and_two_sides",
            {"length_m": 6.0, "width_m": 0.3, "depth_m": 0.6},
        )
        self.assertEqual(report.status, "PASS")

    def test_reinforcement_passes_with_default_density(self):
        report = calculate_civil_quantity(
            "circular_bar_theoretical_mass",
            {"diameter_m": 0.016, "length_m": 12.0},
        )
        self.assertEqual(report.status, "PASS")

    def test_reinforcement_passes_with_custom_density(self):
        report = calculate_civil_quantity(
            "circular_bar_theoretical_mass",
            {
                "diameter_m": 0.016,
                "length_m": 12.0,
                "steel_density_kg_m3": 8000.0,
            },
        )
        self.assertEqual(report.status, "PASS")

    def test_unsupported_method_is_rejected(self):
        report = calculate_civil_quantity(
            "unsupported", {"length_m": 1.0}
        )
        self.assertEqual(report.status, "REJECTED")
        self.assertFalse(report.passed)

    def test_non_string_method_is_rejected(self):
        report = calculate_civil_quantity(
            ["rectangular_prism"],
            {"length_m": 1.0, "width_m": 1.0, "depth_m": 1.0},
        )
        self.assertEqual(report.status, "REJECTED")

    def test_explicit_null_optional_density_is_rejected(self):
        report = calculate_civil_quantity(
            "circular_bar_theoretical_mass",
            {
                "diameter_m": 0.016,
                "length_m": 12.0,
                "steel_density_kg_m3": None,
            },
        )
        self.assertEqual(report.status, "REJECTED")
        self.assertFalse(report.validation.valid)

    def test_non_dictionary_parameters_are_rejected(self):
        report = calculate_civil_quantity("rectangular_prism", None)
        self.assertEqual(report.status, "REJECTED")

    def test_missing_parameter_is_rejected(self):
        report = calculate_civil_quantity(
            "rectangular_prism",
            {"length_m": 5.0, "width_m": 0.3},
        )
        self.assertEqual(report.status, "REJECTED")

    def test_unknown_parameter_is_rejected(self):
        report = calculate_civil_quantity(
            "rectangular_prism",
            {
                "length_m": 5.0,
                "width_m": 0.3,
                "depth_m": 0.2,
                "waste_factor": 0.1,
            },
        )
        self.assertEqual(report.status, "REJECTED")

    def test_zero_dimension_is_rejected(self):
        report = calculate_civil_quantity(
            "rectangular_prism",
            {"length_m": 5.0, "width_m": 0.3, "depth_m": 0.0},
        )
        self.assertEqual(report.status, "REJECTED")

    def test_invalid_tolerance_is_rejected(self):
        for tolerance in (0, -1, 0.010001, float("inf"), True):
            with self.subTest(tolerance=tolerance):
                report = calculate_civil_quantity(
                    "rectangular_prism",
                    {"length_m": 5.0, "width_m": 0.3, "depth_m": 0.2},
                    tolerance=tolerance,
                )
                self.assertEqual(report.status, "REJECTED")

    def test_calculation_exception_returns_failed(self):
        original = civil_workflow.rectangular_concrete_volume

        def broken_calculation(**kwargs):
            raise ArithmeticError("simulated arithmetic failure")

        civil_workflow.CIVIL_QUANTITY_CALCULATORS["rectangular_prism"] = (
            broken_calculation
        )
        try:
            report = calculate_civil_quantity(
                "rectangular_prism",
                {"length_m": 5.0, "width_m": 0.3, "depth_m": 0.2},
            )
        finally:
            civil_workflow.CIVIL_QUANTITY_CALCULATORS["rectangular_prism"] = (
                original
            )

        self.assertEqual(report.status, "FAILED")
        self.assertIn("Calculation error", report.error)

    def test_verification_exception_returns_failed(self):
        original = civil_workflow.verify_civil_quantity

        def broken_verification(**kwargs):
            raise ArithmeticError("simulated verification failure")

        civil_workflow.verify_civil_quantity = broken_verification
        try:
            report = calculate_civil_quantity(
                "rectangular_prism",
                {"length_m": 5.0, "width_m": 0.3, "depth_m": 0.2},
            )
        finally:
            civil_workflow.verify_civil_quantity = original

        self.assertEqual(report.status, "FAILED")
        self.assertIn("Verification error", report.error)

    def test_failed_verification_blocks_pass(self):
        original = civil_workflow.verify_civil_quantity

        def failed_verification(**kwargs):
            return replace(
                original(**kwargs),
                passed=False,
            )

        civil_workflow.verify_civil_quantity = failed_verification
        try:
            report = calculate_civil_quantity(
                "rectangular_prism",
                {"length_m": 5.0, "width_m": 0.3, "depth_m": 0.2},
            )
        finally:
            civil_workflow.verify_civil_quantity = original

        self.assertEqual(report.status, "FAILED")
        self.assertFalse(report.passed)


if __name__ == "__main__":
    unittest.main()
