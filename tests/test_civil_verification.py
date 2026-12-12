"""Tests for independent civil quantity verification."""

import json
import unittest
from dataclasses import asdict, replace

from agent.engineering.civil_quantities import (
    cylindrical_concrete_volume,
    rectangular_beam_formwork_area,
    rectangular_concrete_volume,
    rectangular_excavation_volume,
    reinforcement_bar_mass,
)
from agent.verification.civil_checks import verify_civil_quantity


class CivilVerificationTests(unittest.TestCase):

    def test_rectangular_concrete_verification(self):
        parameters = {"length_m": 5.0, "width_m": 0.3, "depth_m": 0.2}
        result = rectangular_concrete_volume(**parameters)

        report = verify_civil_quantity(
            "rectangular_prism", parameters, result
        )

        self.assertTrue(report.passed)
        self.assertEqual(report.failed_checks, ())

    def test_cylindrical_concrete_verification(self):
        parameters = {"diameter_m": 2.0, "height_m": 3.0}
        result = cylindrical_concrete_volume(**parameters)

        report = verify_civil_quantity(
            "right_circular_cylinder", parameters, result
        )

        self.assertTrue(report.passed)

    def test_excavation_verification(self):
        parameters = {"length_m": 10.0, "width_m": 2.0, "depth_m": 1.5}
        result = rectangular_excavation_volume(**parameters)

        report = verify_civil_quantity(
            "rectangular_excavation", parameters, result
        )

        self.assertTrue(report.passed)

    def test_formwork_verification(self):
        parameters = {"length_m": 6.0, "width_m": 0.3, "depth_m": 0.6}
        result = rectangular_beam_formwork_area(**parameters)

        report = verify_civil_quantity(
            "rectangular_beam_soffit_and_two_sides",
            parameters,
            result,
        )

        self.assertTrue(report.passed)

    def test_reinforcement_verification(self):
        parameters = {"diameter_m": 0.016, "length_m": 12.0}
        result = reinforcement_bar_mass(**parameters)

        report = verify_civil_quantity(
            "circular_bar_theoretical_mass", parameters, result
        )

        self.assertTrue(report.passed)

    def test_custom_steel_density_verification(self):
        parameters = {
            "diameter_m": 0.016,
            "length_m": 12.0,
            "steel_density_kg_m3": 8000.0,
        }
        result = reinforcement_bar_mass(**parameters)

        report = verify_civil_quantity(
            "circular_bar_theoretical_mass", parameters, result
        )

        self.assertTrue(report.passed)

    def test_incorrect_quantity_fails_verification(self):
        parameters = {"length_m": 5.0, "width_m": 0.3, "depth_m": 0.2}
        result = rectangular_concrete_volume(**parameters)
        incorrect = replace(result, quantity=result.quantity * 1.1)

        report = verify_civil_quantity(
            "rectangular_prism", parameters, incorrect
        )

        self.assertFalse(report.passed)
        self.assertIn("quantity", report.failed_checks)

    def test_incorrect_unit_fails_verification(self):
        parameters = {"length_m": 5.0, "width_m": 0.3, "depth_m": 0.2}
        result = rectangular_concrete_volume(**parameters)
        incorrect = replace(result, unit="kg")

        report = verify_civil_quantity(
            "rectangular_prism", parameters, incorrect
        )

        self.assertFalse(report.passed)
        self.assertIn("unit", report.failed_checks)

    def test_incorrect_method_fails_verification(self):
        parameters = {"length_m": 5.0, "width_m": 0.3, "depth_m": 0.2}
        result = rectangular_concrete_volume(**parameters)
        incorrect = replace(result, method="rectangular_excavation")

        report = verify_civil_quantity(
            "rectangular_prism", parameters, incorrect
        )

        self.assertFalse(report.passed)
        self.assertIn("method", report.failed_checks)

    def test_missing_parameter_is_rejected(self):
        with self.assertRaises(ValueError):
            verify_civil_quantity(
                "rectangular_prism",
                {"length_m": 5.0, "width_m": 0.3},
                rectangular_concrete_volume(5.0, 0.3, 0.2),
            )

    def test_unknown_parameter_is_rejected(self):
        with self.assertRaises(ValueError):
            verify_civil_quantity(
                "rectangular_prism",
                {
                    "length_m": 5.0,
                    "width_m": 0.3,
                    "depth_m": 0.2,
                    "waste_factor": 0.1,
                },
                rectangular_concrete_volume(5.0, 0.3, 0.2),
            )

    def test_non_string_method_is_rejected(self):
        from agent.verification.civil_checks import verify_civil_quantity

        with self.assertRaises(TypeError):
            verify_civil_quantity(
                method=[],
                parameters={},
                result=None,
            )

    def test_caller_cannot_override_verification_tolerance(self):
        parameters = {"length_m": 5.0, "width_m": 0.3, "depth_m": 0.2}
        result = rectangular_concrete_volume(**parameters)

        with self.assertRaises(TypeError):
            verify_civil_quantity(
                "rectangular_prism",
                parameters,
                result,
                tolerance=0.01,
            )

    def test_small_quantity_corruption_fails_verification(self):
        parameters = {"length_m": 5.0, "width_m": 0.3, "depth_m": 0.2}
        result = rectangular_concrete_volume(**parameters)
        corrupted = replace(result, quantity=result.quantity * 1.005)

        report = verify_civil_quantity(
            "rectangular_prism", parameters, corrupted
        )

        self.assertFalse(report.passed)
        self.assertIn("quantity", report.failed_checks)

    def test_non_finite_parameter_is_rejected(self):
        parameters = {
            "length_m": float("inf"),
            "width_m": 0.3,
            "depth_m": 0.2,
        }

        with self.assertRaises(ValueError):
            verify_civil_quantity(
                "rectangular_prism",
                parameters,
                rectangular_concrete_volume(5.0, 0.3, 0.2),
            )

    def test_report_is_json_serializable(self):
        parameters = {"length_m": 5.0, "width_m": 0.3, "depth_m": 0.2}
        result = rectangular_concrete_volume(**parameters)
        report = verify_civil_quantity(
            "rectangular_prism", parameters, result
        )

        encoded = json.dumps(asdict(report), allow_nan=False)
        self.assertTrue(encoded)


if __name__ == "__main__":
    unittest.main()
