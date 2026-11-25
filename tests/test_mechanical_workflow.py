"""Tests for the validated mechanical calculation workflow."""

import unittest
from unittest.mock import patch

from agent.engineering.mechanical_workflow import (
    calculate_mechanical_quantity,
)
from agent.verification.mechanical_checks import (
    MechanicalVerificationReport,
)


class MechanicalWorkflowTests(unittest.TestCase):

    def test_all_six_methods_pass(self):
        cases = (
            (
                "newtons_second_law",
                {"mass_kg": 10, "acceleration_m_s2": 2},
            ),
            (
                "work_done",
                {"force_n": 100, "displacement_m": 5},
            ),
            (
                "kinetic_energy",
                {"mass_kg": 10, "velocity_m_s": 4},
            ),
            (
                "gravitational_potential_energy",
                {
                    "mass_kg": 10,
                    "height_m": 5,
                    "gravity_m_s2": 9.80665,
                },
            ),
            (
                "rotational_torque",
                {"force_n": 100, "moment_arm_m": 0.5},
            ),
            (
                "rotational_power",
                {"torque_nm": 50, "angular_velocity_rad_s": 100},
            ),
        )

        for method, parameters in cases:
            with self.subTest(method=method):
                report = calculate_mechanical_quantity(
                    method, parameters
                )
                self.assertEqual(report.status, "PASS", report.error)
                self.assertTrue(report.passed)
                self.assertTrue(report.validation.valid)
                self.assertIsNotNone(report.result)
                self.assertIsNotNone(report.verification)
                self.assertTrue(report.verification.passed)

    def test_default_gravity_is_accepted_and_verified(self):
        report = calculate_mechanical_quantity(
            "gravitational_potential_energy",
            {"mass_kg": 10, "height_m": 5},
        )

        self.assertEqual(report.status, "PASS", report.error)
        self.assertAlmostEqual(
            report.result.quantities["potential_energy_j"],
            10 * 9.80665 * 5,
        )

    def test_zero_work_is_valid(self):
        report = calculate_mechanical_quantity(
            "work_done",
            {"force_n": 0, "displacement_m": 5},
        )
        self.assertEqual(report.status, "PASS", report.error)

    def test_zero_torque_is_valid(self):
        report = calculate_mechanical_quantity(
            "rotational_torque",
            {"force_n": 0, "moment_arm_m": 2},
        )
        self.assertEqual(report.status, "PASS", report.error)

    def test_zero_rotational_power_is_valid(self):
        report = calculate_mechanical_quantity(
            "rotational_power",
            {"torque_nm": 10, "angular_velocity_rad_s": 0},
        )
        self.assertEqual(report.status, "PASS", report.error)

    def test_unsupported_method_rejected(self):
        report = calculate_mechanical_quantity(
            "unsupported_method", {}
        )
        self.assertEqual(report.status, "REJECTED")
        self.assertFalse(report.passed)

    def test_non_dictionary_parameters_rejected(self):
        report = calculate_mechanical_quantity(
            "newtons_second_law", []
        )
        self.assertEqual(report.status, "REJECTED")

    def test_missing_parameter_rejected(self):
        report = calculate_mechanical_quantity(
            "newtons_second_law",
            {"mass_kg": 10},
        )
        self.assertEqual(report.status, "REJECTED")

    def test_unknown_parameter_rejected(self):
        report = calculate_mechanical_quantity(
            "newtons_second_law",
            {
                "mass_kg": 10,
                "acceleration_m_s2": 2,
                "unknown": 1,
            },
        )
        self.assertEqual(report.status, "REJECTED")

    def test_zero_mass_rejected(self):
        report = calculate_mechanical_quantity(
            "newtons_second_law",
            {"mass_kg": 0, "acceleration_m_s2": 2},
        )
        self.assertEqual(report.status, "REJECTED")

    def test_negative_height_rejected(self):
        report = calculate_mechanical_quantity(
            "gravitational_potential_energy",
            {"mass_kg": 10, "height_m": -1},
        )
        self.assertEqual(report.status, "REJECTED")

    def test_zero_gravity_rejected(self):
        report = calculate_mechanical_quantity(
            "gravitational_potential_energy",
            {
                "mass_kg": 10,
                "height_m": 5,
                "gravity_m_s2": 0,
            },
        )
        self.assertEqual(report.status, "REJECTED")

    def test_invalid_tolerance_rejected(self):
        for tolerance in (0, -1, 0.02, float("inf"), True):
            with self.subTest(tolerance=tolerance):
                report = calculate_mechanical_quantity(
                    "newtons_second_law",
                    {"mass_kg": 10, "acceleration_m_s2": 2},
                    tolerance=tolerance,
                )
                self.assertEqual(report.status, "REJECTED")

    def test_independent_verification_failure_blocks_pass(self):
        failed_verification = MechanicalVerificationReport(
            passed=False,
            checks=(),
        )

        with patch(
            "agent.engineering.mechanical_workflow."
            "verify_mechanical_calculation",
            return_value=failed_verification,
        ):
            report = calculate_mechanical_quantity(
                "newtons_second_law",
                {"mass_kg": 10, "acceleration_m_s2": 2},
            )

        self.assertEqual(report.status, "FAILED")
        self.assertFalse(report.passed)
        self.assertIsNotNone(report.error)

    def test_verification_exception_blocks_pass(self):
        with patch(
            "agent.engineering.mechanical_workflow."
            "verify_mechanical_calculation",
            side_effect=ValueError("simulated verifier failure"),
        ):
            report = calculate_mechanical_quantity(
                "newtons_second_law",
                {"mass_kg": 10, "acceleration_m_s2": 2},
            )

        self.assertEqual(report.status, "FAILED")
        self.assertFalse(report.passed)
        self.assertIn("Verification error", report.error)


if __name__ == "__main__":
    unittest.main()
