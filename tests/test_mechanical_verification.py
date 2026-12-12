"""Tests for independent mechanical calculation verification."""

import json
import unittest
from dataclasses import asdict, replace

from agent.engineering.mechanical import (
    calculate_gravitational_potential_energy,
    calculate_kinetic_energy,
    calculate_newtons_second_law,
    calculate_rotational_power,
    calculate_rotational_torque,
    calculate_work_done,
)
from agent.verification.mechanical_checks import (
    verify_mechanical_calculation,
)


class MechanicalVerificationTests(unittest.TestCase):

    def setUp(self):
        self.cases = (
            (
                "newtons_second_law",
                {"mass_kg": 10, "acceleration_m_s2": 2},
                calculate_newtons_second_law(10, 2),
            ),
            (
                "work_done",
                {"force_n": 100, "displacement_m": 5},
                calculate_work_done(100, 5),
            ),
            (
                "kinetic_energy",
                {"mass_kg": 10, "velocity_m_s": 4},
                calculate_kinetic_energy(10, 4),
            ),
            (
                "gravitational_potential_energy",
                {
                    "mass_kg": 10,
                    "height_m": 5,
                    "gravity_m_s2": 9.80665,
                },
                calculate_gravitational_potential_energy(10, 5),
            ),
            (
                "rotational_torque",
                {"force_n": 100, "moment_arm_m": 0.5},
                calculate_rotational_torque(100, 0.5),
            ),
            (
                "rotational_power",
                {"torque_nm": 50, "angular_velocity_rad_s": 100},
                calculate_rotational_power(50, 100),
            ),
        )

    def test_all_six_methods_pass_independent_verification(self):
        for method, parameters, result in self.cases:
            with self.subTest(method=method):
                report = verify_mechanical_calculation(
                    method, parameters, result
                )
                self.assertTrue(report.passed, report.failed_checks)

    def test_tampered_quantity_fails_verification(self):
        method, parameters, result = self.cases[0]
        quantities = dict(result.quantities)
        quantities["force_n"] = 999

        tampered = replace(result, quantities=quantities)

        report = verify_mechanical_calculation(
            method, parameters, tampered
        )

        self.assertFalse(report.passed)
        self.assertIn("quantity:force_n", report.failed_checks)

    def test_tampered_unit_fails_verification(self):
        method, parameters, result = self.cases[0]
        units = dict(result.units)
        units["force_n"] = "kN"

        tampered = replace(result, units=units)

        report = verify_mechanical_calculation(
            method, parameters, tampered
        )

        self.assertFalse(report.passed)
        self.assertIn("unit:force_n", report.failed_checks)

    def test_tampered_method_fails_verification(self):
        method, parameters, result = self.cases[0]
        tampered = replace(result, method="work_done")

        report = verify_mechanical_calculation(
            method, parameters, tampered
        )

        self.assertFalse(report.passed)
        self.assertIn("method", report.failed_checks)

    def test_missing_quantity_fails_verification(self):
        method, parameters, result = self.cases[0]
        quantities = dict(result.quantities)
        del quantities["force_n"]

        tampered = replace(result, quantities=quantities)

        report = verify_mechanical_calculation(
            method, parameters, tampered
        )

        self.assertFalse(report.passed)
        self.assertIn("quantity_names", report.failed_checks)

    def test_extra_quantity_fails_verification(self):
        method, parameters, result = self.cases[0]
        quantities = dict(result.quantities)
        quantities["unexpected"] = 10

        tampered = replace(result, quantities=quantities)

        report = verify_mechanical_calculation(
            method, parameters, tampered
        )

        self.assertFalse(report.passed)
        self.assertIn("quantity_names", report.failed_checks)

    def test_empty_assumptions_fail_verification(self):
        method, parameters, result = self.cases[0]
        tampered = replace(result, assumptions=())

        report = verify_mechanical_calculation(
            method, parameters, tampered
        )

        self.assertFalse(report.passed)
        self.assertIn("assumptions", report.failed_checks)

    def test_invalid_parameters_rejected(self):
        method, _, result = self.cases[0]

        with self.assertRaises(ValueError):
            verify_mechanical_calculation(
                method,
                {"mass_kg": -1, "acceleration_m_s2": 2},
                result,
            )

    def test_unknown_method_rejected(self):
        with self.assertRaises(ValueError):
            verify_mechanical_calculation(
                "unknown",
                {},
                self.cases[0][2],
            )

    def test_missing_parameters_rejected(self):
        with self.assertRaises(ValueError):
            verify_mechanical_calculation(
                "newtons_second_law",
                {"mass_kg": 10},
                self.cases[0][2],
            )

    def test_extra_parameters_rejected(self):
        with self.assertRaises(ValueError):
            verify_mechanical_calculation(
                "newtons_second_law",
                {
                    "mass_kg": 10,
                    "acceleration_m_s2": 2,
                    "extra": 1,
                },
                self.cases[0][2],
            )

    def test_non_finite_parameters_rejected(self):
        with self.assertRaises(ValueError):
            verify_mechanical_calculation(
                "newtons_second_law",
                {
                    "mass_kg": float("nan"),
                    "acceleration_m_s2": 2,
                },
                self.cases[0][2],
            )

    def test_caller_cannot_override_verification_tolerance(self):
        with self.assertRaises(TypeError):
            verify_mechanical_calculation(
                self.cases[0][0],
                self.cases[0][1],
                self.cases[0][2],
                tolerance=0.01,
            )

    def test_small_quantity_corruption_fails_verification(self):
        method, parameters, result = self.cases[0]
        quantities = dict(result.quantities)
        quantities["force_n"] *= 1.005
        tampered = replace(result, quantities=quantities)

        report = verify_mechanical_calculation(
            method, parameters, tampered
        )

        self.assertFalse(report.passed)
        self.assertIn("quantity:force_n", report.failed_checks)

    def test_wrong_result_type_rejected(self):
        with self.assertRaises(TypeError):
            verify_mechanical_calculation(
                "newtons_second_law",
                self.cases[0][1],
                {},
            )

    def test_verification_report_is_json_serializable(self):
        for method, parameters, result in self.cases:
            with self.subTest(method=method):
                report = verify_mechanical_calculation(
                    method, parameters, result
                )
                encoded = json.dumps(asdict(report), allow_nan=False)
                self.assertTrue(encoded)

    def test_malformed_mixed_type_quantity_keys_fail_safely(self):
        method, parameters, result = self.cases[0]
        quantities = dict(result.quantities)
        quantities[1] = 2

        tampered = replace(result, quantities=quantities)

        report = verify_mechanical_calculation(
            method, parameters, tampered
        )

        self.assertFalse(report.passed)
        self.assertIn("quantity_names", report.failed_checks)

    def test_malformed_quantity_mapping_rejected(self):
        method, parameters, result = self.cases[0]
        tampered = replace(result, quantities=None)

        with self.assertRaises(TypeError):
            verify_mechanical_calculation(
                method, parameters, tampered
            )


if __name__ == "__main__":
    unittest.main()
