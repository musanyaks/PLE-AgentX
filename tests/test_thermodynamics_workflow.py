
"""Tests for the validated thermodynamics workflow."""

import json
import unittest
from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import patch

from agent.engineering.thermodynamics_workflow import (
    THERMODYNAMICS_CALCULATORS,
    calculate_thermodynamics_quantity,
)


VALID_CASES = {
    "sensible_heat": {
        "mass_kg": 2.0,
        "specific_heat_capacity_j_kg_k": 4184.0,
        "initial_temperature_k": 290.0,
        "final_temperature_k": 300.0,
    },
    "latent_heat": {
        "mass_kg": 2.0,
        "latent_heat_j_kg": 334000.0,
        "direction": "absorbed",
    },
    "conduction": {
        "hot_temperature_k": 350.0,
        "cold_temperature_k": 300.0,
        "conductivity_w_m_k": 0.6,
        "area_m2": 2.0,
        "thickness_m": 0.1,
    },
    "convection": {
        "surface_temperature_k": 320.0,
        "fluid_temperature_k": 300.0,
        "convection_coefficient_w_m2_k": 10.0,
        "area_m2": 2.0,
    },
    "thermal_resistance": {
        "hot_temperature_k": 350.0,
        "cold_temperature_k": 300.0,
        "resistances_k_w": [0.2, 0.3],
    },
    "first_law_energy_balance": {
        "heat_added_j": 1000.0,
        "work_done_by_system_j": 300.0,
    },
}


class ThermodynamicsWorkflowTests(unittest.TestCase):


    def test_zero_kelvin_is_accepted_across_all_temperature_methods(self):
        cases = {
            "sensible_heat": {
                "mass_kg": 2.0,
                "specific_heat_capacity_j_kg_k": 4184.0,
                "initial_temperature_k": 0.0,
                "final_temperature_k": 300.0,
            },
            "conduction": {
                "hot_temperature_k": 320.0,
                "cold_temperature_k": 0.0,
                "conductivity_w_m_k": 0.5,
                "area_m2": 10.0,
                "thickness_m": 0.2,
            },
            "convection": {
                "surface_temperature_k": 0.0,
                "fluid_temperature_k": 300.0,
                "convection_coefficient_w_m2_k": 10.0,
                "area_m2": 2.0,
            },
            "thermal_resistance": {
                "hot_temperature_k": 350.0,
                "cold_temperature_k": 0.0,
                "resistances_k_w": [0.2, 0.3],
            },
        }

        for method, parameters in cases.items():
            with self.subTest(method=method):
                report = calculate_thermodynamics_quantity(
                    method,
                    parameters,
                )

                self.assertEqual(report.status, "PASS")
                self.assertTrue(report.validation.valid)
                self.assertIsNotNone(report.result)
                self.assertIsNotNone(report.verification)
                self.assertTrue(report.verification.passed)

    def test_negative_absolute_temperature_is_rejected_across_methods(self):
        cases = {
            "sensible_heat": {
                "mass_kg": 2.0,
                "specific_heat_capacity_j_kg_k": 4184.0,
                "initial_temperature_k": -1.0,
                "final_temperature_k": 300.0,
            },
            "conduction": {
                "hot_temperature_k": 320.0,
                "cold_temperature_k": -1.0,
                "conductivity_w_m_k": 0.5,
                "area_m2": 10.0,
                "thickness_m": 0.2,
            },
            "convection": {
                "surface_temperature_k": -1.0,
                "fluid_temperature_k": 300.0,
                "convection_coefficient_w_m2_k": 10.0,
                "area_m2": 2.0,
            },
            "thermal_resistance": {
                "hot_temperature_k": 350.0,
                "cold_temperature_k": -1.0,
                "resistances_k_w": [0.2, 0.3],
            },
        }

        for method, parameters in cases.items():
            with self.subTest(method=method):
                report = calculate_thermodynamics_quantity(
                    method,
                    parameters,
                )

                self.assertEqual(report.status, "REJECTED")
                self.assertFalse(report.passed)
                self.assertIsNone(report.result)

    def test_all_six_methods_pass_independent_verification(self):
        for method, parameters in VALID_CASES.items():
            with self.subTest(method=method):
                report = calculate_thermodynamics_quantity(
                    method,
                    parameters,
                )

                self.assertEqual(report.status, "PASS")
                self.assertTrue(report.passed)
                self.assertTrue(report.validation.valid)
                self.assertIsNotNone(report.result)
                self.assertIsNotNone(report.verification)
                self.assertTrue(report.verification.passed)

    def test_all_six_methods_are_registered(self):
        self.assertEqual(set(THERMODYNAMICS_CALCULATORS), set(VALID_CASES))

    def test_unsupported_method_is_rejected(self):
        report = calculate_thermodynamics_quantity(
            "unsupported_method",
            {},
        )

        self.assertEqual(report.status, "REJECTED")
        self.assertFalse(report.passed)

    def test_non_string_method_is_rejected(self):
        report = calculate_thermodynamics_quantity(
            None,
            {},
        )

        self.assertEqual(report.status, "REJECTED")

    def test_non_dictionary_parameters_are_rejected(self):
        for parameters in (None, [], "invalid", 10):
            with self.subTest(parameters=parameters):
                report = calculate_thermodynamics_quantity(
                    "sensible_heat",
                    parameters,
                )
                self.assertEqual(report.status, "REJECTED")

    def test_missing_parameter_is_rejected(self):
        parameters = dict(VALID_CASES["sensible_heat"])
        parameters.pop("mass_kg")

        report = calculate_thermodynamics_quantity(
            "sensible_heat",
            parameters,
        )

        self.assertEqual(report.status, "REJECTED")

    def test_unknown_parameter_is_rejected(self):
        parameters = dict(VALID_CASES["sensible_heat"])
        parameters["unexpected_parameter"] = 10

        report = calculate_thermodynamics_quantity(
            "sensible_heat",
            parameters,
        )

        self.assertEqual(report.status, "REJECTED")

    def test_null_required_parameter_is_rejected(self):
        parameters = dict(VALID_CASES["sensible_heat"])
        parameters["mass_kg"] = None

        report = calculate_thermodynamics_quantity(
            "sensible_heat",
            parameters,
        )

        self.assertEqual(report.status, "REJECTED")

    def test_boolean_numeric_parameter_is_rejected(self):
        parameters = dict(VALID_CASES["sensible_heat"])
        parameters["mass_kg"] = True

        report = calculate_thermodynamics_quantity(
            "sensible_heat",
            parameters,
        )

        self.assertEqual(report.status, "REJECTED")

    def test_non_finite_numeric_parameter_is_rejected(self):
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                parameters = dict(VALID_CASES["sensible_heat"])
                parameters["mass_kg"] = value

                report = calculate_thermodynamics_quantity(
                    "sensible_heat",
                    parameters,
                )

                self.assertEqual(report.status, "REJECTED")

    def test_strictly_positive_parameters_reject_zero(self):
        cases = (
            ("sensible_heat", "mass_kg"),
            ("latent_heat", "latent_heat_j_kg"),
            ("conduction", "thickness_m"),
            ("convection", "area_m2"),
        )

        for method, parameter in cases:
            with self.subTest(method=method, parameter=parameter):
                parameters = dict(VALID_CASES[method])
                parameters[parameter] = 0.0

                report = calculate_thermodynamics_quantity(
                    method,
                    parameters,
                )

                self.assertEqual(report.status, "REJECTED")

    def test_negative_positive_only_parameter_is_rejected(self):
        parameters = dict(VALID_CASES["conduction"])
        parameters["conductivity_w_m_k"] = -0.5

        report = calculate_thermodynamics_quantity(
            "conduction",
            parameters,
        )

        self.assertEqual(report.status, "REJECTED")

    def test_invalid_latent_heat_direction_is_rejected(self):
        parameters = dict(VALID_CASES["latent_heat"])
        parameters["direction"] = "generated"

        report = calculate_thermodynamics_quantity(
            "latent_heat",
            parameters,
        )

        self.assertEqual(report.status, "REJECTED")

    def test_conduction_requires_hot_temperature_above_cold(self):
        parameters = dict(VALID_CASES["conduction"])
        parameters["hot_temperature_k"] = 300.0
        parameters["cold_temperature_k"] = 300.0

        report = calculate_thermodynamics_quantity(
            "conduction",
            parameters,
        )

        self.assertEqual(report.status, "REJECTED")

    def test_thermal_resistance_requires_hot_above_cold(self):
        parameters = dict(VALID_CASES["thermal_resistance"])
        parameters["hot_temperature_k"] = 290.0
        parameters["cold_temperature_k"] = 300.0

        report = calculate_thermodynamics_quantity(
            "thermal_resistance",
            parameters,
        )

        self.assertEqual(report.status, "REJECTED")

    def test_empty_thermal_resistance_list_is_rejected(self):
        parameters = dict(VALID_CASES["thermal_resistance"])
        parameters["resistances_k_w"] = []

        report = calculate_thermodynamics_quantity(
            "thermal_resistance",
            parameters,
        )

        self.assertEqual(report.status, "REJECTED")

    def test_non_list_thermal_resistances_are_rejected(self):
        for value in ((0.2, 0.3), None, "0.2,0.3"):
            with self.subTest(value=value):
                parameters = dict(VALID_CASES["thermal_resistance"])
                parameters["resistances_k_w"] = value

                report = calculate_thermodynamics_quantity(
                    "thermal_resistance",
                    parameters,
                )

                self.assertEqual(report.status, "REJECTED")

    def test_invalid_thermal_resistance_elements_are_rejected(self):
        invalid_values = (
            0.0,
            -0.2,
            True,
            float("nan"),
            float("inf"),
            float("-inf"),
        )

        for value in invalid_values:
            with self.subTest(value=value):
                parameters = dict(VALID_CASES["thermal_resistance"])
                parameters["resistances_k_w"] = [0.2, value]

                report = calculate_thermodynamics_quantity(
                    "thermal_resistance",
                    parameters,
                )

                self.assertEqual(report.status, "REJECTED")

    def test_first_law_accepts_signed_heat_and_work(self):
        parameters = {
            "heat_added_j": -500.0,
            "work_done_by_system_j": -200.0,
        }

        report = calculate_thermodynamics_quantity(
            "first_law_energy_balance",
            parameters,
        )

        self.assertEqual(report.status, "PASS")

    def test_invalid_tolerances_are_rejected(self):
        invalid_tolerances = (
            True,
            "0.001",
            float("nan"),
            float("inf"),
            0,
            -1,
            0.0101,
        )

        for tolerance in invalid_tolerances:
            with self.subTest(tolerance=tolerance):
                report = calculate_thermodynamics_quantity(
                    "sensible_heat",
                    VALID_CASES["sensible_heat"],
                    tolerance=tolerance,
                )

                self.assertEqual(report.status, "REJECTED")

    def test_rejected_input_never_calls_calculator(self):
        parameters = dict(VALID_CASES["sensible_heat"])
        parameters["mass_kg"] = -1.0

        with patch.dict(
            THERMODYNAMICS_CALCULATORS,
            {"sensible_heat": unittest.mock.Mock()},
        ) as calculators:
            report = calculate_thermodynamics_quantity(
                "sensible_heat",
                parameters,
            )

            self.assertEqual(report.status, "REJECTED")
            calculators["sensible_heat"].assert_not_called()

    def test_independent_verification_failure_blocks_pass(self):
        failed_verification = SimpleNamespace(
            passed=False,
            checks=[
                SimpleNamespace(name="independent_energy_check", passed=False)
            ],
            error="Independent calculation did not match.",
        )

        with patch(
            "agent.engineering.thermodynamics_workflow.verify_thermodynamics_result",
            return_value=failed_verification,
        ):
            report = calculate_thermodynamics_quantity(
                "sensible_heat",
                VALID_CASES["sensible_heat"],
            )

        self.assertEqual(report.status, "FAILED")
        self.assertFalse(report.passed)
        self.assertIsNotNone(report.result)
        self.assertFalse(report.verification.passed)
        self.assertIn("Independent", report.error)

    def test_verification_exception_blocks_pass(self):
        with patch(
            "agent.engineering.thermodynamics_workflow.verify_thermodynamics_result",
            side_effect=ValueError("Verifier unavailable"),
        ):
            report = calculate_thermodynamics_quantity(
                "sensible_heat",
                VALID_CASES["sensible_heat"],
            )

        self.assertEqual(report.status, "FAILED")
        self.assertFalse(report.passed)
        self.assertIn("Verification error", report.error)

    def test_overflowing_calculation_returns_failed_status(self):
        parameters = {
            "mass_kg": 1e308,
            "specific_heat_capacity_j_kg_k": 1e308,
            "initial_temperature_k": 0.0,
            "final_temperature_k": 1.0,
        }

        report = calculate_thermodynamics_quantity(
            "sensible_heat",
            parameters,
        )

        self.assertEqual(report.status, "FAILED")
        self.assertFalse(report.passed)
        self.assertIsNone(report.verification)
        self.assertIn("Calculation error", report.error)

    def test_calculation_exception_returns_failed_status(self):
        with patch.dict(
            THERMODYNAMICS_CALCULATORS,
            {
                "sensible_heat": unittest.mock.Mock(
                    side_effect=ValueError("Calculation failed")
                )
            },
        ):
            report = calculate_thermodynamics_quantity(
                "sensible_heat",
                VALID_CASES["sensible_heat"],
            )

        self.assertEqual(report.status, "FAILED")
        self.assertFalse(report.passed)
        self.assertIn("Calculation error", report.error)

    def test_successful_report_is_json_serializable(self):
        report = calculate_thermodynamics_quantity(
            "sensible_heat",
            VALID_CASES["sensible_heat"],
        )

        serialized = json.dumps(
            asdict(report),
            allow_nan=False,
        )

        self.assertIsInstance(serialized, str)
        self.assertIn('"status": "PASS"', serialized)


if __name__ == "__main__":
    unittest.main()
