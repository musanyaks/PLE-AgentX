"""Tests for independent thermodynamics verification."""

import json
import unittest
from dataclasses import asdict, replace

from agent.engineering.thermodynamics import (
    calculate_conduction,
    calculate_convection,
    calculate_first_law_energy_balance,
    calculate_latent_heat,
    calculate_sensible_heat,
    calculate_thermal_resistance,
)
from agent.verification.thermodynamics_checks import (
    verify_thermodynamics_result,
)


CASES = {
    "sensible_heat": (
        {
            "mass_kg": 2,
            "specific_heat_capacity_j_kg_k": 4184,
            "initial_temperature_k": 290,
            "final_temperature_k": 300,
        },
        calculate_sensible_heat,
    ),
    "latent_heat": (
        {
            "mass_kg": 2,
            "latent_heat_j_kg": 334000,
            "direction": "absorbed",
        },
        calculate_latent_heat,
    ),
    "conduction": (
        {
            "hot_temperature_k": 320,
            "cold_temperature_k": 300,
            "conductivity_w_m_k": 0.5,
            "area_m2": 10,
            "thickness_m": 0.2,
        },
        calculate_conduction,
    ),
    "convection": (
        {
            "surface_temperature_k": 320,
            "fluid_temperature_k": 300,
            "convection_coefficient_w_m2_k": 10,
            "area_m2": 2,
        },
        calculate_convection,
    ),
    "thermal_resistance": (
        {
            "hot_temperature_k": 350,
            "cold_temperature_k": 300,
            "resistances_k_w": [0.2, 0.3],
        },
        calculate_thermal_resistance,
    ),
    "first_law_energy_balance": (
        {
            "heat_added_j": 1000,
            "work_done_by_system_j": 300,
        },
        calculate_first_law_energy_balance,
    ),
}


def build_result(method):
    parameters, calculator = CASES[method]
    return parameters, calculator(**parameters)


class ThermodynamicsVerificationTests(unittest.TestCase):

    def test_all_six_methods_pass_independent_verification(self):
        for method in CASES:
            with self.subTest(method=method):
                parameters, result = build_result(method)

                report = verify_thermodynamics_result(
                    method,
                    parameters,
                    result,
                )

                self.assertTrue(report.passed, report.error)
                self.assertIsNone(report.error)
                self.assertTrue(report.checks)
                self.assertTrue(
                    all(check.passed for check in report.checks)
                )

    def test_every_reported_quantity_is_independently_checked(self):
        for method in CASES:
            with self.subTest(method=method):
                parameters, result = build_result(method)

                report = verify_thermodynamics_result(
                    method,
                    parameters,
                    result,
                )

                checked_names = {
                    check.name
                    for check in report.checks
                }

                self.assertEqual(
                    checked_names - {"units", "assumptions"},
                    set(result.quantities),
                )

    def test_every_reported_quantity_is_checked_for_tampering(self):
        for method in CASES:
            parameters, result = build_result(method)

            for name, value in result.quantities.items():
                with self.subTest(method=method, quantity=name):
                    altered = dict(result.quantities)
                    altered[name] = value + max(abs(value) * 0.1, 1.0)

                    tampered = replace(
                        result,
                        quantities=altered,
                    )

                    report = verify_thermodynamics_result(
                        method,
                        parameters,
                        tampered,
                    )

                    self.assertFalse(report.passed)
                    self.assertIn(
                        name,
                        {
                            check.name
                            for check in report.checks
                            if not check.passed
                        },
                    )

    def test_wrong_units_are_rejected(self):
        parameters, result = build_result("sensible_heat")
        units = dict(result.units)
        units["heat_transfer_j"] = "kJ"

        tampered = replace(result, units=units)
        report = verify_thermodynamics_result(
            "sensible_heat",
            parameters,
            tampered,
        )

        self.assertFalse(report.passed)
        self.assertIn(
            "units",
            [check.name for check in report.checks if not check.passed],
        )

    def test_missing_quantity_is_rejected(self):
        parameters, result = build_result("convection")
        quantities = dict(result.quantities)
        quantities.pop("heat_flux_w_m2")

        report = verify_thermodynamics_result(
            "convection",
            parameters,
            replace(result, quantities=quantities),
        )

        self.assertFalse(report.passed)
        self.assertIn("quantity keys", report.error)

    def test_extra_quantity_is_rejected(self):
        parameters, result = build_result("convection")
        quantities = dict(result.quantities)
        quantities["invented_quantity"] = 123.0

        report = verify_thermodynamics_result(
            "convection",
            parameters,
            replace(result, quantities=quantities),
        )

        self.assertFalse(report.passed)
        self.assertIn("quantity keys", report.error)

    def test_wrong_assumptions_are_rejected(self):
        parameters, result = build_result("conduction")
        assumptions = result.assumptions + ("Unverified assumption.",)

        report = verify_thermodynamics_result(
            "conduction",
            parameters,
            replace(result, assumptions=assumptions),
        )

        self.assertFalse(report.passed)
        self.assertIn(
            "assumptions",
            [check.name for check in report.checks if not check.passed],
        )

    def test_wrong_result_method_is_rejected(self):
        parameters, result = build_result("sensible_heat")

        report = verify_thermodynamics_result(
            "sensible_heat",
            parameters,
            replace(result, method="convection"),
        )

        self.assertFalse(report.passed)
        self.assertIn("does not match", report.error)

    def test_unsupported_method_is_rejected(self):
        parameters, result = build_result("sensible_heat")
        unsupported = replace(result, method="unsupported")

        report = verify_thermodynamics_result(
            "unsupported",
            parameters,
            unsupported,
        )

        self.assertFalse(report.passed)
        self.assertIn("Unsupported", report.error)

    def test_missing_parameter_is_rejected(self):
        parameters, result = build_result("sensible_heat")
        parameters = dict(parameters)
        parameters.pop("mass_kg")

        report = verify_thermodynamics_result(
            "sensible_heat",
            parameters,
            result,
        )

        self.assertFalse(report.passed)
        self.assertIn("parameters", report.error)

    def test_extra_parameter_is_rejected(self):
        parameters, result = build_result("first_law_energy_balance")
        parameters = dict(parameters)
        parameters["unexpected"] = 10

        report = verify_thermodynamics_result(
            "first_law_energy_balance",
            parameters,
            result,
        )

        self.assertFalse(report.passed)
        self.assertIn("parameters", report.error)

    def test_caller_cannot_override_verification_tolerance(self):
        parameters, result = build_result("convection")

        with self.assertRaises(TypeError):
            verify_thermodynamics_result(
                "convection",
                parameters,
                result,
                tolerance=0.01,
            )

    def test_half_percent_tampering_is_rejected(self):
        parameters, result = build_result("sensible_heat")
        quantities = dict(result.quantities)
        quantities["heat_transfer_j"] *= 1.005
        tampered = replace(result, quantities=quantities)

        report = verify_thermodynamics_result(
            "sensible_heat",
            parameters,
            tampered,
        )

        self.assertFalse(report.passed)
        self.assertIn(
            "heat_transfer_j",
            [check.name for check in report.checks if not check.passed],
        )

    def test_non_dictionary_parameters_are_rejected(self):
        _, result = build_result("convection")

        report = verify_thermodynamics_result(
            "convection",
            [],
            result,
        )

        self.assertFalse(report.passed)
        self.assertIn("dictionary", report.error)

    def test_wrong_result_type_is_rejected(self):
        parameters, _ = build_result("convection")

        report = verify_thermodynamics_result(
            "convection",
            parameters,
            {},
        )

        self.assertFalse(report.passed)
        self.assertIn("ThermodynamicsResult", report.error)

    def test_non_dictionary_quantities_are_rejected(self):
        parameters, result = build_result("convection")

        report = verify_thermodynamics_result(
            "convection",
            parameters,
            replace(result, quantities=[]),
        )

        self.assertFalse(report.passed)
        self.assertIn("quantities", report.error)

    def test_non_dictionary_units_are_rejected(self):
        parameters, result = build_result("convection")

        report = verify_thermodynamics_result(
            "convection",
            parameters,
            replace(result, units=[]),
        )

        self.assertFalse(report.passed)
        self.assertIn("units", report.error)

    def test_non_finite_reported_value_is_rejected(self):
        parameters, result = build_result("convection")
        quantities = dict(result.quantities)
        quantities["heat_transfer_rate_w"] = float("nan")

        report = verify_thermodynamics_result(
            "convection",
            parameters,
            replace(result, quantities=quantities),
        )

        self.assertFalse(report.passed)
        self.assertTrue(
            any(
                check.name == "heat_transfer_rate_w" and not check.passed
                for check in report.checks
            )
        )

    def test_boolean_reported_value_is_rejected(self):
        parameters, result = build_result("first_law_energy_balance")
        quantities = dict(result.quantities)
        quantities["change_internal_energy_j"] = True

        report = verify_thermodynamics_result(
            "first_law_energy_balance",
            parameters,
            replace(result, quantities=quantities),
        )

        self.assertFalse(report.passed)

    def test_empty_or_invalid_assumptions_are_rejected(self):
        parameters, result = build_result("latent_heat")

        for assumptions in ((), ("",), (None,)):
            with self.subTest(assumptions=assumptions):
                report = verify_thermodynamics_result(
                    "latent_heat",
                    parameters,
                    replace(result, assumptions=assumptions),
                )

                self.assertFalse(report.passed)

    def test_thermal_resistance_checks_variable_output_keys(self):
        parameters = {
            "hot_temperature_k": 350,
            "cold_temperature_k": 300,
            "resistances_k_w": [0.1, 0.2, 0.3, 0.4],
        }
        result = calculate_thermal_resistance(**parameters)

        report = verify_thermodynamics_result(
            "thermal_resistance",
            parameters,
            result,
        )

        self.assertTrue(report.passed, report.error)

        checked = {
            check.name
            for check in report.checks
        }

        for index in range(1, 5):
            self.assertIn(f"resistance_{index}_k_w", checked)

    def test_thermal_resistance_missing_element_is_rejected(self):
        parameters = {
            "hot_temperature_k": 350,
            "cold_temperature_k": 300,
            "resistances_k_w": [0.1, 0.2, 0.3],
        }
        result = calculate_thermal_resistance(**parameters)
        quantities = dict(result.quantities)
        quantities.pop("resistance_2_k_w")

        report = verify_thermodynamics_result(
            "thermal_resistance",
            parameters,
            replace(result, quantities=quantities),
        )

        self.assertFalse(report.passed)
        self.assertIn("quantity keys", report.error)

    def test_thermal_resistance_tampered_element_is_rejected(self):
        parameters = {
            "hot_temperature_k": 350,
            "cold_temperature_k": 300,
            "resistances_k_w": [0.1, 0.2, 0.3],
        }
        result = calculate_thermal_resistance(**parameters)
        quantities = dict(result.quantities)
        quantities["resistance_2_k_w"] = 99.0

        report = verify_thermodynamics_result(
            "thermal_resistance",
            parameters,
            replace(result, quantities=quantities),
        )

        self.assertFalse(report.passed)

    def test_thermal_resistance_invalid_array_is_rejected(self):
        parameters, result = build_result("thermal_resistance")

        for resistances in ([], (), None, [0.2, True], [0.2, float("nan")]):
            with self.subTest(resistances=resistances):
                altered = dict(parameters)
                altered["resistances_k_w"] = resistances

                report = verify_thermodynamics_result(
                    "thermal_resistance",
                    altered,
                    result,
                )

                self.assertFalse(report.passed)

    def test_latent_heat_direction_is_independently_verified(self):
        parameters = {
            "mass_kg": 2,
            "latent_heat_j_kg": 334000,
            "direction": "released",
        }
        result = calculate_latent_heat(**parameters)

        report = verify_thermodynamics_result(
            "latent_heat",
            parameters,
            result,
        )

        self.assertTrue(report.passed, report.error)
        self.assertLess(result.quantities["heat_transfer_j"], 0)

    def test_signed_first_law_inputs_are_independently_verified(self):
        parameters = {
            "heat_added_j": -100,
            "work_done_by_system_j": -50,
        }
        result = calculate_first_law_energy_balance(**parameters)

        report = verify_thermodynamics_result(
            "first_law_energy_balance",
            parameters,
            result,
        )

        self.assertTrue(report.passed, report.error)

    def test_verification_report_is_json_serializable(self):
        parameters, result = build_result("thermal_resistance")
        report = verify_thermodynamics_result(
            "thermal_resistance",
            parameters,
            result,
        )

        encoded = json.dumps(asdict(report), allow_nan=False)

        self.assertTrue(encoded)
        self.assertTrue(json.loads(encoded)["passed"])
    def test_zero_kelvin_is_accepted_by_independent_verifier(self):
        cases = {
            "sensible_heat": (
                {
                    "mass_kg": 2.0,
                    "specific_heat_capacity_j_kg_k": 4184.0,
                    "initial_temperature_k": 0.0,
                    "final_temperature_k": 300.0,
                },
                calculate_sensible_heat,
            ),
            "conduction": (
                {
                    "hot_temperature_k": 320.0,
                    "cold_temperature_k": 0.0,
                    "conductivity_w_m_k": 0.5,
                    "area_m2": 10.0,
                    "thickness_m": 0.2,
                },
                calculate_conduction,
            ),
            "convection": (
                {
                    "surface_temperature_k": 0.0,
                    "fluid_temperature_k": 300.0,
                    "convection_coefficient_w_m2_k": 10.0,
                    "area_m2": 2.0,
                },
                calculate_convection,
            ),
            "thermal_resistance": (
                {
                    "hot_temperature_k": 350.0,
                    "cold_temperature_k": 0.0,
                    "resistances_k_w": [0.2, 0.3],
                },
                calculate_thermal_resistance,
            ),
        }

        for method, (parameters, calculator) in cases.items():
            with self.subTest(method=method):
                result = calculator(**parameters)

                report = verify_thermodynamics_result(
                    method,
                    parameters,
                    result,
                )

                self.assertTrue(report.passed, report.error)

    def test_negative_absolute_temperature_is_rejected_by_verifier(self):
        cases = {
            "sensible_heat": (
                {
                    "mass_kg": 2.0,
                    "specific_heat_capacity_j_kg_k": 4184.0,
                    "initial_temperature_k": -1.0,
                    "final_temperature_k": 300.0,
                },
                calculate_sensible_heat,
                "initial_temperature_k",
            ),
            "conduction": (
                {
                    "hot_temperature_k": 320.0,
                    "cold_temperature_k": -1.0,
                    "conductivity_w_m_k": 0.5,
                    "area_m2": 10.0,
                    "thickness_m": 0.2,
                },
                calculate_conduction,
                "cold_temperature_k",
            ),
            "convection": (
                {
                    "surface_temperature_k": -1.0,
                    "fluid_temperature_k": 300.0,
                    "convection_coefficient_w_m2_k": 10.0,
                    "area_m2": 2.0,
                },
                calculate_convection,
                "surface_temperature_k",
            ),
            "thermal_resistance": (
                {
                    "hot_temperature_k": 350.0,
                    "cold_temperature_k": -1.0,
                    "resistances_k_w": [0.2, 0.3],
                },
                calculate_thermal_resistance,
                "cold_temperature_k",
            ),
        }

        for method, (parameters, calculator, temperature_key) in cases.items():
            with self.subTest(method=method):
                valid_parameters = dict(parameters)
                valid_parameters[temperature_key] = 0.0

                result = calculator(**valid_parameters)

                report = verify_thermodynamics_result(
                    method,
                    parameters,
                    result,
                )

                self.assertFalse(report.passed)

if __name__ == "__main__":
    unittest.main()