"""Tests for combined Darcy-Weisbach and minor pipe-system head loss."""

import math
import unittest
from dataclasses import replace

import serve
import agent.engineering.fluid_mechanics as fluid_mechanics

from agent.engineering.fluid_mechanics import FluidResult
from agent.engineering.fluid_workflow import calculate_fluid_quantity
from agent.verification.fluid_checks import verify_fluid_result


METHOD = "combined_pipe_head_loss"

PARAMETERS = {
    "darcy_friction_factor": 0.02,
    "pipe_length_m": 10.0,
    "pipe_diameter_m": 0.1,
    "velocity_m_s": 2.0,
    "loss_coefficients": [0.5, 1.0],
    "density_kg_m3": 1000.0,
    "gravity_m_s2": 9.80665,
}


def expected_quantities(parameters):
    """Independent expected values used to construct verifier test data."""
    f = parameters["darcy_friction_factor"]
    length = parameters["pipe_length_m"]
    diameter = parameters["pipe_diameter_m"]
    velocity = parameters["velocity_m_s"]
    coefficients = parameters["loss_coefficients"]
    density = parameters["density_kg_m3"]
    gravity = parameters["gravity_m_s2"]

    major_coefficient = f * length / diameter
    minor_coefficient = math.fsum(coefficients)
    total_coefficient = major_coefficient + minor_coefficient

    dynamic_head = velocity**2 / (2.0 * gravity)
    major_head = major_coefficient * dynamic_head
    minor_head = minor_coefficient * dynamic_head
    total_head = total_coefficient * dynamic_head

    return {
        "darcy_friction_factor": f,
        "pipe_length_m": length,
        "pipe_diameter_m": diameter,
        "velocity_m_s": velocity,
        "density_kg_m3": density,
        "gravity_m_s2": gravity,
        "major_loss_coefficient": major_coefficient,
        "minor_loss_coefficient": minor_coefficient,
        "total_loss_coefficient": total_coefficient,
        "major_head_loss_m": major_head,
        "minor_head_loss_m": minor_head,
        "total_head_loss_m": total_head,
        "pressure_drop_pa": density * total_coefficient * velocity**2 / 2.0,
    }


def expected_units():
    return {
        "darcy_friction_factor": "dimensionless",
        "pipe_length_m": "m",
        "pipe_diameter_m": "m",
        "velocity_m_s": "m/s",
        "density_kg_m3": "kg/m^3",
        "gravity_m_s2": "m/s^2",
        "major_loss_coefficient": "dimensionless",
        "minor_loss_coefficient": "dimensionless",
        "total_loss_coefficient": "dimensionless",
        "major_head_loss_m": "m",
        "minor_head_loss_m": "m",
        "total_head_loss_m": "m",
        "pressure_drop_pa": "Pa",
    }


def valid_result(parameters=None):
    """Build a valid result without calling the production calculator."""
    parameters = dict(PARAMETERS if parameters is None else parameters)
    return FluidResult(
        method=METHOD,
        quantities=expected_quantities(parameters),
        units=expected_units(),
        assumptions=(
            "Steady incompressible flow is assumed.",
            "The supplied Darcy friction factor and local loss coefficients are constant.",
            "All local loss coefficients use the same reference mean velocity.",
            "Density and gravitational acceleration are constant.",
            "Elevation changes and pump or turbine effects are excluded.",
        ),
    )


class CombinedPipeHeadLossCalculatorTests(unittest.TestCase):

    def calculate(self, **overrides):
        parameters = dict(PARAMETERS)
        parameters.update(overrides)
        calculator = getattr(
            fluid_mechanics,
            "calculate_combined_pipe_head_loss",
        )
        return calculator(**parameters)

    def test_combines_major_and_multiple_minor_losses(self):
        result = self.calculate()

        self.assertEqual(result.method, METHOD)

        expected = expected_quantities(PARAMETERS)
        for name, value in expected.items():
            with self.subTest(quantity=name):
                self.assertAlmostEqual(
                    result.quantities[name],
                    value,
                    places=12,
                )

        self.assertEqual(result.units, expected_units())

    def test_empty_loss_list_represents_major_loss_only(self):
        result = self.calculate(loss_coefficients=[])

        self.assertEqual(result.quantities["minor_loss_coefficient"], 0.0)
        self.assertEqual(result.quantities["minor_head_loss_m"], 0.0)
        self.assertGreater(result.quantities["major_head_loss_m"], 0.0)
        self.assertAlmostEqual(
            result.quantities["total_head_loss_m"],
            result.quantities["major_head_loss_m"],
        )

    def test_zero_velocity_produces_zero_head_and_pressure_losses(self):
        result = self.calculate(velocity_m_s=0.0)

        for name in (
            "major_head_loss_m",
            "minor_head_loss_m",
            "total_head_loss_m",
            "pressure_drop_pa",
        ):
            self.assertEqual(result.quantities[name], 0.0)

    def test_custom_gravity_is_used(self):
        result = self.calculate(gravity_m_s2=1.62)

        expected = expected_quantities({
            **PARAMETERS,
            "gravity_m_s2": 1.62,
        })
        self.assertAlmostEqual(
            result.quantities["total_head_loss_m"],
            expected["total_head_loss_m"],
        )

    def test_extreme_finite_inputs_use_log_domain_pressure_fallback(self):
        result = self.calculate(
            darcy_friction_factor=1e-200,
            pipe_length_m=1.0,
            pipe_diameter_m=1.0,
            velocity_m_s=1e200,
            loss_coefficients=[],
            density_kg_m3=1e-200,
        )

        pressure_drop = result.quantities["pressure_drop_pa"]
        self.assertTrue(math.isfinite(pressure_drop))
        self.assertAlmostEqual(pressure_drop, 0.5, places=12)

    def test_invalid_loss_coefficient_lists_are_rejected(self):
        invalid_values = (
            None,
            1.0,
            (),
            "0.5",
            [True],
            [-0.1],
            [float("nan")],
            [float("inf")],
            [float("-inf")],
            ["0.5"],
            [{}],
            [[0.5]],
        )

        calculator = getattr(
            fluid_mechanics,
            "calculate_combined_pipe_head_loss",
        )

        for coefficients in invalid_values:
            with self.subTest(coefficients=coefficients):
                parameters = dict(PARAMETERS)
                parameters["loss_coefficients"] = coefficients

                with self.assertRaises((TypeError, ValueError, ArithmeticError)):
                    calculator(**parameters)


class CombinedPipeHeadLossWorkflowTests(unittest.TestCase):

    def test_combined_calculation_passes_independent_verification(self):
        report = calculate_fluid_quantity(METHOD, PARAMETERS)

        self.assertEqual(report.status, "PASS")
        self.assertTrue(report.validation.valid)
        self.assertIsNotNone(report.result)
        self.assertIsNotNone(report.verification)
        self.assertTrue(report.verification.passed)

        expected = expected_quantities(PARAMETERS)
        for name, value in expected.items():
            with self.subTest(quantity=name):
                self.assertAlmostEqual(
                    report.result.quantities[name],
                    value,
                    places=12,
                )

    def test_empty_loss_list_is_accepted(self):
        parameters = {**PARAMETERS, "loss_coefficients": []}
        report = calculate_fluid_quantity(METHOD, parameters)

        self.assertEqual(report.status, "PASS")
        self.assertEqual(
            report.result.quantities["minor_loss_coefficient"],
            0.0,
        )

    def test_invalid_loss_coefficient_lists_are_rejected(self):
        invalid_values = (
            None,
            1.0,
            (),
            "0.5",
            [True],
            [-0.1],
            [float("nan")],
            [float("inf")],
            [float("-inf")],
            ["0.5"],
            [{}],
            [[0.5]],
        )

        for coefficients in invalid_values:
            with self.subTest(coefficients=coefficients):
                parameters = {
                    **PARAMETERS,
                    "loss_coefficients": coefficients,
                }
                report = calculate_fluid_quantity(METHOD, parameters)
                self.assertEqual(report.status, "REJECTED")

    def test_missing_and_unknown_parameters_are_rejected(self):
        missing = dict(PARAMETERS)
        del missing["loss_coefficients"]

        extra = {
            **PARAMETERS,
            "unexpected_parameter": 1.0,
        }

        self.assertEqual(
            calculate_fluid_quantity(METHOD, missing).status,
            "REJECTED",
        )
        self.assertEqual(
            calculate_fluid_quantity(METHOD, extra).status,
            "REJECTED",
        )

    def test_non_positive_physical_inputs_are_rejected(self):
        cases = (
            {"darcy_friction_factor": 0.0},
            {"pipe_length_m": 0.0},
            {"pipe_diameter_m": 0.0},
            {"density_kg_m3": 0.0},
            {"gravity_m_s2": 0.0},
            {"velocity_m_s": -1.0},
        )

        for overrides in cases:
            with self.subTest(overrides=overrides):
                parameters = {**PARAMETERS, **overrides}
                report = calculate_fluid_quantity(METHOD, parameters)
                self.assertEqual(report.status, "REJECTED")


class CombinedPipeHeadLossVerificationTests(unittest.TestCase):

    def test_valid_result_passes_independent_verification(self):
        report = verify_fluid_result(
            METHOD,
            PARAMETERS,
            valid_result(),
        )

        self.assertTrue(report.passed, report.error)
        self.assertTrue(report.checks)
        self.assertTrue(all(check.passed for check in report.checks))

    def test_tampered_derived_quantities_fail_verification(self):
        result = valid_result()

        for name in (
            "major_loss_coefficient",
            "minor_loss_coefficient",
            "total_loss_coefficient",
            "major_head_loss_m",
            "minor_head_loss_m",
            "total_head_loss_m",
            "pressure_drop_pa",
        ):
            quantities = dict(result.quantities)
            quantities[name] += 1.0
            tampered = replace(result, quantities=quantities)

            with self.subTest(quantity=name):
                report = verify_fluid_result(
                    METHOD,
                    PARAMETERS,
                    tampered,
                )
                self.assertFalse(report.passed)

    def test_wrong_units_fail_verification(self):
        result = valid_result()
        units = dict(result.units)
        units["total_head_loss_m"] = "Pa"

        report = verify_fluid_result(
            METHOD,
            PARAMETERS,
            replace(result, units=units),
        )

        self.assertFalse(report.passed)

    def test_missing_and_extra_inputs_fail_verification(self):
        missing = dict(PARAMETERS)
        del missing["loss_coefficients"]

        extra = {
            **PARAMETERS,
            "unexpected_parameter": 1.0,
        }

        for parameters in (missing, extra):
            with self.subTest(parameters=parameters):
                report = verify_fluid_result(
                    METHOD,
                    parameters,
                    valid_result(),
                )
                self.assertFalse(report.passed)

    def test_invalid_loss_coefficient_lists_fail_verification(self):
        invalid_values = (
            None,
            1.0,
            (),
            [True],
            [-0.1],
            [float("nan")],
            [float("inf")],
            ["0.5"],
            [{}],
            [[0.5]],
        )

        for coefficients in invalid_values:
            parameters = {
                **PARAMETERS,
                "loss_coefficients": coefficients,
            }

            with self.subTest(coefficients=coefficients):
                report = verify_fluid_result(
                    METHOD,
                    parameters,
                    valid_result(),
                )
                self.assertFalse(report.passed)


class CombinedPipeHeadLossToolSchemaTests(unittest.TestCase):

    def test_public_tool_declares_combined_method_and_array_input(self):
        matches = [
            item["function"]
            for item in serve.TOOLS
            if item["function"]["name"] == "calculate_fluid_quantity"
        ]

        self.assertEqual(len(matches), 1)

        schema = matches[0]["parameters"]
        method_enum = schema["properties"]["method"]["enum"]

        self.assertIn(METHOD, method_enum)

        parameter_schema = schema["properties"]["parameters"]
        loss_schema = parameter_schema["properties"]["loss_coefficients"]

        self.assertEqual(loss_schema["type"], "array")
        self.assertEqual(loss_schema["items"]["type"], "number")
        self.assertGreaterEqual(loss_schema["items"].get("minimum", 0), 0)


if __name__ == "__main__":
    unittest.main()
