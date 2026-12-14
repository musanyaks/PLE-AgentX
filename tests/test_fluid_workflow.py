"""Tests for validated fluid mechanics workflows."""

import json
import unittest
from dataclasses import asdict
from unittest.mock import patch

from agent.engineering.fluid_workflow import (
    calculate_fluid_quantity,
)
from agent.verification.fluid_checks import FluidVerificationReport


class FluidWorkflowTests(unittest.TestCase):

    def test_darcy_friction_factor_passes_independent_verification(self):
        report = calculate_fluid_quantity(
            "darcy_friction_factor",
            self.cases["darcy_friction_factor"],
        )

        self.assertEqual(report.status, "PASS")
        self.assertTrue(report.validation.valid)
        self.assertTrue(report.verification.passed)
        self.assertAlmostEqual(
            report.result.quantities["friction_factor"],
            0.01845244530756638,
            places=12,
        )
        self.assertEqual(
            report.result.quantities["correlation"],
            "swamee_jain_1976",
        )

    def test_darcy_laminar_zero_roughness_is_valid(self):
        report = calculate_fluid_quantity(
            "darcy_friction_factor",
            {
                "reynolds_number": 1000.0,
                "absolute_roughness_m": 0.0,
                "pipe_diameter_m": 0.1,
            },
        )

        self.assertEqual(report.status, "PASS")
        self.assertAlmostEqual(
            report.result.quantities["friction_factor"],
            0.064,
        )
        self.assertEqual(
            report.result.quantities["flow_regime"],
            "laminar",
        )

    def test_darcy_zero_reynolds_number_is_rejected(self):
        report = calculate_fluid_quantity(
            "darcy_friction_factor",
            {
                "reynolds_number": 0.0,
                "absolute_roughness_m": 0.00001,
                "pipe_diameter_m": 0.1,
            },
        )

        self.assertEqual(report.status, "REJECTED")
        self.assertIn(
            "not_positive",
            [issue.code for issue in report.validation.issues],
        )

    def test_darcy_zero_pipe_diameter_is_rejected(self):
        report = calculate_fluid_quantity(
            "darcy_friction_factor",
            {
                "reynolds_number": 100000.0,
                "absolute_roughness_m": 0.00001,
                "pipe_diameter_m": 0.0,
            },
        )

        self.assertEqual(report.status, "REJECTED")
        self.assertIn(
            "not_positive",
            [issue.code for issue in report.validation.issues],
        )

    def test_darcy_transitional_flow_is_not_supported(self):
        report = calculate_fluid_quantity(
            "darcy_friction_factor",
            {
                "reynolds_number": 3000.0,
                "absolute_roughness_m": 0.00001,
                "pipe_diameter_m": 0.1,
            },
        )

        self.assertEqual(report.status, "FAILED")
        self.assertIsNotNone(report.error)

    def test_darcy_unsupported_turbulent_range_is_not_supported(self):
        report = calculate_fluid_quantity(
            "darcy_friction_factor",
            {
                "reynolds_number": 4500.0,
                "absolute_roughness_m": 0.00001,
                "pipe_diameter_m": 0.1,
            },
        )

        self.assertEqual(report.status, "FAILED")
        self.assertIsNotNone(report.error)

    def test_flow_regime_classification_passes(self):
        report = calculate_fluid_quantity(
            "flow_regime",
            {"reynolds_number": 3000.0},
        )

        self.assertEqual(report.status, "PASS")
        self.assertEqual(
            report.result.quantities["flow_regime"],
            "transitional",
        )
        self.assertTrue(report.verification.passed)

    def test_flow_regime_zero_reynolds_number_is_valid(self):
        report = calculate_fluid_quantity(
            "flow_regime",
            {"reynolds_number": 0.0},
        )

        self.assertEqual(report.status, "PASS")
        self.assertEqual(
            report.result.quantities["flow_regime"],
            "laminar",
        )

    def test_flow_regime_negative_reynolds_number_is_rejected(self):
        report = calculate_fluid_quantity(
            "flow_regime",
            {"reynolds_number": -1.0},
        )

        self.assertEqual(report.status, "REJECTED")

    def test_flow_regime_boolean_reynolds_number_is_rejected(self):
        report = calculate_fluid_quantity(
            "flow_regime",
            {"reynolds_number": True},
        )

        self.assertEqual(report.status, "REJECTED")

    def test_flow_regime_missing_reynolds_number_is_rejected(self):
        report = calculate_fluid_quantity("flow_regime", {})

        self.assertEqual(report.status, "REJECTED")

    def test_flow_regime_unknown_parameter_is_rejected(self):
        report = calculate_fluid_quantity(
            "flow_regime",
            {
                "reynolds_number": 3000.0,
                "velocity_m_s": 2.0,
            },
        )

        self.assertEqual(report.status, "REJECTED")

    def test_darcy_weisbach_head_loss_passes_independent_verification(self):
        report = calculate_fluid_quantity(
            "darcy_weisbach_head_loss",
            self.cases["darcy_weisbach_head_loss"],
        )

        self.assertEqual(report.status, "PASS")
        self.assertTrue(report.validation.valid)
        self.assertTrue(report.verification.passed)
        self.assertAlmostEqual(
            report.result.quantities["friction_head_loss_m"],
            0.407885,
            places=5,
        )
        self.assertAlmostEqual(
            report.result.quantities["pressure_drop_pa"],
            4000.0,
            places=6,
        )
        self.assertAlmostEqual(
            report.result.quantities["gravity_m_s2"],
            9.80665,
            places=8,
        )

    def test_darcy_weisbach_explicit_gravity_is_respected(self):
        parameters = {
            **self.cases["darcy_weisbach_head_loss"],
            "gravity_m_s2": 9.81,
        }

        report = calculate_fluid_quantity(
            "darcy_weisbach_head_loss",
            parameters,
        )

        self.assertEqual(report.status, "PASS")
        self.assertAlmostEqual(
            report.result.quantities["gravity_m_s2"],
            9.81,
        )

    def test_darcy_weisbach_zero_velocity_is_valid(self):
        parameters = {
            **self.cases["darcy_weisbach_head_loss"],
            "velocity_m_s": 0.0,
        }

        report = calculate_fluid_quantity(
            "darcy_weisbach_head_loss",
            parameters,
        )

        self.assertEqual(report.status, "PASS")
        self.assertEqual(
            report.result.quantities["friction_head_loss_m"],
            0.0,
        )
        self.assertEqual(
            report.result.quantities["pressure_drop_pa"],
            0.0,
        )

    def test_darcy_weisbach_non_positive_required_inputs_are_rejected(self):
        positive_parameters = (
            "darcy_friction_factor",
            "pipe_length_m",
            "pipe_diameter_m",
            "density_kg_m3",
        )

        for parameter in positive_parameters:
            with self.subTest(parameter=parameter):
                parameters = dict(
                    self.cases["darcy_weisbach_head_loss"]
                )
                parameters[parameter] = 0.0

                report = calculate_fluid_quantity(
                    "darcy_weisbach_head_loss",
                    parameters,
                )

                self.assertEqual(report.status, "REJECTED")

        parameters = {
            **self.cases["darcy_weisbach_head_loss"],
            "gravity_m_s2": 0.0,
        }

        report = calculate_fluid_quantity(
            "darcy_weisbach_head_loss",
            parameters,
        )

        self.assertEqual(report.status, "REJECTED")

    def test_minor_head_loss_passes_independent_verification(self):
        report = calculate_fluid_quantity(
            "minor_head_loss",
            self.cases["minor_head_loss"],
        )

        self.assertEqual(report.status, "PASS")
        self.assertTrue(report.validation.valid)
        self.assertTrue(report.verification.passed)
        self.assertAlmostEqual(
            report.result.quantities["minor_head_loss_m"],
            2.5 * (3.0 ** 2) / (2.0 * 9.80665),
        )
        self.assertAlmostEqual(
            report.result.quantities["pressure_drop_pa"],
            11250.0,
        )

    def test_minor_head_loss_default_gravity_is_expanded(self):
        report = calculate_fluid_quantity(
            "minor_head_loss",
            self.cases["minor_head_loss"],
        )

        self.assertEqual(report.status, "PASS")
        self.assertEqual(
            report.result.quantities["gravity_m_s2"],
            9.80665,
        )

    def test_minor_head_loss_explicit_gravity_is_respected(self):
        parameters = {
            **self.cases["minor_head_loss"],
            "gravity_m_s2": 9.81,
        }

        report = calculate_fluid_quantity("minor_head_loss", parameters)

        self.assertEqual(report.status, "PASS")
        self.assertEqual(
            report.result.quantities["gravity_m_s2"],
            9.81,
        )

    def test_minor_head_loss_zero_coefficient_is_valid(self):
        parameters = {
            **self.cases["minor_head_loss"],
            "loss_coefficient": 0.0,
        }

        report = calculate_fluid_quantity("minor_head_loss", parameters)

        self.assertEqual(report.status, "PASS")
        self.assertEqual(
            report.result.quantities["minor_head_loss_m"],
            0.0,
        )
        self.assertEqual(
            report.result.quantities["pressure_drop_pa"],
            0.0,
        )

    def test_minor_head_loss_zero_velocity_is_valid(self):
        parameters = {
            **self.cases["minor_head_loss"],
            "velocity_m_s": 0.0,
        }

        report = calculate_fluid_quantity("minor_head_loss", parameters)

        self.assertEqual(report.status, "PASS")
        self.assertEqual(
            report.result.quantities["minor_head_loss_m"],
            0.0,
        )
        self.assertEqual(
            report.result.quantities["pressure_drop_pa"],
            0.0,
        )

    def test_minor_head_loss_negative_coefficient_is_rejected(self):
        parameters = {
            **self.cases["minor_head_loss"],
            "loss_coefficient": -1.0,
        }

        report = calculate_fluid_quantity("minor_head_loss", parameters)

        self.assertEqual(report.status, "REJECTED")

    def test_minor_head_loss_negative_velocity_is_rejected(self):
        parameters = {
            **self.cases["minor_head_loss"],
            "velocity_m_s": -1.0,
        }

        report = calculate_fluid_quantity("minor_head_loss", parameters)

        self.assertEqual(report.status, "REJECTED")

    def test_minor_head_loss_non_positive_density_or_gravity_is_rejected(self):
        for parameter in ("density_kg_m3", "gravity_m_s2"):
            with self.subTest(parameter=parameter):
                parameters = {
                    **self.cases["minor_head_loss"],
                    parameter: 0.0,
                }

                report = calculate_fluid_quantity(
                    "minor_head_loss",
                    parameters,
                )

                self.assertEqual(report.status, "REJECTED")

    def test_minor_head_loss_unknown_parameter_is_rejected(self):
        parameters = {
            **self.cases["minor_head_loss"],
            "pipe_length_m": 10.0,
        }

        report = calculate_fluid_quantity("minor_head_loss", parameters)

        self.assertEqual(report.status, "REJECTED")
        self.assertIn(
            "unknown_parameter",
            [issue.code for issue in report.validation.issues],
        )

    def test_minor_head_loss_null_optional_gravity_is_rejected(self):
        parameters = {
            **self.cases["minor_head_loss"],
            "gravity_m_s2": None,
        }

        report = calculate_fluid_quantity("minor_head_loss", parameters)

        self.assertEqual(report.status, "REJECTED")

    def test_equivalent_pipe_resistance_methods_pass_independent_verification(self):
        for method in (
            "equivalent_pipe_resistance_series",
            "equivalent_pipe_resistance_parallel",
        ):
            with self.subTest(method=method):
                report = calculate_fluid_quantity(
                    method,
                    self.cases[method],
                )

                self.assertEqual(report.status, "PASS")
                self.assertTrue(report.validation.valid)
                self.assertTrue(report.verification.passed)
                self.assertIsNone(report.error)
                self.assertEqual(
                    report.result.quantities["pipe_count"],
                    2.0,
                )
                self.assertGreater(
                    report.result.quantities["equivalent_resistance_s2_per_m5"],
                    0.0,
                )

    def test_equivalent_pipe_resistance_methods_support_five_pipes(self):
        methods = (
            "equivalent_pipe_resistance_series",
            "equivalent_pipe_resistance_parallel",
        )

        for method in methods:
            with self.subTest(method=method):
                parameters = dict(self.cases[method])
                parameters["pipe_count"] = 5

                for index in range(3, 6):
                    parameters.update(
                        {
                            f"pipe_{index}_friction_factor": 0.02,
                            f"pipe_{index}_length_m": 100.0,
                            f"pipe_{index}_diameter_m": 0.2,
                        }
                    )

                report = calculate_fluid_quantity(method, parameters)

                self.assertEqual(report.status, "PASS")
                self.assertTrue(report.validation.valid)
                self.assertTrue(report.verification.passed)
                self.assertEqual(report.result.quantities["pipe_count"], 5.0)

    def test_equivalent_pipe_resistance_default_gravity_is_expanded(self):
        for method in (
            "equivalent_pipe_resistance_series",
            "equivalent_pipe_resistance_parallel",
        ):
            with self.subTest(method=method):
                report = calculate_fluid_quantity(
                    method,
                    self.cases[method],
                )

                self.assertEqual(report.status, "PASS")
                self.assertEqual(
                    report.result.quantities["gravity_m_s2"],
                    9.80665,
                )

    def test_equivalent_pipe_resistance_explicit_gravity_is_respected(self):
        for method in (
            "equivalent_pipe_resistance_series",
            "equivalent_pipe_resistance_parallel",
        ):
            with self.subTest(method=method):
                parameters = {
                    **self.cases[method],
                    "gravity_m_s2": 9.81,
                }

                report = calculate_fluid_quantity(method, parameters)

                self.assertEqual(report.status, "PASS")
                self.assertEqual(
                    report.result.quantities["gravity_m_s2"],
                    9.81,
                )

    def test_equivalent_pipe_resistance_invalid_pipe_counts_are_rejected(self):
        for method in (
            "equivalent_pipe_resistance_series",
            "equivalent_pipe_resistance_parallel",
        ):
            for pipe_count in (1, 6, 2.5, True, False):
                with self.subTest(
                    method=method,
                    pipe_count=pipe_count,
                ):
                    parameters = {
                        **self.cases[method],
                        "pipe_count": pipe_count,
                    }

                    report = calculate_fluid_quantity(method, parameters)

                    self.assertEqual(report.status, "REJECTED")

    def test_equivalent_pipe_resistance_missing_pipe_parameter_is_rejected(self):
        for method in (
            "equivalent_pipe_resistance_series",
            "equivalent_pipe_resistance_parallel",
        ):
            parameters = dict(self.cases[method])
            del parameters["pipe_2_diameter_m"]

            with self.subTest(method=method):
                report = calculate_fluid_quantity(method, parameters)

                self.assertEqual(report.status, "REJECTED")
                self.assertIn(
                    "missing",
                    [issue.code for issue in report.validation.issues],
                )

    def test_equivalent_pipe_resistance_extra_pipe_parameter_is_rejected(self):
        for method in (
            "equivalent_pipe_resistance_series",
            "equivalent_pipe_resistance_parallel",
        ):
            parameters = {
                **self.cases[method],
                "pipe_3_length_m": 50.0,
            }

            with self.subTest(method=method):
                report = calculate_fluid_quantity(method, parameters)

                self.assertEqual(report.status, "REJECTED")
                self.assertIn(
                    "unknown_parameter",
                    [issue.code for issue in report.validation.issues],
                )

    def test_equivalent_pipe_resistance_non_positive_pipe_inputs_are_rejected(self):
        pipe_parameters = (
            "pipe_1_friction_factor",
            "pipe_1_length_m",
            "pipe_1_diameter_m",
            "pipe_2_friction_factor",
            "pipe_2_length_m",
            "pipe_2_diameter_m",
        )

        for method in (
            "equivalent_pipe_resistance_series",
            "equivalent_pipe_resistance_parallel",
        ):
            for parameter in pipe_parameters:
                with self.subTest(method=method, parameter=parameter):
                    parameters = dict(self.cases[method])
                    parameters[parameter] = 0.0

                    report = calculate_fluid_quantity(method, parameters)

                    self.assertEqual(report.status, "REJECTED")
                    self.assertIn(
                        "not_positive",
                        [issue.code for issue in report.validation.issues],
                    )

    def test_equivalent_pipe_resistance_non_positive_gravity_is_rejected(self):
        for method in (
            "equivalent_pipe_resistance_series",
            "equivalent_pipe_resistance_parallel",
        ):
            parameters = {
                **self.cases[method],
                "gravity_m_s2": 0.0,
            }

            with self.subTest(method=method):
                report = calculate_fluid_quantity(method, parameters)

                self.assertEqual(report.status, "REJECTED")

    def test_equivalent_pipe_resistance_null_optional_gravity_is_rejected(self):
        for method in (
            "equivalent_pipe_resistance_series",
            "equivalent_pipe_resistance_parallel",
        ):
            parameters = {
                **self.cases[method],
                "gravity_m_s2": None,
            }

            with self.subTest(method=method):
                report = calculate_fluid_quantity(method, parameters)

                self.assertEqual(report.status, "REJECTED")

    def setUp(self):
        self.cases = {
            "fluid_properties": {
                "density_kg_m3": 1000.0,
            },
            "equivalent_pipe_resistance_series": {
                "pipe_count": 2,
                "pipe_1_friction_factor": 0.02,
                "pipe_1_length_m": 100.0,
                "pipe_1_diameter_m": 0.2,
                "pipe_2_friction_factor": 0.025,
                "pipe_2_length_m": 80.0,
                "pipe_2_diameter_m": 0.15,
            },
            "equivalent_pipe_resistance_parallel": {
                "pipe_count": 2,
                "pipe_1_friction_factor": 0.02,
                "pipe_1_length_m": 100.0,
                "pipe_1_diameter_m": 0.2,
                "pipe_2_friction_factor": 0.025,
                "pipe_2_length_m": 80.0,
                "pipe_2_diameter_m": 0.15,
            },
            "minor_head_loss": {
                "loss_coefficient": 2.5,
                "velocity_m_s": 3.0,
                "density_kg_m3": 1000.0,
            },
            "darcy_weisbach_head_loss": {
                "darcy_friction_factor": 0.02,
                "pipe_length_m": 10.0,
                "pipe_diameter_m": 0.1,
                "velocity_m_s": 2.0,
                "density_kg_m3": 1000.0,
            },
            "darcy_friction_factor": {
                "reynolds_number": 100000.0,
                "absolute_roughness_m": 0.00001,
                "pipe_diameter_m": 0.1,
            },
            "flow_regime": {
                "reynolds_number": 3000.0,
            },
            "reynolds_number": {
                "density_kg_m3": 1000.0,
                "velocity_m_s": 2.0,
                "characteristic_diameter_m": 0.05,
                "dynamic_viscosity_pa_s": 0.001,
            },
            "hydrostatic_pressure": {
                "density_kg_m3": 1000.0,
                "depth_m": 1.0,
            },
            "continuity": {
                "area_m2": 0.01,
                "velocity_m_s": 2.0,
                "density_kg_m3": 1000.0,
            },
            "bernoulli": {
                "pressure1_pa": 100000.0,
                "velocity1_m_s": 2.0,
                "elevation1_m": 0.0,
                "velocity2_m_s": 2.0,
                "elevation2_m": 0.0,
                "density_kg_m3": 1000.0,
            },
        }

    def test_reynolds_number_zero_velocity_is_valid(self):
        report = calculate_fluid_quantity(
            "reynolds_number",
            {
                "density_kg_m3": 1000.0,
                "velocity_m_s": 0.0,
                "characteristic_diameter_m": 0.05,
                "dynamic_viscosity_pa_s": 0.001,
            },
        )

        self.assertEqual(report.status, "PASS")
        self.assertEqual(
            report.result.quantities["reynolds_number"],
            0.0,
        )

    def test_reynolds_number_zero_density_is_rejected(self):
        parameters = dict(self.cases["reynolds_number"])
        parameters["density_kg_m3"] = 0.0

        report = calculate_fluid_quantity("reynolds_number", parameters)

        self.assertEqual(report.status, "REJECTED")

    def test_reynolds_number_zero_diameter_is_rejected(self):
        parameters = dict(self.cases["reynolds_number"])
        parameters["characteristic_diameter_m"] = 0.0

        report = calculate_fluid_quantity("reynolds_number", parameters)

        self.assertEqual(report.status, "REJECTED")

    def test_reynolds_number_zero_viscosity_is_rejected(self):
        parameters = dict(self.cases["reynolds_number"])
        parameters["dynamic_viscosity_pa_s"] = 0.0

        report = calculate_fluid_quantity("reynolds_number", parameters)

        self.assertEqual(report.status, "REJECTED")

    def test_all_methods_pass(self):
        for method, parameters in self.cases.items():
            with self.subTest(method=method):
                report = calculate_fluid_quantity(method, parameters)

                self.assertEqual(report.status, "PASS")
                self.assertTrue(report.passed)
                self.assertTrue(report.validation.valid)
                self.assertIsNotNone(report.result)
                self.assertIsNotNone(report.verification)
                self.assertTrue(report.verification.passed)
                self.assertIsNone(report.error)

    def test_all_reports_are_json_serializable(self):
        for method, parameters in self.cases.items():
            with self.subTest(method=method):
                report = calculate_fluid_quantity(method, parameters)
                serialized = json.dumps(asdict(report), allow_nan=False)
                self.assertIsInstance(serialized, str)

    def test_fluid_properties_defaults_are_expanded(self):
        report = calculate_fluid_quantity(
            "fluid_properties",
            {"density_kg_m3": 1000.0},
        )

        self.assertTrue(report.passed)
        self.assertEqual(
            report.result.quantities["gravity_m_s2"],
            9.80665,
        )
        self.assertEqual(
            report.result.quantities["reference_density_kg_m3"],
            1000.0,
        )

    def test_hydrostatic_defaults_are_expanded(self):
        report = calculate_fluid_quantity(
            "hydrostatic_pressure",
            {"density_kg_m3": 1000.0, "depth_m": 1.0},
        )

        self.assertTrue(report.passed)
        self.assertEqual(
            report.result.quantities["gravity_m_s2"],
            9.80665,
        )
        self.assertEqual(
            report.result.quantities["surface_gauge_pressure_pa"],
            0.0,
        )

    def test_bernoulli_defaults_are_expanded(self):
        report = calculate_fluid_quantity(
            "bernoulli",
            self.cases["bernoulli"],
        )

        self.assertTrue(report.passed)
        self.assertEqual(report.result.quantities["pump_head_m"], 0.0)
        self.assertEqual(report.result.quantities["turbine_head_m"], 0.0)
        self.assertEqual(report.result.quantities["head_loss_m"], 0.0)

    def test_explicit_optional_parameters_are_respected(self):
        report = calculate_fluid_quantity(
            "bernoulli",
            {
                **self.cases["bernoulli"],
                "gravity_m_s2": 9.81,
                "pump_head_m": 3.0,
                "turbine_head_m": 0.5,
                "head_loss_m": 1.0,
            },
        )

        self.assertTrue(report.passed)
        self.assertEqual(report.result.quantities["gravity_m_s2"], 9.81)
        self.assertEqual(report.result.quantities["pump_head_m"], 3.0)
        self.assertEqual(report.result.quantities["turbine_head_m"], 0.5)
        self.assertEqual(report.result.quantities["head_loss_m"], 1.0)

    def test_unsupported_method_is_rejected(self):
        report = calculate_fluid_quantity("unsupported", {})

        self.assertEqual(report.status, "REJECTED")
        self.assertFalse(report.passed)
        self.assertEqual(
            report.validation.issues[0].code,
            "unsupported_method",
        )

    def test_non_string_method_is_rejected(self):
        report = calculate_fluid_quantity(None, {})

        self.assertEqual(report.status, "REJECTED")

    def test_non_dictionary_parameters_are_rejected(self):
        report = calculate_fluid_quantity("continuity", [])

        self.assertEqual(report.status, "REJECTED")
        self.assertEqual(
            report.validation.issues[0].parameter,
            "parameters",
        )

    def test_missing_required_parameter_is_rejected(self):
        report = calculate_fluid_quantity(
            "hydrostatic_pressure",
            {"density_kg_m3": 1000.0},
        )

        self.assertEqual(report.status, "REJECTED")
        self.assertIn(
            "missing",
            [issue.code for issue in report.validation.issues],
        )

    def test_unknown_parameter_is_rejected(self):
        report = calculate_fluid_quantity(
            "continuity",
            {
                **self.cases["continuity"],
                "unrecognized": 12.0,
            },
        )

        self.assertEqual(report.status, "REJECTED")
        self.assertIn(
            "unknown_parameter",
            [issue.code for issue in report.validation.issues],
        )

    def test_null_optional_parameter_is_rejected(self):
        report = calculate_fluid_quantity(
            "fluid_properties",
            {
                "density_kg_m3": 1000.0,
                "gravity_m_s2": None,
            },
        )

        self.assertEqual(report.status, "REJECTED")
        self.assertIn(
            "invalid_type",
            [issue.code for issue in report.validation.issues],
        )

    def test_boolean_numeric_input_is_rejected(self):
        report = calculate_fluid_quantity(
            "continuity",
            {
                "area_m2": True,
                "velocity_m_s": 2.0,
                "density_kg_m3": 1000.0,
            },
        )

        self.assertEqual(report.status, "REJECTED")

    def test_zero_density_is_rejected(self):
        report = calculate_fluid_quantity(
            "fluid_properties",
            {"density_kg_m3": 0.0},
        )

        self.assertEqual(report.status, "REJECTED")
        self.assertIn(
            "not_positive",
            [issue.code for issue in report.validation.issues],
        )

    def test_zero_depth_is_valid(self):
        report = calculate_fluid_quantity(
            "hydrostatic_pressure",
            {"density_kg_m3": 1000.0, "depth_m": 0.0},
        )

        self.assertTrue(report.passed)
        self.assertEqual(
            report.result.quantities["pressure_increase_pa"],
            0.0,
        )

    def test_zero_velocity_is_valid_for_continuity(self):
        report = calculate_fluid_quantity(
            "continuity",
            {
                "area_m2": 0.01,
                "velocity_m_s": 0.0,
                "density_kg_m3": 1000.0,
            },
        )

        self.assertTrue(report.passed)
        self.assertEqual(
            report.result.quantities["volumetric_flow_m3_s"],
            0.0,
        )

    def test_signed_gauge_pressure_and_elevation_are_valid(self):
        report = calculate_fluid_quantity(
            "bernoulli",
            {
                **self.cases["bernoulli"],
                "pressure1_pa": -5000.0,
                "elevation1_m": -2.0,
                "elevation2_m": 1.0,
            },
        )

        self.assertTrue(report.passed)

    def test_negative_velocity_is_rejected(self):
        report = calculate_fluid_quantity(
            "continuity",
            {
                "area_m2": 0.01,
                "velocity_m_s": -2.0,
                "density_kg_m3": 1000.0,
            },
        )

        self.assertEqual(report.status, "REJECTED")

    def test_negative_head_loss_is_rejected(self):
        report = calculate_fluid_quantity(
            "bernoulli",
            {
                **self.cases["bernoulli"],
                "head_loss_m": -1.0,
            },
        )

        self.assertEqual(report.status, "REJECTED")

    def test_caller_cannot_override_independent_verification_tolerance(self):
        with self.assertRaises(TypeError):
            calculate_fluid_quantity(
                "continuity",
                self.cases["continuity"],
                tolerance=0.01,
            )

    def test_calculation_overflow_returns_failed_report(self):
        report = calculate_fluid_quantity(
            "fluid_properties",
            {"density_kg_m3": 1e308, "gravity_m_s2": 1e308},
        )

        self.assertEqual(report.status, "FAILED")
        self.assertFalse(report.passed)
        self.assertIsNotNone(report.error)

    def test_pipe_network_passes_real_independent_verification(self):
        parameters = {
            "nodes": [
                {"id": "A", "fixed_head_m": 100.0},
                {"id": "B", "fixed_head_m": 95.0},
            ],
            "pipes": [
                {
                    "id": "P1",
                    "start_node": "A",
                    "end_node": "B",
                    "friction_factor": 0.02,
                    "length_m": 100.0,
                    "diameter_m": 0.15,
                    "loss_coefficient": 0.0,
                },
            ],
        }

        report = calculate_fluid_quantity("pipe_network", parameters)

        self.assertEqual(report.status, "PASS", report.error)
        self.assertTrue(report.validation.valid)
        self.assertIsNotNone(report.result)
        self.assertIsNotNone(report.verification)
        self.assertTrue(report.verification.passed, report.verification.error)
        self.assertTrue(report.verification.checks)
        self.assertTrue(
            all(check.passed for check in report.verification.checks)
        )

        pipe = report.result.quantities["pipes"][0]
        self.assertAlmostEqual(
            pipe["flow_rate_m3_s"],
            0.047925137654,
            places=10,
        )

    def test_pumped_pipe_network_passes_independent_workflow_verification(self):
        parameters = {
            "nodes": [
                {"id": "A", "fixed_head_m": 100.0},
                {"id": "B", "fixed_head_m": 95.0},
            ],
            "pipes": [
                {
                    "id": "P1",
                    "start_node": "A",
                    "end_node": "B",
                    "friction_factor": 0.02,
                    "length_m": 100.0,
                    "diameter_m": 0.15,
                    "loss_coefficient": 0.0,
                    "pump_shutoff_head_m": 10.0,
                    "pump_curve_coefficient_s2_per_m5": 500.0,
                },
            ],
        }

        report = calculate_fluid_quantity("pipe_network", parameters)

        self.assertEqual(report.status, "PASS", report.error)
        self.assertTrue(report.validation.valid)
        self.assertIsNotNone(report.result)
        self.assertIsNotNone(report.verification)
        self.assertTrue(report.verification.passed, report.verification.error)
        self.assertGreater(
            report.result.quantities["pipes"][0]["flow_rate_m3_s"],
            0.0,
        )

    def test_pipe_network_rejects_incomplete_pump_curve(self):
        parameters = {
            "nodes": [
                {"id": "A", "fixed_head_m": 100.0},
                {"id": "B", "fixed_head_m": 95.0},
            ],
            "pipes": [
                {
                    "id": "P1",
                    "start_node": "A",
                    "end_node": "B",
                    "friction_factor": 0.02,
                    "length_m": 100.0,
                    "diameter_m": 0.15,
                    "pump_shutoff_head_m": 10.0,
                },
            ],
        }

        report = calculate_fluid_quantity("pipe_network", parameters)

        self.assertEqual(report.status, "REJECTED")
        self.assertFalse(report.validation.valid)
        self.assertIsNone(report.result)
        self.assertTrue(
            any(
                issue.code == "incomplete_pump_curve"
                for issue in report.validation.issues
            )
        )

    def test_pipe_network_rejects_negative_pump_curve_coefficient(self):
        parameters = {
            "nodes": [
                {"id": "A", "fixed_head_m": 100.0},
                {"id": "B", "fixed_head_m": 95.0},
            ],
            "pipes": [
                {
                    "id": "P1",
                    "start_node": "A",
                    "end_node": "B",
                    "friction_factor": 0.02,
                    "length_m": 100.0,
                    "diameter_m": 0.15,
                    "pump_shutoff_head_m": 10.0,
                    "pump_curve_coefficient_s2_per_m5": -1.0,
                },
            ],
        }

        report = calculate_fluid_quantity("pipe_network", parameters)

        self.assertEqual(report.status, "REJECTED")
        self.assertFalse(report.validation.valid)
        self.assertIsNone(report.result)
        self.assertTrue(
            any(
                issue.code == "below_minimum"
                and "pump_curve_coefficient" in issue.parameter
                for issue in report.validation.issues
            )
        )

    def test_pipe_network_loose_solver_tolerances_cannot_bypass_verification(self):
        parameters = {
            "nodes": [
                {"id": "A", "fixed_head_m": 100.0},
                {"id": "J", "demand_m3_s": 0.01},
                {"id": "B", "fixed_head_m": 95.0},
            ],
            "pipes": [
                {
                    "id": "P1",
                    "start_node": "A",
                    "end_node": "J",
                    "friction_factor": 0.02,
                    "length_m": 50.0,
                    "diameter_m": 0.15,
                },
                {
                    "id": "P2",
                    "start_node": "J",
                    "end_node": "B",
                    "friction_factor": 0.02,
                    "length_m": 100.0,
                    "diameter_m": 0.15,
                },
            ],
            "head_tolerance_m": 1e6,
            "flow_tolerance_m3_s": 1e6,
        }

        report = calculate_fluid_quantity("pipe_network", parameters)

        self.assertEqual(report.status, "FAILED")
        self.assertIsNotNone(report.verification)
        self.assertFalse(report.verification.passed)
        continuity_check = next(
            check
            for check in report.verification.checks
            if check.name == "node:J:continuity"
        )
        self.assertFalse(continuity_check.passed)
        self.assertGreater(continuity_check.residual, 0.3)

    def test_pipe_network_passes_workflow_with_valid_verification(self):
        parameters = {
            "nodes": [
                {"id": "A", "fixed_head_m": 100.0},
                {"id": "B", "fixed_head_m": 95.0},
            ],
            "pipes": [
                {
                    "id": "P1",
                    "start_node": "A",
                    "end_node": "B",
                    "friction_factor": 0.02,
                    "length_m": 100.0,
                    "diameter_m": 0.15,
                    "loss_coefficient": 0.0,
                },
            ],
        }

        successful_verification = FluidVerificationReport(
            method="pipe_network",
            passed=True,
            checks=(),
        )

        with patch(
            "agent.engineering.fluid_workflow.verify_fluid_result",
            return_value=successful_verification,
        ) as mock_verifier:
            report = calculate_fluid_quantity(
                "pipe_network",
                parameters,
            )

        self.assertEqual(report.status, "PASS")
        self.assertTrue(report.validation.valid)
        self.assertIsNotNone(report.result)
        self.assertTrue(report.verification.passed)

        pipe = report.result.quantities["pipes"][0]

        self.assertAlmostEqual(
            pipe["flow_rate_m3_s"],
            0.047925137654,
            places=10,
        )

        mock_verifier.assert_called_once()

    def test_verification_failure_prevents_pass(self):
        failed_verification = FluidVerificationReport(
            method="continuity",
            passed=False,
            checks=(),
            error="Injected verification failure.",
        )

        with patch(
            "agent.engineering.fluid_workflow.verify_fluid_result",
            return_value=failed_verification,
        ):
            report = calculate_fluid_quantity(
                "continuity",
                self.cases["continuity"],
            )

        self.assertEqual(report.status, "FAILED")
        self.assertFalse(report.passed)
        self.assertFalse(report.verification.passed)
        self.assertIn("Injected verification failure", report.error)

    def test_verification_exception_returns_failed_report(self):
        with patch(
            "agent.engineering.fluid_workflow.verify_fluid_result",
            side_effect=ValueError("Verifier unavailable."),
        ):
            report = calculate_fluid_quantity(
                "continuity",
                self.cases["continuity"],
            )

        self.assertEqual(report.status, "FAILED")
        self.assertIsNotNone(report.result)
        self.assertIsNone(report.verification)
        self.assertIn("Verification error", report.error)


if __name__ == "__main__":
    unittest.main()
