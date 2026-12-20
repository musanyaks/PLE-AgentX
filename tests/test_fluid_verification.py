"""Tests for independent fluid mechanics verification."""

import json
import unittest
from dataclasses import asdict, replace

from agent.engineering.fluid_mechanics import (
    calculate_bernoulli,
    calculate_continuity,
    calculate_fluid_properties,
    calculate_hydrostatic_pressure,
    calculate_reynolds_number,
    classify_flow_regime,
    calculate_darcy_friction_factor,
    calculate_darcy_weisbach_head_loss,
    calculate_minor_head_loss,
    calculate_equivalent_pipe_resistance_series,
    calculate_equivalent_pipe_resistance_parallel,
    calculate_pipe_network,
)
from agent.verification.fluid_checks import verify_fluid_result


class FluidVerificationTests(unittest.TestCase):

    def test_minor_head_loss_overflow_fails_verification_safely(self):
        parameters = {
            "loss_coefficient": 1.0,
            "velocity_m_s": 1e308,
            "density_kg_m3": 1000.0,
            "gravity_m_s2": 9.80665,
        }

        _, valid_result = self.cases["minor_head_loss"]

        report = verify_fluid_result(
            "minor_head_loss",
            parameters,
            valid_result,
        )

        self.assertFalse(report.passed)
        self.assertIsNotNone(report.error)
        self.assertIn(
            "Independent verification failed safely",
            report.error,
        )

    def test_flow_regime_is_independently_verified(self):
        parameters, result = self.cases["flow_regime"]

        report = verify_fluid_result(
            "flow_regime",
            parameters,
            result,
        )

        self.assertTrue(report.passed, report.error)
        self.assertEqual(
            result.quantities["flow_regime"],
            "transitional",
        )

    def test_tampered_flow_regime_is_rejected(self):
        parameters, result = self.cases["flow_regime"]
        quantities = dict(result.quantities)
        quantities["flow_regime"] = "turbulent"

        tampered = replace(result, quantities=quantities)

        report = verify_fluid_result(
            "flow_regime",
            parameters,
            tampered,
        )

        self.assertFalse(report.passed)
        self.assertTrue(
            any(
                check.name == "flow_regime" and not check.passed
                for check in report.checks
            )
        )

    def test_invalid_flow_regime_inputs_are_rejected(self):
        _, result = self.cases["flow_regime"]

        invalid_values = [
            -1,
            True,
            float("nan"),
            float("inf"),
            float("-inf"),
            "3000",
            None,
        ]

        for value in invalid_values:
            with self.subTest(value=value):
                report = verify_fluid_result(
                    "flow_regime",
                    {"reynolds_number": value},
                    result,
                )
                self.assertFalse(report.passed)

    def test_flow_regime_boundary_classifications_are_verified(self):
        cases = [
            (2299.99, "laminar"),
            (2300, "transitional"),
            (4000, "transitional"),
            (4000.01, "turbulent"),
        ]

        for reynolds_number, expected_regime in cases:
            with self.subTest(reynolds_number=reynolds_number):
                result = classify_flow_regime(reynolds_number)

                report = verify_fluid_result(
                    "flow_regime",
                    {"reynolds_number": reynolds_number},
                    result,
                )

                self.assertTrue(report.passed, report.error)
                self.assertEqual(
                    result.quantities["flow_regime"],
                    expected_regime,
                )

    def test_reynolds_number_is_independently_verified(self):
        parameters, result = self.cases["reynolds_number"]

        report = verify_fluid_result(
            "reynolds_number",
            parameters,
            result,
        )

        self.assertTrue(report.passed, report.error)
        self.assertAlmostEqual(
            result.quantities["reynolds_number"],
            100000.0,
        )

    def test_tampered_reynolds_number_is_rejected(self):
        parameters, result = self.cases["reynolds_number"]
        quantities = dict(result.quantities)
        quantities["reynolds_number"] *= 1.5

        tampered = replace(result, quantities=quantities)

        report = verify_fluid_result(
            "reynolds_number",
            parameters,
            tampered,
        )

        self.assertFalse(report.passed)
        self.assertTrue(
            any(
                not check.passed
                for check in report.checks
            )
        )

    def test_invalid_reynolds_inputs_are_rejected(self):
        parameters, result = self.cases["reynolds_number"]

        invalid_cases = [
            {"density_kg_m3": 0},
            {"velocity_m_s": -1},
            {"characteristic_diameter_m": 0},
            {"dynamic_viscosity_pa_s": 0},
            {"density_kg_m3": True},
            {"velocity_m_s": float("nan")},
        ]

        for changes in invalid_cases:
            with self.subTest(changes=changes):
                invalid_parameters = {
                    **parameters,
                    **changes,
                }

                report = verify_fluid_result(
                    "reynolds_number",
                    invalid_parameters,
                    result,
                )

                self.assertFalse(report.passed)

    def test_darcy_friction_factor_is_independently_verified(self):
        parameters, result = self.cases["darcy_friction_factor"]

        report = verify_fluid_result(
            "darcy_friction_factor",
            parameters,
            result,
        )

        self.assertTrue(report.passed, report.error)
        self.assertAlmostEqual(
            result.quantities["friction_factor"],
            0.01845244530756638,
        )
        self.assertEqual(
            result.quantities["flow_regime"],
            "turbulent",
        )
        self.assertEqual(
            result.quantities["correlation"],
            "swamee_jain_1976",
        )

    def test_laminar_darcy_friction_factor_is_independently_verified(self):
        parameters = {
            "reynolds_number": 1000,
            "absolute_roughness_m": 0.00001,
            "pipe_diameter_m": 0.1,
        }

        result = calculate_darcy_friction_factor(**parameters)

        report = verify_fluid_result(
            "darcy_friction_factor",
            parameters,
            result,
        )

        self.assertTrue(report.passed, report.error)
        self.assertAlmostEqual(
            result.quantities["friction_factor"],
            0.064,
        )
        self.assertEqual(
            result.quantities["flow_regime"],
            "laminar",
        )

    def test_tampered_darcy_friction_factor_is_rejected(self):
        parameters, result = self.cases["darcy_friction_factor"]
        quantities = dict(result.quantities)
        quantities["friction_factor"] *= 1.5

        tampered = replace(result, quantities=quantities)

        report = verify_fluid_result(
            "darcy_friction_factor",
            parameters,
            tampered,
        )

        self.assertFalse(report.passed)
        self.assertTrue(
            any(
                check.name == "friction_factor" and not check.passed
                for check in report.checks
            )
        )

    def test_tampered_darcy_correlation_is_rejected(self):
        parameters, result = self.cases["darcy_friction_factor"]
        quantities = dict(result.quantities)
        quantities["correlation"] = "colebrook_white"

        tampered = replace(result, quantities=quantities)

        report = verify_fluid_result(
            "darcy_friction_factor",
            parameters,
            tampered,
        )

        self.assertFalse(report.passed)
        self.assertTrue(
            any(
                check.name == "correlation" and not check.passed
                for check in report.checks
            )
        )

    def test_invalid_darcy_friction_factor_inputs_are_rejected(self):
        parameters, result = self.cases["darcy_friction_factor"]

        invalid_cases = [
            {"reynolds_number": 0},
            {"reynolds_number": 2300},
            {"reynolds_number": 4000},
            {"reynolds_number": 4500},
            {"reynolds_number": 1e8 + 1},
            {"reynolds_number": True},
            {"reynolds_number": float("nan")},
            {"absolute_roughness_m": -1},
            {"absolute_roughness_m": True},
            {"absolute_roughness_m": float("inf")},
            {"pipe_diameter_m": 0},
            {"pipe_diameter_m": -0.1},
            {"pipe_diameter_m": True},
            {"pipe_diameter_m": float("nan")},
        ]

        for changes in invalid_cases:
            with self.subTest(changes=changes):
                invalid_parameters = {
                    **parameters,
                    **changes,
                }

                report = verify_fluid_result(
                    "darcy_friction_factor",
                    invalid_parameters,
                    result,
                )

                self.assertFalse(report.passed)

    def test_darcy_laminar_verification_allows_high_relative_roughness(self):
        parameters = {
            "reynolds_number": 1000,
            "absolute_roughness_m": 0.006,
            "pipe_diameter_m": 0.1,
        }
        result = calculate_darcy_friction_factor(**parameters)

        self.assertGreater(
            result.quantities["relative_roughness"],
            0.05,
        )

        report = verify_fluid_result(
            "darcy_friction_factor",
            parameters,
            result,
        )

        self.assertTrue(report.passed, report.error)
        self.assertAlmostEqual(
            result.quantities["friction_factor"],
            0.064,
        )
        self.assertEqual(result.quantities["flow_regime"], "laminar")

    def test_darcy_swamee_jain_roughness_limits_are_enforced(self):
        parameters, result = self.cases["darcy_friction_factor"]

        for relative_roughness in (0, 0.5e-6, 0.050001):
            with self.subTest(relative_roughness=relative_roughness):
                invalid_parameters = {
                    **parameters,
                    "absolute_roughness_m": (
                        relative_roughness
                        * parameters["pipe_diameter_m"]
                    ),
                }

                report = verify_fluid_result(
                    "darcy_friction_factor",
                    invalid_parameters,
                    result,
                )

                self.assertFalse(report.passed)

    def test_darcy_missing_and_extra_parameters_are_rejected(self):
        parameters, result = self.cases["darcy_friction_factor"]

        missing = dict(parameters)
        missing.pop("pipe_diameter_m")

        extra = {
            **parameters,
            "unexpected": 123,
        }

        for invalid_parameters in (missing, extra):
            with self.subTest(parameters=invalid_parameters):
                report = verify_fluid_result(
                    "darcy_friction_factor",
                    invalid_parameters,
                    result,
                )

                self.assertFalse(report.passed)


    def setUp(self):
        self.cases = {
            "fluid_properties": (
                {
                    "density_kg_m3": 1000,
                    "gravity_m_s2": 9.80665,
                    "reference_density_kg_m3": 1000,
                },
                calculate_fluid_properties(1000),
            ),
            "minor_head_loss": (
                {
                    "loss_coefficient": 2.5,
                    "velocity_m_s": 3.0,
                    "density_kg_m3": 1000.0,
                    "gravity_m_s2": 9.80665,
                },
                calculate_minor_head_loss(
                    loss_coefficient=2.5,
                    velocity_m_s=3.0,
                    density_kg_m3=1000.0,
                    gravity_m_s2=9.80665,
                ),
            ),
            "darcy_weisbach_head_loss": (
                {
                    "darcy_friction_factor": 0.02,
                    "pipe_length_m": 10.0,
                    "pipe_diameter_m": 0.1,
                    "velocity_m_s": 2.0,
                    "density_kg_m3": 1000.0,
                    "gravity_m_s2": 9.80665,
                },
                calculate_darcy_weisbach_head_loss(
                    darcy_friction_factor=0.02,
                    pipe_length_m=10.0,
                    pipe_diameter_m=0.1,
                    velocity_m_s=2.0,
                    density_kg_m3=1000.0,
                    gravity_m_s2=9.80665,
                ),
            ),
            "darcy_friction_factor": (
                {
                    "reynolds_number": 100000,
                    "absolute_roughness_m": 0.00001,
                    "pipe_diameter_m": 0.1,
                },
                calculate_darcy_friction_factor(
                    reynolds_number=100000,
                    absolute_roughness_m=0.00001,
                    pipe_diameter_m=0.1,
                ),
            ),
            "flow_regime": (
                {
                    "reynolds_number": 3000
                },
                classify_flow_regime(3000),
            ),
            "hydrostatic_pressure": (
                {
                    "density_kg_m3": 1000,
                    "depth_m": 2,
                    "gravity_m_s2": 9.80665,
                    "surface_gauge_pressure_pa": 0,
                },
                calculate_hydrostatic_pressure(1000, 2),
            ),
            "continuity": (
                {
                    "area_m2": 0.01,
                    "velocity_m_s": 2,
                    "density_kg_m3": 1000,
                },
                calculate_continuity(0.01, 2, 1000),
            ),
            "bernoulli": (
                {
                    "pressure1_pa": 100000,
                    "velocity1_m_s": 2,
                    "elevation1_m": 0,
                    "velocity2_m_s": 3,
                    "elevation2_m": 2,
                    "density_kg_m3": 1000,
                    "gravity_m_s2": 9.80665,
                    "pump_head_m": 5,
                    "turbine_head_m": 1,
                    "head_loss_m": 0.5,
                },
                calculate_bernoulli(
                    pressure1_pa=100000,
                    velocity1_m_s=2,
                    elevation1_m=0,
                    velocity2_m_s=3,
                    elevation2_m=2,
                    density_kg_m3=1000,
                    pump_head_m=5,
                    turbine_head_m=1,
                    head_loss_m=0.5,
                ),
            ),
            "reynolds_number": (
                {
                    "density_kg_m3": 1000,
                    "velocity_m_s": 2,
                    "characteristic_diameter_m": 0.05,
                    "dynamic_viscosity_pa_s": 0.001,
                },
                calculate_reynolds_number(
                    density_kg_m3=1000,
                    velocity_m_s=2,
                    characteristic_diameter_m=0.05,
                    dynamic_viscosity_pa_s=0.001,
                ),
            ),
            "equivalent_pipe_resistance_series": (
                {
                    "pipe_count": 2,
                    "gravity_m_s2": 9.80665,
                    "pipe_1_friction_factor": 0.02,
                    "pipe_1_length_m": 100.0,
                    "pipe_1_diameter_m": 0.1,
                    "pipe_2_friction_factor": 0.025,
                    "pipe_2_length_m": 50.0,
                    "pipe_2_diameter_m": 0.08,
                },
                calculate_equivalent_pipe_resistance_series(
                    pipe_count=2,
                    gravity_m_s2=9.80665,
                    pipe_1_friction_factor=0.02,
                    pipe_1_length_m=100.0,
                    pipe_1_diameter_m=0.1,
                    pipe_2_friction_factor=0.025,
                    pipe_2_length_m=50.0,
                    pipe_2_diameter_m=0.08,
                ),
            ),
            "equivalent_pipe_resistance_parallel": (
                {
                    "pipe_count": 2,
                    "gravity_m_s2": 9.80665,
                    "pipe_1_friction_factor": 0.02,
                    "pipe_1_length_m": 100.0,
                    "pipe_1_diameter_m": 0.1,
                    "pipe_2_friction_factor": 0.025,
                    "pipe_2_length_m": 50.0,
                    "pipe_2_diameter_m": 0.08,
                },
                calculate_equivalent_pipe_resistance_parallel(
                    pipe_count=2,
                    gravity_m_s2=9.80665,
                    pipe_1_friction_factor=0.02,
                    pipe_1_length_m=100.0,
                    pipe_1_diameter_m=0.1,
                    pipe_2_friction_factor=0.025,
                    pipe_2_length_m=50.0,
                    pipe_2_diameter_m=0.08,
                ),
            ),
                        "pipe_network": (
                {
                    "nodes": [
                        {
                            "id": "A",
                            "fixed_head_m": 100.0,
                        },
                        {
                            "id": "B",
                            "fixed_head_m": 95.0,
                        },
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
                    "gravity_m_s2": 9.80665,
                    "head_tolerance_m": 1e-8,
                    "flow_tolerance_m3_s": 1e-9,
                    "max_iterations": 10000,
                },
                calculate_pipe_network(
                    nodes=[
                        {
                            "id": "A",
                            "fixed_head_m": 100.0,
                        },
                        {
                            "id": "B",
                            "fixed_head_m": 95.0,
                        },
                    ],
                    pipes=[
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
                    gravity_m_s2=9.80665,
                    head_tolerance_m=1e-8,
                    flow_tolerance_m3_s=1e-9,
                    max_iterations=10000,
                ),
            ),
        }

    def test_pipe_network_rejects_isolated_nodes(self):
        parameters, valid_result = self.cases["pipe_network"]
        invalid_parameters = json.loads(json.dumps(parameters))
        invalid_parameters["nodes"].append(
            {"id": "ISOLATED", "fixed_head_m": 80.0}
        )

        with self.assertRaisesRegex(ValueError, "Node ISOLATED is isolated"):
            calculate_pipe_network(**invalid_parameters)

        report = verify_fluid_result(
            "pipe_network",
            invalid_parameters,
            valid_result,
        )

        self.assertFalse(report.passed)
        self.assertIn("Node ISOLATED is isolated", report.error)

    def test_pipe_network_verifier_rejects_identifiers_with_surrounding_whitespace(self):
        parameters, valid_result = self.cases["pipe_network"]
        invalid_identifiers = (
            ("node", "id", " A "),
            ("pipe", "id", " P1 "),
            ("pipe", "start_node", " A "),
            ("pipe", "end_node", " B "),
        )

        for record_type, field, value in invalid_identifiers:
            with self.subTest(record_type=record_type, field=field):
                invalid_parameters = json.loads(json.dumps(parameters))
                records = (
                    invalid_parameters["nodes"]
                    if record_type == "node"
                    else invalid_parameters["pipes"]
                )
                records[0][field] = value
                report = verify_fluid_result(
                    "pipe_network",
                    invalid_parameters,
                    valid_result,
                )

                self.assertFalse(report.passed)
                self.assertIsNotNone(report.error)

    def test_pipe_network_verifier_honors_configured_flow_tolerance(self):
        parameters = {
            "nodes": [
                {"id": "A", "fixed_head_m": 100.0},
                {"id": "J1", "demand_m3_s": 0.01},
                {"id": "J2", "demand_m3_s": 0.02},
                {"id": "B", "fixed_head_m": 90.0},
            ],
            "pipes": [
                {
                    "id": pipe_id,
                    "start_node": start,
                    "end_node": end,
                    "friction_factor": 0.02,
                    "length_m": 100.0,
                    "diameter_m": 0.15,
                    "loss_coefficient": 0.0,
                }
                for pipe_id, start, end in (
                    ("P1", "A", "J1"),
                    ("P2", "J1", "J2"),
                    ("P3", "J2", "B"),
                )
            ],
            "gravity_m_s2": 9.80665,
            "head_tolerance_m": 1e-8,
            "flow_tolerance_m3_s": 1e-3,
            "max_iterations": 3,
        }

        result = calculate_pipe_network(**parameters)
        residual = result.quantities[
            "maximum_junction_residual_m3_s"
        ]

        self.assertGreater(residual, 1e-9)
        self.assertLessEqual(
            residual,
            parameters["flow_tolerance_m3_s"],
        )

        report = verify_fluid_result(
            "pipe_network",
            parameters,
            result,
        )

        self.assertTrue(report.passed, report.error)
        self.assertTrue(all(check.passed for check in report.checks))

    def test_pipe_network_continuity_uses_reported_pipe_flows(self):
        parameters = {
            "nodes": [
                {"id": "A", "fixed_head_m": 100.0},
                {"id": "J", "demand_m3_s": 0.01},
                {"id": "B", "fixed_head_m": 90.0},
            ],
            "pipes": [
                {
                    "id": "P1", "start_node": "A", "end_node": "J",
                    "friction_factor": 0.02, "length_m": 100.0,
                    "diameter_m": 0.15, "loss_coefficient": 0.0,
                },
                {
                    "id": "P2", "start_node": "J", "end_node": "B",
                    "friction_factor": 0.02, "length_m": 100.0,
                    "diameter_m": 0.15, "loss_coefficient": 0.0,
                },
            ],
            "gravity_m_s2": 9.80665,
            "head_tolerance_m": 1e-10,
            "flow_tolerance_m3_s": 1e-12,
            "max_iterations": 10000,
        }

        result = calculate_pipe_network(**parameters)
        quantities = dict(result.quantities)
        pipes = [dict(pipe) for pipe in quantities["pipes"]]
        pipes[0]["flow_rate_m3_s"] *= 1.0 + 4e-9
        quantities["pipes"] = pipes
        tampered = replace(result, quantities=quantities)

        report = verify_fluid_result(
            "pipe_network",
            parameters,
            tampered,
        )

        self.assertFalse(report.passed)
        self.assertTrue(
            any(
                check.name == "node:J:continuity" and not check.passed
                for check in report.checks
            )
        )

    def test_pipe_network_is_independently_verified(self):
        parameters, result = self.cases["pipe_network"]

        report = verify_fluid_result(
            "pipe_network",
            parameters,
            result,
        )

        self.assertTrue(report.passed, report.error)
        self.assertTrue(report.checks)
        self.assertTrue(
            all(check.passed for check in report.checks)
        )
        self.assertAlmostEqual(
            result.quantities["pipes"][0]["flow_rate_m3_s"],
            0.047925137654,
            places=9,
        )

    def test_zero_flow_passive_pipe_direction_is_independently_verified(self):
        parameters = json.loads(json.dumps(self.cases["pipe_network"][0]))
        parameters["nodes"][1]["fixed_head_m"] = 100.0

        result = calculate_pipe_network(**parameters)
        pipe = result.quantities["pipes"][0]

        self.assertEqual(pipe["flow_rate_m3_s"], 0.0)
        self.assertEqual(pipe["velocity_m_s"], 0.0)
        self.assertEqual(pipe["head_loss_m"], 0.0)
        self.assertEqual(pipe["flow_direction"], "zero")

        report = verify_fluid_result("pipe_network", parameters, result)
        self.assertTrue(report.passed, report.error)

        quantities = dict(result.quantities)
        pipes = [dict(item) for item in quantities["pipes"]]
        pipes[0]["flow_direction"] = "start_to_end"
        quantities["pipes"] = pipes
        tampered = replace(result, quantities=quantities)

        tampered_report = verify_fluid_result(
            "pipe_network", parameters, tampered
        )
        self.assertFalse(tampered_report.passed)
        self.assertTrue(
            any(
                check.name == "pipe:P1:flow_direction" and not check.passed
                for check in tampered_report.checks
            )
        )

    def test_pipe_network_verifier_rejects_unhashable_reported_node_id(self):
        parameters, result = self.cases["pipe_network"]
        quantities = dict(result.quantities)
        nodes = [dict(node) for node in quantities["nodes"]]
        nodes[0]["node_id"] = ["A"]
        quantities["nodes"] = nodes
        tampered = replace(result, quantities=quantities)

        report = verify_fluid_result("pipe_network", parameters, tampered)

        self.assertFalse(report.passed)
        self.assertEqual(report.error, "Invalid reported node identifier.")

    def test_pipe_network_verifier_rejects_unhashable_reported_pipe_id(self):
        parameters, result = self.cases["pipe_network"]
        quantities = dict(result.quantities)
        pipes = [dict(pipe) for pipe in quantities["pipes"]]
        pipes[0]["pipe_id"] = ["P1"]
        quantities["pipes"] = pipes
        tampered = replace(result, quantities=quantities)

        report = verify_fluid_result("pipe_network", parameters, tampered)

        self.assertFalse(report.passed)
        self.assertEqual(report.error, "Invalid reported pipe identifier.")

    def test_pipe_network_verifier_rejects_invalid_reported_node_ids(self):
        parameters, result = self.cases["pipe_network"]

        for invalid_id in (123, " A"):
            with self.subTest(node_id=invalid_id):
                quantities = dict(result.quantities)
                nodes = [dict(node) for node in quantities["nodes"]]
                nodes[0]["node_id"] = invalid_id
                quantities["nodes"] = nodes
                tampered = replace(result, quantities=quantities)

                report = verify_fluid_result("pipe_network", parameters, tampered)

                self.assertFalse(report.passed)
                self.assertEqual(report.error, "Invalid reported node identifier.")

    def test_pipe_network_verifier_rejects_invalid_reported_pipe_ids(self):
        parameters, result = self.cases["pipe_network"]

        for invalid_id in (123, " P1"):
            with self.subTest(pipe_id=invalid_id):
                quantities = dict(result.quantities)
                pipes = [dict(pipe) for pipe in quantities["pipes"]]
                pipes[0]["pipe_id"] = invalid_id
                quantities["pipes"] = pipes
                tampered = replace(result, quantities=quantities)

                report = verify_fluid_result("pipe_network", parameters, tampered)

                self.assertFalse(report.passed)
                self.assertEqual(report.error, "Invalid reported pipe identifier.")

    def test_pipe_network_rejects_invalid_reported_collection_types(self):
        parameters, result = self.cases["pipe_network"]

        malformed_collections = (None, (), "invalid", {"unexpected": []})

        for collection_name, error in (
            ("nodes", "Invalid reported node results."),
            ("pipes", "Invalid reported pipe results."),
        ):
            for malformed in malformed_collections:
                with self.subTest(collection=collection_name, malformed=malformed):
                    quantities = dict(result.quantities)
                    quantities[collection_name] = malformed
                    tampered = replace(result, quantities=quantities)

                    report = verify_fluid_result(
                        "pipe_network", parameters, tampered
                    )

                    self.assertFalse(report.passed)
                    self.assertEqual(report.error, error)

    def test_pipe_network_rejects_incorrect_reported_collection_lengths(self):
        parameters, result = self.cases["pipe_network"]

        for collection_name, error in (
            ("nodes", "Invalid reported node results."),
            ("pipes", "Invalid reported pipe results."),
        ):
            for adjustment in ("missing", "extra"):
                with self.subTest(collection=collection_name, adjustment=adjustment):
                    quantities = dict(result.quantities)
                    collection = [
                        dict(item) for item in quantities[collection_name]
                    ]

                    if adjustment == "missing":
                        collection.pop()
                    else:
                        collection.append(dict(collection[0]))

                    quantities[collection_name] = collection
                    tampered = replace(result, quantities=quantities)

                    report = verify_fluid_result(
                        "pipe_network", parameters, tampered
                    )

                    self.assertFalse(report.passed)
                    self.assertEqual(report.error, error)

    def test_pipe_network_rejects_unknown_or_duplicate_reported_node_ids(self):
        parameters, result = self.cases["pipe_network"]

        for invalid_ids in (("UNKNOWN", "B"), ("A", "A")):
            with self.subTest(node_ids=invalid_ids):
                quantities = dict(result.quantities)
                nodes = [dict(node) for node in quantities["nodes"]]

                for node, node_id in zip(nodes, invalid_ids):
                    node["node_id"] = node_id

                quantities["nodes"] = nodes
                tampered = replace(result, quantities=quantities)

                report = verify_fluid_result(
                    "pipe_network", parameters, tampered
                )

                self.assertFalse(report.passed)
                self.assertEqual(
                    report.error, "Unknown or duplicate reported node."
                )

    def test_pipe_network_rejects_unknown_or_duplicate_reported_pipe_ids(self):
        parameters = {
            "nodes": [
                {"id": "A", "fixed_head_m": 100.0},
                {"id": "J", "demand_m3_s": 0.01},
                {"id": "B", "fixed_head_m": 90.0},
            ],
            "pipes": [
                {
                    "id": "P1", "start_node": "A", "end_node": "J",
                    "friction_factor": 0.02, "length_m": 100.0,
                    "diameter_m": 0.15, "loss_coefficient": 0.0,
                },
                {
                    "id": "P2", "start_node": "J", "end_node": "B",
                    "friction_factor": 0.02, "length_m": 100.0,
                    "diameter_m": 0.15, "loss_coefficient": 0.0,
                },
            ],
            "gravity_m_s2": 9.80665,
            "head_tolerance_m": 1e-8,
            "flow_tolerance_m3_s": 1e-9,
            "max_iterations": 10000,
        }
        result = calculate_pipe_network(**parameters)

        for invalid_ids in (("UNKNOWN", "P2"), ("P1", "P1")):
            with self.subTest(pipe_ids=invalid_ids):
                quantities = dict(result.quantities)
                pipes = [dict(pipe) for pipe in quantities["pipes"]]

                for pipe, pipe_id in zip(pipes, invalid_ids):
                    pipe["pipe_id"] = pipe_id

                quantities["pipes"] = pipes
                tampered = replace(result, quantities=quantities)

                report = verify_fluid_result(
                    "pipe_network", parameters, tampered
                )

                self.assertFalse(report.passed)
                self.assertEqual(
                    report.error, "Unknown or duplicate reported pipe."
                )

    def test_pipe_network_rejects_malformed_reported_pipe_structures(self):
        parameters, result = self.cases["pipe_network"]
        malformed_structures = (
            None,
            [],
            "missing_field",
            "unexpected_field",
        )

        for malformed in malformed_structures:
            with self.subTest(malformed=malformed):
                quantities = dict(result.quantities)
                pipes = [dict(pipe) for pipe in quantities["pipes"]]

                if malformed == "missing_field":
                    pipes[0].pop("flow_rate_m3_s")
                elif malformed == "unexpected_field":
                    pipes[0]["unexpected"] = 0.0
                else:
                    pipes[0] = malformed

                quantities["pipes"] = pipes
                tampered = replace(result, quantities=quantities)

                report = verify_fluid_result(
                    "pipe_network", parameters, tampered
                )

                self.assertFalse(report.passed)
                self.assertEqual(
                    report.error, "Malformed reported pipe structure."
                )

    def test_pipe_network_rejects_malformed_reported_node_structures(self):
        parameters, result = self.cases["pipe_network"]
        malformed_structures = (
            None,
            [],
            "missing_field",
            "unexpected_field",
        )

        for malformed in malformed_structures:
            with self.subTest(malformed=malformed):
                quantities = dict(result.quantities)
                nodes = [dict(node) for node in quantities["nodes"]]

                if malformed == "missing_field":
                    nodes[0].pop("demand_m3_s")
                elif malformed == "unexpected_field":
                    nodes[0]["unexpected"] = 0.0
                else:
                    nodes[0] = malformed

                quantities["nodes"] = nodes
                tampered = replace(result, quantities=quantities)

                report = verify_fluid_result(
                    "pipe_network", parameters, tampered
                )

                self.assertFalse(report.passed)
                self.assertEqual(
                    report.error, "Malformed reported node structure."
                )

    def test_pipe_network_rejects_malformed_reported_node_values(self):
        parameters, result = self.cases["pipe_network"]
        invalid_values = (
            True,
            False,
            "invalid",
            None,
            float("nan"),
            float("inf"),
            float("-inf"),
        )
        quantities_to_tamper = (
            "hydraulic_head_m",
            "demand_m3_s",
            "boundary_supply_m3_s",
            "continuity_residual_m3_s",
        )

        for quantity in quantities_to_tamper:
            for invalid_value in invalid_values:
                with self.subTest(
                    quantity=quantity,
                    invalid_value=invalid_value,
                ):
                    quantities = dict(result.quantities)
                    nodes = [dict(node) for node in quantities["nodes"]]
                    nodes[0][quantity] = invalid_value
                    quantities["nodes"] = nodes
                    tampered = replace(result, quantities=quantities)

                    report = verify_fluid_result(
                        "pipe_network", parameters, tampered
                    )

                    self.assertFalse(report.passed)


    def test_pipe_network_rejects_malformed_reported_pipe_values(self):
        parameters, result = self.cases["pipe_network"]
        invalid_numeric_values = (
            True,
            False,
            "invalid",
            None,
            float("nan"),
            float("inf"),
            float("-inf"),
        )
        invalid_directions = (
            None, "", " ", True, False, 0, [], "end_to_start"
        )
        quantities_to_tamper = (
            ("resistance_s2_per_m5", invalid_numeric_values, "pipe:P1:resistance"),
            ("flow_rate_m3_s", invalid_numeric_values, None),
            ("velocity_m_s", invalid_numeric_values, "pipe:P1:velocity"),
            ("head_loss_m", invalid_numeric_values, "pipe:P1:head_loss"),
            ("flow_direction", invalid_directions, "pipe:P1:flow_direction"),
        )

        for quantity, invalid_values, expected_check in quantities_to_tamper:
            for invalid_value in invalid_values:
                with self.subTest(quantity=quantity, invalid_value=invalid_value):
                    quantities = dict(result.quantities)
                    pipes = [dict(pipe) for pipe in quantities["pipes"]]
                    pipes[0][quantity] = invalid_value
                    quantities["pipes"] = pipes
                    tampered = replace(result, quantities=quantities)

                    report = verify_fluid_result(
                        "pipe_network", parameters, tampered
                    )

                    self.assertFalse(report.passed)
                    if expected_check is None:
                        self.assertEqual(
                            report.error, "Invalid flow for pipe P1."
                        )
                    else:
                        self.assertTrue(
                            any(
                                check.name == expected_check and not check.passed
                                for check in report.checks
                            )
                        )

    def test_pipe_network_rejects_malformed_reported_pipe_endpoints(self):
        parameters, result = self.cases["pipe_network"]
        invalid_endpoint_values = (None, "", " ", True, False, 0, [], "UNKNOWN")
        endpoint_cases = (
            ("start_node", "pipe:P1:start_node", "B"),
            ("end_node", "pipe:P1:end_node", "A"),
        )

        for field, expected_check, wrong_endpoint in endpoint_cases:
            for invalid_value in invalid_endpoint_values + (wrong_endpoint,):
                with self.subTest(field=field, invalid_value=invalid_value):
                    quantities = dict(result.quantities)
                    pipes = [dict(pipe) for pipe in quantities["pipes"]]
                    pipes[0][field] = invalid_value
                    quantities["pipes"] = pipes
                    tampered = replace(result, quantities=quantities)

                    report = verify_fluid_result(
                        "pipe_network", parameters, tampered
                    )

                    self.assertFalse(report.passed)
                    self.assertTrue(
                        any(
                            check.name == expected_check and not check.passed
                            for check in report.checks
                        )
                    )

    def test_pipe_network_rejects_invalid_reported_node_types(self):
        parameters, result = self.cases["pipe_network"]
        invalid_node_types = (None, "", " ", True, False, 0, [], "junction")

        for invalid_node_type in invalid_node_types:
            with self.subTest(invalid_node_type=invalid_node_type):
                quantities = dict(result.quantities)
                nodes = [dict(node) for node in quantities["nodes"]]
                boundary = next(
                    node for node in nodes if node["node_id"] == "A"
                )
                boundary["node_type"] = invalid_node_type
                quantities["nodes"] = nodes
                tampered = replace(result, quantities=quantities)

                report = verify_fluid_result(
                    "pipe_network", parameters, tampered
                )

                self.assertFalse(report.passed)
                self.assertTrue(
                    any(
                        check.name == "node:A:type" and not check.passed
                        for check in report.checks
                    )
                )

    def test_multiple_fixed_head_boundaries_are_independently_verified(self):
        parameters = {
            "nodes": [
                {"id": "A", "fixed_head_m": 100.0},
                {"id": "B", "fixed_head_m": 95.0},
                {"id": "C", "fixed_head_m": 90.0},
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
                {
                    "id": "P2",
                    "start_node": "B",
                    "end_node": "C",
                    "friction_factor": 0.02,
                    "length_m": 100.0,
                    "diameter_m": 0.15,
                    "loss_coefficient": 0.0,
                },
            ],
            "gravity_m_s2": 9.80665,
            "head_tolerance_m": 1e-8,
            "flow_tolerance_m3_s": 1e-9,
            "max_iterations": 10000,
        }

        result = calculate_pipe_network(**parameters)
        report = verify_fluid_result("pipe_network", parameters, result)

        self.assertTrue(report.passed, report.error)
        self.assertTrue(report.checks)
        self.assertTrue(all(check.passed for check in report.checks))

        pipes = {
            pipe["pipe_id"]: pipe
            for pipe in result.quantities["pipes"]
        }
        self.assertGreater(pipes["P1"]["flow_rate_m3_s"], 0.0)
        self.assertGreater(pipes["P2"]["flow_rate_m3_s"], 0.0)
        self.assertAlmostEqual(
            pipes["P1"]["flow_rate_m3_s"],
            pipes["P2"]["flow_rate_m3_s"],
            delta=1e-9,
        )

        nodes = {
            node["node_id"]: node
            for node in result.quantities["nodes"]
        }
        self.assertGreater(nodes["A"]["boundary_supply_m3_s"], 0.0)
        self.assertAlmostEqual(
            nodes["B"]["boundary_supply_m3_s"],
            0.0,
            delta=1e-9,
        )
        self.assertLess(nodes["C"]["boundary_supply_m3_s"], 0.0)
        self.assertAlmostEqual(
            sum(
                node["boundary_supply_m3_s"]
                for node in nodes.values()
            ),
            0.0,
            delta=1e-9,
        )

        quantities = dict(result.quantities)
        tampered_nodes = [
            dict(node)
            for node in quantities["nodes"]
        ]
        intermediate = next(
            node for node in tampered_nodes
            if node["node_id"] == "B"
        )
        intermediate["boundary_supply_m3_s"] += 0.01
        quantities["nodes"] = tampered_nodes
        tampered = replace(result, quantities=quantities)

        tampered_report = verify_fluid_result(
            "pipe_network",
            parameters,
            tampered,
        )

        self.assertFalse(tampered_report.passed)
        self.assertTrue(
            any(
                check.name == "node:B:boundary_supply" and not check.passed
                for check in tampered_report.checks
            )
        )

    def test_disconnected_boundary_components_are_independently_verified(self):
        parameters = {
            "nodes": [
                {"id": "A", "fixed_head_m": 100.0},
                {"id": "B", "fixed_head_m": 95.0},
                {"id": "C", "fixed_head_m": 80.0},
                {"id": "D", "fixed_head_m": 70.0},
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
                {
                    "id": "P2",
                    "start_node": "C",
                    "end_node": "D",
                    "friction_factor": 0.02,
                    "length_m": 100.0,
                    "diameter_m": 0.15,
                    "loss_coefficient": 0.0,
                },
            ],
            "gravity_m_s2": 9.80665,
            "head_tolerance_m": 1e-8,
            "flow_tolerance_m3_s": 1e-9,
            "max_iterations": 10000,
        }

        result = calculate_pipe_network(**parameters)
        report = verify_fluid_result("pipe_network", parameters, result)

        self.assertTrue(report.passed, report.error)
        self.assertTrue(report.checks)
        self.assertTrue(all(check.passed for check in report.checks))

        pipes = {
            pipe["pipe_id"]: pipe
            for pipe in result.quantities["pipes"]
        }
        first_flow = pipes["P1"]["flow_rate_m3_s"]
        second_flow = pipes["P2"]["flow_rate_m3_s"]

        self.assertGreater(first_flow, 0.0)
        self.assertGreater(second_flow, first_flow)
        self.assertAlmostEqual(
            second_flow / first_flow,
            2.0 ** 0.5,
            delta=1e-8,
        )

        nodes = {
            node["node_id"]: node
            for node in result.quantities["nodes"]
        }

        for source_id, sink_id in (("A", "B"), ("C", "D")):
            with self.subTest(component=(source_id, sink_id)):
                self.assertGreater(
                    nodes[source_id]["boundary_supply_m3_s"],
                    0.0,
                )
                self.assertLess(
                    nodes[sink_id]["boundary_supply_m3_s"],
                    0.0,
                )
                self.assertAlmostEqual(
                    nodes[source_id]["boundary_supply_m3_s"]
                    + nodes[sink_id]["boundary_supply_m3_s"],
                    0.0,
                    delta=1e-9,
                )

        quantities = dict(result.quantities)
        tampered_nodes = [
            dict(node)
            for node in quantities["nodes"]
        ]
        second_source = next(
            node for node in tampered_nodes
            if node["node_id"] == "C"
        )
        second_source["boundary_supply_m3_s"] += 0.01
        quantities["nodes"] = tampered_nodes
        tampered = replace(result, quantities=quantities)

        tampered_report = verify_fluid_result(
            "pipe_network",
            parameters,
            tampered,
        )

        self.assertFalse(tampered_report.passed)
        self.assertTrue(
            any(
                check.name == "node:C:boundary_supply" and not check.passed
                for check in tampered_report.checks
            )
        )

    def _pump_network_case(self):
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
            "gravity_m_s2": 9.80665,
            "head_tolerance_m": 1e-8,
            "flow_tolerance_m3_s": 1e-9,
            "max_iterations": 10000,
        }
        result = calculate_pipe_network(**parameters)
        return parameters, result

    def test_solver_rejects_pump_beyond_non_negative_head_curve(self):
        parameters, _ = self._pump_network_case()
        parameters["nodes"] = [
            {"id": "A", "fixed_head_m": 200.0},
            {"id": "B", "fixed_head_m": 95.0},
        ]

        with self.assertRaisesRegex(
            ArithmeticError,
            "Pump P1 operates beyond its non-negative-head curve",
        ):
            calculate_pipe_network(**parameters)

    def test_solver_rejects_pump_beyond_specified_operating_curve(self):
        parameters, _ = self._pump_network_case()
        parameters["nodes"] = [
            {"id": "A", "fixed_head_m": 10095.0},
            {"id": "B", "fixed_head_m": 95.0},
        ]
        parameters["pipes"][0]["pump_shutoff_head_m"] = 1.0
        parameters["pipes"][0]["pump_curve_coefficient_s2_per_m5"] = 1.0

        with self.assertRaisesRegex(
            ArithmeticError,
            "Pump P1 requires flow beyond its specified operating curve",
        ):
            calculate_pipe_network(**parameters)

    def test_zero_flow_pump_at_exact_shutoff_head_is_verified(self):
        parameters, _ = self._pump_network_case()
        parameters["nodes"] = [
            {"id": "A", "fixed_head_m": 90.0},
            {"id": "B", "fixed_head_m": 100.0},
        ]
        result = calculate_pipe_network(**parameters)

        self.assertEqual(
            result.quantities["pipes"][0]["flow_rate_m3_s"], 0.0
        )
        report = verify_fluid_result("pipe_network", parameters, result)
        self.assertTrue(report.passed, report.error)

    def test_zero_flow_pump_with_excess_opposing_head_is_verified(self):
        parameters, _ = self._pump_network_case()
        parameters["nodes"] = [
            {"id": "A", "fixed_head_m": 85.0},
            {"id": "B", "fixed_head_m": 100.0},
        ]
        result = calculate_pipe_network(**parameters)

        self.assertEqual(
            result.quantities["pipes"][0]["flow_rate_m3_s"], 0.0
        )
        report = verify_fluid_result("pipe_network", parameters, result)
        self.assertTrue(report.passed, report.error)

    def test_pumped_pipe_network_is_independently_verified(self):
        parameters, result = self._pump_network_case()

        report = verify_fluid_result("pipe_network", parameters, result)

        self.assertTrue(report.passed, report.error)
        self.assertGreater(
            result.quantities["pipes"][0]["flow_rate_m3_s"], 0.0
        )

    def test_pump_network_rejects_malformed_reported_pipe_values(self):
        parameters, result = self._pump_network_case()
        invalid_values = (
            True,
            False,
            "invalid",
            None,
            float("nan"),
            float("inf"),
            float("-inf"),
        )
        quantities_to_tamper = (
            "resistance_s2_per_m5",
            "flow_rate_m3_s",
            "velocity_m_s",
            "head_loss_m",
        )

        for quantity in quantities_to_tamper:
            for invalid_value in invalid_values:
                with self.subTest(
                    quantity=quantity,
                    invalid_value=invalid_value,
                ):
                    quantities = dict(result.quantities)
                    pipes = [dict(pipe) for pipe in quantities["pipes"]]
                    pipes[0][quantity] = invalid_value
                    quantities["pipes"] = pipes
                    tampered = replace(result, quantities=quantities)

                    report = verify_fluid_result(
                        "pipe_network", parameters, tampered
                    )

                    self.assertFalse(report.passed)


    def test_tampered_pump_velocity_and_head_loss_are_rejected(self):
        parameters, result = self._pump_network_case()

        for quantity, check_suffix in (
            ("velocity_m_s", ":velocity"),
            ("head_loss_m", ":head_loss"),
        ):
            with self.subTest(quantity=quantity):
                quantities = dict(result.quantities)
                pipes = [dict(pipe) for pipe in quantities["pipes"]]
                pipes[0][quantity] += 1.0
                quantities["pipes"] = pipes
                tampered = replace(result, quantities=quantities)

                report = verify_fluid_result(
                    "pipe_network", parameters, tampered
                )

                self.assertFalse(report.passed)
                self.assertTrue(
                    any(
                        check.name.endswith(check_suffix) and not check.passed
                        for check in report.checks
                    )
                )

    def test_two_parallel_pumps_are_independently_verified(self):
        parameters = {
            "nodes": [
                {"id": "A", "fixed_head_m": 100.0},
                {"id": "B", "fixed_head_m": 95.0},
            ],
            "pipes": [
                {
                    "id": pipe_id,
                    "start_node": "A",
                    "end_node": "B",
                    "friction_factor": 0.02,
                    "length_m": 100.0,
                    "diameter_m": 0.15,
                    "loss_coefficient": 0.0,
                    "pump_shutoff_head_m": 10.0,
                    "pump_curve_coefficient_s2_per_m5": 500.0,
                }
                for pipe_id in ("P1", "P2")
            ],
            "gravity_m_s2": 9.80665,
            "head_tolerance_m": 1e-8,
            "flow_tolerance_m3_s": 1e-9,
            "max_iterations": 10000,
        }

        result = calculate_pipe_network(**parameters)
        report = verify_fluid_result("pipe_network", parameters, result)

        self.assertTrue(report.passed, report.error)
        self.assertTrue(report.checks)
        self.assertTrue(all(check.passed for check in report.checks))

        pipes = {
            pipe["pipe_id"]: pipe
            for pipe in result.quantities["pipes"]
        }
        expected_branch_flow = (
            15.0 / (2176.923995195120 + 500.0)
        ) ** 0.5

        for pipe in pipes.values():
            self.assertAlmostEqual(
                pipe["flow_rate_m3_s"],
                expected_branch_flow,
                places=10,
            )

        self.assertAlmostEqual(
            pipes["P1"]["flow_rate_m3_s"],
            pipes["P2"]["flow_rate_m3_s"],
            places=12,
        )

    def test_two_pumped_branches_and_passive_bypass_are_independently_verified(self):
        common = {
            "friction_factor": 0.02,
            "length_m": 100.0,
            "diameter_m": 0.15,
            "loss_coefficient": 0.0,
        }

        def pipe(pipe_id, start, end, **extra):
            return {
                "id": pipe_id,
                "start_node": start,
                "end_node": end,
                **common,
                **extra,
            }

        parameters = {
            "nodes": [
                {"id": "A", "fixed_head_m": 100.0},
                {"id": "J1", "demand_m3_s": 0.0},
                {"id": "J2", "demand_m3_s": 0.0},
                {"id": "B", "fixed_head_m": 95.0},
            ],
            "pipes": [
                pipe(
                    "P1", "A", "J1",
                    pump_shutoff_head_m=8.0,
                    pump_curve_coefficient_s2_per_m5=300.0,
                ),
                pipe("P2", "J1", "B"),
                pipe(
                    "P3", "A", "J2",
                    pump_shutoff_head_m=12.0,
                    pump_curve_coefficient_s2_per_m5=700.0,
                ),
                pipe("P4", "J2", "B"),
                pipe("P5", "A", "B"),
            ],
            "gravity_m_s2": 9.80665,
            "head_tolerance_m": 1e-8,
            "flow_tolerance_m3_s": 1e-9,
            "max_iterations": 10000,
        }

        result = calculate_pipe_network(**parameters)
        report = verify_fluid_result("pipe_network", parameters, result)

        self.assertTrue(report.passed, report.error)
        self.assertTrue(report.checks)
        self.assertTrue(all(check.passed for check in report.checks))

        resistance = 2176.923995195120
        expected_flows = {
            "P1": (13.0 / (2.0 * resistance + 300.0)) ** 0.5,
            "P2": (13.0 / (2.0 * resistance + 300.0)) ** 0.5,
            "P3": (17.0 / (2.0 * resistance + 700.0)) ** 0.5,
            "P4": (17.0 / (2.0 * resistance + 700.0)) ** 0.5,
            "P5": (5.0 / resistance) ** 0.5,
        }

        for item in result.quantities["pipes"]:
            with self.subTest(pipe=item["pipe_id"]):
                self.assertAlmostEqual(
                    item["flow_rate_m3_s"],
                    expected_flows[item["pipe_id"]],
                    places=9,
                )

        quantities = dict(result.quantities)
        tampered_pipes = [
            dict(item)
            for item in quantities["pipes"]
        ]
        bypass = next(
            item for item in tampered_pipes
            if item["pipe_id"] == "P5"
        )
        bypass["flow_rate_m3_s"] += 0.01
        quantities["pipes"] = tampered_pipes

        tampered = replace(result, quantities=quantities)
        tampered_report = verify_fluid_result(
            "pipe_network",
            parameters,
            tampered,
        )
        self.assertFalse(tampered_report.passed)
        self.assertTrue(
            any(
                check.name == "pipe:P5:flow_rate" and not check.passed
                for check in tampered_report.checks
            )
        )
        for pipe_id in ("P1", "P3"):
            with self.subTest(tampered_pump=pipe_id):
                branch_quantities = dict(result.quantities)
                branch_pipes = [dict(item) for item in branch_quantities["pipes"]]
                branch = next(
                    item for item in branch_pipes
                    if item["pipe_id"] == pipe_id
                )
                branch["flow_rate_m3_s"] += 0.01
                branch_quantities["pipes"] = branch_pipes
                branch_result = replace(result, quantities=branch_quantities)
                branch_report = verify_fluid_result(
                    "pipe_network", parameters, branch_result
                )
                self.assertFalse(branch_report.passed)
                self.assertTrue(
                    any(
                        check.name == f"pipe:{pipe_id}:flow_rate"
                        and not check.passed
                        for check in branch_report.checks
                    )
                )

    def test_two_series_pumps_are_independently_verified(self):
        parameters = {
            "nodes": [
                {"id": "A", "fixed_head_m": 100.0},
                {"id": "J", "demand_m3_s": 0.0},
                {"id": "B", "fixed_head_m": 90.0},
            ],
            "pipes": [
                {
                    "id": pipe_id,
                    "start_node": start,
                    "end_node": end,
                    "friction_factor": 0.02,
                    "length_m": 100.0,
                    "diameter_m": 0.15,
                    "loss_coefficient": 0.0,
                    "pump_shutoff_head_m": 10.0,
                    "pump_curve_coefficient_s2_per_m5": 500.0,
                }
                for pipe_id, start, end in (
                    ("P1", "A", "J"),
                    ("P2", "J", "B"),
                )
            ],
            "gravity_m_s2": 9.80665,
            "head_tolerance_m": 1e-8,
            "flow_tolerance_m3_s": 1e-9,
            "max_iterations": 10000,
        }

        result = calculate_pipe_network(**parameters)
        report = verify_fluid_result("pipe_network", parameters, result)

        self.assertTrue(report.passed, report.error)
        self.assertTrue(report.checks)
        self.assertTrue(all(check.passed for check in report.checks))

        pipes = {
            pipe["pipe_id"]: pipe
            for pipe in result.quantities["pipes"]
        }
        expected_flow = (
            30.0 / (2.0 * 2176.923995195120 + 1000.0)
        ) ** 0.5

        for pipe in pipes.values():
            self.assertAlmostEqual(
                pipe["flow_rate_m3_s"],
                expected_flow,
                places=9,
            )

        self.assertAlmostEqual(
            pipes["P1"]["flow_rate_m3_s"],
            pipes["P2"]["flow_rate_m3_s"],
            places=10,
        )

        for pipe_id in ("P1", "P2"):
            with self.subTest(tampered_series_pump=pipe_id):
                quantities = dict(result.quantities)
                tampered_pipes = [
                    dict(item) for item in quantities["pipes"]
                ]
                pump = next(
                    item for item in tampered_pipes
                    if item["pipe_id"] == pipe_id
                )
                pump["flow_rate_m3_s"] += 0.01
                quantities["pipes"] = tampered_pipes
                tampered = replace(result, quantities=quantities)
                tampered_report = verify_fluid_result(
                    "pipe_network", parameters, tampered
                )
                self.assertFalse(tampered_report.passed)
                self.assertTrue(
                    any(
                        check.name == f"pipe:{pipe_id}:flow_rate"
                        and not check.passed
                        for check in tampered_report.checks
                    )
                )

    def test_unequal_parallel_pumps_are_independently_verified(self):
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
                {
                    "id": "P2",
                    "start_node": "A",
                    "end_node": "B",
                    "friction_factor": 0.02,
                    "length_m": 100.0,
                    "diameter_m": 0.15,
                    "loss_coefficient": 0.0,
                    "pump_shutoff_head_m": 8.0,
                    "pump_curve_coefficient_s2_per_m5": 300.0,
                },
            ],
            "gravity_m_s2": 9.80665,
            "head_tolerance_m": 1e-8,
            "flow_tolerance_m3_s": 1e-9,
            "max_iterations": 10000,
        }

        result = calculate_pipe_network(**parameters)
        report = verify_fluid_result("pipe_network", parameters, result)

        self.assertTrue(report.passed, report.error)
        self.assertTrue(report.checks)
        self.assertTrue(all(check.passed for check in report.checks))

        pipes = {
            pipe["pipe_id"]: pipe
            for pipe in result.quantities["pipes"]
        }
        resistance = 2176.923995195120
        expected_flows = {
            "P1": (15.0 / (resistance + 500.0)) ** 0.5,
            "P2": (13.0 / (resistance + 300.0)) ** 0.5,
        }

        for pipe_id, expected_flow in expected_flows.items():
            self.assertAlmostEqual(
                pipes[pipe_id]["flow_rate_m3_s"],
                expected_flow,
                places=9,
            )

        self.assertNotAlmostEqual(
            pipes["P1"]["flow_rate_m3_s"],
            pipes["P2"]["flow_rate_m3_s"],
            places=6,
        )

        for pipe_id in ("P1", "P2"):
            with self.subTest(tampered_unequal_pump=pipe_id):
                quantities = dict(result.quantities)
                tampered_pipes = [
                    dict(item) for item in quantities["pipes"]
                ]
                pump = next(
                    item for item in tampered_pipes
                    if item["pipe_id"] == pipe_id
                )
                pump["flow_rate_m3_s"] += 0.01
                quantities["pipes"] = tampered_pipes
                tampered = replace(result, quantities=quantities)
                tampered_report = verify_fluid_result(
                    "pipe_network", parameters, tampered
                )
                self.assertFalse(tampered_report.passed)
                self.assertTrue(
                    any(
                        check.name == f"pipe:{pipe_id}:flow_rate"
                        and not check.passed
                        for check in tampered_report.checks
                    )
                )

    def test_unequal_parallel_pumps_and_pipe_resistances_are_independently_verified(self):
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
                {
                    "id": "P2",
                    "start_node": "A",
                    "end_node": "B",
                    "friction_factor": 0.025,
                    "length_m": 140.0,
                    "diameter_m": 0.12,
                    "loss_coefficient": 0.0,
                    "pump_shutoff_head_m": 8.0,
                    "pump_curve_coefficient_s2_per_m5": 300.0,
                },
            ],
            "gravity_m_s2": 9.80665,
            "head_tolerance_m": 1e-8,
            "flow_tolerance_m3_s": 1e-9,
            "max_iterations": 10000,
        }

        result = calculate_pipe_network(**parameters)
        report = verify_fluid_result("pipe_network", parameters, result)

        self.assertTrue(report.passed, report.error)
        self.assertTrue(report.checks)
        self.assertTrue(all(check.passed for check in report.checks))

        pipes = {
            pipe["pipe_id"]: pipe
            for pipe in result.quantities["pipes"]
        }
        gravity = parameters["gravity_m_s2"]

        for inputs in parameters["pipes"]:
            pipe_id = inputs["id"]
            resistance = (
                8.0
                * inputs["friction_factor"]
                * inputs["length_m"]
                / (
                    gravity
                    * 3.141592653589793**2
                    * inputs["diameter_m"]**5
                )
            )
            expected_flow = (
                (
                    5.0 + inputs["pump_shutoff_head_m"]
                )
                / (
                    resistance
                    + inputs["pump_curve_coefficient_s2_per_m5"]
                )
            ) ** 0.5
            self.assertAlmostEqual(
                pipes[pipe_id]["resistance_s2_per_m5"],
                resistance,
                places=7,
            )
            self.assertAlmostEqual(
                pipes[pipe_id]["flow_rate_m3_s"],
                expected_flow,
                places=9,
            )

        self.assertNotAlmostEqual(
            pipes["P1"]["resistance_s2_per_m5"],
            pipes["P2"]["resistance_s2_per_m5"],
            places=3,
        )
        self.assertNotAlmostEqual(
            pipes["P1"]["flow_rate_m3_s"],
            pipes["P2"]["flow_rate_m3_s"],
            places=6,
        )

        quantities = dict(result.quantities)
        tampered_pipes = [
            dict(item)
            for item in quantities["pipes"]
        ]
        tampered_pipes[0]["flow_rate_m3_s"] += 0.01
        quantities["pipes"] = tampered_pipes

        tampered = replace(result, quantities=quantities)
        tampered_report = verify_fluid_result(
            "pipe_network",
            parameters,
            tampered,
        )

        self.assertFalse(tampered_report.passed)

    def test_unequal_parallel_pumps_feed_shared_demanded_junction_are_independently_verified(self):
        common = {
            "friction_factor": 0.02,
            "length_m": 100.0,
            "diameter_m": 0.15,
            "loss_coefficient": 0.0,
        }

        def pipe(pipe_id, start, end, **extra):
            return {
                "id": pipe_id,
                "start_node": start,
                "end_node": end,
                **common,
                **extra,
            }

        parameters = {
            "nodes": [
                {"id": "A", "fixed_head_m": 100.0},
                {"id": "J", "demand_m3_s": 0.01},
                {"id": "B", "fixed_head_m": 95.0},
            ],
            "pipes": [
                pipe(
                    "P1", "A", "J",
                    pump_shutoff_head_m=8.0,
                    pump_curve_coefficient_s2_per_m5=300.0,
                ),
                pipe(
                    "P2", "A", "J",
                    pump_shutoff_head_m=12.0,
                    pump_curve_coefficient_s2_per_m5=700.0,
                ),
                pipe("P3", "J", "B"),
            ],
            "gravity_m_s2": 9.80665,
            "head_tolerance_m": 1e-8,
            "flow_tolerance_m3_s": 1e-9,
            "max_iterations": 10000,
        }

        result = calculate_pipe_network(**parameters)
        report = verify_fluid_result("pipe_network", parameters, result)

        self.assertTrue(report.passed, report.error)
        self.assertTrue(report.checks)
        self.assertTrue(all(check.passed for check in report.checks))

        expected_head = 105.48890419273883
        expected_flows = {
            "P1": 0.03184016438524995,
            "P2": 0.04757325296619777,
            "P3": 0.06941341735144776,
        }

        pipes = {
            item["pipe_id"]: item
            for item in result.quantities["pipes"]
        }
        nodes = {
            item["node_id"]: item
            for item in result.quantities["nodes"]
        }

        self.assertAlmostEqual(
            nodes["J"]["hydraulic_head_m"],
            expected_head,
            places=7,
        )

        for pipe_id, expected_flow in expected_flows.items():
            with self.subTest(pipe=pipe_id):
                self.assertAlmostEqual(
                    pipes[pipe_id]["flow_rate_m3_s"],
                    expected_flow,
                    places=9,
                )

        self.assertAlmostEqual(
            pipes["P1"]["flow_rate_m3_s"]
            + pipes["P2"]["flow_rate_m3_s"],
            pipes["P3"]["flow_rate_m3_s"] + 0.01,
            places=9,
        )
        self.assertAlmostEqual(
            nodes["J"]["continuity_residual_m3_s"],
            0.0,
            delta=1e-9,
        )
        self.assertAlmostEqual(
            nodes["A"]["boundary_supply_m3_s"],
            expected_flows["P1"] + expected_flows["P2"],
            places=9,
        )
        self.assertAlmostEqual(
            nodes["B"]["boundary_supply_m3_s"],
            -expected_flows["P3"],
            places=9,
        )

        quantities = dict(result.quantities)
        tampered_pipes = [
            dict(item)
            for item in quantities["pipes"]
        ]
        pump = next(
            item for item in tampered_pipes
            if item["pipe_id"] == "P2"
        )
        pump["flow_rate_m3_s"] += 0.01
        quantities["pipes"] = tampered_pipes

        tampered = replace(result, quantities=quantities)
        tampered_report = verify_fluid_result(
            "pipe_network",
            parameters,
            tampered,
        )

        self.assertFalse(tampered_report.passed)

    def test_pumped_branch_and_passive_bypass_are_independently_verified(self):
        parameters = {
            "nodes": [
                {"id": "A", "fixed_head_m": 100.0},
                {"id": "J", "demand_m3_s": 0.0},
                {"id": "B", "fixed_head_m": 95.0},
            ],
            "pipes": [
                {
                    "id": "P1",
                    "start_node": "A",
                    "end_node": "J",
                    "friction_factor": 0.02,
                    "length_m": 100.0,
                    "diameter_m": 0.15,
                    "loss_coefficient": 0.0,
                    "pump_shutoff_head_m": 10.0,
                    "pump_curve_coefficient_s2_per_m5": 500.0,
                },
                {
                    "id": "P2",
                    "start_node": "J",
                    "end_node": "B",
                    "friction_factor": 0.02,
                    "length_m": 100.0,
                    "diameter_m": 0.15,
                    "loss_coefficient": 0.0,
                },
                {
                    "id": "P3",
                    "start_node": "A",
                    "end_node": "B",
                    "friction_factor": 0.02,
                    "length_m": 100.0,
                    "diameter_m": 0.15,
                    "loss_coefficient": 0.0,
                },
            ],
            "gravity_m_s2": 9.80665,
            "head_tolerance_m": 1e-8,
            "flow_tolerance_m3_s": 1e-9,
            "max_iterations": 10000,
        }

        result = calculate_pipe_network(**parameters)
        report = verify_fluid_result("pipe_network", parameters, result)

        self.assertTrue(report.passed, report.error)
        self.assertTrue(report.checks)
        self.assertTrue(all(check.passed for check in report.checks))

        pipes = {
            pipe["pipe_id"]: pipe
            for pipe in result.quantities["pipes"]
        }
        resistance = 2176.923995195120
        expected_pumped_flow = (
            15.0 / (2.0 * resistance + 500.0)
        ) ** 0.5
        expected_bypass_flow = (5.0 / resistance) ** 0.5

        self.assertAlmostEqual(
            pipes["P1"]["flow_rate_m3_s"],
            expected_pumped_flow,
            places=9,
        )
        self.assertAlmostEqual(
            pipes["P2"]["flow_rate_m3_s"],
            expected_pumped_flow,
            places=9,
        )
        self.assertAlmostEqual(
            pipes["P3"]["flow_rate_m3_s"],
            expected_bypass_flow,
            places=9,
        )

        quantities = dict(result.quantities)
        tampered_pipes = [
            dict(pipe)
            for pipe in quantities["pipes"]
        ]
        bypass = next(
            pipe for pipe in tampered_pipes
            if pipe["pipe_id"] == "P3"
        )
        bypass["flow_rate_m3_s"] += 0.01
        quantities["pipes"] = tampered_pipes

        tampered = replace(result, quantities=quantities)
        tampered_report = verify_fluid_result(
            "pipe_network",
            parameters,
            tampered,
        )

        self.assertFalse(tampered_report.passed)
        self.assertTrue(
            any(
                check.name == "pipe:P3:flow_rate" and not check.passed
                for check in tampered_report.checks
            )
        )

    def test_tampered_pump_flow_is_rejected(self):
        parameters, result = self._pump_network_case()
        quantities = dict(result.quantities)
        pipes = [dict(pipe) for pipe in quantities["pipes"]]
        pipes[0]["flow_rate_m3_s"] += 0.01
        quantities["pipes"] = pipes
        tampered = replace(result, quantities=quantities)

        report = verify_fluid_result("pipe_network", parameters, tampered)

        self.assertFalse(report.passed)
        self.assertTrue(
            any(
                check.name == "pipe:P1:energy_balance" and not check.passed
                for check in report.checks
            )
        )

    def test_zero_reported_flow_for_operating_pump_is_rejected(self):
        parameters, result = self._pump_network_case()
        quantities = dict(result.quantities)
        pipes = [dict(pipe) for pipe in quantities["pipes"]]
        pipes[0]["flow_rate_m3_s"] = 0.0
        quantities["pipes"] = pipes
        tampered = replace(result, quantities=quantities)

        report = verify_fluid_result("pipe_network", parameters, tampered)

        self.assertFalse(report.passed)
        self.assertIn("zero flow without sufficient shut-off head", report.error)

    def test_pump_flow_beyond_zero_head_curve_is_rejected(self):
        parameters, result = self._pump_network_case()
        quantities = dict(result.quantities)
        pipes = [dict(pipe) for pipe in quantities["pipes"]]
        pipes[0]["flow_rate_m3_s"] = 0.2
        quantities["pipes"] = pipes
        tampered = replace(result, quantities=quantities)

        report = verify_fluid_result("pipe_network", parameters, tampered)

        self.assertFalse(report.passed)
        self.assertIn("non-negative-head curve", report.error)

    def test_reverse_flow_through_pump_is_rejected(self):
        parameters, result = self._pump_network_case()
        quantities = dict(result.quantities)
        pipes = [dict(pipe) for pipe in quantities["pipes"]]
        pipes[0]["flow_rate_m3_s"] = -0.01
        quantities["pipes"] = pipes
        tampered = replace(result, quantities=quantities)

        report = verify_fluid_result("pipe_network", parameters, tampered)

        self.assertFalse(report.passed)
        self.assertIn("reverse flow", report.error)

    def test_incomplete_pump_curve_is_rejected_by_verifier(self):
        parameters, result = self._pump_network_case()
        invalid_parameters = {
            **parameters,
            "pipes": [
                {
                    key: value
                    for key, value in parameters["pipes"][0].items()
                    if key != "pump_curve_coefficient_s2_per_m5"
                }
            ],
        }

        report = verify_fluid_result(
            "pipe_network", invalid_parameters, result
        )

        self.assertFalse(report.passed)
        self.assertIn("Incomplete pump curve", report.error)

    def test_pipe_network_reverse_flow_is_independently_verified(self):
        parameters, _ = self.cases["pipe_network"]

        reverse_parameters = {
            **parameters,
            "nodes": [
                {
                    "id": "A",
                    "fixed_head_m": 95.0,
                },
                {
                    "id": "B",
                    "fixed_head_m": 100.0,
                },
            ],
        }

        reverse_result = calculate_pipe_network(
            **reverse_parameters
        )

        report = verify_fluid_result(
            "pipe_network",
            reverse_parameters,
            reverse_result,
        )

        self.assertTrue(report.passed, report.error)

        reverse_flow = (
            reverse_result.quantities["pipes"][0]["flow_rate_m3_s"]
        )

        self.assertLess(reverse_flow, 0.0)
        self.assertAlmostEqual(
            reverse_flow,
            -0.047925137654,
            places=9,
        )

    def test_pipe_network_junction_continuity_is_independently_verified(self):
        parameters = {
            "nodes": [
                {
                    "id": "A",
                    "fixed_head_m": 100.0,
                },
                {
                    "id": "J",
                    "demand_m3_s": 0.01,
                },
                {
                    "id": "B",
                    "fixed_head_m": 95.0,
                },
            ],
            "pipes": [
                {
                    "id": "P1",
                    "start_node": "A",
                    "end_node": "J",
                    "friction_factor": 0.02,
                    "length_m": 50.0,
                    "diameter_m": 0.15,
                    "loss_coefficient": 0.0,
                },
                {
                    "id": "P2",
                    "start_node": "J",
                    "end_node": "B",
                    "friction_factor": 0.02,
                    "length_m": 50.0,
                    "diameter_m": 0.15,
                    "loss_coefficient": 0.0,
                },
            ],
            "gravity_m_s2": 9.80665,
            "head_tolerance_m": 1e-8,
            "flow_tolerance_m3_s": 1e-9,
            "max_iterations": 10000,
        }

        result = calculate_pipe_network(**parameters)

        report = verify_fluid_result(
            "pipe_network",
            parameters,
            result,
        )

        self.assertTrue(report.passed, report.error)

        pipes = result.quantities["pipes"]
        upstream_flow = pipes[0]["flow_rate_m3_s"]
        downstream_flow = pipes[1]["flow_rate_m3_s"]

        self.assertGreater(upstream_flow, 0.0)
        self.assertGreater(downstream_flow, 0.0)

        self.assertAlmostEqual(
            upstream_flow - downstream_flow,
            0.01,
            delta=1e-9,
        )

        junction = next(
            node
            for node in result.quantities["nodes"]
            if node["node_id"] == "J"
        )

        self.assertLessEqual(
            abs(junction["continuity_residual_m3_s"]),
            1e-9,
        )

        for invalid_residual in (
            float("nan"),
            float("inf"),
            float("-inf"),
            True,
            False,
            "invalid",
        ):
            with self.subTest(invalid_residual=invalid_residual):
                quantities = dict(result.quantities)
                nodes = [dict(node) for node in quantities["nodes"]]
                junction = next(node for node in nodes if node["node_id"] == "J")
                junction["continuity_residual_m3_s"] = invalid_residual
                quantities["nodes"] = nodes
                tampered = replace(result, quantities=quantities)

                tampered_report = verify_fluid_result(
                    "pipe_network", parameters, tampered
                )

                self.assertFalse(tampered_report.passed)
                self.assertTrue(
                    any(
                        check.name == "node:J:reported_residual"
                        and not check.passed
                        for check in tampered_report.checks
                    )
                )

        quantities = dict(result.quantities)
        nodes = [dict(node) for node in quantities["nodes"]]
        junction = next(node for node in nodes if node["node_id"] == "J")
        junction["continuity_residual_m3_s"] += 0.01
        quantities["nodes"] = nodes
        tampered = replace(result, quantities=quantities)

        tampered_report = verify_fluid_result(
            "pipe_network", parameters, tampered
        )

        self.assertFalse(tampered_report.passed)
        self.assertTrue(
            any(
                check.name == "node:J:reported_residual"
                and not check.passed
                for check in tampered_report.checks
            )
        )

    def test_pipe_network_junction_injection_is_independently_verified(self):
        parameters = {
            "nodes": [
                {"id": "A", "fixed_head_m": 100.0},
                {"id": "J", "demand_m3_s": -0.01},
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
                    "loss_coefficient": 0.0,
                },
                {
                    "id": "P2",
                    "start_node": "J",
                    "end_node": "B",
                    "friction_factor": 0.02,
                    "length_m": 50.0,
                    "diameter_m": 0.15,
                    "loss_coefficient": 0.0,
                },
            ],
            "gravity_m_s2": 9.80665,
            "head_tolerance_m": 1e-8,
            "flow_tolerance_m3_s": 1e-9,
            "max_iterations": 10000,
        }

        result = calculate_pipe_network(**parameters)

        report = verify_fluid_result(
            "pipe_network",
            parameters,
            result,
        )

        self.assertTrue(report.passed, report.error)

        pipes = result.quantities["pipes"]
        upstream_flow = pipes[0]["flow_rate_m3_s"]
        downstream_flow = pipes[1]["flow_rate_m3_s"]

        self.assertAlmostEqual(
            downstream_flow - upstream_flow,
            0.01,
            delta=1e-9,
        )

        quantities = dict(result.quantities)
        nodes = [dict(node) for node in quantities["nodes"]]
        junction = next(node for node in nodes if node["node_id"] == "J")
        junction["hydraulic_head_m"] += 1.0
        quantities["nodes"] = nodes
        tampered = replace(result, quantities=quantities)

        tampered_report = verify_fluid_result(
            "pipe_network", parameters, tampered
        )

        self.assertFalse(tampered_report.passed)
        self.assertTrue(
            any(
                check.name in (
                    "pipe:P1:energy_balance",
                    "pipe:P2:energy_balance",
                )
                and not check.passed
                for check in tampered_report.checks
            )
        )

    def test_pipe_network_tampered_junction_injection_demand_is_rejected(self):
        parameters = {
            "nodes": [
                {"id": "A", "fixed_head_m": 100.0},
                {"id": "J", "demand_m3_s": -0.01},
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
                    "loss_coefficient": 0.0,
                },
                {
                    "id": "P2",
                    "start_node": "J",
                    "end_node": "B",
                    "friction_factor": 0.02,
                    "length_m": 50.0,
                    "diameter_m": 0.15,
                    "loss_coefficient": 0.0,
                },
            ],
            "gravity_m_s2": 9.80665,
            "head_tolerance_m": 1e-8,
            "flow_tolerance_m3_s": 1e-9,
            "max_iterations": 10000,
        }
        result = calculate_pipe_network(**parameters)

        quantities = dict(result.quantities)
        nodes = [dict(node) for node in quantities["nodes"]]
        junction = next(node for node in nodes if node["node_id"] == "J")
        junction["demand_m3_s"] = -0.02
        quantities["nodes"] = nodes
        tampered = replace(result, quantities=quantities)

        report = verify_fluid_result("pipe_network", parameters, tampered)

        self.assertFalse(report.passed)
        self.assertTrue(
            any(
                check.name == "node:J:demand" and not check.passed
                for check in report.checks
            )
        )

    def test_pipe_network_missing_nested_records_are_rejected(self):
        parameters, result = self.cases["pipe_network"]

        for field in ("nodes", "pipes"):
            with self.subTest(field=field):
                quantities = dict(result.quantities)
                quantities.pop(field)

                tampered = replace(
                    result,
                    quantities=quantities,
                )

                report = verify_fluid_result(
                    "pipe_network",
                    parameters,
                    tampered,
                )

                self.assertFalse(report.passed)

    def test_pipe_network_malformed_nested_records_are_rejected(self):
        parameters, result = self.cases["pipe_network"]

        malformed_values = [
            None,
            "invalid",
            {},
            [None],
            [{}],
        ]

        for field in ("nodes", "pipes"):
            for malformed in malformed_values:
                with self.subTest(field=field, malformed=malformed):
                    quantities = dict(result.quantities)
                    quantities[field] = malformed

                    tampered = replace(
                        result,
                        quantities=quantities,
                    )

                    report = verify_fluid_result(
                        "pipe_network",
                        parameters,
                        tampered,
                    )

                    self.assertFalse(report.passed)

    def test_pipe_network_tampered_metadata_is_rejected(self):
        parameters, result = self.cases["pipe_network"]

        mutations = {
            "iterations": parameters["max_iterations"] + 1,
            "node_count": result.quantities["node_count"] + 1,
            "pipe_count": result.quantities["pipe_count"] + 1,
            "maximum_junction_residual_m3_s": (
                result.quantities["maximum_junction_residual_m3_s"] + 1.0
            ),
        }

        for field, value in mutations.items():
            with self.subTest(field=field):
                quantities = dict(result.quantities)
                quantities[field] = value

                tampered = replace(
                    result,
                    quantities=quantities,
                )

                report = verify_fluid_result(
                    "pipe_network",
                    parameters,
                    tampered,
                )

                self.assertFalse(report.passed)

    def test_pipe_network_invalid_iteration_metadata_is_rejected(self):
        parameters, result = self.cases["pipe_network"]

        invalid_values = [
            -1,
            parameters["max_iterations"] + 1,
            True,
            1.5,
            float("nan"),
        ]

        for value in invalid_values:
            with self.subTest(value=value):
                quantities = dict(result.quantities)
                quantities["iterations"] = value

                tampered = replace(
                    result,
                    quantities=quantities,
                )

                report = verify_fluid_result(
                    "pipe_network",
                    parameters,
                    tampered,
                )

                self.assertFalse(report.passed)

    def test_pipe_network_invalid_verifier_parameters_are_rejected(self):
        parameters, result = self.cases["pipe_network"]

        invalid_cases = [
            {"gravity_m_s2": 0.0},
            {"head_tolerance_m": 0.0},
            {"flow_tolerance_m3_s": -1.0},
            {"max_iterations": 0},
            {"max_iterations": 1.5},
            {"nodes": []},
            {"pipes": []},
        ]

        for override in invalid_cases:
            with self.subTest(override=override):
                invalid_parameters = {
                    **parameters,
                    **override,
                }

                report = verify_fluid_result(
                    "pipe_network",
                    invalid_parameters,
                    result,
                )

                self.assertFalse(report.passed)

    def test_tampered_pipe_network_boundary_supply_is_rejected(self):
        parameters, result = self.cases["pipe_network"]

        quantities = dict(result.quantities)
        nodes = [dict(node) for node in quantities["nodes"]]

        boundary = next(
            node for node in nodes
            if node["node_type"] == "boundary"
        )
        boundary["boundary_supply_m3_s"] += 1.0
        quantities["nodes"] = nodes

        tampered = replace(result, quantities=quantities)
        report = verify_fluid_result(
            "pipe_network",
            parameters,
            tampered,
        )

        self.assertFalse(report.passed)
        self.assertTrue(
            any(
                check.name.endswith(":boundary_supply") and not check.passed
                for check in report.checks
            )
        )

    def test_tampered_pipe_network_outputs_are_rejected(self):
        parameters, result = self.cases["pipe_network"]

        for quantity, expected_check in (
            ("flow_rate_m3_s", "pipe:P1:flow_rate"),
            ("velocity_m_s", "pipe:P1:velocity"),
            ("head_loss_m", "pipe:P1:head_loss"),
            ("resistance_s2_per_m5", "pipe:P1:resistance"),
        ):
            with self.subTest(quantity=quantity):
                quantities = dict(result.quantities)
                pipes = [
                    dict(pipe)
                    for pipe in quantities["pipes"]
                ]
                pipes[0][quantity] += 1.0
                quantities["pipes"] = pipes

                tampered = replace(
                    result,
                    quantities=quantities,
                )

                report = verify_fluid_result(
                    "pipe_network",
                    parameters,
                    tampered,
                )

                self.assertFalse(report.passed)

                self.assertIn(
                    expected_check,
                    {
                        check.name
                        for check in report.checks
                        if not check.passed
                    },
                )

    def test_tampered_pipe_network_node_heads_are_rejected(self):
        parameters, result = self.cases["pipe_network"]

        quantities = dict(result.quantities)
        nodes = [
            dict(node)
            for node in quantities["nodes"]
        ]
        nodes[0]["hydraulic_head_m"] += 1.0
        quantities["nodes"] = nodes

        tampered = replace(
            result,
            quantities=quantities,
        )

        report = verify_fluid_result(
            "pipe_network",
            parameters,
            tampered,
        )

        self.assertFalse(report.passed)

    def test_darcy_verifier_handles_intermediate_length_diameter_overflow(self):
        parameters = {
            "darcy_friction_factor": 1e-308,
            "pipe_length_m": 1e308,
            "pipe_diameter_m": 1e-308,
            "velocity_m_s": 1.0,
            "density_kg_m3": 1.0,
            "gravity_m_s2": 1.0,
        }
        result = calculate_darcy_weisbach_head_loss(**parameters)

        report = verify_fluid_result(
            "darcy_weisbach_head_loss",
            parameters,
            result,
        )

        self.assertTrue(report.passed, report.error)

    def test_darcy_verifier_handles_intermediate_density_gravity_overflow(self):
        parameters = {
            "darcy_friction_factor": 1.0,
            "pipe_length_m": 1.0,
            "pipe_diameter_m": 1.0,
            "velocity_m_s": 2.0 ** 0.5,
            "density_kg_m3": 1e308,
            "gravity_m_s2": 1e307,
        }
        result = calculate_darcy_weisbach_head_loss(**parameters)

        report = verify_fluid_result(
            "darcy_weisbach_head_loss",
            parameters,
            result,
        )

        self.assertTrue(report.passed, report.error)

    def test_darcy_verifier_accepts_zero_velocity(self):
        parameters = {
            "darcy_friction_factor": 0.02,
            "pipe_length_m": 10.0,
            "pipe_diameter_m": 0.1,
            "velocity_m_s": 0.0,
            "density_kg_m3": 1000.0,
            "gravity_m_s2": 9.80665,
        }

        result = calculate_darcy_weisbach_head_loss(**parameters)

        report = verify_fluid_result(
            "darcy_weisbach_head_loss",
            parameters,
            result,
        )

        self.assertTrue(report.passed, report.error)
        self.assertEqual(result.quantities["friction_head_loss_m"], 0.0)
        self.assertEqual(result.quantities["pressure_drop_pa"], 0.0)

    def test_darcy_verifier_rejects_unrepresentable_positive_result(self):
        parameters = {
            "darcy_friction_factor": 1.0,
            "pipe_length_m": 1e308,
            "pipe_diameter_m": 1e-308,
            "velocity_m_s": 1e308,
            "density_kg_m3": 1.0,
            "gravity_m_s2": 1.0,
        }

        _, result = self.cases["darcy_weisbach_head_loss"]

        report = verify_fluid_result(
            "darcy_weisbach_head_loss",
            parameters,
            result,
        )

        self.assertFalse(report.passed)
        self.assertIsNotNone(report.error)
        self.assertIn("outside the representable positive float range", report.error)

    def test_darcy_weisbach_head_loss_is_independently_verified(self):
        parameters, result = self.cases["darcy_weisbach_head_loss"]

        report = verify_fluid_result(
            "darcy_weisbach_head_loss",
            parameters,
            result,
        )

        self.assertTrue(report.passed, report.error)
        self.assertTrue(report.checks)
        self.assertTrue(
            all(check.passed for check in report.checks)
        )

    def test_tampered_darcy_weisbach_outputs_are_rejected(self):
        parameters, result = self.cases["darcy_weisbach_head_loss"]

        for quantity in (
            "friction_head_loss_m",
            "pressure_drop_pa",
        ):
            with self.subTest(quantity=quantity):
                tampered_result = replace(
                    result,
                    quantities={
                        **result.quantities,
                        quantity: result.quantities[quantity] + 1.0,
                    },
                )

                report = verify_fluid_result(
                    "darcy_weisbach_head_loss",
                    parameters,
                    tampered_result,
                )

                self.assertFalse(report.passed)

    def test_darcy_weisbach_wrong_units_are_rejected(self):
        parameters, result = self.cases["darcy_weisbach_head_loss"]

        units = dict(result.units)
        units["friction_head_loss_m"] = "Pa"

        tampered_result = replace(
            result,
            units=units,
        )

        report = verify_fluid_result(
            "darcy_weisbach_head_loss",
            parameters,
            tampered_result,
        )

        self.assertFalse(report.passed)
        self.assertIn("units", report.error.lower())

    def test_tampered_darcy_weisbach_input_quantities_are_rejected(self):
        parameters, result = self.cases["darcy_weisbach_head_loss"]

        for quantity in (
            "darcy_friction_factor",
            "pipe_length_m",
            "pipe_diameter_m",
            "velocity_m_s",
            "density_kg_m3",
            "gravity_m_s2",
        ):
            with self.subTest(quantity=quantity):
                tampered_result = replace(
                    result,
                    quantities={
                        **result.quantities,
                        quantity: result.quantities[quantity] + 1.0,
                    },
                )

                report = verify_fluid_result(
                    "darcy_weisbach_head_loss",
                    parameters,
                    tampered_result,
                )

                self.assertFalse(report.passed)

    def test_darcy_weisbach_missing_and_extra_parameters_are_rejected(self):
        parameters, result = self.cases["darcy_weisbach_head_loss"]

        missing = dict(parameters)
        missing.pop("pipe_diameter_m")

        extra = {
            **parameters,
            "unexpected": 123,
        }

        for invalid_parameters in (missing, extra):
            with self.subTest(parameters=invalid_parameters):
                report = verify_fluid_result(
                    "darcy_weisbach_head_loss",
                    invalid_parameters,
                    result,
                )

                self.assertFalse(report.passed)

    def test_minor_head_loss_is_independently_verified(self):
        parameters, result = self.cases["minor_head_loss"]

        report = verify_fluid_result(
            "minor_head_loss",
            parameters,
            result,
        )

        self.assertTrue(report.passed, report.error)
        self.assertTrue(report.checks)
        self.assertTrue(all(check.passed for check in report.checks))

    def test_tampered_minor_head_loss_outputs_are_rejected(self):
        parameters, result = self.cases["minor_head_loss"]

        for quantity in ("minor_head_loss_m", "pressure_drop_pa"):
            with self.subTest(quantity=quantity):
                tampered_result = replace(
                    result,
                    quantities={
                        **result.quantities,
                        quantity: result.quantities[quantity] + 1.0,
                    },
                )

                report = verify_fluid_result(
                    "minor_head_loss",
                    parameters,
                    tampered_result,
                )

                self.assertFalse(report.passed)

    def test_minor_head_loss_zero_coefficient_and_velocity_are_verified(self):
        cases = [
            {
                "loss_coefficient": 0.0,
                "velocity_m_s": 3.0,
                "density_kg_m3": 1000.0,
                "gravity_m_s2": 9.80665,
            },
            {
                "loss_coefficient": 2.5,
                "velocity_m_s": 0.0,
                "density_kg_m3": 1000.0,
                "gravity_m_s2": 9.80665,
            },
            {
                "loss_coefficient": 0.0,
                "velocity_m_s": 0.0,
                "density_kg_m3": 1000.0,
                "gravity_m_s2": 9.80665,
            },
        ]

        for parameters in cases:
            with self.subTest(parameters=parameters):
                result = calculate_minor_head_loss(**parameters)

                report = verify_fluid_result(
                    "minor_head_loss",
                    parameters,
                    result,
                )

                self.assertTrue(report.passed, report.error)
                self.assertEqual(
                    result.quantities["minor_head_loss_m"],
                    0.0,
                )
                self.assertEqual(
                    result.quantities["pressure_drop_pa"],
                    0.0,
                )

    def test_invalid_minor_head_loss_inputs_are_rejected(self):
        parameters, result = self.cases["minor_head_loss"]

        invalid_values = [
            -1,
            True,
            float("nan"),
            float("inf"),
            float("-inf"),
            "3.0",
            None,
        ]

        for parameter_name in (
            "loss_coefficient",
            "velocity_m_s",
            "density_kg_m3",
            "gravity_m_s2",
        ):
            for value in invalid_values:
                invalid_parameters = dict(parameters)
                invalid_parameters[parameter_name] = value

                with self.subTest(
                    parameter=parameter_name,
                    value=value,
                ):
                    report = verify_fluid_result(
                        "minor_head_loss",
                        invalid_parameters,
                        result,
                    )

                    self.assertFalse(report.passed)

    def test_minor_head_loss_missing_and_extra_parameters_are_rejected(self):
        parameters, result = self.cases["minor_head_loss"]

        missing = dict(parameters)
        missing.pop("loss_coefficient")

        extra = {
            **parameters,
            "unexpected": 123,
        }

        for invalid_parameters in (missing, extra):
            with self.subTest(parameters=invalid_parameters):
                report = verify_fluid_result(
                    "minor_head_loss",
                    invalid_parameters,
                    result,
                )

                self.assertFalse(report.passed)

    def test_equivalent_pipe_resistance_methods_are_independently_verified(self):
        methods = (
            "equivalent_pipe_resistance_series",
            "equivalent_pipe_resistance_parallel",
        )

        for method in methods:
            with self.subTest(method=method):
                parameters, result = self.cases[method]

                report = verify_fluid_result(
                    method,
                    parameters,
                    result,
                )

                self.assertTrue(report.passed, report.error)
                self.assertTrue(report.checks)
                self.assertTrue(
                    all(check.passed for check in report.checks)
                )

    def test_tampered_equivalent_pipe_resistance_outputs_are_rejected(self):
        methods = (
            "equivalent_pipe_resistance_series",
            "equivalent_pipe_resistance_parallel",
        )

        for method in methods:
            parameters, result = self.cases[method]

            quantities_to_tamper = [
                "equivalent_resistance_s2_per_m5",
                "pipe_1_resistance_s2_per_m5",
                "pipe_2_resistance_s2_per_m5",
            ]

            for quantity in quantities_to_tamper:
                with self.subTest(method=method, quantity=quantity):
                    tampered_result = replace(
                        result,
                        quantities={
                            **result.quantities,
                            quantity: result.quantities[quantity] * 1.1,
                        },
                    )

                    report = verify_fluid_result(
                        method,
                        parameters,
                        tampered_result,
                    )

                    self.assertFalse(report.passed)


    def test_equivalent_pipe_resistance_rejects_malformed_reported_values(self):
        methods = (
            "equivalent_pipe_resistance_series",
            "equivalent_pipe_resistance_parallel",
        )
        invalid_values = [
            True,
            False,
            "invalid",
            None,
            float("nan"),
            float("inf"),
            float("-inf"),
        ]
        quantities_to_tamper = (
            "equivalent_resistance_s2_per_m5",
            "pipe_1_resistance_s2_per_m5",
            "pipe_2_resistance_s2_per_m5",
        )

        for method in methods:
            parameters, result = self.cases[method]

            for quantity in quantities_to_tamper:
                for invalid_value in invalid_values:
                    with self.subTest(
                        method=method,
                        quantity=quantity,
                        invalid_value=invalid_value,
                    ):
                        tampered_result = replace(
                            result,
                            quantities={
                                **result.quantities,
                                quantity: invalid_value,
                            },
                        )

                        report = verify_fluid_result(
                            method,
                            parameters,
                            tampered_result,
                        )

                        self.assertFalse(report.passed)

    def test_tampered_fifth_pipe_resistance_is_rejected(self):
        parameters = {
            "pipe_count": 5,
            "gravity_m_s2": 9.80665,
            "pipe_1_friction_factor": 0.020,
            "pipe_1_length_m": 100.0,
            "pipe_1_diameter_m": 0.10,
            "pipe_2_friction_factor": 0.025,
            "pipe_2_length_m": 80.0,
            "pipe_2_diameter_m": 0.08,
            "pipe_3_friction_factor": 0.022,
            "pipe_3_length_m": 120.0,
            "pipe_3_diameter_m": 0.12,
            "pipe_4_friction_factor": 0.030,
            "pipe_4_length_m": 60.0,
            "pipe_4_diameter_m": 0.09,
            "pipe_5_friction_factor": 0.018,
            "pipe_5_length_m": 150.0,
            "pipe_5_diameter_m": 0.11,
        }

        methods = (
            (
                "equivalent_pipe_resistance_series",
                calculate_equivalent_pipe_resistance_series,
            ),
            (
                "equivalent_pipe_resistance_parallel",
                calculate_equivalent_pipe_resistance_parallel,
            ),
        )

        for method, calculator in methods:
            with self.subTest(method=method):
                result = calculator(**parameters)

                valid_report = verify_fluid_result(
                    method,
                    parameters,
                    result,
                )
                self.assertTrue(valid_report.passed, valid_report.error)

                quantities = dict(result.quantities)
                quantities["pipe_5_resistance_s2_per_m5"] *= 1.1

                tampered_result = replace(
                    result,
                    quantities=quantities,
                )

                report = verify_fluid_result(
                    method,
                    parameters,
                    tampered_result,
                )

                self.assertFalse(report.passed)


    def test_equivalent_pipe_resistance_invalid_inputs_are_rejected(self):
        methods = (
            "equivalent_pipe_resistance_series",
            "equivalent_pipe_resistance_parallel",
        )

        invalid_values = [
            0,
            -1,
            True,
            float("nan"),
            float("inf"),
            float("-inf"),
            "invalid",
            None,
        ]

        for method in methods:
            parameters, result = self.cases[method]

            for parameter_name in (
                "pipe_1_friction_factor",
                "pipe_1_length_m",
                "pipe_1_diameter_m",
                "pipe_2_friction_factor",
                "pipe_2_length_m",
                "pipe_2_diameter_m",
                "gravity_m_s2",
            ):
                for value in invalid_values:
                    invalid_parameters = dict(parameters)
                    invalid_parameters[parameter_name] = value

                    with self.subTest(
                        method=method,
                        parameter=parameter_name,
                        value=value,
                    ):
                        report = verify_fluid_result(
                            method,
                            invalid_parameters,
                            result,
                        )

                        self.assertFalse(report.passed)

    def test_equivalent_pipe_resistance_invalid_pipe_counts_are_rejected(self):
        methods = (
            "equivalent_pipe_resistance_series",
            "equivalent_pipe_resistance_parallel",
        )

        invalid_counts = [
            1,
            6,
            2.5,
            True,
            float("nan"),
            float("inf"),
            "2",
            None,
        ]

        for method in methods:
            parameters, result = self.cases[method]

            for pipe_count in invalid_counts:
                invalid_parameters = dict(parameters)
                invalid_parameters["pipe_count"] = pipe_count

                with self.subTest(
                    method=method,
                    pipe_count=pipe_count,
                ):
                    report = verify_fluid_result(
                        method,
                        invalid_parameters,
                        result,
                    )

                    self.assertFalse(report.passed)

    def test_equivalent_pipe_resistance_missing_and_extra_parameters_are_rejected(self):
        methods = (
            "equivalent_pipe_resistance_series",
            "equivalent_pipe_resistance_parallel",
        )

        for method in methods:
            parameters, result = self.cases[method]

            missing = dict(parameters)
            missing.pop("pipe_2_diameter_m")

            extra = {
                **parameters,
                "unexpected_parameter": 123,
            }

            for invalid_parameters in (missing, extra):
                with self.subTest(
                    method=method,
                    parameters=invalid_parameters,
                ):
                    report = verify_fluid_result(
                        method,
                        invalid_parameters,
                        result,
                    )

                    self.assertFalse(report.passed)

    def test_equivalent_pipe_resistance_overflow_fails_verification_safely(self):
        methods = (
            "equivalent_pipe_resistance_series",
            "equivalent_pipe_resistance_parallel",
        )

        for method in methods:
            parameters, valid_result = self.cases[method]

            overflow_parameters = dict(parameters)
            overflow_parameters["pipe_1_diameter_m"] = 1e-100

            with self.subTest(method=method, failure="pipe resistance"):
                report = verify_fluid_result(
                    method,
                    overflow_parameters,
                    valid_result,
                )

                self.assertFalse(report.passed)
                self.assertIsNotNone(report.error)

    def test_equivalent_pipe_series_handles_intermediate_overflow(self):
        parameters, _ = self.cases[
            "equivalent_pipe_resistance_series"
        ]

        stable_parameters = dict(parameters)
        stable_parameters.update(
            {
                "pipe_1_length_m": 1e308,
                "pipe_1_diameter_m": 1e100,
                "pipe_2_length_m": 1e308,
                "pipe_2_diameter_m": 1e100,
            }
        )

        result = calculate_equivalent_pipe_resistance_series(
            **stable_parameters
        )

        report = verify_fluid_result(
            "equivalent_pipe_resistance_series",
            stable_parameters,
            result,
        )

        self.assertTrue(report.passed, report.error)
        self.assertIsNone(report.error)
        self.assertTrue(report.checks)

    def test_all_methods_pass_independent_verification(self):
        for method, (parameters, result) in self.cases.items():
            with self.subTest(method=method):
                report = verify_fluid_result(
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

    def test_every_reported_quantity_is_checked(self):
        for method, (parameters, result) in self.cases.items():
            if method == "pipe_network":
                continue

            with self.subTest(method=method):
                report = verify_fluid_result(
                    method,
                    parameters,
                    result,
                )
                checked_names = {check.name for check in report.checks}

                self.assertEqual(
                    checked_names,
                    set(result.quantities),
                )

    def test_tampered_quantity_is_rejected(self):
        for method, (parameters, result) in self.cases.items():
            if method == "pipe_network":
                continue

            with self.subTest(method=method):
                quantities = dict(result.quantities)
                first_key = next(iter(quantities))
                quantities[first_key] += 100

                tampered = replace(
                    result,
                    quantities=quantities,
                )

                report = verify_fluid_result(
                    method,
                    parameters,
                    tampered,
                )

                self.assertFalse(report.passed)
                self.assertTrue(
                    any(not check.passed for check in report.checks)
                )

    def test_wrong_units_are_rejected(self):
        parameters, result = self.cases["continuity"]
        units = dict(result.units)
        units["volumetric_flow_m3_s"] = "L/s"

        tampered = replace(result, units=units)
        report = verify_fluid_result(
            "continuity",
            parameters,
            tampered,
        )

        self.assertFalse(report.passed)
        self.assertIn("units", report.error.lower())

    def test_equivalent_pipe_resistance_wrong_units_are_rejected(self):
        methods = (
            "equivalent_pipe_resistance_series",
            "equivalent_pipe_resistance_parallel",
        )

        for method in methods:
            with self.subTest(method=method):
                parameters, result = self.cases[method]

                units = dict(result.units)
                units["equivalent_resistance_s2_per_m5"] = "m"

                tampered = replace(
                    result,
                    units=units,
                )

                report = verify_fluid_result(
                    method,
                    parameters,
                    tampered,
                )

                self.assertFalse(report.passed)
                self.assertIn("units", report.error.lower())

    def test_missing_quantity_is_rejected(self):
        parameters, result = self.cases["hydrostatic_pressure"]
        quantities = dict(result.quantities)
        quantities.pop("pressure_increase_pa")

        tampered = replace(result, quantities=quantities)
        report = verify_fluid_result(
            "hydrostatic_pressure",
            parameters,
            tampered,
        )

        self.assertFalse(report.passed)
        self.assertIn("keys", report.error.lower())

    def test_extra_quantity_is_rejected(self):
        parameters, result = self.cases["continuity"]
        quantities = dict(result.quantities)
        quantities["unverified_quantity"] = 123

        tampered = replace(result, quantities=quantities)
        report = verify_fluid_result(
            "continuity",
            parameters,
            tampered,
        )

        self.assertFalse(report.passed)

    def test_non_finite_quantity_is_rejected(self):
        parameters, result = self.cases["bernoulli"]
        quantities = dict(result.quantities)
        quantities["pressure2_pa"] = float("nan")

        tampered = replace(result, quantities=quantities)
        report = verify_fluid_result(
            "bernoulli",
            parameters,
            tampered,
        )

        self.assertFalse(report.passed)
        pressure_check = next(
            check for check in report.checks
            if check.name == "pressure2_pa"
        )
        self.assertFalse(pressure_check.passed)

    def test_wrong_method_is_rejected(self):
        parameters, result = self.cases["continuity"]

        report = verify_fluid_result(
            "bernoulli",
            parameters,
            result,
        )

        self.assertFalse(report.passed)
        self.assertIsNotNone(report.error)

    def test_unknown_method_is_rejected(self):
        parameters, result = self.cases["continuity"]

        report = verify_fluid_result(
            "unknown_method",
            parameters,
            result,
        )

        self.assertFalse(report.passed)

    def test_missing_parameter_is_rejected(self):
        parameters, result = self.cases["continuity"]
        incomplete = dict(parameters)
        incomplete.pop("density_kg_m3")

        report = verify_fluid_result(
            "continuity",
            incomplete,
            result,
        )

        self.assertFalse(report.passed)

    def test_extra_parameter_is_rejected(self):
        parameters, result = self.cases["continuity"]
        extended = dict(parameters)
        extended["unexpected"] = 123

        report = verify_fluid_result(
            "continuity",
            extended,
            result,
        )

        self.assertFalse(report.passed)

    def test_caller_cannot_override_independent_verification_tolerance(self):
        parameters, result = self.cases["continuity"]

        with self.assertRaises(TypeError):
            verify_fluid_result(
                "continuity",
                parameters,
                result,
                tolerance=0.01,
            )

    def test_half_percent_quantity_tampering_fails_verification(self):
        parameters, result = self.cases["continuity"]
        quantities = dict(result.quantities)
        quantities["volumetric_flow_m3_s"] *= 1.005

        tampered = replace(result, quantities=quantities)
        report = verify_fluid_result("continuity", parameters, tampered)

        self.assertFalse(report.passed)
        self.assertTrue(any(not check.passed for check in report.checks))

    def test_invalid_result_type_is_rejected(self):
        parameters, _ = self.cases["continuity"]

        report = verify_fluid_result(
            "continuity",
            parameters,
            {"quantities": {}},
        )

        self.assertFalse(report.passed)

    def test_invalid_parameter_type_is_rejected(self):
        _, result = self.cases["continuity"]

        report = verify_fluid_result(
            "continuity",
            None,
            result,
        )

        self.assertFalse(report.passed)

    def test_verification_report_is_json_serializable(self):
        for method, (parameters, result) in self.cases.items():
            with self.subTest(method=method):
                report = verify_fluid_result(
                    method,
                    parameters,
                    result,
                )

                encoded = json.dumps(
                    asdict(report),
                    allow_nan=False,
                )
                self.assertIsInstance(encoded, str)


if __name__ == "__main__":

    unittest.main()
