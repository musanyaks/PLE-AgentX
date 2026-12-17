"""Tests for core fluid mechanics calculations."""

import json
import math
import unittest
from dataclasses import asdict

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
    _positive_float_from_log,
    _build_result,
    calculate_pipe_network,
)


class FluidPropertiesTests(unittest.TestCase):

    def test_water_reference_properties(self):
        result = calculate_fluid_properties(1000)

        self.assertEqual(result.method, "fluid_properties")
        self.assertAlmostEqual(
            result.quantities["specific_weight_n_m3"],
            9806.65,
        )
        self.assertAlmostEqual(
            result.quantities["specific_gravity"],
            1.0,
        )

    def test_custom_reference_density(self):
        result = calculate_fluid_properties(
            density_kg_m3=800,
            reference_density_kg_m3=1000,
        )

        self.assertAlmostEqual(
            result.quantities["specific_gravity"],
            0.8,
        )

    def test_custom_gravity(self):
        result = calculate_fluid_properties(
            density_kg_m3=1000,
            gravity_m_s2=9.81,
        )

        self.assertAlmostEqual(
            result.quantities["specific_weight_n_m3"],
            9810,
        )

    def test_zero_density_is_rejected(self):
        with self.assertRaises(ValueError):
            calculate_fluid_properties(0)

    def test_negative_density_is_rejected(self):
        with self.assertRaises(ValueError):
            calculate_fluid_properties(-1000)

    def test_invalid_gravity_is_rejected(self):
        with self.assertRaises(ValueError):
            calculate_fluid_properties(
                density_kg_m3=1000,
                gravity_m_s2=0,
            )

    def test_boolean_density_is_rejected(self):
        with self.assertRaises(ValueError):
            calculate_fluid_properties(True)

    def test_non_finite_density_is_rejected(self):
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    calculate_fluid_properties(value)


class HydrostaticPressureTests(unittest.TestCase):

    def test_one_metre_water_column(self):
        result = calculate_hydrostatic_pressure(
            density_kg_m3=1000,
            depth_m=1,
        )

        self.assertAlmostEqual(
            result.quantities["pressure_increase_pa"],
            9806.65,
        )
        self.assertAlmostEqual(
            result.quantities["bottom_gauge_pressure_pa"],
            9806.65,
        )

    def test_pressure_scales_with_depth(self):
        shallow = calculate_hydrostatic_pressure(1000, 1)
        deep = calculate_hydrostatic_pressure(1000, 2)

        self.assertAlmostEqual(
            deep.quantities["pressure_increase_pa"],
            2 * shallow.quantities["pressure_increase_pa"],
        )

    def test_zero_depth_has_no_pressure_increase(self):
        result = calculate_hydrostatic_pressure(
            density_kg_m3=1000,
            depth_m=0,
        )

        self.assertEqual(
            result.quantities["pressure_increase_pa"],
            0,
        )

    def test_surface_gauge_pressure_is_included(self):
        result = calculate_hydrostatic_pressure(
            density_kg_m3=1000,
            depth_m=1,
            surface_gauge_pressure_pa=50000,
        )

        self.assertAlmostEqual(
            result.quantities["bottom_gauge_pressure_pa"],
            59806.65,
        )

    def test_negative_surface_gauge_pressure_is_allowed(self):
        result = calculate_hydrostatic_pressure(
            density_kg_m3=1000,
            depth_m=1,
            surface_gauge_pressure_pa=-20000,
        )

        self.assertAlmostEqual(
            result.quantities["bottom_gauge_pressure_pa"],
            -10193.35,
        )

    def test_negative_depth_is_rejected(self):
        with self.assertRaises(ValueError):
            calculate_hydrostatic_pressure(1000, -1)

    def test_boolean_depth_is_rejected(self):
        with self.assertRaises(ValueError):
            calculate_hydrostatic_pressure(1000, True)

    def test_non_finite_surface_pressure_is_rejected(self):
        for value in (float("nan"), float("inf")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    calculate_hydrostatic_pressure(
                        1000,
                        1,
                        surface_gauge_pressure_pa=value,
                    )

    def test_overflowing_pressure_is_rejected(self):
        with self.assertRaises(ArithmeticError):
            calculate_hydrostatic_pressure(
                density_kg_m3=1e308,
                depth_m=1e308,
            )


class ContinuityTests(unittest.TestCase):

    def test_volumetric_and_mass_flow(self):
        result = calculate_continuity(
            area_m2=0.01,
            velocity_m_s=2,
            density_kg_m3=1000,
        )

        self.assertAlmostEqual(
            result.quantities["volumetric_flow_m3_s"],
            0.02,
        )
        self.assertAlmostEqual(
            result.quantities["mass_flow_kg_s"],
            20,
        )

    def test_zero_velocity_gives_zero_flow(self):
        result = calculate_continuity(
            area_m2=0.01,
            velocity_m_s=0,
            density_kg_m3=1000,
        )

        self.assertEqual(
            result.quantities["volumetric_flow_m3_s"],
            0,
        )
        self.assertEqual(
            result.quantities["mass_flow_kg_s"],
            0,
        )

    def test_flow_scales_with_area(self):
        first = calculate_continuity(0.01, 2, 1000)
        second = calculate_continuity(0.02, 2, 1000)

        self.assertAlmostEqual(
            second.quantities["volumetric_flow_m3_s"],
            2 * first.quantities["volumetric_flow_m3_s"],
        )

    def test_flow_scales_with_velocity(self):
        first = calculate_continuity(0.01, 2, 1000)
        second = calculate_continuity(0.01, 4, 1000)

        self.assertAlmostEqual(
            second.quantities["volumetric_flow_m3_s"],
            2 * first.quantities["volumetric_flow_m3_s"],
        )

    def test_zero_area_is_rejected(self):
        with self.assertRaises(ValueError):
            calculate_continuity(0, 2, 1000)

    def test_negative_velocity_is_rejected(self):
        with self.assertRaises(ValueError):
            calculate_continuity(0.01, -2, 1000)

    def test_boolean_velocity_is_rejected(self):
        with self.assertRaises(ValueError):
            calculate_continuity(0.01, True, 1000)

    def test_non_finite_velocity_is_rejected(self):
        for value in (float("nan"), float("inf")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    calculate_continuity(0.01, value, 1000)


class BernoulliTests(unittest.TestCase):

    def test_equal_sections_produce_equal_pressure(self):
        result = calculate_bernoulli(
            pressure1_pa=100000,
            velocity1_m_s=2,
            elevation1_m=0,
            velocity2_m_s=2,
            elevation2_m=0,
            density_kg_m3=1000,
        )

        self.assertAlmostEqual(
            result.quantities["pressure2_pa"],
            100000,
        )

    def test_velocity_increase_reduces_pressure(self):
        result = calculate_bernoulli(
            pressure1_pa=100000,
            velocity1_m_s=2,
            elevation1_m=0,
            velocity2_m_s=4,
            elevation2_m=0,
            density_kg_m3=1000,
        )

        self.assertLess(
            result.quantities["pressure2_pa"],
            100000,
        )

    def test_elevation_increase_reduces_pressure(self):
        result = calculate_bernoulli(
            pressure1_pa=100000,
            velocity1_m_s=2,
            elevation1_m=0,
            velocity2_m_s=2,
            elevation2_m=5,
            density_kg_m3=1000,
        )

        expected = 100000 - 1000 * 9.80665 * 5

        self.assertAlmostEqual(
            result.quantities["pressure2_pa"],
            expected,
        )

    def test_pump_head_increases_downstream_pressure(self):
        result = calculate_bernoulli(
            pressure1_pa=100000,
            velocity1_m_s=2,
            elevation1_m=0,
            velocity2_m_s=2,
            elevation2_m=0,
            density_kg_m3=1000,
            pump_head_m=10,
        )

        expected = 100000 + 1000 * 9.80665 * 10

        self.assertAlmostEqual(
            result.quantities["pressure2_pa"],
            expected,
        )

    def test_turbine_head_reduces_downstream_pressure(self):
        result = calculate_bernoulli(
            pressure1_pa=200000,
            velocity1_m_s=2,
            elevation1_m=0,
            velocity2_m_s=2,
            elevation2_m=0,
            density_kg_m3=1000,
            turbine_head_m=5,
        )

        expected = 200000 - 1000 * 9.80665 * 5

        self.assertAlmostEqual(
            result.quantities["pressure2_pa"],
            expected,
        )

    def test_head_loss_reduces_downstream_pressure(self):
        result = calculate_bernoulli(
            pressure1_pa=200000,
            velocity1_m_s=2,
            elevation1_m=0,
            velocity2_m_s=2,
            elevation2_m=0,
            density_kg_m3=1000,
            head_loss_m=3,
        )

        expected = 200000 - 1000 * 9.80665 * 3

        self.assertAlmostEqual(
            result.quantities["pressure2_pa"],
            expected,
        )

    def test_combined_pump_turbine_and_loss_balance(self):
        result = calculate_bernoulli(
            pressure1_pa=100000,
            velocity1_m_s=2,
            elevation1_m=0,
            velocity2_m_s=3,
            elevation2_m=2,
            density_kg_m3=1000,
            pump_head_m=8,
            turbine_head_m=2,
            head_loss_m=1,
        )

        q = result.quantities
        expected_head2 = (
            q["total_head1_m"] + 8 - 2 - 1
        )

        self.assertAlmostEqual(q["total_head2_m"], expected_head2)
        self.assertAlmostEqual(
            q["energy_balance_residual_m"],
            0,
            places=12,
        )

    def test_negative_elevation_is_allowed(self):
        result = calculate_bernoulli(
            pressure1_pa=100000,
            velocity1_m_s=2,
            elevation1_m=-10,
            velocity2_m_s=2,
            elevation2_m=-10,
            density_kg_m3=1000,
        )

        self.assertAlmostEqual(
            result.quantities["pressure2_pa"],
            100000,
        )

    def test_negative_pressure_is_allowed(self):
        result = calculate_bernoulli(
            pressure1_pa=-1000,
            velocity1_m_s=2,
            elevation1_m=0,
            velocity2_m_s=2,
            elevation2_m=0,
            density_kg_m3=1000,
        )

        self.assertAlmostEqual(
            result.quantities["pressure2_pa"],
            -1000,
        )

    def test_negative_velocity_is_rejected(self):
        with self.assertRaises(ValueError):
            calculate_bernoulli(
                100000, -2, 0, 2, 0, 1000
            )

    def test_negative_head_loss_is_rejected(self):
        with self.assertRaises(ValueError):
            calculate_bernoulli(
                100000, 2, 0, 2, 0, 1000,
                head_loss_m=-1,
            )

    def test_boolean_density_is_rejected(self):
        with self.assertRaises(ValueError):
            calculate_bernoulli(
                100000, 2, 0, 2, 0, True
            )

    def test_non_finite_elevation_is_rejected(self):
        with self.assertRaises(ValueError):
            calculate_bernoulli(
                100000, 2, float("nan"), 2, 0, 1000
            )

    def test_missing_required_argument_is_rejected(self):
        with self.assertRaises(TypeError):
            calculate_bernoulli(
                pressure1_pa=100000,
                velocity1_m_s=2,
                elevation1_m=0,
                velocity2_m_s=2,
                elevation2_m=0,
            )


class ReynoldsNumberTests(unittest.TestCase):

    def test_water_pipe_flow_reynolds_number(self):
        result = calculate_reynolds_number(
            density_kg_m3=1000.0,
            velocity_m_s=2.0,
            characteristic_diameter_m=0.05,
            dynamic_viscosity_pa_s=0.001,
        )

        self.assertEqual(result.method, "reynolds_number")
        self.assertAlmostEqual(
            result.quantities["reynolds_number"],
            100000.0,
        )
        self.assertEqual(
            result.units["reynolds_number"],
            "dimensionless",
        )

    def test_zero_velocity_gives_zero_reynolds_number(self):
        result = calculate_reynolds_number(
            density_kg_m3=1000.0,
            velocity_m_s=0.0,
            characteristic_diameter_m=0.05,
            dynamic_viscosity_pa_s=0.001,
        )

        self.assertEqual(
            result.quantities["reynolds_number"],
            0.0,
        )

    def test_reynolds_number_scales_with_velocity(self):
        slow = calculate_reynolds_number(1000, 1, 0.05, 0.001)
        fast = calculate_reynolds_number(1000, 2, 0.05, 0.001)

        self.assertAlmostEqual(
            fast.quantities["reynolds_number"],
            2 * slow.quantities["reynolds_number"],
        )

    def test_reynolds_number_scales_with_diameter(self):
        small = calculate_reynolds_number(1000, 2, 0.025, 0.001)
        large = calculate_reynolds_number(1000, 2, 0.05, 0.001)

        self.assertAlmostEqual(
            large.quantities["reynolds_number"],
            2 * small.quantities["reynolds_number"],
        )

    def test_zero_density_is_rejected(self):
        with self.assertRaises(ValueError):
            calculate_reynolds_number(0, 2, 0.05, 0.001)

    def test_zero_diameter_is_rejected(self):
        with self.assertRaises(ValueError):
            calculate_reynolds_number(1000, 2, 0, 0.001)

    def test_zero_viscosity_is_rejected(self):
        with self.assertRaises(ValueError):
            calculate_reynolds_number(1000, 2, 0.05, 0)

    def test_negative_velocity_is_rejected(self):
        with self.assertRaises(ValueError):
            calculate_reynolds_number(1000, -2, 0.05, 0.001)

    def test_boolean_input_is_rejected(self):
        with self.assertRaises(ValueError):
            calculate_reynolds_number(True, 2, 0.05, 0.001)

    def test_non_finite_input_is_rejected(self):
        with self.assertRaises(ValueError):
            calculate_reynolds_number(
                1000, float("inf"), 0.05, 0.001
            )

    def test_overflow_is_not_silent(self):
        with self.assertRaises((ArithmeticError, OverflowError)):
            calculate_reynolds_number(
                density_kg_m3=1e308,
                velocity_m_s=1e308,
                characteristic_diameter_m=1e308,
                dynamic_viscosity_pa_s=1e-308,
            )


class DarcyFrictionFactorTests(unittest.TestCase):

    def test_laminar_reference_case(self):
        result = calculate_darcy_friction_factor(
            reynolds_number=1000,
            absolute_roughness_m=0.0001,
            pipe_diameter_m=0.1,
        )

        self.assertEqual(result.method, "darcy_friction_factor")
        self.assertAlmostEqual(
            result.quantities["friction_factor"],
            0.064,
        )
        self.assertEqual(result.quantities["flow_regime"], "laminar")
        self.assertEqual(
            result.quantities["correlation"],
            "laminar_64_over_re",
        )

    def test_laminar_friction_factor_is_independent_of_roughness(self):
        smooth = calculate_darcy_friction_factor(1000, 0, 0.1)
        rough = calculate_darcy_friction_factor(1000, 0.006, 0.1)

        self.assertGreater(
            rough.quantities["relative_roughness"],
            0.05,
        )
        self.assertAlmostEqual(
            smooth.quantities["friction_factor"],
            0.064,
        )
        self.assertAlmostEqual(
            rough.quantities["friction_factor"],
            0.064,
        )

    def test_turbulent_swamee_jain_reference_case(self):
        result = calculate_darcy_friction_factor(
            reynolds_number=100000,
            absolute_roughness_m=0.00001,
            pipe_diameter_m=0.1,
        )

        self.assertAlmostEqual(
            result.quantities["friction_factor"],
            0.0184524453,
            places=9,
        )
        self.assertAlmostEqual(
            result.quantities["relative_roughness"],
            0.0001,
        )
        self.assertEqual(result.quantities["flow_regime"], "turbulent")
        self.assertEqual(
            result.quantities["correlation"],
            "swamee_jain_1976",
        )

    def test_swamee_jain_lower_reynolds_boundary(self):
        result = calculate_darcy_friction_factor(5000, 0.00001, 0.1)

        self.assertEqual(result.quantities["flow_regime"], "turbulent")
        self.assertGreater(result.quantities["friction_factor"], 0)

    def test_swamee_jain_upper_reynolds_boundary(self):
        result = calculate_darcy_friction_factor(
            1e8,
            0.00001,
            0.1,
        )

        self.assertEqual(result.quantities["flow_regime"], "turbulent")
        self.assertGreater(result.quantities["friction_factor"], 0)

    def test_swamee_jain_lower_roughness_boundary(self):
        result = calculate_darcy_friction_factor(
            100000,
            absolute_roughness_m=1e-7,
            pipe_diameter_m=0.1,
        )

        self.assertAlmostEqual(
            result.quantities["relative_roughness"],
            1e-6,
        )

    def test_swamee_jain_upper_roughness_boundary(self):
        result = calculate_darcy_friction_factor(
            100000,
            absolute_roughness_m=0.005,
            pipe_diameter_m=0.1,
        )

        self.assertAlmostEqual(
            result.quantities["relative_roughness"],
            0.05,
        )

    def test_transitional_flow_is_rejected(self):
        for reynolds_number in (2300, 3000, 4000):
            with self.subTest(reynolds_number=reynolds_number):
                with self.assertRaises(ValueError):
                    calculate_darcy_friction_factor(
                        reynolds_number,
                        0.00001,
                        0.1,
                    )

    def test_unsupported_turbulent_reynolds_numbers_are_rejected(self):
        for reynolds_number in (4000.01, 4999.99, 100000001):
            with self.subTest(reynolds_number=reynolds_number):
                with self.assertRaises(ValueError):
                    calculate_darcy_friction_factor(
                        reynolds_number,
                        0.00001,
                        0.1,
                    )

    def test_relative_roughness_below_swamee_jain_limit_is_rejected(self):
        with self.assertRaises(ValueError):
            calculate_darcy_friction_factor(
                100000,
                absolute_roughness_m=1e-8,
                pipe_diameter_m=0.1,
            )

    def test_relative_roughness_above_maximum_is_rejected(self):
        with self.assertRaises(ValueError):
            calculate_darcy_friction_factor(
                100000,
                absolute_roughness_m=0.006,
                pipe_diameter_m=0.1,
            )

    def test_zero_and_negative_reynolds_numbers_are_rejected(self):
        for value in (0, -1):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    calculate_darcy_friction_factor(value, 0.00001, 0.1)

    def test_invalid_diameter_is_rejected(self):
        for value in (0, -0.1, True, float("nan"), float("inf")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    calculate_darcy_friction_factor(
                        100000,
                        0.00001,
                        value,
                    )

    def test_invalid_absolute_roughness_is_rejected(self):
        for value in (-0.00001, True, float("nan"), float("inf")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    calculate_darcy_friction_factor(
                        100000,
                        value,
                        0.1,
                    )

    def test_invalid_reynolds_number_is_rejected(self):
        for value in (True, float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    calculate_darcy_friction_factor(
                        value,
                        0.00001,
                        0.1,
                    )

    def test_relative_roughness_overflow_is_rejected(self):
        with self.assertRaises(ValueError):
            calculate_darcy_friction_factor(
                100000,
                absolute_roughness_m=1e308,
                pipe_diameter_m=1e-308,
            )

    def test_result_units_are_dimensionally_consistent(self):
        result = calculate_darcy_friction_factor(100000, 0.00001, 0.1)

        self.assertEqual(
            result.units["friction_factor"],
            "dimensionless",
        )
        self.assertEqual(
            result.units["relative_roughness"],
            "dimensionless",
        )
        self.assertEqual(
            result.units["reynolds_number"],
            "dimensionless",
        )
        self.assertEqual(result.units["absolute_roughness_m"], "m")
        self.assertEqual(result.units["pipe_diameter_m"], "m")

    def test_result_documents_engineering_assumptions(self):
        result = calculate_darcy_friction_factor(100000, 0.00001, 0.1)

        assumptions = " ".join(result.assumptions).lower()

        self.assertIn("darcy friction factor", assumptions)
        self.assertIn("swamee-jain", assumptions)
        self.assertIn("transitional flow", assumptions)
        self.assertIn("minor losses", assumptions)

class FluidResultIntegrityTests(unittest.TestCase):

    def test_all_results_are_json_serializable(self):
        results = [
            calculate_fluid_properties(1000),
            calculate_reynolds_number(1000, 2, 0.05, 0.001),
            calculate_hydrostatic_pressure(1000, 2),
            calculate_continuity(0.01, 2, 1000),
            calculate_bernoulli(
                100000, 2, 0, 2, 0, 1000
            ),
        ]

        for result in results:
            with self.subTest(method=result.method):
                encoded = json.dumps(
                    asdict(result),
                    allow_nan=False,
                )
                self.assertIsInstance(encoded, str)

    def test_result_assumptions_are_documented(self):
        results = [
            calculate_fluid_properties(1000),
            calculate_reynolds_number(1000, 2, 0.05, 0.001),
            calculate_hydrostatic_pressure(1000, 2),
            calculate_continuity(0.01, 2, 1000),
            calculate_bernoulli(
                100000, 2, 0, 2, 0, 1000
            ),
        ]

        for result in results:
            with self.subTest(method=result.method):
                self.assertTrue(result.assumptions)
                self.assertTrue(
                    all(isinstance(item, str) for item in result.assumptions)
                )

    def test_nested_quantities_are_json_serializable(self):
        result = _build_result(
            method="pipe_network",
            quantities={
                "node_results": [
                    {
                        "node_id": "J1",
                        "head_m": 98.5,
                        "residual_m3_s": 1e-10,
                    }
                ],
                "pipe_results": {
                    "P1": {
                        "flow_rate_m3_s": 0.05,
                        "flow_direction": "start_to_end",
                    }
                },
            },
            units={
                "node_results": "structured",
                "pipe_results": "structured",
            },
            assumptions=("Test network result.",),
        )

        encoded = json.dumps(asdict(result), allow_nan=False)
        self.assertIsInstance(encoded, str)

    def test_nested_quantities_reject_non_finite_numbers(self):
        invalid_values = [
            float("nan"),
            float("inf"),
            float("-inf"),
        ]

        for invalid_value in invalid_values:
            with self.subTest(value=invalid_value):
                with self.assertRaises(ArithmeticError):
                    _build_result(
                        method="pipe_network",
                        quantities={"nodes": [{"head_m": invalid_value}]},
                        units={"nodes": "structured"},
                        assumptions=("Test.",),
                    )

    def test_nested_quantities_reject_unsupported_values(self):
        invalid_values = [True, None, object()]

        for invalid_value in invalid_values:
            with self.subTest(value=type(invalid_value).__name__):
                with self.assertRaises(ArithmeticError):
                    _build_result(
                        method="pipe_network",
                        quantities={"nodes": [{"value": invalid_value}]},
                        units={"nodes": "structured"},
                        assumptions=("Test.",),
                    )

    def test_nested_quantities_reject_empty_strings(self):
        with self.assertRaises(ValueError):
            _build_result(
                method="pipe_network",
                quantities={"nodes": [{"node_id": "  "}]},
                units={"nodes": "structured"},
                assumptions=("Test.",),
            )

    def test_nested_quantities_reject_invalid_dictionary_keys(self):
        with self.assertRaises(ValueError):
            _build_result(
                method="pipe_network",
                quantities={"nodes": [{1: "invalid key"}]},
                units={"nodes": "structured"},
                assumptions=("Test.",),
            )

    def test_overflowing_bernoulli_velocity_is_not_silent(self):
        with self.assertRaises((ArithmeticError, OverflowError)):
            calculate_bernoulli(
                pressure1_pa=100000,
                velocity1_m_s=1e308,
                elevation1_m=0,
                velocity2_m_s=2,
                elevation2_m=0,
                density_kg_m3=1000,
            )


class FlowRegimeClassificationTests(unittest.TestCase):
    def test_laminar_flow(self):
        result = classify_flow_regime(1500)
        self.assertEqual(result.quantities["flow_regime"], "laminar")

    def test_transitional_flow(self):
        result = classify_flow_regime(3000)
        self.assertEqual(result.quantities["flow_regime"], "transitional")

    def test_turbulent_flow(self):
        result = classify_flow_regime(5000)
        self.assertEqual(result.quantities["flow_regime"], "turbulent")

    def test_lower_boundary_is_transitional(self):
        result = classify_flow_regime(2300)
        self.assertEqual(result.quantities["flow_regime"], "transitional")

    def test_value_below_lower_boundary_is_laminar(self):
        result = classify_flow_regime(2299.99)
        self.assertEqual(result.quantities["flow_regime"], "laminar")

    def test_upper_boundary_is_transitional(self):
        result = classify_flow_regime(4000)
        self.assertEqual(result.quantities["flow_regime"], "transitional")

    def test_value_above_upper_boundary_is_turbulent(self):
        result = classify_flow_regime(4000.01)
        self.assertEqual(result.quantities["flow_regime"], "turbulent")

    def test_zero_reynolds_number_is_laminar(self):
        result = classify_flow_regime(0)
        self.assertEqual(result.quantities["flow_regime"], "laminar")

    def test_result_contains_dimensionless_reynolds_number(self):
        result = classify_flow_regime(3000)
        self.assertEqual(result.quantities["reynolds_number"], 3000.0)
        self.assertEqual(result.units["reynolds_number"], "dimensionless")

    def test_result_uses_classification_unit(self):
        result = classify_flow_regime(3000)
        self.assertEqual(result.units["flow_regime"], "classification")

    def test_negative_reynolds_number_is_rejected(self):
        with self.assertRaises(ValueError):
            classify_flow_regime(-1)

    def test_boolean_reynolds_number_is_rejected(self):
        with self.assertRaises(ValueError):
            classify_flow_regime(True)

    def test_non_finite_reynolds_number_is_rejected(self):
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    classify_flow_regime(value)


class DarcyWeisbachHeadLossTests(unittest.TestCase):

    def test_standard_pipe_head_loss_and_pressure_drop(self):
        result = calculate_darcy_weisbach_head_loss(
            darcy_friction_factor=0.02,
            pipe_length_m=100.0,
            pipe_diameter_m=0.1,
            velocity_m_s=2.0,
            density_kg_m3=1000.0,
        )

        expected_head_loss = (
            0.02 * (100.0 / 0.1) * (2.0 ** 2)
            / (2.0 * 9.80665)
        )

        self.assertEqual(result.method, "darcy_weisbach_head_loss")
        self.assertAlmostEqual(
            result.quantities["friction_head_loss_m"],
            expected_head_loss,
            places=12,
        )
        self.assertAlmostEqual(
            result.quantities["pressure_drop_pa"],
            40000.0,
            places=8,
        )

    def test_zero_velocity_produces_zero_losses(self):
        result = calculate_darcy_weisbach_head_loss(
            0.02, 100.0, 0.1, 0.0, 1000.0
        )

        self.assertEqual(
            result.quantities["friction_head_loss_m"], 0.0
        )
        self.assertEqual(
            result.quantities["pressure_drop_pa"], 0.0
        )

    def test_pressure_drop_scales_with_density(self):
        first = calculate_darcy_weisbach_head_loss(
            0.02, 100.0, 0.1, 2.0, 1000.0
        )
        second = calculate_darcy_weisbach_head_loss(
            0.02, 100.0, 0.1, 2.0, 2000.0
        )

        self.assertAlmostEqual(
            second.quantities["pressure_drop_pa"],
            2.0 * first.quantities["pressure_drop_pa"],
        )

    def test_head_loss_scales_with_pipe_length(self):
        first = calculate_darcy_weisbach_head_loss(
            0.02, 100.0, 0.1, 2.0, 1000.0
        )
        second = calculate_darcy_weisbach_head_loss(
            0.02, 200.0, 0.1, 2.0, 1000.0
        )

        self.assertAlmostEqual(
            second.quantities["friction_head_loss_m"],
            2.0 * first.quantities["friction_head_loss_m"],
        )

    def test_head_loss_scales_with_square_of_velocity(self):
        first = calculate_darcy_weisbach_head_loss(
            0.02, 100.0, 0.1, 2.0, 1000.0
        )
        second = calculate_darcy_weisbach_head_loss(
            0.02, 100.0, 0.1, 4.0, 1000.0
        )

        self.assertAlmostEqual(
            second.quantities["friction_head_loss_m"],
            4.0 * first.quantities["friction_head_loss_m"],
        )

    def test_custom_gravity_is_used(self):
        result = calculate_darcy_weisbach_head_loss(
            0.02, 100.0, 0.1, 2.0, 1000.0,
            gravity_m_s2=9.81,
        )

        expected = (
            0.02 * (100.0 / 0.1) * (2.0 ** 2)
            / (2.0 * 9.81)
        )

        self.assertAlmostEqual(
            result.quantities["friction_head_loss_m"],
            expected,
        )

    def test_pressure_drop_is_independent_of_gravity(self):
        parameters = {
            "darcy_friction_factor": 0.02,
            "pipe_length_m": 100.0,
            "pipe_diameter_m": 0.1,
            "velocity_m_s": 2.0,
            "density_kg_m3": 1000.0,
        }
        standard_gravity = 9.80665
        custom_gravity = 3.71

        standard = calculate_darcy_weisbach_head_loss(
            **parameters,
            gravity_m_s2=standard_gravity,
        )
        custom = calculate_darcy_weisbach_head_loss(
            **parameters,
            gravity_m_s2=custom_gravity,
        )

        expected_pressure_drop = (
            parameters["density_kg_m3"]
            * parameters["darcy_friction_factor"]
            * parameters["pipe_length_m"]
            * parameters["velocity_m_s"] ** 2
            / (2.0 * parameters["pipe_diameter_m"])
        )

        self.assertAlmostEqual(
            standard.quantities["pressure_drop_pa"],
            expected_pressure_drop,
            places=8,
        )
        self.assertAlmostEqual(
            custom.quantities["pressure_drop_pa"],
            expected_pressure_drop,
            places=8,
        )
        self.assertAlmostEqual(
            custom.quantities["friction_head_loss_m"],
            standard.quantities["friction_head_loss_m"]
            * standard_gravity / custom_gravity,
            places=12,
        )

    def test_negative_velocity_is_rejected(self):
        with self.assertRaises(ValueError):
            calculate_darcy_weisbach_head_loss(
                0.02, 100.0, 0.1, -2.0, 1000.0
            )

    def test_zero_friction_factor_is_rejected(self):
        with self.assertRaises(ValueError):
            calculate_darcy_weisbach_head_loss(
                0.0, 100.0, 0.1, 2.0, 1000.0
            )

    def test_zero_pipe_length_is_rejected(self):
        with self.assertRaises(ValueError):
            calculate_darcy_weisbach_head_loss(
                0.02, 0.0, 0.1, 2.0, 1000.0
            )

    def test_zero_pipe_diameter_is_rejected(self):
        with self.assertRaises(ValueError):
            calculate_darcy_weisbach_head_loss(
                0.02, 100.0, 0.0, 2.0, 1000.0
            )

    def test_zero_density_is_rejected(self):
        with self.assertRaises(ValueError):
            calculate_darcy_weisbach_head_loss(
                0.02, 100.0, 0.1, 2.0, 0.0
            )

    def test_zero_gravity_is_rejected(self):
        with self.assertRaises(ValueError):
            calculate_darcy_weisbach_head_loss(
                0.02, 100.0, 0.1, 2.0, 1000.0,
                gravity_m_s2=0.0,
            )

    def test_boolean_velocity_is_rejected(self):
        with self.assertRaises(ValueError):
            calculate_darcy_weisbach_head_loss(
                0.02, 100.0, 0.1, True, 1000.0
            )

    def test_non_finite_velocity_is_rejected(self):
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    calculate_darcy_weisbach_head_loss(
                        0.02, 100.0, 0.1, value, 1000.0
                    )

    def test_head_loss_handles_intermediate_length_diameter_overflow(self):
        result = calculate_darcy_weisbach_head_loss(
            darcy_friction_factor=1e-308,
            pipe_length_m=1e308,
            pipe_diameter_m=1e-308,
            velocity_m_s=1.0,
            density_kg_m3=1.0,
            gravity_m_s2=1.0,
        )

        expected_head_loss = 5e307
        expected_pressure_drop = 5e307

        self.assertAlmostEqual(
            result.quantities["friction_head_loss_m"]
            / expected_head_loss,
            1.0,
            places=12,
        )
        self.assertAlmostEqual(
            result.quantities["pressure_drop_pa"]
            / expected_pressure_drop,
            1.0,
            places=12,
        )

    def test_pressure_drop_handles_intermediate_density_gravity_overflow(self):
        result = calculate_darcy_weisbach_head_loss(
            darcy_friction_factor=1.0,
            pipe_length_m=1.0,
            pipe_diameter_m=1.0,
            velocity_m_s=2.0 ** 0.5,
            density_kg_m3=1e308,
            gravity_m_s2=1e307,
        )

        expected_head_loss = 1e-307
        expected_pressure_drop = 1e308

        self.assertAlmostEqual(
            result.quantities["friction_head_loss_m"]
            / expected_head_loss,
            1.0,
            places=12,
        )
        self.assertAlmostEqual(
            result.quantities["pressure_drop_pa"]
            / expected_pressure_drop,
            1.0,
            places=12,
        )

    def test_overflowing_result_is_rejected(self):
        with self.assertRaises(ArithmeticError):
            calculate_darcy_weisbach_head_loss(
                darcy_friction_factor=1e308,
                pipe_length_m=1e308,
                pipe_diameter_m=1e-308,
                velocity_m_s=1e308,
                density_kg_m3=1000.0,
            )


class MinorHeadLossTests(unittest.TestCase):

    def test_standard_minor_head_loss_and_pressure_drop(self):
        result = calculate_minor_head_loss(
            loss_coefficient=2.5,
            velocity_m_s=3.0,
            density_kg_m3=1000.0,
        )

        expected_head_loss = (
            2.5 * (3.0 ** 2) / (2.0 * 9.80665)
        )

        self.assertEqual(result.method, "minor_head_loss")
        self.assertAlmostEqual(
            result.quantities["minor_head_loss_m"],
            expected_head_loss,
            places=12,
        )
        self.assertAlmostEqual(
            result.quantities["pressure_drop_pa"],
            11250.0,
            places=8,
        )

    def test_zero_loss_coefficient_produces_zero_losses(self):
        result = calculate_minor_head_loss(
            loss_coefficient=0.0,
            velocity_m_s=3.0,
            density_kg_m3=1000.0,
        )

        self.assertEqual(result.quantities["minor_head_loss_m"], 0.0)
        self.assertEqual(result.quantities["pressure_drop_pa"], 0.0)

    def test_zero_velocity_produces_zero_losses(self):
        result = calculate_minor_head_loss(
            loss_coefficient=2.5,
            velocity_m_s=0.0,
            density_kg_m3=1000.0,
        )

        self.assertEqual(result.quantities["minor_head_loss_m"], 0.0)
        self.assertEqual(result.quantities["pressure_drop_pa"], 0.0)

    def test_head_loss_scales_linearly_with_loss_coefficient(self):
        first = calculate_minor_head_loss(1.0, 3.0, 1000.0)
        second = calculate_minor_head_loss(2.0, 3.0, 1000.0)

        self.assertAlmostEqual(
            second.quantities["minor_head_loss_m"],
            2.0 * first.quantities["minor_head_loss_m"],
        )

    def test_head_loss_scales_with_square_of_velocity(self):
        first = calculate_minor_head_loss(2.5, 2.0, 1000.0)
        second = calculate_minor_head_loss(2.5, 4.0, 1000.0)

        self.assertAlmostEqual(
            second.quantities["minor_head_loss_m"],
            4.0 * first.quantities["minor_head_loss_m"],
        )

    def test_pressure_drop_scales_linearly_with_density(self):
        first = calculate_minor_head_loss(2.5, 3.0, 1000.0)
        second = calculate_minor_head_loss(2.5, 3.0, 2000.0)

        self.assertAlmostEqual(
            second.quantities["pressure_drop_pa"],
            2.0 * first.quantities["pressure_drop_pa"],
        )

    def test_custom_gravity_is_used(self):
        result = calculate_minor_head_loss(
            loss_coefficient=2.5,
            velocity_m_s=3.0,
            density_kg_m3=1000.0,
            gravity_m_s2=9.81,
        )

        expected = 2.5 * (3.0 ** 2) / (2.0 * 9.81)

        self.assertAlmostEqual(
            result.quantities["minor_head_loss_m"],
            expected,
        )

    def test_default_gravity_is_recorded(self):
        result = calculate_minor_head_loss(2.5, 3.0, 1000.0)

        self.assertEqual(
            result.quantities["gravity_m_s2"],
            9.80665,
        )

    def test_negative_loss_coefficient_is_rejected(self):
        with self.assertRaises(ValueError):
            calculate_minor_head_loss(-1.0, 3.0, 1000.0)

    def test_negative_velocity_is_rejected(self):
        with self.assertRaises(ValueError):
            calculate_minor_head_loss(2.5, -3.0, 1000.0)

    def test_non_positive_density_is_rejected(self):
        for value in (0.0, -1000.0):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    calculate_minor_head_loss(2.5, 3.0, value)

    def test_non_positive_gravity_is_rejected(self):
        for value in (0.0, -9.81):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    calculate_minor_head_loss(
                        2.5, 3.0, 1000.0,
                        gravity_m_s2=value,
                    )

    def test_boolean_inputs_are_rejected(self):
        cases = [
            (True, 3.0, 1000.0, 9.80665),
            (2.5, True, 1000.0, 9.80665),
            (2.5, 3.0, True, 9.80665),
            (2.5, 3.0, 1000.0, True),
        ]

        for parameters in cases:
            with self.subTest(parameters=parameters):
                with self.assertRaises(ValueError):
                    calculate_minor_head_loss(
                        parameters[0],
                        parameters[1],
                        parameters[2],
                        gravity_m_s2=parameters[3],
                    )

    def test_non_finite_inputs_are_rejected(self):
        invalid_values = (
            float("nan"),
            float("inf"),
            float("-inf"),
        )

        for value in invalid_values:
            cases = [
                (value, 3.0, 1000.0, 9.80665),
                (2.5, value, 1000.0, 9.80665),
                (2.5, 3.0, value, 9.80665),
                (2.5, 3.0, 1000.0, value),
            ]

            for parameters in cases:
                with self.subTest(parameters=parameters):
                    with self.assertRaises(ValueError):
                        calculate_minor_head_loss(
                            parameters[0],
                            parameters[1],
                            parameters[2],
                            gravity_m_s2=parameters[3],
                        )

    def test_overflowing_result_is_rejected(self):
        with self.assertRaises(ArithmeticError):
            calculate_minor_head_loss(
                loss_coefficient=1e308,
                velocity_m_s=1e308,
                density_kg_m3=1000.0,
            )

class EquivalentPipeResistanceTests(unittest.TestCase):

    @staticmethod
    def pipe_parameters(
        friction_factor=0.02,
        length=100.0,
        diameter=0.1,
    ):
        return {
            "pipe_1_friction_factor": friction_factor,
            "pipe_1_length_m": length,
            "pipe_1_diameter_m": diameter,
            "pipe_2_friction_factor": friction_factor,
            "pipe_2_length_m": length,
            "pipe_2_diameter_m": diameter,
        }

    @staticmethod
    def pipe_parameters_for_count(
        pipe_count,
        friction_factor=0.02,
        length=100.0,
        diameter=0.1,
    ):
        parameters = {}

        for index in range(1, pipe_count + 1):
            parameters.update(
                {
                    f"pipe_{index}_friction_factor": friction_factor,
                    f"pipe_{index}_length_m": length,
                    f"pipe_{index}_diameter_m": diameter,
                }
            )

        return parameters

    def test_series_resistance_with_unequal_pipes(self):
        parameters = self.pipe_parameters()

        parameters.update({
            "pipe_1_friction_factor": 0.02,
            "pipe_1_length_m": 100.0,
            "pipe_1_diameter_m": 0.2,
            "pipe_2_friction_factor": 0.025,
            "pipe_2_length_m": 50.0,
            "pipe_2_diameter_m": 0.08,
        })

        result = calculate_equivalent_pipe_resistance_series(
            pipe_count=2,
            **parameters,
        )

        r1 = (
            8.0 * 0.02 * 100.0
            / (9.80665 * 3.141592653589793**2 * 0.2**5)
        )
        r2 = (
            8.0 * 0.025 * 50.0
            / (9.80665 * 3.141592653589793**2 * 0.08**5)
        )

        expected = r1 + r2

        self.assertAlmostEqual(
            result.quantities["equivalent_resistance_s2_per_m5"],
            expected,
            places=8,
        )

    def test_parallel_resistance_with_unequal_pipes(self):
        parameters = self.pipe_parameters()

        parameters.update({
            "pipe_1_friction_factor": 0.02,
            "pipe_1_length_m": 100.0,
            "pipe_1_diameter_m": 0.2,
            "pipe_2_friction_factor": 0.025,
            "pipe_2_length_m": 50.0,
            "pipe_2_diameter_m": 0.08,
        })

        result = calculate_equivalent_pipe_resistance_parallel(
            pipe_count=2,
            **parameters,
        )

        r1 = (
            8.0 * 0.02 * 100.0
            / (9.80665 * 3.141592653589793**2 * 0.2**5)
        )
        r2 = (
            8.0 * 0.025 * 50.0
            / (9.80665 * 3.141592653589793**2 * 0.08**5)
        )

        expected = (
            1.0 / (r1**-0.5 + r2**-0.5)**2
        )

        self.assertAlmostEqual(
            result.quantities["equivalent_resistance_s2_per_m5"],
            expected,
            places=8,
        )

    def test_series_resistance_matches_darcy_relationship(self):
        parameters = self.pipe_parameters()

        result = calculate_equivalent_pipe_resistance_series(
            pipe_count=2,
            **parameters,
        )

        expected_single = (
            8.0 * 0.02 * 100.0
            / (
                9.80665
                * 3.141592653589793**2
                * 0.1**5
            )
        )

        self.assertAlmostEqual(
            result.quantities["equivalent_resistance_s2_per_m5"],
            2.0 * expected_single,
            places=10,
        )
        self.assertEqual(result.quantities["pipe_count"], 2.0)
        self.assertEqual(
            result.units["equivalent_resistance_s2_per_m5"],
            "s^2/m^5",
        )

    def test_parallel_resistance_matches_darcy_relationship(self):
        parameters = self.pipe_parameters()

        result = calculate_equivalent_pipe_resistance_parallel(
            pipe_count=2,
            **parameters,
        )

        expected_single = (
            8.0 * 0.02 * 100.0
            / (
                9.80665
                * 3.141592653589793**2
                * 0.1**5
            )
        )

        self.assertAlmostEqual(
            result.quantities["equivalent_resistance_s2_per_m5"],
            expected_single / 4.0,
            places=10,
        )

    def test_five_pipe_series_resistance(self):
        parameters = self.pipe_parameters_for_count(5)

        result = calculate_equivalent_pipe_resistance_series(
            pipe_count=5,
            **parameters,
        )

        expected_single = (
            8.0 * 0.02 * 100.0
            / (
                9.80665
                * 3.141592653589793**2
                * 0.1**5
            )
        )

        self.assertAlmostEqual(
            result.quantities["equivalent_resistance_s2_per_m5"],
            5.0 * expected_single,
            places=8,
        )

    def test_five_pipe_parallel_resistance(self):
        parameters = self.pipe_parameters_for_count(5)

        result = calculate_equivalent_pipe_resistance_parallel(
            pipe_count=5,
            **parameters,
        )

        expected_single = (
            8.0 * 0.02 * 100.0
            / (
                9.80665
                * 3.141592653589793**2
                * 0.1**5
            )
        )

        self.assertAlmostEqual(
            result.quantities["equivalent_resistance_s2_per_m5"],
            expected_single / 25.0,
            places=10,
        )

    def test_series_equivalent_resistance_exceeds_each_pipe_resistance(self):
        parameters = {
            "pipe_1_friction_factor": 0.02,
            "pipe_1_length_m": 100.0,
            "pipe_1_diameter_m": 0.2,
            "pipe_2_friction_factor": 0.025,
            "pipe_2_length_m": 50.0,
            "pipe_2_diameter_m": 0.08,
            "pipe_3_friction_factor": 0.03,
            "pipe_3_length_m": 150.0,
            "pipe_3_diameter_m": 0.15,
            "pipe_4_friction_factor": 0.018,
            "pipe_4_length_m": 75.0,
            "pipe_4_diameter_m": 0.12,
            "pipe_5_friction_factor": 0.022,
            "pipe_5_length_m": 200.0,
            "pipe_5_diameter_m": 0.1,
        }

        result = calculate_equivalent_pipe_resistance_series(
            pipe_count=5,
            **parameters,
        )

        equivalent = result.quantities[
            "equivalent_resistance_s2_per_m5"
        ]

        for index in range(1, 6):
            resistance = result.quantities[
                f"pipe_{index}_resistance_s2_per_m5"
            ]

            with self.subTest(pipe=index):
                self.assertGreater(equivalent, resistance)

    def test_parallel_equivalent_resistance_is_below_each_pipe_resistance(self):
        parameters = {
            "pipe_1_friction_factor": 0.02,
            "pipe_1_length_m": 100.0,
            "pipe_1_diameter_m": 0.2,
            "pipe_2_friction_factor": 0.025,
            "pipe_2_length_m": 50.0,
            "pipe_2_diameter_m": 0.08,
            "pipe_3_friction_factor": 0.03,
            "pipe_3_length_m": 150.0,
            "pipe_3_diameter_m": 0.15,
            "pipe_4_friction_factor": 0.018,
            "pipe_4_length_m": 75.0,
            "pipe_4_diameter_m": 0.12,
            "pipe_5_friction_factor": 0.022,
            "pipe_5_length_m": 200.0,
            "pipe_5_diameter_m": 0.1,
        }

        result = calculate_equivalent_pipe_resistance_parallel(
            pipe_count=5,
            **parameters,
        )

        equivalent = result.quantities[
            "equivalent_resistance_s2_per_m5"
        ]

        for index in range(1, 6):
            resistance = result.quantities[
                f"pipe_{index}_resistance_s2_per_m5"
            ]

            with self.subTest(pipe=index):
                self.assertLess(equivalent, resistance)

    def test_parallel_equivalent_resistance_matches_branch_flow_distribution(self):
        parameters = {
            "pipe_1_friction_factor": 0.02,
            "pipe_1_length_m": 100.0,
            "pipe_1_diameter_m": 0.2,
            "pipe_2_friction_factor": 0.025,
            "pipe_2_length_m": 50.0,
            "pipe_2_diameter_m": 0.08,
            "pipe_3_friction_factor": 0.03,
            "pipe_3_length_m": 150.0,
            "pipe_3_diameter_m": 0.15,
            "pipe_4_friction_factor": 0.018,
            "pipe_4_length_m": 75.0,
            "pipe_4_diameter_m": 0.12,
            "pipe_5_friction_factor": 0.022,
            "pipe_5_length_m": 200.0,
            "pipe_5_diameter_m": 0.1,
        }

        result = calculate_equivalent_pipe_resistance_parallel(
            pipe_count=5,
            **parameters,
        )

        head_loss_m = 12.0

        branch_flows = []

        for index in range(1, 6):
            resistance = result.quantities[
                f"pipe_{index}_resistance_s2_per_m5"
            ]

            branch_flow = math.sqrt(head_loss_m / resistance)
            branch_flows.append(branch_flow)

            with self.subTest(pipe=index):
                calculated_head_loss = resistance * branch_flow**2

                self.assertAlmostEqual(
                    calculated_head_loss,
                    head_loss_m,
                    places=10,
                )

        total_branch_flow = math.fsum(branch_flows)

        equivalent_resistance = result.quantities[
            "equivalent_resistance_s2_per_m5"
        ]

        equivalent_flow = math.sqrt(
            head_loss_m / equivalent_resistance
        )

        self.assertAlmostEqual(
            equivalent_flow,
            total_branch_flow,
            places=12,
        )


    def test_series_equivalent_resistance_matches_total_head_loss(self):
        parameters = {
            "pipe_1_friction_factor": 0.02,
            "pipe_1_length_m": 100.0,
            "pipe_1_diameter_m": 0.2,
            "pipe_2_friction_factor": 0.025,
            "pipe_2_length_m": 50.0,
            "pipe_2_diameter_m": 0.08,
            "pipe_3_friction_factor": 0.03,
            "pipe_3_length_m": 150.0,
            "pipe_3_diameter_m": 0.15,
            "pipe_4_friction_factor": 0.018,
            "pipe_4_length_m": 75.0,
            "pipe_4_diameter_m": 0.12,
            "pipe_5_friction_factor": 0.022,
            "pipe_5_length_m": 200.0,
            "pipe_5_diameter_m": 0.1,
        }

        result = calculate_equivalent_pipe_resistance_series(
            pipe_count=5,
            **parameters,
        )

        flow_rate_m3_s = 0.025

        individual_head_losses = []

        for index in range(1, 6):
            resistance = result.quantities[
                f"pipe_{index}_resistance_s2_per_m5"
            ]

            head_loss = resistance * flow_rate_m3_s**2
            individual_head_losses.append(head_loss)

            with self.subTest(pipe=index):
                self.assertGreater(head_loss, 0.0)

        total_head_loss = math.fsum(individual_head_losses)

        equivalent_resistance = result.quantities[
            "equivalent_resistance_s2_per_m5"
        ]

        equivalent_head_loss = (
            equivalent_resistance * flow_rate_m3_s**2
        )

        self.assertAlmostEqual(
            equivalent_head_loss,
            total_head_loss,
            places=10,
        )


    def test_resistance_calculation_handles_intermediate_overflow(self):
        parameters = self.pipe_parameters(
            friction_factor=1e250,
            length=1e100,
            diameter=1e70,
        )

        result = calculate_equivalent_pipe_resistance_series(
            pipe_count=2,
            **parameters,
        )

        resistance = result.quantities[
            "pipe_1_resistance_s2_per_m5"
        ]

        self.assertTrue(resistance > 0)
        self.assertTrue(resistance < float("inf"))

    def test_resistance_calculation_handles_intermediate_underflow(self):
        parameters = self.pipe_parameters(
            friction_factor=1e-200,
            length=1e-200,
            diameter=1e-100,
        )

        result = calculate_equivalent_pipe_resistance_series(
            pipe_count=2,
            **parameters,
        )

        resistance = result.quantities[
            "pipe_1_resistance_s2_per_m5"
        ]

        self.assertTrue(resistance > 0)
        self.assertTrue(resistance < float("inf"))

    def test_parallel_calculation_handles_conductance_square_overflow(self):
        parameters = self.pipe_parameters(
            friction_factor=1.0,
            length=1.0,
            diameter=1e62,
        )

        result = calculate_equivalent_pipe_resistance_parallel(
            pipe_count=2,
            **parameters,
        )

        equivalent = result.quantities[
            "equivalent_resistance_s2_per_m5"
        ]

        self.assertTrue(equivalent > 0)
        self.assertTrue(equivalent < float("inf"))

    def test_unrepresentable_resistance_is_rejected(self):
        parameters = self.pipe_parameters(
            friction_factor=1e308,
            length=1e308,
            diameter=1.0,
        )

        with self.assertRaises(ArithmeticError):
            calculate_equivalent_pipe_resistance_series(
                pipe_count=2,
                **parameters,
            )

    def test_positive_float_from_log_accepts_representable_boundaries(self):
        minimum_positive = math.nextafter(0.0, 1.0)
        maximum_finite = float.fromhex("0x1.fffffffffffffp+1023")

        boundary_cases = (
            ("minimum", math.log(minimum_positive)),
            ("maximum", math.log(maximum_finite)),
        )

        for name, log_value in boundary_cases:
            with self.subTest(boundary=name):
                result = _positive_float_from_log(
                    log_value,
                    f"{name} boundary",
                )

                self.assertTrue(math.isfinite(result))
                self.assertGreater(result, 0.0)

    def test_positive_float_from_log_rejects_values_outside_boundaries(self):
        minimum_positive = math.nextafter(0.0, 1.0)
        maximum_finite = float.fromhex("0x1.fffffffffffffp+1023")

        boundary_cases = (
            ("below minimum", math.nextafter(
                math.log(minimum_positive),
                -math.inf,
            )),
            ("above maximum", math.nextafter(
                math.log(maximum_finite),
                math.inf,
            )),
        )

        for name, log_value in boundary_cases:
            with self.subTest(boundary=name):
                with self.assertRaises(ArithmeticError):
                    _positive_float_from_log(log_value, name)


class PipeNetworkCalculationTests(unittest.TestCase):

    def test_solver_raises_when_max_iterations_is_exhausted(self):
        nodes = [
            {"id": "A", "fixed_head_m": 100.0},
            {"id": "J1", "demand_m3_s": 0.01},
            {"id": "J2", "demand_m3_s": 0.02},
            {"id": "B", "fixed_head_m": 90.0},
        ]

        pipes = [
            self.pipe("P1", "A", "J1"),
            self.pipe("P2", "J1", "J2"),
            self.pipe("P3", "J2", "B"),
        ]

        with self.assertRaisesRegex(
            ArithmeticError,
            "did not converge within 1 sweeps",
        ):
            calculate_pipe_network(
                nodes=nodes,
                pipes=pipes,
                max_iterations=1,
            )

    def setUp(self):
        self.common_pipe = {
            "friction_factor": 0.02,
            "length_m": 100.0,
            "diameter_m": 0.15,
            "loss_coefficient": 0.0,
        }

    def pipe(self, pipe_id, start, end, **overrides):
        return {
            "id": pipe_id,
            "start_node": start,
            "end_node": end,
            **self.common_pipe,
            **overrides,
        }

    def test_pipe_network_rejects_identifiers_with_surrounding_whitespace(self):
        invalid_identifiers = (
            ("node", "id", " A "),
            ("pipe", "id", " P1 "),
            ("pipe", "start_node", " A "),
            ("pipe", "end_node", " B "),
        )

        for record_type, field, value in invalid_identifiers:
            with self.subTest(record_type=record_type, field=field):
                nodes = [
                    {"id": "A", "fixed_head_m": 100.0},
                    {"id": "B", "fixed_head_m": 95.0},
                ]
                pipes = [self.pipe("P1", "A", "B")]
                records = nodes if record_type == "node" else pipes
                records[0][field] = value

                with self.assertRaises(ValueError):
                    calculate_pipe_network(nodes=nodes, pipes=pipes)

    def test_single_pipe_matches_independent_benchmark(self):
        result = calculate_pipe_network(
            nodes=[
                {"id": "A", "fixed_head_m": 100.0},
                {"id": "B", "fixed_head_m": 95.0},
            ],
            pipes=[self.pipe("P1", "A", "B")],
        )

        pipe = result.quantities["pipes"][0]

        self.assertEqual(result.method, "pipe_network")
        assumptions = " ".join(result.assumptions).lower()
        self.assertIn("pumps", assumptions)
        self.assertIn("excluded", assumptions)
        self.assertAlmostEqual(
            pipe["resistance_s2_per_m5"],
            2176.923995195120,
            places=8,
        )
        self.assertAlmostEqual(
            pipe["flow_rate_m3_s"],
            0.047925137654,
            places=10,
        )
        self.assertAlmostEqual(pipe["velocity_m_s"], 2.7120080199)
        self.assertAlmostEqual(pipe["head_loss_m"], 5.0)
        self.assertEqual(pipe["flow_direction"], "start_to_end")

    def test_pump_curve_calculates_forward_flow_and_head(self):
        result = calculate_pipe_network(
            nodes=[
                {"id": "A", "fixed_head_m": 100.0},
                {"id": "B", "fixed_head_m": 95.0},
            ],
            pipes=[
                self.pipe(
                    "P1",
                    "A",
                    "B",
                    pump_shutoff_head_m=10.0,
                    pump_curve_coefficient_s2_per_m5=500.0,
                )
            ],
        )

        pipe = result.quantities["pipes"][0]
        flow = pipe["flow_rate_m3_s"]
        pump_head = 10.0 - 500.0 * flow**2

        self.assertGreater(flow, 0.0)
        self.assertGreaterEqual(pump_head, 0.0)
        assumptions = " ".join(result.assumptions).lower()
        self.assertIn("pump", assumptions)
        self.assertIn("quadratic", assumptions)
        self.assertIn("transient effects are excluded", assumptions)
        self.assertAlmostEqual(
            pipe["head_loss_m"],
            pipe["resistance_s2_per_m5"] * flow**2 - pump_head,
            places=8,
        )

    def test_pump_drives_forward_flow_against_adverse_head_difference(self):
        result = calculate_pipe_network(
            nodes=[
                {"id": "A", "fixed_head_m": 95.0},
                {"id": "B", "fixed_head_m": 100.0},
            ],
            pipes=[
                self.pipe(
                    "P1",
                    "A",
                    "B",
                    pump_shutoff_head_m=10.0,
                    pump_curve_coefficient_s2_per_m5=500.0,
                )
            ],
        )

        pipe = result.quantities["pipes"][0]

        self.assertGreater(pipe["flow_rate_m3_s"], 0.0)
        self.assertEqual(pipe["flow_direction"], "start_to_end")

    def test_pump_produces_zero_flow_above_shutoff_head_difference(self):
        result = calculate_pipe_network(
            nodes=[
                {"id": "A", "fixed_head_m": 85.0},
                {"id": "B", "fixed_head_m": 100.0},
            ],
            pipes=[
                self.pipe(
                    "P1",
                    "A",
                    "B",
                    pump_shutoff_head_m=10.0,
                    pump_curve_coefficient_s2_per_m5=500.0,
                )
            ],
        )

        pipe = result.quantities["pipes"][0]

        self.assertEqual(pipe["flow_rate_m3_s"], 0.0)
        self.assertEqual(pipe["velocity_m_s"], 0.0)
        self.assertEqual(pipe["flow_direction"], "zero")

    def test_parallel_pumps_both_produce_zero_flow_above_shutoff_head(self):
        result = calculate_pipe_network(
            nodes=[
                {"id": "A", "fixed_head_m": 80.0},
                {"id": "B", "fixed_head_m": 100.0},
            ],
            pipes=[
                self.pipe(
                    "P1",
                    "A",
                    "B",
                    pump_shutoff_head_m=10.0,
                    pump_curve_coefficient_s2_per_m5=500.0,
                ),
                self.pipe(
                    "P2",
                    "A",
                    "B",
                    pump_shutoff_head_m=15.0,
                    pump_curve_coefficient_s2_per_m5=300.0,
                ),
            ],
        )

        for pipe in result.quantities["pipes"]:
            with self.subTest(pipe=pipe["pipe_id"]):
                self.assertEqual(pipe["flow_rate_m3_s"], 0.0)
                self.assertEqual(pipe["velocity_m_s"], 0.0)
                self.assertEqual(pipe["flow_direction"], "zero")

    def test_parallel_pump_at_exact_shutoff_head_has_zero_flow(self):
        result = calculate_pipe_network(
            nodes=[
                {"id": "A", "fixed_head_m": 90.0},
                {"id": "B", "fixed_head_m": 100.0},
            ],
            pipes=[
                self.pipe(
                    "P1",
                    "A",
                    "B",
                    pump_shutoff_head_m=10.0,
                    pump_curve_coefficient_s2_per_m5=500.0,
                ),
                self.pipe(
                    "P2",
                    "A",
                    "B",
                    pump_shutoff_head_m=12.0,
                    pump_curve_coefficient_s2_per_m5=300.0,
                ),
            ],
        )

        pipes = {
            pipe["pipe_id"]: pipe
            for pipe in result.quantities["pipes"]
        }

        self.assertEqual(pipes["P1"]["flow_rate_m3_s"], 0.0)
        self.assertEqual(pipes["P1"]["flow_direction"], "zero")
        self.assertGreater(pipes["P2"]["flow_rate_m3_s"], 0.0)
        self.assertEqual(pipes["P2"]["flow_direction"], "start_to_end")

    def test_pump_operating_point_beyond_zero_head_curve_is_rejected(self):
        with self.assertRaises(ArithmeticError):
            calculate_pipe_network(
                nodes=[
                    {"id": "A", "fixed_head_m": 100.0},
                    {"id": "B", "fixed_head_m": 95.0},
                ],
                pipes=[
                    self.pipe(
                        "P1",
                        "A",
                        "B",
                        pump_shutoff_head_m=1.0,
                        pump_curve_coefficient_s2_per_m5=500.0,
                    )
                ],
            )

    def test_constant_head_pump_is_supported(self):
        result = calculate_pipe_network(
            nodes=[
                {"id": "A", "fixed_head_m": 100.0},
                {"id": "B", "fixed_head_m": 95.0},
            ],
            pipes=[
                self.pipe(
                    "P1",
                    "A",
                    "B",
                    pump_shutoff_head_m=10.0,
                    pump_curve_coefficient_s2_per_m5=0.0,
                )
            ],
        )

        pipe = result.quantities["pipes"][0]
        flow = pipe["flow_rate_m3_s"]

        self.assertGreater(flow, 0.0)
        self.assertAlmostEqual(
            pipe["head_loss_m"],
            pipe["resistance_s2_per_m5"] * flow**2 - 10.0,
            places=8,
        )

    def test_invalid_pump_curve_parameters_are_rejected(self):
        invalid_pipes = (
            (
                "incomplete curve",
                {"pump_shutoff_head_m": 10.0},
            ),
            (
                "zero shutoff head",
                {
                    "pump_shutoff_head_m": 0.0,
                    "pump_curve_coefficient_s2_per_m5": 500.0,
                },
            ),
            (
                "negative curve coefficient",
                {
                    "pump_shutoff_head_m": 10.0,
                    "pump_curve_coefficient_s2_per_m5": -1.0,
                },
            ),
            (
                "boolean shutoff head",
                {
                    "pump_shutoff_head_m": True,
                    "pump_curve_coefficient_s2_per_m5": 500.0,
                },
            ),
            (
                "boolean curve coefficient",
                {
                    "pump_shutoff_head_m": 10.0,
                    "pump_curve_coefficient_s2_per_m5": True,
                },
            ),
        )

        for label, overrides in invalid_pipes:
            with self.subTest(case=label):
                with self.assertRaises(ValueError):
                    calculate_pipe_network(
                        nodes=[
                            {"id": "A", "fixed_head_m": 100.0},
                            {"id": "B", "fixed_head_m": 95.0},
                        ],
                        pipes=[self.pipe("P1", "A", "B", **overrides)],
                    )

    def test_two_identical_pumps_in_parallel_match_analytical_benchmark(self):
        result = calculate_pipe_network(
            nodes=[
                {"id": "A", "fixed_head_m": 100.0},
                {"id": "B", "fixed_head_m": 95.0},
            ],
            pipes=[
                self.pipe(
                    "P1",
                    "A",
                    "B",
                    pump_shutoff_head_m=10.0,
                    pump_curve_coefficient_s2_per_m5=500.0,
                ),
                self.pipe(
                    "P2",
                    "A",
                    "B",
                    pump_shutoff_head_m=10.0,
                    pump_curve_coefficient_s2_per_m5=500.0,
                ),
            ],
        )

        pipes = {
            pipe["pipe_id"]: pipe
            for pipe in result.quantities["pipes"]
        }
        nodes = {
            node["node_id"]: node
            for node in result.quantities["nodes"]
        }

        resistance = 2176.923995195120
        expected_branch_flow = (15.0 / (resistance + 500.0)) ** 0.5
        expected_total_flow = 2.0 * expected_branch_flow

        self.assertAlmostEqual(
            pipes["P1"]["flow_rate_m3_s"],
            expected_branch_flow,
            places=10,
        )
        self.assertAlmostEqual(
            pipes["P2"]["flow_rate_m3_s"],
            expected_branch_flow,
            places=10,
        )
        self.assertAlmostEqual(
            pipes["P1"]["flow_rate_m3_s"],
            pipes["P2"]["flow_rate_m3_s"],
            places=12,
        )
        self.assertAlmostEqual(
            nodes["A"]["boundary_supply_m3_s"],
            expected_total_flow,
            places=10,
        )
        self.assertAlmostEqual(
            nodes["B"]["boundary_supply_m3_s"],
            -expected_total_flow,
            places=10,
        )

        for pipe in pipes.values():
            flow = pipe["flow_rate_m3_s"]
            pump_head = 10.0 - 500.0 * flow**2
            self.assertGreaterEqual(pump_head, 0.0)
            self.assertAlmostEqual(
                pipe["head_loss_m"],
                pipe["resistance_s2_per_m5"] * flow**2 - pump_head,
                places=8,
            )

    def test_two_identical_pumps_in_series_match_analytical_benchmark(self):
        result = calculate_pipe_network(
            nodes=[
                {"id": "A", "fixed_head_m": 100.0},
                {"id": "J", "demand_m3_s": 0.0},
                {"id": "B", "fixed_head_m": 90.0},
            ],
            pipes=[
                self.pipe(
                    "P1",
                    "A",
                    "J",
                    pump_shutoff_head_m=10.0,
                    pump_curve_coefficient_s2_per_m5=500.0,
                ),
                self.pipe(
                    "P2",
                    "J",
                    "B",
                    pump_shutoff_head_m=10.0,
                    pump_curve_coefficient_s2_per_m5=500.0,
                ),
            ],
        )

        pipes = {
            pipe["pipe_id"]: pipe
            for pipe in result.quantities["pipes"]
        }
        nodes = {
            node["node_id"]: node
            for node in result.quantities["nodes"]
        }

        resistance = 2176.923995195120
        expected_flow = (30.0 / (2.0 * resistance + 1000.0)) ** 0.5

        self.assertAlmostEqual(
            pipes["P1"]["flow_rate_m3_s"],
            expected_flow,
            places=9,
        )
        self.assertAlmostEqual(
            pipes["P2"]["flow_rate_m3_s"],
            expected_flow,
            places=9,
        )
        self.assertAlmostEqual(
            pipes["P1"]["flow_rate_m3_s"],
            pipes["P2"]["flow_rate_m3_s"],
            places=10,
        )
        self.assertLessEqual(
            abs(nodes["J"]["continuity_residual_m3_s"]),
            1e-9,
        )

        for pipe in pipes.values():
            flow = pipe["flow_rate_m3_s"]
            pump_head = 10.0 - 500.0 * flow**2
            self.assertGreaterEqual(pump_head, 0.0)
            self.assertAlmostEqual(
                pipe["head_loss_m"],
                pipe["resistance_s2_per_m5"] * flow**2 - pump_head,
                places=7,
            )

    def test_unequal_pumps_in_parallel_match_analytical_benchmark(self):
        result = calculate_pipe_network(
            nodes=[
                {"id": "A", "fixed_head_m": 100.0},
                {"id": "B", "fixed_head_m": 95.0},
            ],
            pipes=[
                self.pipe(
                    "P1",
                    "A",
                    "B",
                    pump_shutoff_head_m=10.0,
                    pump_curve_coefficient_s2_per_m5=500.0,
                ),
                self.pipe(
                    "P2",
                    "A",
                    "B",
                    pump_shutoff_head_m=8.0,
                    pump_curve_coefficient_s2_per_m5=300.0,
                ),
            ],
        )

        pipes = {
            pipe["pipe_id"]: pipe
            for pipe in result.quantities["pipes"]
        }
        resistance = 2176.923995195120
        expected_p1 = (15.0 / (resistance + 500.0)) ** 0.5
        expected_p2 = (13.0 / (resistance + 300.0)) ** 0.5

        self.assertAlmostEqual(
            pipes["P1"]["flow_rate_m3_s"],
            expected_p1,
            places=9,
        )
        self.assertAlmostEqual(
            pipes["P2"]["flow_rate_m3_s"],
            expected_p2,
            places=9,
        )
        self.assertNotAlmostEqual(
            pipes["P1"]["flow_rate_m3_s"],
            pipes["P2"]["flow_rate_m3_s"],
            places=6,
        )
        self.assertAlmostEqual(
            result.quantities["nodes"][0]["boundary_supply_m3_s"],
            expected_p1 + expected_p2,
            places=9,
        )

    def test_unequal_parallel_pumps_and_pipe_resistances_match_benchmark(self):
        gravity = 9.80665
        pipe_inputs = {
            "P1": {
                "friction_factor": 0.02,
                "length_m": 100.0,
                "diameter_m": 0.15,
                "pump_shutoff_head_m": 10.0,
                "pump_curve_coefficient_s2_per_m5": 500.0,
            },
            "P2": {
                "friction_factor": 0.025,
                "length_m": 140.0,
                "diameter_m": 0.12,
                "pump_shutoff_head_m": 8.0,
                "pump_curve_coefficient_s2_per_m5": 300.0,
            },
        }

        result = calculate_pipe_network(
            nodes=[
                {"id": "A", "fixed_head_m": 100.0},
                {"id": "B", "fixed_head_m": 95.0},
            ],
            pipes=[
                self.pipe("P1", "A", "B", **pipe_inputs["P1"]),
                self.pipe("P2", "A", "B", **pipe_inputs["P2"]),
            ],
        )

        pipes = {
            pipe["pipe_id"]: pipe
            for pipe in result.quantities["pipes"]
        }

        expected_flows = {}
        for pipe_id, inputs in pipe_inputs.items():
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
            available_head = (
                5.0 + inputs["pump_shutoff_head_m"]
            )
            expected_flows[pipe_id] = (
                available_head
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
                expected_flows[pipe_id],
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
        self.assertAlmostEqual(
            result.quantities["nodes"][0]["boundary_supply_m3_s"],
            sum(expected_flows.values()),
            places=9,
        )

    def test_reverse_flow_is_signed_correctly(self):
        result = calculate_pipe_network(
            nodes=[
                {"id": "A", "fixed_head_m": 95.0},
                {"id": "B", "fixed_head_m": 100.0},
            ],
            pipes=[self.pipe("P1", "A", "B")],
        )

        pipe = result.quantities["pipes"][0]

        self.assertLess(pipe["flow_rate_m3_s"], 0.0)
        self.assertEqual(pipe["flow_direction"], "end_to_start")
        self.assertAlmostEqual(pipe["head_loss_m"], -5.0)

    def test_equal_boundary_heads_produce_zero_flow(self):
        result = calculate_pipe_network(
            nodes=[
                {"id": "A", "fixed_head_m": 100.0},
                {"id": "B", "fixed_head_m": 100.0},
            ],
            pipes=[self.pipe("P1", "A", "B")],
        )

        pipe = result.quantities["pipes"][0]

        self.assertEqual(pipe["flow_rate_m3_s"], 0.0)
        self.assertEqual(pipe["velocity_m_s"], 0.0)
        self.assertEqual(pipe["head_loss_m"], 0.0)
        self.assertEqual(pipe["flow_direction"], "zero")

    def test_junction_continuity_with_external_demand(self):
        result = calculate_pipe_network(
            nodes=[
                {"id": "A", "fixed_head_m": 100.0},
                {"id": "J", "demand_m3_s": 0.01},
                {"id": "B", "fixed_head_m": 90.0},
            ],
            pipes=[
                self.pipe("P1", "A", "J"),
                self.pipe("P2", "J", "B"),
            ],
        )

        nodes = {
            node["node_id"]: node
            for node in result.quantities["nodes"]
        }
        pipes = {
            pipe["pipe_id"]: pipe
            for pipe in result.quantities["pipes"]
        }

        junction = nodes["J"]

        self.assertAlmostEqual(
            pipes["P1"]["flow_rate_m3_s"]
            - pipes["P2"]["flow_rate_m3_s"],
            0.01,
            places=8,
        )
        self.assertLessEqual(
            abs(junction["continuity_residual_m3_s"]),
            1e-9,
        )
        self.assertAlmostEqual(
            junction["hydraulic_head_m"],
            93.9623996383,
            places=7,
        )

    def test_branching_network_flow_distribution(self):
        result = calculate_pipe_network(
            nodes=[
                {"id": "A", "fixed_head_m": 100.0},
                {"id": "J", "demand_m3_s": 0.02},
                {"id": "B", "fixed_head_m": 90.0},
                {"id": "C", "fixed_head_m": 92.0},
            ],
            pipes=[
                self.pipe("P1", "A", "J"),
                self.pipe("P2", "J", "B"),
                self.pipe("P3", "J", "C"),
            ],
        )

        pipes = {
            pipe["pipe_id"]: pipe
            for pipe in result.quantities["pipes"]
        }

        junction = next(
            node
            for node in result.quantities["nodes"]
            if node["node_id"] == "J"
        )

        inflow = pipes["P1"]["flow_rate_m3_s"]
        outflow = (
            pipes["P2"]["flow_rate_m3_s"]
            + pipes["P3"]["flow_rate_m3_s"]
        )

        self.assertGreater(inflow, 0.0)
        self.assertGreater(pipes["P2"]["flow_rate_m3_s"], 0.0)
        self.assertGreater(pipes["P3"]["flow_rate_m3_s"], 0.0)

        self.assertAlmostEqual(
            inflow,
            outflow + 0.02,
            places=8,
        )

        self.assertLessEqual(
            abs(junction["continuity_residual_m3_s"]),
            1e-9,
        )

        self.assertLessEqual(
            result.quantities["maximum_junction_residual_m3_s"],
            1e-9,
        )

    def test_pumped_branch_and_passive_bypass_match_analytical_benchmark(self):
        result = calculate_pipe_network(
            nodes=[
                {"id": "A", "fixed_head_m": 100.0},
                {"id": "J", "demand_m3_s": 0.0},
                {"id": "B", "fixed_head_m": 95.0},
            ],
            pipes=[
                self.pipe(
                    "P1",
                    "A",
                    "J",
                    pump_shutoff_head_m=10.0,
                    pump_curve_coefficient_s2_per_m5=500.0,
                ),
                self.pipe("P2", "J", "B"),
                self.pipe("P3", "A", "B"),
            ],
        )

        pipes = {
            pipe["pipe_id"]: pipe
            for pipe in result.quantities["pipes"]
        }
        nodes = {
            node["node_id"]: node
            for node in result.quantities["nodes"]
        }

        resistance = 2176.923995195120
        expected_pumped_flow = (
            15.0 / (2.0 * resistance + 500.0)
        ) ** 0.5
        expected_bypass_flow = (5.0 / resistance) ** 0.5
        expected_junction_head = (
            95.0 + resistance * expected_pumped_flow**2
        )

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

        self.assertAlmostEqual(
            pipes["P1"]["flow_rate_m3_s"],
            pipes["P2"]["flow_rate_m3_s"],
            places=9,
        )
        self.assertNotAlmostEqual(
            pipes["P1"]["flow_rate_m3_s"],
            pipes["P3"]["flow_rate_m3_s"],
            places=6,
        )

        self.assertAlmostEqual(
            nodes["J"]["hydraulic_head_m"],
            expected_junction_head,
            places=7,
        )
        self.assertAlmostEqual(
            nodes["J"]["continuity_residual_m3_s"],
            0.0,
            delta=1e-9,
        )

        expected_boundary_supply = (
            expected_pumped_flow + expected_bypass_flow
        )
        self.assertAlmostEqual(
            nodes["A"]["boundary_supply_m3_s"],
            expected_boundary_supply,
            places=9,
        )
        self.assertAlmostEqual(
            nodes["B"]["boundary_supply_m3_s"],
            -expected_boundary_supply,
            places=9,
        )

        pump_head = (
            10.0
            - 500.0 * expected_pumped_flow**2
        )
        self.assertGreaterEqual(pump_head, 0.0)
        self.assertAlmostEqual(
            pipes["P1"]["head_loss_m"],
            resistance * expected_pumped_flow**2 - pump_head,
            places=7,
        )
        self.assertAlmostEqual(
            pipes["P2"]["head_loss_m"],
            resistance * expected_pumped_flow**2,
            places=7,
        )
        self.assertAlmostEqual(
            pipes["P3"]["head_loss_m"],
            5.0,
            places=8,
        )

    def test_two_pumped_branches_and_passive_bypass_match_analytical_benchmark(self):
        result = calculate_pipe_network(
            nodes=[
                {"id": "A", "fixed_head_m": 100.0},
                {"id": "J1", "demand_m3_s": 0.0},
                {"id": "J2", "demand_m3_s": 0.0},
                {"id": "B", "fixed_head_m": 95.0},
            ],
            pipes=[
                self.pipe(
                    "P1", "A", "J1",
                    pump_shutoff_head_m=8.0,
                    pump_curve_coefficient_s2_per_m5=300.0,
                ),
                self.pipe("P2", "J1", "B"),
                self.pipe(
                    "P3", "A", "J2",
                    pump_shutoff_head_m=12.0,
                    pump_curve_coefficient_s2_per_m5=700.0,
                ),
                self.pipe("P4", "J2", "B"),
                self.pipe("P5", "A", "B"),
            ],
        )

        resistance = 2176.923995195120
        expected_flows = {
            "P1": (13.0 / (2.0 * resistance + 300.0)) ** 0.5,
            "P2": (13.0 / (2.0 * resistance + 300.0)) ** 0.5,
            "P3": (17.0 / (2.0 * resistance + 700.0)) ** 0.5,
            "P4": (17.0 / (2.0 * resistance + 700.0)) ** 0.5,
            "P5": (5.0 / resistance) ** 0.5,
        }
        expected_heads = {
            "J1": 95.0 + resistance * expected_flows["P2"] ** 2,
            "J2": 95.0 + resistance * expected_flows["P4"] ** 2,
        }

        pipes = {
            item["pipe_id"]: item
            for item in result.quantities["pipes"]
        }
        nodes = {
            item["node_id"]: item
            for item in result.quantities["nodes"]
        }

        for pipe_id, expected_flow in expected_flows.items():
            with self.subTest(pipe=pipe_id):
                self.assertAlmostEqual(
                    pipes[pipe_id]["flow_rate_m3_s"],
                    expected_flow,
                    places=9,
                )

        for junction_id, expected_head in expected_heads.items():
            with self.subTest(junction=junction_id):
                self.assertAlmostEqual(
                    nodes[junction_id]["hydraulic_head_m"],
                    expected_head,
                    places=7,
                )
                self.assertAlmostEqual(
                    nodes[junction_id]["continuity_residual_m3_s"],
                    0.0,
                    delta=1e-9,
                )

        self.assertAlmostEqual(
            pipes["P1"]["flow_rate_m3_s"],
            pipes["P2"]["flow_rate_m3_s"],
            places=9,
        )
        self.assertAlmostEqual(
            pipes["P3"]["flow_rate_m3_s"],
            pipes["P4"]["flow_rate_m3_s"],
            places=9,
        )
        self.assertAlmostEqual(
            nodes["A"]["boundary_supply_m3_s"],
            expected_flows["P1"] + expected_flows["P3"] + expected_flows["P5"],
            places=9,
        )
        self.assertAlmostEqual(
            nodes["B"]["boundary_supply_m3_s"],
            -(expected_flows["P1"] + expected_flows["P3"] + expected_flows["P5"]),
            places=9,
        )
        self.assertLessEqual(
            result.quantities["maximum_junction_residual_m3_s"],
            1e-9,
        )

    def test_unequal_parallel_pumps_feed_shared_demanded_junction(self):
        result = calculate_pipe_network(
            nodes=[
                {"id": "A", "fixed_head_m": 100.0},
                {"id": "J", "demand_m3_s": 0.01},
                {"id": "B", "fixed_head_m": 95.0},
            ],
            pipes=[
                self.pipe(
                    "P1", "A", "J",
                    pump_shutoff_head_m=8.0,
                    pump_curve_coefficient_s2_per_m5=300.0,
                ),
                self.pipe(
                    "P2", "A", "J",
                    pump_shutoff_head_m=12.0,
                    pump_curve_coefficient_s2_per_m5=700.0,
                ),
                self.pipe("P3", "J", "B"),
            ],
        )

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

        self.assertNotAlmostEqual(
            pipes["P1"]["flow_rate_m3_s"],
            pipes["P2"]["flow_rate_m3_s"],
            places=6,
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

    def test_negative_junction_demand_represents_injection(self):
        result = calculate_pipe_network(
            nodes=[
                {"id": "A", "fixed_head_m": 100.0},
                {"id": "J", "demand_m3_s": -0.01},
                {"id": "B", "fixed_head_m": 90.0},
            ],
            pipes=[
                self.pipe("P1", "A", "J"),
                self.pipe("P2", "J", "B"),
            ],
        )

        nodes = {
            node["node_id"]: node
            for node in result.quantities["nodes"]
        }

        self.assertGreater(
            nodes["J"]["hydraulic_head_m"],
            95.0,
        )
        self.assertLessEqual(
            abs(nodes["J"]["continuity_residual_m3_s"]),
            1e-9,
        )

    def test_minor_loss_reduces_flow(self):
        baseline = calculate_pipe_network(
            nodes=[
                {"id": "A", "fixed_head_m": 100.0},
                {"id": "B", "fixed_head_m": 95.0},
            ],
            pipes=[self.pipe("P1", "A", "B")],
        )

        with_minor_loss = calculate_pipe_network(
            nodes=[
                {"id": "A", "fixed_head_m": 100.0},
                {"id": "B", "fixed_head_m": 95.0},
            ],
            pipes=[
                self.pipe("P1", "A", "B", loss_coefficient=5.0)
            ],
        )

        baseline_flow = baseline.quantities["pipes"][0]["flow_rate_m3_s"]
        minor_flow = with_minor_loss.quantities["pipes"][0]["flow_rate_m3_s"]

        self.assertGreater(baseline_flow, minor_flow)
        self.assertGreater(
            with_minor_loss.quantities["pipes"][0][
                "resistance_s2_per_m5"
            ],
            baseline.quantities["pipes"][0][
                "resistance_s2_per_m5"
            ],
        )

    def test_multiple_fixed_head_boundaries(self):
        result = calculate_pipe_network(
            nodes=[
                {"id": "A", "fixed_head_m": 100.0},
                {"id": "B", "fixed_head_m": 95.0},
                {"id": "C", "fixed_head_m": 90.0},
            ],
            pipes=[
                self.pipe("P1", "A", "B"),
                self.pipe("P2", "B", "C"),
            ],
        )

        self.assertEqual(result.quantities["node_count"], 3)
        self.assertEqual(result.quantities["pipe_count"], 2)

        supplies = [
            node["boundary_supply_m3_s"]
            for node in result.quantities["nodes"]
        ]

        self.assertGreater(supplies[0], 0.0)
        self.assertAlmostEqual(supplies[1], 0.0, places=12)
        self.assertLess(supplies[2], 0.0)

    def test_boundary_supply_balances_junction_demand(self):
        result = calculate_pipe_network(
            nodes=[
                {"id": "A", "fixed_head_m": 100.0},
                {"id": "J", "demand_m3_s": 0.01},
                {"id": "B", "fixed_head_m": 90.0},
            ],
            pipes=[
                self.pipe("P1", "A", "J"),
                self.pipe("P2", "J", "B"),
            ],
        )

        boundary_supply = math.fsum(
            node["boundary_supply_m3_s"]
            for node in result.quantities["nodes"]
        )

        self.assertAlmostEqual(boundary_supply, 0.01, places=8)

    def test_result_is_json_serializable(self):
        result = calculate_pipe_network(
            nodes=[
                {"id": "A", "fixed_head_m": 100.0},
                {"id": "J", "demand_m3_s": 0.01},
                {"id": "B", "fixed_head_m": 90.0},
            ],
            pipes=[
                self.pipe("P1", "A", "J"),
                self.pipe("P2", "J", "B"),
            ],
        )

        serialized = json.dumps(asdict(result), allow_nan=False)

        self.assertTrue(serialized)
        self.assertIn('"pipe_network"', serialized)

    def test_duplicate_node_ids_are_rejected(self):
        with self.assertRaises(ValueError):
            calculate_pipe_network(
                nodes=[
                    {"id": "A", "fixed_head_m": 100.0},
                    {"id": "A", "fixed_head_m": 95.0},
                ],
                pipes=[self.pipe("P1", "A", "A")],
            )

    def test_duplicate_pipe_ids_are_rejected(self):
        with self.assertRaises(ValueError):
            calculate_pipe_network(
                nodes=[
                    {"id": "A", "fixed_head_m": 100.0},
                    {"id": "B", "fixed_head_m": 95.0},
                ],
                pipes=[
                    self.pipe("P1", "A", "B"),
                    self.pipe("P1", "A", "B"),
                ],
            )

    def test_unknown_node_and_pipe_fields_are_rejected(self):
        nodes = [
            {"id": "A", "fixed_head_m": 100.0},
            {"id": "B", "fixed_head_m": 95.0},
        ]

        invalid_node = [
            {"id": "A", "fixed_head_m": 100.0, "elevation": 10.0},
            nodes[1],
        ]

        with self.assertRaisesRegex(ValueError, "unsupported fields"):
            calculate_pipe_network(
                nodes=invalid_node,
                pipes=[self.pipe("P1", "A", "B")],
            )

        invalid_pipe = self.pipe("P1", "A", "B")
        invalid_pipe["roughness_m"] = 0.0001

        with self.assertRaisesRegex(ValueError, "unsupported fields"):
            calculate_pipe_network(
                nodes=nodes,
                pipes=[invalid_pipe],
            )

    def test_unknown_pipe_endpoint_is_rejected(self):
        with self.assertRaises(ValueError):
            calculate_pipe_network(
                nodes=[
                    {"id": "A", "fixed_head_m": 100.0},
                    {"id": "B", "fixed_head_m": 95.0},
                ],
                pipes=[self.pipe("P1", "A", "UNKNOWN")],
            )

    def test_self_loop_is_rejected(self):
        with self.assertRaises(ValueError):
            calculate_pipe_network(
                nodes=[
                    {"id": "A", "fixed_head_m": 100.0},
                    {"id": "B", "fixed_head_m": 95.0},
                ],
                pipes=[self.pipe("P1", "A", "A")],
            )

    def test_node_must_specify_exactly_one_boundary_or_demand(self):
        invalid_nodes = [
            {"id": "J"},
            {
                "id": "J",
                "fixed_head_m": 100.0,
                "demand_m3_s": 0.01,
            },
        ]

        for invalid_node in invalid_nodes:
            with self.subTest(node=invalid_node):
                with self.assertRaises(ValueError):
                    calculate_pipe_network(
                        nodes=[
                            {"id": "A", "fixed_head_m": 100.0},
                            invalid_node,
                        ],
                        pipes=[self.pipe("P1", "A", "J")],
                    )

    def test_invalid_pipe_properties_are_rejected(self):
        invalid_properties = {
            "friction_factor": 0.0,
            "length_m": 0.0,
            "diameter_m": 0.0,
            "loss_coefficient": -1.0,
        }

        for property_name, invalid_value in invalid_properties.items():
            with self.subTest(property=property_name):
                with self.assertRaises(ValueError):
                    calculate_pipe_network(
                        nodes=[
                            {"id": "A", "fixed_head_m": 100.0},
                            {"id": "B", "fixed_head_m": 95.0},
                        ],
                        pipes=[
                            self.pipe(
                                "P1",
                                "A",
                                "B",
                                **{property_name: invalid_value},
                            )
                        ],
                    )

    def test_boolean_pipe_parameters_are_rejected(self):
        for property_name in (
            "friction_factor",
            "length_m",
            "diameter_m",
            "loss_coefficient",
        ):
            with self.subTest(property=property_name):
                with self.assertRaises(ValueError):
                    calculate_pipe_network(
                        nodes=[
                            {"id": "A", "fixed_head_m": 100.0},
                            {"id": "B", "fixed_head_m": 95.0},
                        ],
                        pipes=[
                            self.pipe(
                                "P1",
                                "A",
                                "B",
                                **{property_name: True},
                            )
                        ],
                    )

    def test_non_finite_node_values_are_rejected(self):
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    calculate_pipe_network(
                        nodes=[
                            {"id": "A", "fixed_head_m": value},
                            {"id": "B", "fixed_head_m": 95.0},
                        ],
                        pipes=[self.pipe("P1", "A", "B")],
                    )

    def test_component_without_fixed_head_is_rejected(self):
        with self.assertRaisesRegex(
            ValueError,
            "fixed.head|boundary",
        ):
            calculate_pipe_network(
                nodes=[
                    {"id": "A", "fixed_head_m": 100.0},
                    {"id": "J1", "demand_m3_s": 0.01},
                    {"id": "J2", "demand_m3_s": 0.02},
                ],
                pipes=[
                    self.pipe("P1", "J1", "J2"),
                ],
            )
    def test_invalid_solver_controls_are_rejected(self):
        nodes = [
            {"id": "A", "fixed_head_m": 100.0},
            {"id": "B", "fixed_head_m": 95.0},
        ]
        pipes = [self.pipe("P1", "A", "B")]

        with self.assertRaises(ValueError):
            calculate_pipe_network(
                nodes,
                pipes,
                head_tolerance_m=0.0,
            )

        with self.assertRaises(ValueError):
            calculate_pipe_network(
                nodes,
                pipes,
                flow_tolerance_m3_s=-1.0,
            )

        for value in (0, -1, True, 1.5):
            with self.subTest(max_iterations=value):
                with self.assertRaises(ValueError):
                    calculate_pipe_network(
                        nodes,
                        pipes,
                        max_iterations=value,
                    )

    def test_node_and_pipe_limits_are_enforced(self):
        nodes = [
            {"id": f"N{i}", "fixed_head_m": 100.0}
            for i in range(51)
        ]
        pipes = [
            self.pipe(f"P{i}", "N0", f"N{i}")
            for i in range(1, 51)
        ]

        with self.assertRaises(ValueError):
            calculate_pipe_network(nodes, pipes)

        nodes = [
            {"id": f"N{i}", "fixed_head_m": 100.0}
            for i in range(102)
        ]
        pipes = [
            self.pipe(f"P{i}", "N0", f"N{i}")
            for i in range(1, 102)
        ]

        with self.assertRaises(ValueError):
            calculate_pipe_network(nodes, pipes)

    def test_disconnected_boundary_components_are_allowed(self):
        result = calculate_pipe_network(
            nodes=[
                {"id": "A", "fixed_head_m": 100.0},
                {"id": "B", "fixed_head_m": 95.0},
                {"id": "C", "fixed_head_m": 80.0},
                {"id": "D", "fixed_head_m": 75.0},
            ],
            pipes=[
                self.pipe("P1", "A", "B"),
                self.pipe("P2", "C", "D"),
            ],
        )

        self.assertEqual(result.quantities["node_count"], 4)
        self.assertEqual(result.quantities["pipe_count"], 2)
        self.assertEqual(result.quantities["iterations"], 0)


    def test_unhashable_pipe_endpoints_are_rejected(self):
        for endpoint in ([], {}, None, 123):
            with self.subTest(endpoint=endpoint):
                with self.assertRaises(ValueError):
                    calculate_pipe_network(
                        nodes=[
                            {"id": "A", "fixed_head_m": 100.0},
                            {"id": "B", "fixed_head_m": 95.0},
                        ],
                        pipes=[
                            self.pipe("P1", "A", endpoint),
                        ],
                    )

    def test_all_boundary_network_requires_zero_solver_iterations(self):
        result = calculate_pipe_network(
            nodes=[
                {"id": "A", "fixed_head_m": 100.0},
                {"id": "B", "fixed_head_m": 95.0},
            ],
            pipes=[self.pipe("P1", "A", "B")],
        )

        self.assertEqual(result.quantities["iterations"], 0)
        self.assertEqual(
            result.quantities["maximum_junction_residual_m3_s"],
            0.0,
        )


if __name__ == "__main__":

    unittest.main()
