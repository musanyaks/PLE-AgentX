
"""Tests for thermodynamics and heat-transfer calculations."""

import json
import unittest
from dataclasses import asdict

from agent.engineering.thermodynamics import (
    calculate_conduction,
    calculate_convection,
    calculate_first_law_energy_balance,
    calculate_latent_heat,
    calculate_sensible_heat,
    calculate_thermal_resistance,
)


class SensibleHeatTests(unittest.TestCase):

    def test_heating_calculation(self):
        result = calculate_sensible_heat(
            mass_kg=2,
            specific_heat_capacity_j_kg_k=4184,
            initial_temperature_k=290,
            final_temperature_k=300,
        )

        self.assertEqual(result.method, "sensible_heat")
        self.assertAlmostEqual(
            result.quantities["heat_transfer_j"],
            83680,
        )
        self.assertEqual(
            result.quantities["temperature_change_k"],
            10,
        )

    def test_overflowing_heat_calculation_is_rejected(self):
        with self.assertRaises(ArithmeticError):
            calculate_sensible_heat(
                mass_kg=1e308,
                specific_heat_capacity_j_kg_k=1e308,
                initial_temperature_k=0,
                final_temperature_k=1,
            )

    def test_cooling_produces_negative_heat(self):
        result = calculate_sensible_heat(2, 4184, 300, 290)

        self.assertAlmostEqual(
            result.quantities["heat_transfer_j"],
            -83680,
        )

    def test_no_temperature_change(self):
        result = calculate_sensible_heat(2, 4184, 300, 300)

        self.assertEqual(result.quantities["heat_transfer_j"], 0)

    def test_zero_kelvin_is_accepted(self):
        result = calculate_sensible_heat(2, 4184, 0, 300)

        self.assertAlmostEqual(
            result.quantities["heat_transfer_j"],
            2 * 4184 * 300,
        )

    def test_negative_absolute_temperature_is_rejected(self):
        for value in (-1, True, float("nan"), float("inf")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    calculate_sensible_heat(2, 4184, value, 300)

    def test_invalid_mass(self):
        for value in (0, -1, True, float("nan"), float("inf")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    calculate_sensible_heat(value, 4184, 290, 300)

    def test_invalid_specific_heat_capacity(self):
        for value in (0, -1, True, float("nan")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    calculate_sensible_heat(2, value, 290, 300)

    def test_result_contains_assumptions_and_units(self):
        result = calculate_sensible_heat(2, 4184, 290, 300)

        self.assertIn("heat_transfer_j", result.units)
        self.assertTrue(result.assumptions)


class LatentHeatTests(unittest.TestCase):

    def test_absorbed_latent_heat(self):
        result = calculate_latent_heat(2, 334000, "absorbed")

        self.assertEqual(result.method, "latent_heat")
        self.assertAlmostEqual(
            result.quantities["heat_transfer_j"],
            668000,
        )

    def test_released_latent_heat(self):
        result = calculate_latent_heat(2, 334000, "released")

        self.assertAlmostEqual(
            result.quantities["heat_transfer_j"],
            -668000,
        )

    def test_invalid_direction(self):
        for direction in ("heating", "cooling", "", None, 1):
            with self.subTest(direction=direction):
                with self.assertRaises(ValueError):
                    calculate_latent_heat(2, 334000, direction)

    def test_invalid_mass_and_latent_heat(self):
        for mass, latent_heat in (
            (0, 334000),
            (-1, 334000),
            (2, 0),
            (2, -334000),
            (True, 334000),
            (2, float("nan")),
        ):
            with self.subTest(mass=mass, latent_heat=latent_heat):
                with self.assertRaises(ValueError):
                    calculate_latent_heat(
                        mass,
                        latent_heat,
                        "absorbed",
                    )


class ConductionTests(unittest.TestCase):

    def test_plane_wall_conduction(self):
        result = calculate_conduction(
            hot_temperature_k=320,
            cold_temperature_k=300,
            conductivity_w_m_k=0.5,
            area_m2=10,
            thickness_m=0.2,
        )

        self.assertEqual(result.method, "conduction")
        self.assertAlmostEqual(
            result.quantities["thermal_resistance_k_w"],
            0.04,
        )
        self.assertAlmostEqual(
            result.quantities["heat_transfer_rate_w"],
            500,
        )
        self.assertAlmostEqual(
            result.quantities["heat_flux_w_m2"],
            50,
        )

    def test_zero_kelvin_cold_boundary_is_accepted(self):
        result = calculate_conduction(320, 0, 0.5, 10, 0.2)

        self.assertAlmostEqual(
            result.quantities["heat_transfer_rate_w"],
            8000,
        )

    def test_negative_absolute_temperatures_are_rejected(self):
        cases = (
            (-1, 300, 0.5, 10, 0.2),
            (320, -1, 0.5, 10, 0.2),
        )

        for parameters in cases:
            with self.subTest(parameters=parameters):
                with self.assertRaises(ValueError):
                    calculate_conduction(*parameters)

    def test_hot_temperature_must_exceed_cold_temperature(self):
        for hot, cold in ((300, 320), (300, 300)):
            with self.subTest(hot=hot, cold=cold):
                with self.assertRaises(ValueError):
                    calculate_conduction(hot, cold, 0.5, 10, 0.2)

    def test_invalid_conduction_parameters(self):
        cases = (
            (320, 300, 0, 10, 0.2),
            (320, 300, 0.5, 0, 0.2),
            (320, 300, 0.5, 10, 0),
            (320, 300, True, 10, 0.2),
            (320, 300, 0.5, float("inf"), 0.2),
        )

        for parameters in cases:
            with self.subTest(parameters=parameters):
                with self.assertRaises(ValueError):
                    calculate_conduction(*parameters)


class ConvectionTests(unittest.TestCase):

    def test_surface_to_fluid_heat_transfer(self):
        result = calculate_convection(320, 300, 10, 2)

        self.assertEqual(result.method, "convection")
        self.assertAlmostEqual(
            result.quantities["heat_transfer_rate_w"],
            400,
        )
        self.assertAlmostEqual(
            result.quantities["heat_flux_w_m2"],
            200,
        )

    def test_fluid_to_surface_heat_transfer(self):
        result = calculate_convection(290, 300, 10, 2)

        self.assertAlmostEqual(
            result.quantities["heat_transfer_rate_w"],
            -200,
        )

    def test_equal_temperatures_produce_zero_heat_transfer(self):
        result = calculate_convection(300, 300, 10, 2)

        self.assertEqual(
            result.quantities["heat_transfer_rate_w"],
            0,
        )

    def test_zero_kelvin_is_accepted(self):
        surface_zero = calculate_convection(0, 300, 10, 2)
        fluid_zero = calculate_convection(300, 0, 10, 2)

        self.assertEqual(
            surface_zero.quantities["heat_transfer_rate_w"],
            -6000,
        )
        self.assertEqual(
            fluid_zero.quantities["heat_transfer_rate_w"],
            6000,
        )

    def test_invalid_convection_parameters(self):
        cases = (
            (-1, 300, 10, 2),
            (300, -1, 10, 2),
            (300, 300, 0, 2),
            (300, 300, 10, 0),
            (True, 300, 10, 2),
            (300, 300, 10, float("nan")),
        )

        for parameters in cases:
            with self.subTest(parameters=parameters):
                with self.assertRaises(ValueError):
                    calculate_convection(*parameters)


class ThermalResistanceTests(unittest.TestCase):

    def test_two_resistances_in_series(self):
        result = calculate_thermal_resistance(
            hot_temperature_k=350,
            cold_temperature_k=300,
            resistances_k_w=[0.2, 0.3],
        )

        self.assertEqual(result.method, "thermal_resistance")
        self.assertAlmostEqual(
            result.quantities["total_thermal_resistance_k_w"],
            0.5,
        )
        self.assertAlmostEqual(
            result.quantities["heat_transfer_rate_w"],
            100,
        )

    def test_multiple_resistances_in_series(self):
        result = calculate_thermal_resistance(
            350,
            300,
            [0.1, 0.2, 0.3, 0.4],
        )

        self.assertAlmostEqual(
            result.quantities["total_thermal_resistance_k_w"],
            1.0,
        )
        self.assertAlmostEqual(
            result.quantities["heat_transfer_rate_w"],
            50,
        )

    def test_zero_kelvin_cold_boundary_is_accepted(self):
        result = calculate_thermal_resistance(350, 0, [0.5])

        self.assertAlmostEqual(
            result.quantities["heat_transfer_rate_w"],
            700,
        )

    def test_invalid_resistance_collection(self):
        for resistances in ([], (), None, 0.5, "0.5"):
            with self.subTest(resistances=resistances):
                with self.assertRaises(ValueError):
                    calculate_thermal_resistance(
                        350,
                        300,
                        resistances,
                    )

    def test_invalid_individual_resistance(self):
        cases = (
            [0.2, 0],
            [0.2, -0.1],
            [0.2, True],
            [0.2, float("nan")],
            [0.2, float("inf")],
        )

        for resistances in cases:
            with self.subTest(resistances=resistances):
                with self.assertRaises(ValueError):
                    calculate_thermal_resistance(
                        350,
                        300,
                        resistances,
                    )

    def test_hot_temperature_must_exceed_cold_temperature(self):
        with self.assertRaises(ValueError):
            calculate_thermal_resistance(300, 350, [0.2])

    def test_each_resistance_is_reported(self):
        result = calculate_thermal_resistance(
            350,
            300,
            [0.2, 0.3],
        )

        self.assertIn("resistance_1_k_w", result.quantities)
        self.assertIn("resistance_2_k_w", result.quantities)
        self.assertEqual(
            result.quantities["number_of_resistances"],
            2,
        )


class FirstLawTests(unittest.TestCase):

    def test_heat_added_and_work_done(self):
        result = calculate_first_law_energy_balance(
            heat_added_j=1000,
            work_done_by_system_j=300,
        )

        self.assertEqual(
            result.quantities["change_internal_energy_j"],
            700,
        )

    def test_work_exceeds_heat_added(self):
        result = calculate_first_law_energy_balance(200, 500)

        self.assertEqual(
            result.quantities["change_internal_energy_j"],
            -300,
        )

    def test_negative_heat_and_work_are_supported(self):
        result = calculate_first_law_energy_balance(-100, -50)

        self.assertEqual(
            result.quantities["change_internal_energy_j"],
            -50,
        )

    def test_invalid_energy_inputs(self):
        cases = (
            (True, 100),
            (100, False),
            (float("nan"), 100),
            (100, float("inf")),
            ("100", 50),
            (100, None),
        )

        for heat, work in cases:
            with self.subTest(heat=heat, work=work):
                with self.assertRaises(ValueError):
                    calculate_first_law_energy_balance(heat, work)


class SerializationTests(unittest.TestCase):

    def test_all_results_are_json_serializable(self):
        results = [
            calculate_sensible_heat(2, 4184, 290, 300),
            calculate_latent_heat(2, 334000, "absorbed"),
            calculate_conduction(320, 300, 0.5, 10, 0.2),
            calculate_convection(320, 300, 10, 2),
            calculate_thermal_resistance(350, 300, [0.2, 0.3]),
            calculate_first_law_energy_balance(1000, 300),
        ]

        for result in results:
            with self.subTest(method=result.method):
                encoded = json.dumps(asdict(result), allow_nan=False)
                self.assertTrue(encoded)


if __name__ == "__main__":
    unittest.main()
