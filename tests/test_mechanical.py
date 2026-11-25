"""Tests for core mechanical calculations."""

import unittest

from agent.engineering.mechanical import (
    calculate_gravitational_potential_energy,
    calculate_kinetic_energy,
    calculate_newtons_second_law,
    calculate_rotational_power,
    calculate_rotational_torque,
    calculate_work_done,
)


class MechanicalCalculationTests(unittest.TestCase):

    def test_newtons_second_law(self):
        result = calculate_newtons_second_law(10, 2)
        self.assertEqual(result.quantities["force_n"], 20)

    def test_newtons_second_law_allows_negative_acceleration(self):
        result = calculate_newtons_second_law(10, -2)
        self.assertEqual(result.quantities["force_n"], -20)

    def test_work_done(self):
        result = calculate_work_done(100, 5)
        self.assertEqual(result.quantities["work_j"], 500)

    def test_work_done_allows_zero(self):
        result = calculate_work_done(0, 5)
        self.assertEqual(result.quantities["work_j"], 0)

    def test_kinetic_energy(self):
        result = calculate_kinetic_energy(10, 4)
        self.assertEqual(result.quantities["kinetic_energy_j"], 80)

    def test_kinetic_energy_is_independent_of_velocity_sign(self):
        positive = calculate_kinetic_energy(10, 4)
        negative = calculate_kinetic_energy(10, -4)
        self.assertEqual(
            positive.quantities["kinetic_energy_j"],
            negative.quantities["kinetic_energy_j"],
        )

    def test_gravitational_potential_energy(self):
        result = calculate_gravitational_potential_energy(
            10, 5, 9.81
        )
        self.assertAlmostEqual(
            result.quantities["potential_energy_j"],
            490.5,
        )

    def test_potential_energy_at_datum_is_zero(self):
        result = calculate_gravitational_potential_energy(10, 0)
        self.assertEqual(
            result.quantities["potential_energy_j"],
            0,
        )

    def test_rotational_torque(self):
        result = calculate_rotational_torque(100, 0.5)
        self.assertEqual(result.quantities["torque_nm"], 50)

    def test_rotational_power(self):
        result = calculate_rotational_power(50, 100)
        self.assertEqual(result.quantities["power_w"], 5000)

    def test_all_results_have_assumptions(self):
        results = (
            calculate_newtons_second_law(10, 2),
            calculate_work_done(100, 5),
            calculate_kinetic_energy(10, 4),
            calculate_gravitational_potential_energy(10, 5),
            calculate_rotational_torque(100, 0.5),
            calculate_rotational_power(50, 100),
        )

        for result in results:
            with self.subTest(method=result.method):
                self.assertTrue(result.assumptions)
                self.assertTrue(result.units)
                self.assertTrue(result.quantities)

    def test_invalid_mass_rejected(self):
        for mass in (0, -1, float("nan"), float("inf"), True):
            with self.subTest(mass=mass):
                with self.assertRaises(ValueError):
                    calculate_newtons_second_law(mass, 2)

    def test_non_finite_acceleration_rejected(self):
        for acceleration in (float("nan"), float("inf"), True):
            with self.subTest(acceleration=acceleration):
                with self.assertRaises(ValueError):
                    calculate_newtons_second_law(10, acceleration)

    def test_negative_work_inputs_rejected(self):
        with self.assertRaises(ValueError):
            calculate_work_done(-1, 5)

        with self.assertRaises(ValueError):
            calculate_work_done(10, -5)

    def test_invalid_kinetic_energy_inputs_rejected(self):
        with self.assertRaises(ValueError):
            calculate_kinetic_energy(0, 5)

        with self.assertRaises(ValueError):
            calculate_kinetic_energy(10, float("nan"))

    def test_invalid_potential_energy_inputs_rejected(self):
        with self.assertRaises(ValueError):
            calculate_gravitational_potential_energy(10, -1)

        with self.assertRaises(ValueError):
            calculate_gravitational_potential_energy(10, 5, 0)

    def test_invalid_torque_inputs_rejected(self):
        with self.assertRaises(ValueError):
            calculate_rotational_torque(-1, 2)

        with self.assertRaises(ValueError):
            calculate_rotational_torque(10, -2)

    def test_invalid_rotational_power_inputs_rejected(self):
        with self.assertRaises(ValueError):
            calculate_rotational_power(-1, 2)

        with self.assertRaises(ValueError):
            calculate_rotational_power(10, -2)

    def test_extremely_large_values_rejected(self):
        huge = 10**10000

        calculations = (
            lambda: calculate_newtons_second_law(huge, 2),
            lambda: calculate_work_done(huge, 2),
            lambda: calculate_kinetic_energy(huge, 2),
            lambda: calculate_gravitational_potential_energy(huge, 2),
            lambda: calculate_rotational_torque(huge, 2),
            lambda: calculate_rotational_power(huge, 2),
        )

        for calculation in calculations:
            with self.subTest(calculation=calculation):
                with self.assertRaises(ValueError):
                    calculation()


if __name__ == "__main__":
    unittest.main()
