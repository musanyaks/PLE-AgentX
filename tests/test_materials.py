"""Tests for engineering material-property calculations."""

import math
import unittest

from agent.engineering.materials import derive_material_properties


VALID = {
    "density_kg_m3": 7850,
    "youngs_modulus_pa": 200e9,
    "poissons_ratio": 0.3,
    "thermal_conductivity_w_m_k": 45,
    "specific_heat_capacity_j_kg_k": 490,
    "gravity_m_s2": 9.80665,
}


class MaterialsCalculatorTests(unittest.TestCase):

    def test_derives_expected_material_properties(self):
        result = derive_material_properties(**VALID)
        quantities = result.quantities

        self.assertAlmostEqual(
            quantities["shear_modulus_pa"],
            200e9 / (2 * 1.3),
        )
        self.assertAlmostEqual(
            quantities["bulk_modulus_pa"],
            200e9 / (3 * 0.4),
        )
        self.assertAlmostEqual(
            quantities["thermal_diffusivity_m2_s"],
            45 / (7850 * 490),
        )
        self.assertAlmostEqual(
            quantities["specific_weight_n_m3"],
            7850 * 9.80665,
        )

    def test_preserves_all_input_properties(self):
        result = derive_material_properties(**VALID)

        for name, value in VALID.items():
            with self.subTest(parameter=name):
                self.assertEqual(result.quantities[name], value)

    def test_reports_expected_method_and_units(self):
        result = derive_material_properties(**VALID)

        self.assertEqual(result.method, "derive_material_properties")
        self.assertEqual(
            result.units["thermal_diffusivity_m2_s"],
            "m^2/s",
        )
        self.assertEqual(result.units["specific_weight_n_m3"], "N/m^3")
        self.assertEqual(result.units["poissons_ratio"], "dimensionless")
        self.assertEqual(set(result.quantities), set(result.units))

    def test_reports_explicit_assumptions(self):
        result = derive_material_properties(**VALID)

        self.assertEqual(len(result.assumptions), 8)
        self.assertTrue(
            any("homogeneous and isotropic" in item
                for item in result.assumptions)
        )
        self.assertTrue(
            any("not certified" in item for item in result.assumptions)
        )

    def test_accepts_negative_poisson_ratio_in_stable_range(self):
        parameters = {**VALID, "poissons_ratio": -0.5}
        result = derive_material_properties(**parameters)

        self.assertGreater(result.quantities["shear_modulus_pa"], 0)
        self.assertGreater(result.quantities["bulk_modulus_pa"], 0)

    def test_rejects_poisson_ratio_at_or_outside_stability_limits(self):
        for value in (-1.0, -1.01, 0.5, 0.51):
            with self.subTest(poissons_ratio=value):
                with self.assertRaises(ValueError):
                    derive_material_properties(
                        **{**VALID, "poissons_ratio": value}
                    )

    def test_rejects_zero_or_negative_positive_only_inputs(self):
        names = (
            "density_kg_m3",
            "youngs_modulus_pa",
            "thermal_conductivity_w_m_k",
            "specific_heat_capacity_j_kg_k",
            "gravity_m_s2",
        )

        for name in names:
            for value in (0, -1):
                with self.subTest(parameter=name, value=value):
                    with self.assertRaises(ValueError):
                        derive_material_properties(
                            **{**VALID, name: value}
                        )

    def test_rejects_boolean_inputs(self):
        for name in VALID:
            with self.subTest(parameter=name):
                with self.assertRaises(ValueError):
                    derive_material_properties(
                        **{**VALID, name: True}
                    )

    def test_rejects_non_finite_inputs(self):
        for name in VALID:
            for value in (math.nan, math.inf, -math.inf):
                with self.subTest(parameter=name, value=value):
                    with self.assertRaises(ValueError):
                        derive_material_properties(
                            **{**VALID, name: value}
                        )

    def test_rejects_overflowing_volumetric_heat_capacity(self):
        parameters = {
            **VALID,
            "density_kg_m3": 1e308,
            "specific_heat_capacity_j_kg_k": 1e308,
        }

        with self.assertRaises(ArithmeticError):
            derive_material_properties(**parameters)

    def test_rejects_overflowing_specific_weight(self):
        parameters = {
            **VALID,
            "density_kg_m3": 1e308,
            "gravity_m_s2": 1e308,
        }

        with self.assertRaises(ArithmeticError):
            derive_material_properties(**parameters)


if __name__ == "__main__":
    unittest.main()
