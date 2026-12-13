"""Tests for independent verification of material-property results."""

import unittest
from dataclasses import replace
from unittest.mock import patch

from agent.engineering.materials import (
    derive_material_properties,
)
from agent.verification.materials_checks import (
    verify_material_properties,
)


VALID = {
    "density_kg_m3": 7850,
    "youngs_modulus_pa": 200e9,
    "poissons_ratio": 0.3,
    "thermal_conductivity_w_m_k": 45,
    "specific_heat_capacity_j_kg_k": 490,
    "gravity_m_s2": 9.80665,
}


class MaterialsVerificationTests(unittest.TestCase):

    def setUp(self):
        self.result = derive_material_properties(**VALID)

    def test_valid_result_passes_all_checks(self):
        report = verify_material_properties(VALID, self.result)

        self.assertTrue(report.passed)
        self.assertEqual(report.failed_checks, ())
        self.assertEqual(len(report.checks), 24)

    def test_tampered_shear_modulus_fails_verification(self):
        quantities = dict(self.result.quantities)
        quantities["shear_modulus_pa"] *= 1.1
        tampered = replace(self.result, quantities=quantities)

        report = verify_material_properties(VALID, tampered)

        self.assertFalse(report.passed)
        self.assertIn("shear_modulus_pa", report.failed_checks)

    def test_tampered_bulk_modulus_fails_verification(self):
        quantities = dict(self.result.quantities)
        quantities["bulk_modulus_pa"] *= 0.9
        tampered = replace(self.result, quantities=quantities)

        report = verify_material_properties(VALID, tampered)

        self.assertFalse(report.passed)
        self.assertIn("bulk_modulus_pa", report.failed_checks)

    def test_tampered_thermal_diffusivity_fails_verification(self):
        quantities = dict(self.result.quantities)
        quantities["thermal_diffusivity_m2_s"] *= 2
        tampered = replace(self.result, quantities=quantities)

        report = verify_material_properties(VALID, tampered)

        self.assertFalse(report.passed)
        self.assertIn("thermal_diffusivity_m2_s", report.failed_checks)

    def test_tampered_specific_weight_fails_verification(self):
        quantities = dict(self.result.quantities)
        quantities["specific_weight_n_m3"] += 100
        tampered = replace(self.result, quantities=quantities)

        report = verify_material_properties(VALID, tampered)

        self.assertFalse(report.passed)
        self.assertIn("specific_weight_n_m3", report.failed_checks)

    def test_missing_quantity_fails_verification(self):
        quantities = dict(self.result.quantities)
        del quantities["bulk_modulus_pa"]
        tampered = replace(self.result, quantities=quantities)

        report = verify_material_properties(VALID, tampered)

        self.assertFalse(report.passed)
        self.assertIn("quantity_keys", report.failed_checks)

    def test_extra_quantity_fails_verification(self):
        quantities = dict(self.result.quantities)
        quantities["unsupported"] = 1
        tampered = replace(self.result, quantities=quantities)

        report = verify_material_properties(VALID, tampered)

        self.assertFalse(report.passed)
        self.assertIn("quantity_keys", report.failed_checks)

    def test_wrong_unit_fails_verification(self):
        units = dict(self.result.units)
        units["bulk_modulus_pa"] = "kPa"
        tampered = replace(self.result, units=units)

        report = verify_material_properties(VALID, tampered)

        self.assertFalse(report.passed)
        self.assertIn("unit:bulk_modulus_pa", report.failed_checks)

    def test_missing_unit_fails_verification(self):
        units = dict(self.result.units)
        del units["specific_weight_n_m3"]
        tampered = replace(self.result, units=units)

        report = verify_material_properties(VALID, tampered)

        self.assertFalse(report.passed)
        self.assertIn("unit_keys", report.failed_checks)

    def test_modified_assumptions_fail_verification(self):
        tampered = replace(
            self.result,
            assumptions=("The material is anisotropic.",),
        )

        report = verify_material_properties(VALID, tampered)

        self.assertFalse(report.passed)
        self.assertIn("assumptions", report.failed_checks)

    def test_calculator_assumption_constant_is_not_trusted(self):
        with patch(
            "agent.engineering.materials.ASSUMPTIONS",
            ("Changed calculator assumption.",),
        ):
            changed_result = derive_material_properties(**VALID)

        report = verify_material_properties(VALID, changed_result)

        self.assertFalse(report.passed)
        self.assertIn("assumptions", report.failed_checks)

    def test_non_dictionary_parameters_are_rejected(self):
        for parameters in (None, [], "invalid"):
            with self.subTest(parameters=parameters):
                with self.assertRaises(TypeError):
                    verify_material_properties(parameters, self.result)

    def test_missing_or_extra_parameters_are_rejected(self):
        missing = dict(VALID)
        missing.pop("gravity_m_s2")

        extra = {**VALID, "unexpected": 1}

        for parameters in (missing, extra):
            with self.subTest(parameters=parameters):
                with self.assertRaises(ValueError):
                    verify_material_properties(parameters, self.result)

    def test_boolean_and_non_finite_parameters_are_rejected(self):
        cases = (
            {**VALID, "density_kg_m3": True},
            {**VALID, "density_kg_m3": float("nan")},
            {**VALID, "density_kg_m3": float("inf")},
        )

        for parameters in cases:
            with self.subTest(parameters=parameters):
                with self.assertRaises(ValueError):
                    verify_material_properties(parameters, self.result)

    def test_invalid_poisson_ratio_is_rejected(self):
        for value in (-1.0, 0.5):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    verify_material_properties(
                        {**VALID, "poissons_ratio": value},
                        self.result,
                    )

    def test_non_result_object_is_rejected(self):
        with self.assertRaises(TypeError):
            verify_material_properties(VALID, {})

    def test_wrong_method_fails_verification(self):
        tampered = replace(self.result, method="other_method")

        report = verify_material_properties(VALID, tampered)

        self.assertFalse(report.passed)
        self.assertIn("method", report.failed_checks)


if __name__ == "__main__":
    unittest.main()
