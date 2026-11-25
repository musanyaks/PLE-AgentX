import unittest
from unittest.mock import patch

from agent.engineering.structural_design import (
    design_rectangular_beam,
)


class TestStructuralDesign(unittest.TestCase):

    def setUp(self):
        self.parameters = {
            "span_m": 6.0,
            "udl_n_per_m": 10000.0,
            "elastic_modulus_pa": 200e9,
            "width_m": 0.3,
            "depth_m": 0.6,
            "allowable_bending_stress_pa": 150e6,
            "allowable_shear_stress_pa": 10e6,
        }

    def test_valid_rectangular_beam_design(self):
        report = design_rectangular_beam(self.parameters)

        self.assertEqual(report.status, "PASS")
        self.assertTrue(report.passed)
        self.assertTrue(report.validation.valid)

    def test_rectangular_section_geometry(self):
        report = design_rectangular_beam(self.parameters)

        self.assertAlmostEqual(report.area_m2, 0.18)
        self.assertAlmostEqual(
            report.second_moment_area_m4, 0.0054
        )
        self.assertAlmostEqual(report.section_modulus_m3, 0.018)

    def test_bending_and_shear_stress(self):
        report = design_rectangular_beam(self.parameters)

        self.assertAlmostEqual(report.bending_stress_pa, 2.5e6)
        self.assertAlmostEqual(report.shear_stress_pa, 250000.0)

    def test_unsafe_bending_capacity(self):
        parameters = self.parameters.copy()
        parameters["allowable_bending_stress_pa"] = 1e6

        report = design_rectangular_beam(parameters)

        self.assertEqual(report.status, "FAIL")
        self.assertFalse(report.bending_passed)
        self.assertTrue(report.shear_passed)

    def test_unsafe_shear_capacity(self):
        parameters = self.parameters.copy()
        parameters["allowable_shear_stress_pa"] = 1e5

        report = design_rectangular_beam(parameters)

        self.assertEqual(report.status, "FAIL")
        self.assertTrue(report.bending_passed)
        self.assertFalse(report.shear_passed)

    def test_invalid_zero_width_rejected(self):
        parameters = self.parameters.copy()
        parameters["width_m"] = 0

        report = design_rectangular_beam(parameters)

        self.assertEqual(report.status, "REJECTED")
        self.assertFalse(report.validation.valid)

    def test_missing_parameter_rejected(self):
        parameters = self.parameters.copy()
        del parameters["depth_m"]

        report = design_rectangular_beam(parameters)

        self.assertEqual(report.status, "REJECTED")

    def test_unknown_parameter_rejected(self):
        parameters = self.parameters.copy()
        parameters["unapproved_parameter"] = 10

        report = design_rectangular_beam(parameters)

        self.assertEqual(report.status, "REJECTED")

    def test_zero_allowable_stress_rejected(self):
        parameters = self.parameters.copy()
        parameters["allowable_bending_stress_pa"] = 0

        report = design_rectangular_beam(parameters)

        self.assertEqual(report.status, "REJECTED")

    def test_non_dictionary_input_rejected(self):
        report = design_rectangular_beam(None)

        self.assertEqual(report.status, "REJECTED")

    def test_invalid_tolerance_rejected(self):
        report = design_rectangular_beam(
            self.parameters,
            tolerance=0,
        )

        self.assertEqual(report.status, "REJECTED")

    def test_allowable_deflection_passes(self):
        parameters = self.parameters.copy()
        parameters["allowable_deflection_m"] = 0.001

        report = design_rectangular_beam(parameters)

        self.assertEqual(report.status, "PASS")
        self.assertTrue(report.deflection_passed)
        self.assertLessEqual(report.deflection_utilization, 1.0)

    def test_excessive_deflection_fails(self):
        parameters = self.parameters.copy()
        parameters["allowable_deflection_m"] = 0.0001

        report = design_rectangular_beam(parameters)

        self.assertEqual(report.status, "FAIL")
        self.assertFalse(report.deflection_passed)
        self.assertGreater(report.deflection_utilization, 1.0)

    def test_omitted_deflection_limit_is_not_assessed(self):
        report = design_rectangular_beam(self.parameters)

        self.assertEqual(report.status, "PASS")
        self.assertIsNone(report.allowable_deflection_m)
        self.assertIsNone(report.deflection_utilization)
        self.assertIsNone(report.deflection_passed)

    def test_zero_deflection_limit_rejected(self):
        parameters = self.parameters.copy()
        parameters["allowable_deflection_m"] = 0

        report = design_rectangular_beam(parameters)

        self.assertEqual(report.status, "REJECTED")

    def test_zero_load(self):
        parameters = self.parameters.copy()
        parameters["udl_n_per_m"] = 0

        report = design_rectangular_beam(parameters)

        self.assertEqual(report.status, "PASS")
        self.assertAlmostEqual(report.bending_stress_pa, 0)
        self.assertAlmostEqual(report.shear_stress_pa, 0)

    @patch(
        "agent.engineering.structural_design."
        "analyze_beam_with_quality_control"
    )
    def test_failed_beam_analysis_stops_design(self, mock_analysis):
        mock_analysis.return_value.passed = False

        report = design_rectangular_beam(self.parameters)

        self.assertEqual(report.status, "FAILED")
        self.assertIn("verification failed", report.error)


if __name__ == "__main__":
    unittest.main()
