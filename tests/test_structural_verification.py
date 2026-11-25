import unittest
from dataclasses import replace

from agent.engineering.structural_design import design_rectangular_beam
from agent.verification.structural_checks import (
    verify_rectangular_beam_design,
)


class TestStructuralVerification(unittest.TestCase):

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
        self.report = design_rectangular_beam(self.parameters)

    def verify(self, parameters=None, report=None):
        return verify_rectangular_beam_design(
            parameters or self.parameters,
            report or self.report,
        )

    def test_valid_design_passes_independent_verification(self):
        result = self.verify()

        self.assertTrue(result.passed)
        self.assertEqual(result.failed_checks, ())
        self.assertGreaterEqual(len(result.checks), 15)

    def test_consistent_unsafe_design_is_verified_as_fail(self):
        parameters = self.parameters.copy()
        parameters["allowable_bending_stress_pa"] = 1e6
        report = design_rectangular_beam(parameters)

        result = self.verify(parameters, report)

        self.assertEqual(report.status, "FAIL")
        self.assertTrue(result.passed)

    def test_deflection_limit_is_verified(self):
        parameters = self.parameters.copy()
        parameters["allowable_deflection_m"] = 0.001
        report = design_rectangular_beam(parameters)

        result = self.verify(parameters, report)

        self.assertTrue(result.passed)
        self.assertIn(
            "allowable_deflection_m",
            {check.name for check in result.checks},
        )

    def test_omitted_deflection_limit_is_verified(self):
        result = self.verify()

        self.assertTrue(result.passed)
        names = {check.name for check in result.checks}
        self.assertIn("deflection_utilization_absent", names)
        self.assertIn("allowable_deflection_absent", names)

    def test_corrupted_area_is_detected(self):
        report = replace(self.report, area_m2=self.report.area_m2 * 1.1)

        result = self.verify(report=report)

        self.assertFalse(result.passed)
        self.assertIn("area_m2", {c.name for c in result.failed_checks})

    def test_small_absolute_area_error_is_detected(self):
        report = replace(self.report, area_m2=self.report.area_m2 + 0.005)

        result = verify_rectangular_beam_design(
            self.parameters,
            report,
            tolerance=0.01,
        )

        self.assertFalse(result.passed)
        self.assertIn(
            "area_m2",
            {check.name for check in result.failed_checks},
        )

    def test_zero_expected_stress_requires_exact_match(self):
        parameters = self.parameters.copy()
        parameters["udl_n_per_m"] = 0.0
        report = design_rectangular_beam(parameters)
        report = replace(report, bending_stress_pa=1e-12)

        result = verify_rectangular_beam_design(
            parameters,
            report,
            tolerance=0.01,
        )

        self.assertFalse(result.passed)
        self.assertIn(
            "bending_stress_pa",
            {check.name for check in result.failed_checks},
        )

    def test_corrupted_second_moment_is_detected(self):
        report = replace(
            self.report,
            second_moment_area_m4=self.report.second_moment_area_m4 * 1.1,
        )

        result = self.verify(report=report)

        self.assertFalse(result.passed)
        self.assertIn(
            "second_moment_area_m4",
            {c.name for c in result.failed_checks},
        )

    def test_corrupted_section_modulus_is_detected(self):
        report = replace(
            self.report,
            section_modulus_m3=self.report.section_modulus_m3 * 1.1,
        )

        result = self.verify(report=report)

        self.assertFalse(result.passed)

    def test_corrupted_bending_stress_is_detected(self):
        report = replace(
            self.report,
            bending_stress_pa=self.report.bending_stress_pa * 1.1,
        )

        result = self.verify(report=report)

        self.assertFalse(result.passed)
        self.assertIn(
            "bending_stress_pa",
            {c.name for c in result.failed_checks},
        )

    def test_corrupted_shear_stress_is_detected(self):
        report = replace(
            self.report,
            shear_stress_pa=self.report.shear_stress_pa * 1.1,
        )

        result = self.verify(report=report)

        self.assertFalse(result.passed)

    def test_corrupted_bending_utilization_is_detected(self):
        report = replace(
            self.report,
            bending_utilization=self.report.bending_utilization * 1.1,
        )

        result = self.verify(report=report)

        self.assertFalse(result.passed)

    def test_corrupted_shear_utilization_is_detected(self):
        report = replace(
            self.report,
            shear_utilization=self.report.shear_utilization * 1.1,
        )

        result = self.verify(report=report)

        self.assertFalse(result.passed)

    def test_corrupted_beam_moment_is_detected(self):
        beam_result = replace(
            self.report.analysis.result,
            maximum_moment_nm=(
                self.report.analysis.result.maximum_moment_nm * 1.1
            ),
        )
        analysis = replace(self.report.analysis, result=beam_result)
        report = replace(self.report, analysis=analysis)

        result = self.verify(report=report)

        self.assertFalse(result.passed)
        self.assertIn(
            "beam_maximum_moment_nm",
            {c.name for c in result.failed_checks},
        )

    def test_corrupted_beam_reaction_is_detected(self):
        beam_result = replace(
            self.report.analysis.result,
            left_reaction_n=(
                self.report.analysis.result.left_reaction_n + 100
            ),
        )
        analysis = replace(self.report.analysis, result=beam_result)
        report = replace(self.report, analysis=analysis)

        result = self.verify(report=report)

        self.assertFalse(result.passed)

    def test_corrupted_beam_deflection_is_detected(self):
        beam_result = replace(
            self.report.analysis.result,
            maximum_deflection_m=(
                self.report.analysis.result.maximum_deflection_m * 1.1
            ),
        )
        analysis = replace(self.report.analysis, result=beam_result)
        report = replace(self.report, analysis=analysis)

        result = self.verify(report=report)

        self.assertFalse(result.passed)

    def test_corrupted_bending_flag_is_detected(self):
        report = replace(self.report, bending_passed=False)

        result = self.verify(report=report)

        self.assertFalse(result.passed)
        self.assertIn(
            "bending_passed",
            {c.name for c in result.failed_checks},
        )

    def test_corrupted_shear_flag_is_detected(self):
        report = replace(self.report, shear_passed=False)

        result = self.verify(report=report)

        self.assertFalse(result.passed)

    def test_corrupted_overall_status_is_detected(self):
        report = replace(self.report, status="FAIL")

        result = self.verify(report=report)

        self.assertFalse(result.passed)
        self.assertIn(
            "overall_status",
            {c.name for c in result.failed_checks},
        )

    def test_corrupted_allowable_deflection_is_detected(self):
        parameters = self.parameters.copy()
        parameters["allowable_deflection_m"] = 0.001
        report = design_rectangular_beam(parameters)
        report = replace(report, allowable_deflection_m=0.002)

        result = self.verify(parameters, report)

        self.assertFalse(result.passed)

    def test_unexpected_deflection_utilization_is_detected(self):
        report = replace(self.report, deflection_utilization=0.5)

        result = self.verify(report=report)

        self.assertFalse(result.passed)
        self.assertIn(
            "deflection_utilization_absent",
            {c.name for c in result.failed_checks},
        )

    def test_wrong_beam_result_type_is_rejected(self):
        analysis = replace(self.report.analysis, result=object())
        report = replace(self.report, analysis=analysis)

        with self.assertRaisesRegex(ValueError, "invalid beam result"):
            self.verify(report=report)

    def test_missing_beam_result_field_is_rejected(self):
        beam_result = replace(self.report.analysis.result)
        object.__delattr__(beam_result, "maximum_deflection_m")

        analysis = replace(self.report.analysis, result=beam_result)
        report = replace(self.report, analysis=analysis)

        with self.assertRaisesRegex(
            ValueError, "maximum_deflection_m.*finite and numeric"
        ):
            self.verify(report=report)

    def test_non_finite_beam_result_field_is_rejected(self):
        beam_result = replace(
            self.report.analysis.result,
            maximum_deflection_m=float("nan"),
        )

        analysis = replace(self.report.analysis, result=beam_result)
        report = replace(self.report, analysis=analysis)

        with self.assertRaisesRegex(
            ValueError, "maximum_deflection_m.*finite and numeric"
        ):
            self.verify(report=report)

    def test_wrong_report_type_is_rejected(self):
        with self.assertRaises(TypeError):
            verify_rectangular_beam_design(self.parameters, {})

    def test_non_dictionary_parameters_are_rejected(self):
        with self.assertRaises(TypeError):
            verify_rectangular_beam_design(None, self.report)

    def test_missing_parameter_is_rejected(self):
        parameters = self.parameters.copy()
        del parameters["width_m"]

        with self.assertRaises(ValueError):
            self.verify(parameters=parameters)

    def test_non_finite_parameter_is_rejected(self):
        parameters = self.parameters.copy()
        parameters["width_m"] = float("nan")

        with self.assertRaises(ValueError):
            self.verify(parameters=parameters)

    def test_boolean_parameter_is_rejected(self):
        parameters = self.parameters.copy()
        parameters["width_m"] = True

        with self.assertRaises(ValueError):
            self.verify(parameters=parameters)

    def test_zero_geometry_is_rejected(self):
        parameters = self.parameters.copy()
        parameters["depth_m"] = 0

        with self.assertRaises(ValueError):
            self.verify(parameters=parameters)

    def test_invalid_tolerance_is_rejected(self):
        with self.assertRaises(ValueError):
            verify_rectangular_beam_design(
                self.parameters,
                self.report,
                tolerance=0,
            )

    def test_maximum_tolerance_is_accepted(self):
        result = verify_rectangular_beam_design(
            self.parameters,
            self.report,
            tolerance=0.01,
        )
        self.assertTrue(result.passed)

    def test_tolerance_above_maximum_is_rejected(self):
        with self.assertRaises(ValueError):
            verify_rectangular_beam_design(
                self.parameters,
                self.report,
                tolerance=0.010001,
            )

    def test_failed_beam_verification_is_rejected(self):
        analysis = replace(
            self.report.analysis,
            verification=replace(
                self.report.analysis.verification,
                passed=False,
            ),
        )
        report = replace(self.report, analysis=analysis)

        with self.assertRaises(ValueError):
            self.verify(report=report)

    def test_missing_beam_verification_is_rejected(self):
        analysis = replace(self.report.analysis, verification=None)
        report = replace(self.report, analysis=analysis)

        with self.assertRaises(ValueError):
            self.verify(report=report)

    def test_extreme_input_overflow_is_rejected(self):
        parameters = self.parameters.copy()
        parameters["span_m"] = 1e308

        with self.assertRaises(ValueError):
            self.verify(parameters=parameters)

    def test_verification_report_is_json_serializable(self):
        import json
        from dataclasses import asdict

        result = self.verify()

        encoded = json.dumps(asdict(result), allow_nan=False)

        self.assertIsInstance(encoded, str)


if __name__ == "__main__":
    unittest.main()
