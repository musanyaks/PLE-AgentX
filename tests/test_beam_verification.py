import unittest
from dataclasses import replace

from agent.engineering.beam import simply_supported_udl
from agent.verification.beam_checks import verify_simply_supported_udl


class BeamVerificationTests(unittest.TestCase):

    def setUp(self):
        self.inputs = {
            "span_m": 6.0,
            "udl_n_per_m": 10_000.0,
            "elastic_modulus_pa": 200e9,
            "second_moment_area_m4": 8e-5,
        }
        self.result = simply_supported_udl(**self.inputs)

    def verify(self, result):
        return verify_simply_supported_udl(
            **self.inputs,
            result=result,
        )

    def test_correct_result_passes(self):
        report = self.verify(self.result)
        self.assertTrue(report.passed)
        self.assertEqual(len(report.failed_checks), 0)

    def test_all_nine_checks_are_performed(self):
        report = self.verify(self.result)
        self.assertEqual(len(report.checks), 9)

    def test_total_load_error_detected(self):
        incorrect = replace(self.result, total_load_n=50_000)
        report = self.verify(incorrect)
        self.assertFalse(report.passed)
        self.assertIn("total_load", {
            check.name for check in report.failed_checks
        })

    def test_reaction_error_detected(self):
        incorrect = replace(self.result, left_reaction_n=25_000)
        report = self.verify(incorrect)
        self.assertFalse(report.passed)

    def test_moment_error_detected(self):
        incorrect = replace(self.result, maximum_moment_nm=40_000)
        report = self.verify(incorrect)
        self.assertFalse(report.passed)

    def test_deflection_error_detected(self):
        incorrect = replace(self.result, maximum_deflection_m=0.01)
        report = self.verify(incorrect)
        self.assertFalse(report.passed)

    def test_extremely_large_input_rejected(self):
        with self.assertRaises(ValueError):
            verify_simply_supported_udl(
                span_m=10**10000,
                udl_n_per_m=1000.0,
                elastic_modulus_pa=200e9,
                second_moment_area_m4=8e-5,
                result=self.result,
            )

    def test_invalid_tolerance_rejected(self):
        with self.assertRaises(ValueError):
            verify_simply_supported_udl(
                **self.inputs,
                result=self.result,
                tolerance=0,
            )

    def test_invalid_result_type_rejected(self):
        with self.assertRaises(TypeError):
            verify_simply_supported_udl(
                **self.inputs,
                result={"maximum_moment_nm": 45_000},
            )


    def test_span_error_detected(self):
        incorrect = replace(self.result, span_m=5.0)
        report = self.verify(incorrect)
        self.assertFalse(report.passed)
        self.assertIn("span", {
            check.name for check in report.failed_checks
        })

    def test_non_finite_expected_result_rejected(self):
        with self.assertRaises(ValueError):
            verify_simply_supported_udl(
                span_m=1e308,
                udl_n_per_m=1e308,
                elastic_modulus_pa=200e9,
                second_moment_area_m4=8e-5,
                result=self.result,
            )

    def test_solver_rejects_overflowing_calculation(self):
        with self.assertRaises(ValueError):
            simply_supported_udl(
                span_m=1e308,
                udl_n_per_m=1e308,
                elastic_modulus_pa=200e9,
                second_moment_area_m4=8e-5,
            )


if __name__ == "__main__":
    unittest.main()
