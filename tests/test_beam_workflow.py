import unittest
from unittest.mock import patch

from agent.engineering.beam_workflow import (
    analyze_beam_with_quality_control,
)
from agent.verification.beam_checks import BeamVerificationReport


VALID_INPUT = {
    "span_m": 6.0,
    "udl_n_per_m": 10000.0,
    "elastic_modulus_pa": 200e9,
    "second_moment_area_m4": 8e-5,
}


class BeamWorkflowTests(unittest.TestCase):

    def test_valid_input_passes(self):
        report = analyze_beam_with_quality_control(VALID_INPUT)

        self.assertEqual(report.status, "PASS")
        self.assertTrue(report.passed)
        self.assertIsNotNone(report.result)
        self.assertIsNotNone(report.verification)
        self.assertTrue(report.verification.passed)

    def test_missing_parameter_rejected(self):
        data = VALID_INPUT.copy()
        del data["span_m"]

        report = analyze_beam_with_quality_control(data)

        self.assertEqual(report.status, "REJECTED")
        self.assertIsNone(report.result)

    def test_unknown_parameter_rejected(self):
        data = VALID_INPUT.copy()
        data["unknown_parameter"] = 10

        report = analyze_beam_with_quality_control(data)

        self.assertEqual(report.status, "REJECTED")

    def test_zero_span_rejected(self):
        data = VALID_INPUT.copy()
        data["span_m"] = 0

        report = analyze_beam_with_quality_control(data)

        self.assertEqual(report.status, "REJECTED")

    def test_zero_elastic_modulus_rejected(self):
        data = VALID_INPUT.copy()
        data["elastic_modulus_pa"] = 0

        report = analyze_beam_with_quality_control(data)

        self.assertEqual(report.status, "REJECTED")

    def test_zero_second_moment_rejected(self):
        data = VALID_INPUT.copy()
        data["second_moment_area_m4"] = 0

        report = analyze_beam_with_quality_control(data)

        self.assertEqual(report.status, "REJECTED")

    def test_invalid_tolerance_rejected(self):
        report = analyze_beam_with_quality_control(
            VALID_INPUT,
            tolerance=0,
        )

        self.assertEqual(report.status, "REJECTED")

    def test_maximum_tolerance_is_accepted(self):
        report = analyze_beam_with_quality_control(
            VALID_INPUT,
            tolerance=0.01,
        )
        self.assertEqual(report.status, "PASS")

    def test_tolerance_above_maximum_is_rejected(self):
        report = analyze_beam_with_quality_control(
            VALID_INPUT,
            tolerance=0.010001,
        )
        self.assertEqual(report.status, "REJECTED")
        self.assertIsNone(report.result)

    def test_overflowing_calculation_fails(self):
        data = VALID_INPUT.copy()
        data["span_m"] = 1e100

        report = analyze_beam_with_quality_control(data)

        self.assertEqual(report.status, "FAILED")

    def test_failed_verification_prevents_pass(self):
        failed_verification = BeamVerificationReport(
            passed=False,
            checks=(),
        )

        with patch(
            "agent.engineering.beam_workflow.verify_simply_supported_udl",
            return_value=failed_verification,
        ):
            report = analyze_beam_with_quality_control(VALID_INPUT)

        self.assertEqual(report.status, "FAILED")
        self.assertFalse(report.passed)

    def test_extremely_large_span_rejected(self):
        data = VALID_INPUT.copy()
        data["span_m"] = 10**10000

        report = analyze_beam_with_quality_control(data)

        self.assertEqual(report.status, "REJECTED")
        self.assertIsNone(report.result)

    def test_extremely_large_udl_rejected(self):
        data = VALID_INPUT.copy()
        data["udl_n_per_m"] = 10**10000

        report = analyze_beam_with_quality_control(data)

        self.assertEqual(report.status, "REJECTED")
        self.assertIsNone(report.result)

    def test_extremely_large_tolerance_rejected(self):
        report = analyze_beam_with_quality_control(
            VALID_INPUT,
            tolerance=10**10000,
        )

        self.assertEqual(report.status, "REJECTED")
        self.assertIsNone(report.result)

    def test_non_dictionary_parameters_rejected(self):
        for invalid_input in (None, [], "invalid"):
            with self.subTest(invalid_input=type(invalid_input).__name__):
                report = analyze_beam_with_quality_control(invalid_input)

                self.assertEqual(report.status, "REJECTED")
                self.assertFalse(report.validation.valid)
                self.assertIsNone(report.result)



if __name__ == "__main__":
    unittest.main()
