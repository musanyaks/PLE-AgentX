"""Tests for the validated 2D truss analysis workflow."""

import unittest
from unittest.mock import patch

from agent.engineering.truss_workflow import analyze_2d_truss_workflow
from agent.verification.truss_checks import (
    TrussVerificationCheck,
    TrussVerificationReport,
)
from tests.test_truss import triangle_parameters


class TestTrussWorkflow(unittest.TestCase):
    def test_valid_truss_passes_calculation_and_verification(self):
        report = analyze_2d_truss_workflow(triangle_parameters())

        self.assertEqual(report.status, "PASS")
        self.assertTrue(report.passed)
        self.assertTrue(report.validation.valid)
        self.assertIsNotNone(report.result)
        self.assertIsNotNone(report.verification)
        self.assertTrue(report.verification.passed)

    def test_redundantly_supported_truss_passes_workflow(self):
        parameters = triangle_parameters()
        parameters["supports"] = [
            {"node_id": "A", "restrain_ux": True, "restrain_uy": True},
            {"node_id": "B", "restrain_ux": True, "restrain_uy": True},
        ]

        report = analyze_2d_truss_workflow(parameters)

        self.assertEqual(report.status, "PASS")
        self.assertTrue(report.validation.valid)
        self.assertIsNotNone(report.verification)
        self.assertTrue(report.verification.passed, report.verification.failed_checks)

    def test_invalid_input_is_rejected(self):
        report = analyze_2d_truss_workflow({"nodes": [], "members": []})

        self.assertEqual(report.status, "REJECTED")
        self.assertFalse(report.passed)
        self.assertFalse(report.validation.valid)
        self.assertIsNotNone(report.error)

    def test_non_dictionary_input_is_rejected(self):
        report = analyze_2d_truss_workflow(None)

        self.assertEqual(report.status, "REJECTED")
        self.assertFalse(report.validation.valid)

    def test_calculation_arithmetic_error_is_failed(self):
        with patch(
            "agent.engineering.truss_workflow.analyze_2d_truss",
            side_effect=ArithmeticError("numerical failure"),
        ):
            report = analyze_2d_truss_workflow(triangle_parameters())

        self.assertEqual(report.status, "FAILED")
        self.assertIn("Calculation error", report.error)

    def test_failed_independent_verification_prevents_pass(self):
        failed_check = TrussVerificationCheck(
            name="forced_equilibrium_failure",
            passed=False,
            actual=1.0,
            expected=0.0,
            residual=1.0,
        )
        failed_verification = TrussVerificationReport(
            passed=False,
            checks=(failed_check,),
        )

        with patch(
            "agent.engineering.truss_workflow.verify_2d_truss",
            return_value=failed_verification,
        ):
            report = analyze_2d_truss_workflow(triangle_parameters())

        self.assertEqual(report.status, "FAILED")
        self.assertFalse(report.passed)
        self.assertFalse(report.verification.passed)
        self.assertIn("forced_equilibrium_failure", report.error)

    def test_verification_exception_is_failed(self):
        with patch(
            "agent.engineering.truss_workflow.verify_2d_truss",
            side_effect=ValueError("verification unavailable"),
        ):
            report = analyze_2d_truss_workflow(triangle_parameters())

        self.assertEqual(report.status, "FAILED")
        self.assertIn("Verification error", report.error)


if __name__ == "__main__":
    unittest.main()
