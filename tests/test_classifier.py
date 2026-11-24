"""Tests for the PLE-AgentX engineering classifier."""

import unittest

from agent.classifier import classify_task


class ClassifierTests(unittest.TestCase):

    def test_structural_task(self):
        result = classify_task(
            "Calculate wind diaphragm shear and seismic loads."
        )
        self.assertIn("structural", result.domains)

    def test_civil_task(self):
        result = classify_task(
            "Verify footing settlement and soil compaction."
        )
        self.assertIn("civil", result.domains)

    def test_electrical_task(self):
        result = classify_task(
            "Perform low voltage cable sizing and transformer analysis."
        )
        self.assertIn("electrical", result.domains)

    def test_mechanical_task(self):
        result = classify_task(
            "Evaluate HVAC cooling capacity and heat rejection."
        )
        self.assertIn("mechanical", result.domains)

    def test_multi_disciplinary_task(self):
        result = classify_task(
            "Review structural steel beams and electrical cable sizing."
        )
        self.assertEqual(result.primary_domain, "multi-disciplinary")
        self.assertGreaterEqual(len(result.domains), 2)

    def test_empty_instruction(self):
        result = classify_task("")
        self.assertEqual(result.primary_domain, "unknown")

    def test_unknown_instruction(self):
        result = classify_task("Prepare a general project summary.")
        self.assertEqual(result.primary_domain, "unknown")


if __name__ == "__main__":
    unittest.main()
