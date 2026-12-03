"""Tests for the PLE-AgentX engineering classifier."""

import unittest

from agent.classifier import classify_task


class ClassifierTests(unittest.TestCase):

    def test_flow_regime_classification_is_fluid_only(self):
        result = classify_task(
            "Classify the flow regime for internal pipe flow."
        )
        self.assertEqual(result.primary_domain, "fluid")
        self.assertEqual(result.domains, ("fluid",))

    def test_thermal_resistance_is_thermodynamics_only(self):
        result = classify_task(
            "Calculate thermal resistance in a series network."
        )
        self.assertEqual(result.primary_domain, "thermodynamics")
        self.assertEqual(result.domains, ("thermodynamics",))

    def test_bernoulli_pipe_flow_is_fluid_only(self):
        result = classify_task(
            "Calculate Bernoulli pressure and fluid flow in a pipe."
        )
        self.assertEqual(result.primary_domain, "fluid")
        self.assertEqual(result.domains, ("fluid",))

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

    def test_fluid_task(self):
        result = classify_task(
            "Calculate hydrostatic pressure and Bernoulli head loss "
            "for pipe flow using fluid mechanics."
        )
        self.assertIn("fluid", result.domains)
        self.assertEqual(result.primary_domain, "fluid")

    def test_fluid_properties_task(self):
        result = classify_task(
            "Determine fluid density, specific weight and specific gravity."
        )
        self.assertIn("fluid", result.domains)

    def test_fluid_and_mechanical_task(self):
        result = classify_task(
            "Evaluate HVAC pump pressure drop and Bernoulli pipe flow."
        )
        self.assertEqual(result.primary_domain, "multi-disciplinary")
        self.assertIn("fluid", result.domains)
        self.assertIn("mechanical", result.domains)

    def test_fluid_and_civil_task(self):
        result = classify_task(
            "Design a hydraulic spillway and calculate hydrostatic pressure."
        )
        self.assertEqual(result.primary_domain, "multi-disciplinary")
        self.assertIn("fluid", result.domains)
        self.assertIn("civil", result.domains)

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

    def test_thermodynamics_task(self):
        result = classify_task(
            "Calculate sensible heat and latent heat during phase change."
        )
        self.assertIn("thermodynamics", result.domains)
        self.assertEqual(result.primary_domain, "thermodynamics")

    def test_heat_transfer_task(self):
        result = classify_task(
            "Calculate conduction through a wall and convection "
            "from its surface."
        )
        self.assertIn("thermodynamics", result.domains)

    def test_first_law_energy_balance_task(self):
        result = classify_task(
            "Apply the first law of thermodynamics to an energy balance."
        )
        self.assertIn("thermodynamics", result.domains)

    def test_thermodynamics_and_mechanical_task(self):
        result = classify_task(
            "Evaluate HVAC cooling and calculate heat transfer "
            "through thermal resistance."
        )
        self.assertEqual(result.primary_domain, "multi-disciplinary")
        self.assertIn("thermodynamics", result.domains)
        self.assertIn("mechanical", result.domains)

class ClassifierRegressionTests(unittest.TestCase):

    def test_generic_power_does_not_imply_electrical(self):
        result = classify_task(
            "Calculate the power required to lift a 500 kg load."
        )
        self.assertNotEqual(result.primary_domain, "electrical")

    def test_agricultural_soil_moisture_does_not_imply_civil(self):
        result = classify_task(
            "Analyze soil moisture for agricultural planning."
        )
        self.assertNotEqual(result.primary_domain, "civil")

    def test_semiconductor_conduction_does_not_imply_thermodynamics(self):
        result = classify_task(
            "Explain conduction in a semiconductor."
        )
        self.assertNotEqual(result.primary_domain, "thermodynamics")

    def test_pump_pipe_network_recognizes_fluid_and_mechanical(self):
        result = classify_task(
            "Design a pump and calculate pressure losses in a pipe network."
        )
        self.assertIn("fluid", result.domains)
        self.assertIn("mechanical", result.domains)
        self.assertEqual(result.primary_domain, "multi-disciplinary")

    def test_steam_turbine_thermal_efficiency_is_recognized(self):
        result = classify_task(
            "Calculate the thermal efficiency of a steam turbine."
        )
        self.assertIn("thermodynamics", result.domains)

    def test_confidence_is_bounded(self):
        result = classify_task(
            "Calculate electrical power in a three-phase circuit."
        )
        self.assertGreaterEqual(result.confidence, 0.0)
        self.assertLessEqual(result.confidence, 1.0)


    def test_bolted_steel_connection_is_structural(self):
        result = classify_task(
            "Check the capacity of a bolted steel connection."
        )
        self.assertIn("structural", result.domains)

    def test_axial_buckling_is_structural(self):
        result = classify_task(
            "Analyze the axial buckling capacity of a compression member."
        )
        self.assertIn("structural", result.domains)

    def test_reinforced_concrete_foundation_and_soil_are_multidisciplinary(self):
        result = classify_task(
            "Design a reinforced concrete foundation and assess "
            "soil bearing capacity."
        )
        self.assertEqual(result.primary_domain, "multi-disciplinary")
        self.assertIn("structural", result.domains)
        self.assertIn("civil", result.domains)

    def test_refrigeration_cycle_and_heat_rejection_are_multidisciplinary(self):
        result = classify_task(
            "Design a refrigeration cycle and calculate its required "
            "heat rejection."
        )
        self.assertEqual(result.primary_domain, "multi-disciplinary")
        self.assertIn("mechanical", result.domains)
        self.assertIn("thermodynamics", result.domains)

    def test_topographic_survey_is_civil(self):
        result = classify_task(
            "Develop a topographic survey and site model for a road project."
        )
        self.assertIn("civil", result.domains)

    def test_customer_satisfaction_survey_is_not_civil(self):
        result = classify_task(
            "Develop a customer satisfaction survey for a hotel."
        )
        self.assertEqual(result.primary_domain, "unknown")
if __name__ == "__main__":
    unittest.main()
