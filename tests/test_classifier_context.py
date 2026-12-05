import unittest

from agent.classifier import classify_task


class WeakIndicatorContextTests(unittest.TestCase):
    """Weak vocabulary must not classify unrelated language as engineering."""

    def assert_unknown(self, instruction):
        result = classify_task(instruction)
        self.assertEqual(
            result.primary_domain,
            "unknown",
            msg=f"{instruction!r} produced {result.primary_domain!r}",
        )

    def assert_domain(self, instruction, expected):
        result = classify_task(instruction)
        self.assertEqual(
            result.domains,
            (expected,),
            msg=f"{instruction!r} produced {result.domains!r}",
        )

    def test_road_as_metaphor_is_not_civil(self):
        self.assert_unknown("Discuss the road to economic recovery.")

    def test_shear_as_fabric_action_is_not_structural(self):
        self.assert_unknown("Explain how to shear wool from a sheep.")

    def test_reinforcement_in_learning_is_not_structural(self):
        self.assert_unknown("Develop a reinforcement strategy for employee training.")

    def test_settlement_in_finance_is_not_civil(self):
        self.assert_unknown("Calculate the settlement amount for a financial agreement.")

    def test_grading_in_education_is_not_civil(self):
        self.assert_unknown("Review the grading policy for university examinations.")

    def test_compression_in_data_is_not_structural(self):
        self.assert_unknown("Compare two data compression algorithms.")

    def test_convection_in_social_context_is_not_thermal(self):
        self.assert_unknown("Study convection of ideas through social networks.")

    def test_entropy_in_information_theory_is_not_automatically_thermal(self):
        self.assert_unknown("Explain information entropy in a communication system.")

    def test_transformer_in_machine_learning_is_not_electrical(self):
        self.assert_unknown("Train a transformer model for text classification.")

    def test_power_in_business_is_not_electrical(self):
        self.assert_unknown("Analyze the distribution of power among business executives.")

    def test_piping_in_conversation_is_not_mechanical(self):
        self.assert_unknown("Discuss piping up during a public meeting.")

    def test_road_pavement_design_is_civil(self):
        self.assert_domain(
            "Design a road pavement structure for heavy vehicle loading.",
            "civil",
        )

    def test_beam_shear_analysis_is_structural(self):
        self.assert_domain(
            "Calculate the shear force and bending moment in a simply supported beam.",
            "structural",
        )

    def test_pipe_pressure_loss_is_fluid(self):
        self.assert_domain(
            "Calculate pressure loss and head loss in a water pipeline.",
            "fluid",
        )

    def test_transformer_winding_electrical_analysis(self):
        self.assert_domain(
            "Calculate voltage regulation and current in a power transformer winding.",
            "electrical",
        )

    def test_refrigeration_cycle_is_thermodynamics(self):
        self.assert_domain(
            "Determine the coefficient of performance of a vapor compression refrigeration cycle.",
            "thermodynamics",
        )

    def test_hvac_duct_design_is_mechanical(self):
        self.assert_domain(
            "Size HVAC ductwork for the required cooling load and ventilation rate.",
            "mechanical",
        )



class AmbiguousIndicatorEngineeringContextTests(unittest.TestCase):
    """Ambiguous terms remain valid when engineering context supports them."""

    def assert_unknown(self, instruction):
        result = classify_task(instruction)
        self.assertEqual(
            result.primary_domain,
            "unknown",
            msg=f"{instruction!r} produced {result.primary_domain!r}",
        )

    def assert_domain(self, instruction, expected):
        result = classify_task(instruction)
        self.assertEqual(
            result.domains,
            (expected,),
            msg=f"{instruction!r} produced {result.domains!r}",
        )

    def test_road_pavement_context(self):
        self.assert_domain(
            "Design the road pavement for heavy commercial vehicle loading.",
            "civil",
        )

    def test_shear_stress_in_concrete_beam(self):
        self.assert_domain(
            "Calculate shear stress in a reinforced concrete beam.",
            "structural",
        )

    def test_foundation_settlement(self):
        self.assert_domain(
            "Estimate settlement of a shallow foundation.",
            "civil",
        )

    def test_soil_grading(self):
        self.assert_domain(
            "Determine soil grading and compaction requirements.",
            "civil",
        )

    def test_thermodynamic_entropy_change(self):
        self.assert_domain(
            "Calculate entropy change during gas compression.",
            "thermodynamics",
        )

    def test_industrial_process_piping(self):
        self.assert_domain(
            "Design industrial process piping for a centrifugal pump.",
            "mechanical",
        )

    def test_electrical_transformer_selection(self):
        self.assert_domain(
            "Select a transformer for a three-phase electrical supply.",
            "electrical",
        )


    def test_organizational_alignment_does_not_make_road_civil(self):
        self.assert_unknown(
            "Discuss the road to better alignment in the organization."
        )

    def test_fluid_shear_stress_does_not_become_structural(self):
        self.assert_unknown(
            "Explain shear stress in a fluid flowing through a pipe."
        )

    def test_steel_price_reinforcement_does_not_become_structural(self):
        self.assert_unknown(
            "Discuss reinforcement of steel prices in the construction market."
        )

    def test_heat_metaphor_does_not_make_convection_thermodynamic(self):
        self.assert_unknown(
            "Study the heat and convection of public opinion through social networks."
        )


if __name__ == "__main__":
    unittest.main()
