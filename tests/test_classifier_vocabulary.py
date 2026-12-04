"""Vocabulary coverage and false-positive tests for the engineering classifier."""

import unittest

from agent.classifier import classify_task


class EngineeringVocabularyTests(unittest.TestCase):

    def assert_domain(self, instruction, expected):
        result = classify_task(instruction)
        self.assertIn(
            expected,
            result.domains,
            msg=f"{instruction!r} produced {result.domains!r}",
        )

    def assert_unknown(self, instruction):
        result = classify_task(instruction)
        self.assertEqual(
            result.primary_domain,
            "unknown",
            msg=f"{instruction!r} produced {result.domains!r}",
        )

    def test_structural_vocabulary(self):
        cases = [
            "Estimate midspan deflection of a simply supported girder.",
            "Check the Euler buckling resistance of a slender steel strut.",
            "Assess the tensile resistance of a welded gusset plate.",
            "Calculate reinforcement required in a concrete retaining wall.",
        ]
        for instruction in cases:
            with self.subTest(instruction=instruction):
                self.assert_domain(instruction, "structural")

    def test_civil_vocabulary(self):
        cases = [
            "Estimate cut-and-fill volumes for a highway alignment.",
            "Assess an embankment constructed from compacted earth.",
            "Prepare a contour-based terrain model for a building site.",
            "Determine the dimensions of a road drainage culvert.",
        ]
        for instruction in cases:
            with self.subTest(instruction=instruction):
                self.assert_domain(instruction, "civil")

    def test_electrical_vocabulary(self):
        cases = [
            "Determine impedance in a three-phase supply circuit.",
            "Calculate short-circuit current at an electrical switchboard.",
            "Select an inverter for a photovoltaic array.",
            "Calculate conductor cross-sectional area for a power cable.",
        ]
        for instruction in cases:
            with self.subTest(instruction=instruction):
                self.assert_domain(instruction, "electrical")

    def test_mechanical_vocabulary(self):
        cases = [
            "Determine torque transmitted by a rotating shaft.",
            "Select rolling-element bearings for an industrial machine.",
            "Specify a compressor for a compressed-air plant.",
            "Evaluate the gear ratio of an industrial gearbox.",
        ]
        for instruction in cases:
            with self.subTest(instruction=instruction):
                self.assert_domain(instruction, "mechanical")

    def test_fluid_vocabulary(self):
        cases = [
            "Use Darcy-Weisbach to estimate frictional resistance in a conduit.",
            "Determine discharge through an orifice in a reservoir.",
            "Calculate pressure difference measured by a Venturi meter.",
            "Estimate energy dissipated by bends and valves in a pipeline.",
        ]
        for instruction in cases:
            with self.subTest(instruction=instruction):
                self.assert_domain(instruction, "fluid")

    def test_structural_paraphrases(self):
        cases = [
            "Check whether a slender steel strut will fail by Euler instability.",
            "Calculate reinforcing bar required in a reinforced concrete retaining wall.",
            "Design the steel support structure for an installation.",
        ]
        for instruction in cases:
            with self.subTest(instruction=instruction):
                self.assert_domain(instruction, "structural")

    def test_culvert_hydraulics_requires_engineering_context(self):
        self.assert_domain(
            "Size a stormwater culvert and calculate the velocity and "
            "pressure of water flowing through it.",
            "fluid",
        )

    def test_water_in_a_garden_is_not_fluid_engineering(self):
        self.assert_unknown(
            "Describe water flowing through a decorative garden fountain."
        )

    def test_energy_efficiency_alone_is_not_thermodynamics(self):
        result = classify_task(
            "Evaluate energy efficiency in a retail distribution process."
        )
        self.assertNotIn("thermodynamics", result.domains)

    def test_thermodynamics_vocabulary(self):
        cases = [
            "Determine entropy change during isothermal gas expansion.",
            "Calculate the efficiency of a reversible heat engine.",
            "Estimate energy transfer through an insulated composite partition.",
            "Determine internal energy change during a constant-volume process.",
        ]
        for instruction in cases:
            with self.subTest(instruction=instruction):
                self.assert_domain(instruction, "thermodynamics")


class EngineeringInterdisciplinaryVocabularyTests(unittest.TestCase):

    def assert_multidisciplinary(self, instruction, expected_domains):
        result = classify_task(instruction)
        self.assertEqual(
            result.primary_domain,
            "multi-disciplinary",
            msg=f"{instruction!r} produced {result.primary_domain!r}",
        )
        self.assertTrue(
            expected_domains.issubset(set(result.domains)),
            msg=f"{instruction!r}: expected {expected_domains}, got {result.domains}",
        )

    def test_mechanical_and_fluid(self):
        self.assert_multidisciplinary(
            "Size a centrifugal pump and calculate frictional resistance "
            "in its discharge pipeline.",
            {"mechanical", "fluid"},
        )

    def test_structural_and_civil(self):
        self.assert_multidisciplinary(
            "Design a reinforced concrete retaining structure and assess "
            "the stability of its surrounding embankment.",
            {"structural", "civil"},
        )

    def test_electrical_and_structural(self):
        self.assert_multidisciplinary(
            "Select an electrical inverter and design its steel support frame.",
            {"electrical", "structural"},
        )

    def test_mechanical_and_thermodynamics(self):
        self.assert_multidisciplinary(
            "Specify an industrial compressor and calculate thermodynamic "
            "work required for gas compression.",
            {"mechanical", "thermodynamics"},
        )

    def test_civil_and_fluid(self):
        self.assert_multidisciplinary(
            "Size a stormwater culvert and calculate water velocity "
            "and pressure through it.",
            {"civil", "fluid"},
        )

    def test_three_discipline_task(self):
        self.assert_multidisciplinary(
            "Determine electrical supply requirements for a motor-driven "
            "refrigeration plant and evaluate thermodynamic performance of its refrigeration cycle.",
            {"electrical", "mechanical", "thermodynamics"},
        )


class EngineeringVocabularyNegativeTests(unittest.TestCase):

    def test_customer_retention_is_not_engineering(self):
        result = classify_task(
            "Prepare a customer retention strategy for a retail business."
        )
        self.assertEqual(result.primary_domain, "unknown")

    def test_employee_turnover_is_not_engineering(self):
        result = classify_task(
            "Analyze employee turnover and improve recruitment."
        )
        self.assertEqual(result.primary_domain, "unknown")

    def test_customer_satisfaction_survey_is_not_civil(self):
        result = classify_task(
            "Develop a customer satisfaction survey for a hotel."
        )
        self.assertEqual(result.primary_domain, "unknown")

    def test_agricultural_soil_moisture_is_not_civil(self):
        result = classify_task(
            "Analyze soil moisture for agricultural planning."
        )
        self.assertEqual(result.primary_domain, "unknown")

    def test_semiconductor_conduction_is_not_thermal_conduction(self):
        result = classify_task(
            "Explain electrical conduction in a semiconductor."
        )
        self.assertNotIn("thermodynamics", result.domains)

    def test_general_business_power_is_not_electrical(self):
        result = classify_task(
            "Calculate the power required to lift a heavy load."
        )
        self.assertNotIn("electrical", result.domains)


class EngineeringVocabularyContextRegressionTests(unittest.TestCase):

    def test_ambiguous_non_engineering_phrases_remain_unknown(self):
        cases = [
            "Explain how a beam of light travels through a prism.",
            "Develop a strategy to pump up employee morale.",
            "Describe the voltage of public debate during an election.",
            "Map the business communication circuit between departments.",
            "Write a newspaper column about economic development.",
            "Explain an important moment in national history.",
            "Review solar energy policy and its economic impact.",
            "Analyze the cooling demand in the retail market.",
            "Prepare a landscape photography portfolio.",
            "Explain the footing of an argument in a legal dispute.",
            "Describe the drainage basin of a major river.",
        ]

        for instruction in cases:
            with self.subTest(instruction=instruction):
                self.assertEqual(
                    classify_task(instruction).primary_domain,
                    "unknown",
                    msg=f"{instruction!r} should not trigger engineering classification",
                )

    def test_contextual_engineering_phrases_remain_recognized(self):
        cases = [
            (
                "Calculate the bending moment in a simply supported steel beam.",
                "structural",
            ),
            (
                "Select a centrifugal pump for an industrial process.",
                "mechanical",
            ),
            (
                "Design a low voltage electrical supply circuit.",
                "electrical",
            ),
            (
                "Size a solar panel array and its inverter.",
                "electrical",
            ),
            (
                "Evaluate HVAC cooling capacity and heat rejection.",
                "mechanical",
            ),
            (
                "Determine the dimensions of a road drainage culvert.",
                "civil",
            ),
        ]

        for instruction, expected_domain in cases:
            with self.subTest(instruction=instruction):
                self.assertIn(
                    expected_domain,
                    classify_task(instruction).domains,
                    msg=f"{instruction!r} should classify as {expected_domain}",
                )


class MechanicalTransmissionVocabularyTests(unittest.TestCase):

    def assert_domain(self, instruction, expected):
        result = classify_task(instruction)
        self.assertIn(
            expected,
            result.domains,
            msg=f"{instruction!r} produced {result.domains!r}",
        )

    def assert_unknown(self, instruction):
        result = classify_task(instruction)
        self.assertEqual(
            result.primary_domain,
            "unknown",
            msg=f"{instruction!r} produced {result.domains!r}",
        )

    def test_drive_shaft_is_mechanical(self):
        self.assert_domain(
            "Determine the torque transmitted by a rotating drive shaft.",
            "mechanical",
        )

    def test_transmission_shaft_is_mechanical(self):
        self.assert_domain(
            "Calculate torsional stress in a transmission shaft.",
            "mechanical",
        )

    def test_shaft_coupling_is_mechanical(self):
        self.assert_domain(
            "Select a flexible shaft coupling for a motor drive.",
            "mechanical",
        )

    def test_splined_shaft_is_mechanical(self):
        self.assert_domain(
            "Evaluate torque capacity of a splined drive shaft.",
            "mechanical",
        )

    def test_parallel_key_is_mechanical(self):
        self.assert_domain(
            "Select a parallel key for transmitting torque between a shaft and gear.",
            "mechanical",
        )

    def test_shaft_keyway_is_mechanical(self):
        self.assert_domain(
            "Check the dimensions of a shaft keyway for a torque-transmitting connection.",
            "mechanical",
        )

    def test_generic_drive_phrase_is_not_mechanical(self):
        self.assert_unknown(
            "Develop a community drive to improve public participation."
        )

    def test_generic_key_phrase_is_not_mechanical(self):
        self.assert_unknown(
            "Identify the key factors affecting business performance."
        )

if __name__ == "__main__":
    unittest.main()
