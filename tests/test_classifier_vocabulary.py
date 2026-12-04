"""Vocabulary coverage and false-positive tests for the engineering classifier."""

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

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



class RobustnessCycleVocabularyTests(unittest.TestCase):
    """Regression coverage for the expanded classifier vocabulary."""

    def assert_detects(self, instruction, expected_domains):
        result = classify_task(instruction)
        self.assertTrue(
            expected_domains.issubset(set(result.domains)),
            msg=(
                f"{instruction!r}: expected {expected_domains}, "
                f"got {set(result.domains)}"
            ),
        )

    def test_structural_robustness_vocabulary(self):
        cases = [
            "Check a post-tensioned floor plate.",
            "Assess a prestressed concrete member.",
            "Size the anchorage zone of a prestressed beam.",
            "Calculate the section modulus of a cantilever support.",
            "Check the stability of a braced frame.",
        ]
        for instruction in cases:
            with self.subTest(instruction=instruction):
                self.assert_detects(instruction, {"structural"})

    def test_civil_robustness_vocabulary(self):
        cases = [
            "Estimate borrow material for a construction platform.",
            "Calculate earthworks between road formation levels.",
            "Create a terrain surface from surveyed spot heights.",
            "Set out a rural access route.",
            "Determine storage in a roadside detention basin.",
        ]
        for instruction in cases:
            with self.subTest(instruction=instruction):
                self.assert_detects(instruction, {"civil"})

    def test_electrical_robustness_vocabulary(self):
        cases = [
            "Coordinate protective devices on a radial distribution circuit.",
            "Size a capacitor bank using the installation displacement factor.",
            "Estimate the short-circuit level at a distribution board.",
            "Assess harmonic distortion caused by nonlinear electrical loads.",
            "Calculate touch potential during an earth fault.",
        ]
        for instruction in cases:
            with self.subTest(instruction=instruction):
                self.assert_detects(instruction, {"electrical"})

    def test_mechanical_robustness_vocabulary(self):
        cases = [
            "Estimate fatigue life of a rotating spindle.",
            "Determine the geometry of a machine impeller.",
            "Calculate power transmitted by a belt-driven transmission.",
            "Select a rolling bearing for a rotating assembly.",
            "Calculate the dynamic balancing correction for a rotor.",
        ]
        for instruction in cases:
            with self.subTest(instruction=instruction):
                self.assert_detects(instruction, {"mechanical"})

    def test_fluid_robustness_vocabulary(self):
        cases = [
            "Calculate buoyant force on a submerged pontoon.",
            "Determine jet reaction from a converging nozzle.",
            "Estimate discharge through a sharp-edged opening.",
            "Calculate pressure on a submerged curved gate.",
            "Determine critical depth in an open channel.",
            "Calculate the water surface profile upstream of a broad-crested weir.",
        ]
        for instruction in cases:
            with self.subTest(instruction=instruction):
                self.assert_detects(instruction, {"fluid"})

    def test_thermodynamics_robustness_vocabulary(self):
        cases = [
            "Calculate the coefficient of performance of a refrigeration unit.",
            "Quantify exergy destruction during a throttling process.",
            "Determine the thermal efficiency of an ideal Brayton cycle.",
            "Calculate the quality of wet steam from its enthalpy.",
            "Evaluate entropy generation in a heat exchanger.",
            "Calculate the work required for gas compression.",
        ]
        for instruction in cases:
            with self.subTest(instruction=instruction):
                self.assert_detects(instruction, {"thermodynamics"})

    def test_refrigeration_and_heat_rejection_remain_multidisciplinary(self):
        result = classify_task(
            "Design a refrigeration cycle and calculate its required "
            "heat rejection."
        )
        self.assertEqual(result.primary_domain, "multi-disciplinary")
        self.assertTrue(
            {"mechanical", "thermodynamics"}.issubset(set(result.domains))
        )

    def test_transformer_cooling_does_not_create_mechanical_classification(self):
        result = classify_task(
            "Evaluate electrical losses in a power transformer and "
            "calculate the heat that its cooling system must remove."
        )
        self.assertEqual(result.primary_domain, "multi-disciplinary")
        self.assertTrue(
            {"electrical", "thermodynamics"}.issubset(set(result.domains))
        )
        self.assertNotIn("mechanical", result.domains)


class RobustnessCycleMissedCaseTests(unittest.TestCase):
    """Regression tests for misses found in the 72-case development run."""

    def assert_exact_domains(self, instruction, expected_domains):
        result = classify_task(instruction)
        self.assertEqual(
            set(result.domains),
            set(expected_domains),
            msg=(
                f"{instruction!r}: expected {set(expected_domains)}, "
                f"got {set(result.domains)}"
            ),
        )

    def test_condenser_heat_rejection_is_thermodynamics(self):
        self.assert_exact_domains(
            "Evaluate the energy rejected by a condenser during steady operation.",
            {"thermodynamics"},
        )

    def test_gas_compression_work_is_thermodynamics(self):
        self.assert_exact_domains(
            "Calculate the ideal work requirement for compressing a gas between two specified states.",
            {"thermodynamics"},
        )

    def test_photovoltaic_rooftop_support_is_structural_and_electrical(self):
        self.assert_exact_domains(
            "Design a rooftop support frame for photovoltaic modules and check the electrical loading of its supply conductors.",
            {"structural", "electrical"},
        )

    def test_stormwater_detention_outlet_is_civil_and_fluid(self):
        self.assert_exact_domains(
            "Lay out a stormwater detention facility and calculate the outlet channel's discharge capacity.",
            {"civil", "fluid"},
        )

    def test_electric_motor_conveyor_duty_is_electrical_and_mechanical(self):
        self.assert_exact_domains(
            "Select an electric motor for a conveyor drive and determine its mechanical duty under variable loading.",
            {"electrical", "mechanical"},
        )

    def test_signalized_intersection_capacity_is_civil(self):
        self.assert_exact_domains(
            "Calculate the traffic capacity of a signalized intersection during the design peak hour.",
            {"civil"},
        )

    def test_drainage_infiltration_capacity_is_civil(self):
        self.assert_exact_domains(
            "Estimate the infiltration capacity of a landscaped drainage feature from field test results.",
            {"civil"},
        )

    def test_flywheel_acceleration_torque_is_mechanical(self):
        self.assert_exact_domains(
            "Estimate the torque required to accelerate a flywheel to its operating speed.",
            {"mechanical"},
        )

    def test_journal_bearing_lubricant_film_is_mechanical(self):
        self.assert_exact_domains(
            "Determine the lubricant film requirements for a heavily loaded journal bearing.",
            {"mechanical"},
        )
if __name__ == "__main__":
    unittest.main()
