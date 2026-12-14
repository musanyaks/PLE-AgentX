"""Integration tests for PLE-AgentX engineering tools."""

import json
import unittest

import serve


class FakeSession:
    workdir = "/tmp"

    async def log(self, message):
        pass


class EngineeringToolIntegrationTests(unittest.IsolatedAsyncioTestCase):

    async def test_pipe_network_tool_passes_independent_verification(self):
        result = await self.call_tool(
            "calculate_fluid_quantity",
            {
                "method": "pipe_network",
                "parameters": {
                    "nodes": [
                        {
                            "id": "A",
                            "fixed_head_m": 100.0,
                        },
                        {
                            "id": "B",
                            "fixed_head_m": 95.0,
                        },
                    ],
                    "pipes": [
                        {
                            "id": "P1",
                            "start_node": "A",
                            "end_node": "B",
                            "friction_factor": 0.02,
                            "length_m": 100.0,
                            "diameter_m": 0.15,
                            "loss_coefficient": 0.0,
                        },
                    ],
                },
            },
        )

        data = json.loads(result)

        self.assertEqual(data["status"], "PASS")
        self.assertTrue(data["verification"]["passed"])

        quantities = data["result"]["quantities"]

        self.assertEqual(quantities["node_count"], 2)
        self.assertEqual(quantities["pipe_count"], 1)
        self.assertAlmostEqual(
            quantities["pipes"][0]["flow_rate_m3_s"],
            0.047925137654,
            places=9,
        )

    async def test_pumped_pipe_network_tool_passes_independent_verification(self):
        result = await self.call_tool(
            "calculate_fluid_quantity",
            {
                "method": "pipe_network",
                "parameters": {
                    "nodes": [
                        {"id": "A", "fixed_head_m": 100.0},
                        {"id": "B", "fixed_head_m": 95.0},
                    ],
                    "pipes": [
                        {
                            "id": "P1",
                            "start_node": "A",
                            "end_node": "B",
                            "friction_factor": 0.02,
                            "length_m": 100.0,
                            "diameter_m": 0.15,
                            "loss_coefficient": 0.0,
                            "pump_shutoff_head_m": 10.0,
                            "pump_curve_coefficient_s2_per_m5": 500.0,
                        },
                    ],
                },
            },
        )

        data = json.loads(result)

        self.assertEqual(data["status"], "PASS", result)
        self.assertTrue(data["verification"]["passed"], result)

        pipe = data["result"]["quantities"]["pipes"][0]
        self.assertGreater(pipe["flow_rate_m3_s"], 0.0)

    async def test_pipe_network_tool_rejects_invalid_pipe_properties(self):
        result = await self.call_tool(
            "calculate_fluid_quantity",
            {
                "method": "pipe_network",
                "parameters": {
                    "nodes": [
                        {"id": "A", "fixed_head_m": 100.0},
                        {"id": "B", "fixed_head_m": 95.0},
                    ],
                    "pipes": [
                        {
                            "id": "P1",
                            "start_node": "A",
                            "end_node": "B",
                            "friction_factor": 0.0,
                            "length_m": 100.0,
                            "diameter_m": 0.15,
                        },
                    ],
                },
            },
        )

        data = json.loads(result)

        self.assertEqual(data["status"], "REJECTED")
        self.assertFalse(data["validation"]["valid"])


    async def test_equivalent_pipe_series_tool_passes_verification(self):
        result = await self.call_tool(
            "calculate_fluid_quantity",
            {
                "method": "equivalent_pipe_resistance_series",
                "parameters": {
                    "pipe_count": 2,
                    "pipe_1_friction_factor": 0.02,
                    "pipe_1_length_m": 100.0,
                    "pipe_1_diameter_m": 0.2,
                    "pipe_2_friction_factor": 0.025,
                    "pipe_2_length_m": 80.0,
                    "pipe_2_diameter_m": 0.15,
                },
            },
        )

        data = json.loads(result)
        self.assertEqual(data["status"], "PASS")
        self.assertTrue(data["verification"]["passed"])

        quantities = data["result"]["quantities"]
        units = data["result"]["units"]

        self.assertGreater(
            quantities["pipe_1_resistance_s2_per_m5"],
            0.0,
        )
        self.assertGreater(
            quantities["pipe_2_resistance_s2_per_m5"],
            0.0,
        )
        self.assertGreater(
            quantities["equivalent_resistance_s2_per_m5"],
            0.0,
        )

        self.assertNotEqual(
            quantities["pipe_1_resistance_s2_per_m5"],
            quantities["pipe_2_resistance_s2_per_m5"],
        )
        self.assertEqual(
            units["pipe_1_resistance_s2_per_m5"],
            "s^2/m^5",
        )
        self.assertEqual(
            units["pipe_2_resistance_s2_per_m5"],
            "s^2/m^5",
        )
        self.assertEqual(
            units["equivalent_resistance_s2_per_m5"],
            "s^2/m^5",
        )
        self.assertTrue(data["verification"]["checks"])
        self.assertTrue(
            all(
                check["passed"]
                for check in data["verification"]["checks"]
            )
        )

    async def test_equivalent_pipe_parallel_tool_passes_verification(self):
        result = await self.call_tool(
            "calculate_fluid_quantity",
            {
                "method": "equivalent_pipe_resistance_parallel",
                "parameters": {
                    "pipe_count": 2,
                    "pipe_1_friction_factor": 0.02,
                    "pipe_1_length_m": 100.0,
                    "pipe_1_diameter_m": 0.2,
                    "pipe_2_friction_factor": 0.025,
                    "pipe_2_length_m": 80.0,
                    "pipe_2_diameter_m": 0.15,
                },
            },
        )

        data = json.loads(result)
        self.assertEqual(data["status"], "PASS")
        self.assertTrue(data["verification"]["passed"])

        quantities = data["result"]["quantities"]
        units = data["result"]["units"]

        self.assertGreater(
            quantities["pipe_1_resistance_s2_per_m5"],
            0.0,
        )
        self.assertGreater(
            quantities["pipe_2_resistance_s2_per_m5"],
            0.0,
        )
        self.assertGreater(
            quantities["equivalent_resistance_s2_per_m5"],
            0.0,
        )

        self.assertNotEqual(
            quantities["pipe_1_resistance_s2_per_m5"],
            quantities["pipe_2_resistance_s2_per_m5"],
        )
        self.assertEqual(
            units["pipe_1_resistance_s2_per_m5"],
            "s^2/m^5",
        )
        self.assertEqual(
            units["pipe_2_resistance_s2_per_m5"],
            "s^2/m^5",
        )
        self.assertEqual(
            units["equivalent_resistance_s2_per_m5"],
            "s^2/m^5",
        )
        self.assertTrue(data["verification"]["checks"])
        self.assertTrue(
            all(
                check["passed"]
                for check in data["verification"]["checks"]
            )
        )

    async def test_equivalent_pipe_tool_rejects_invalid_pipe_count(self):
        result = await self.call_tool(
            "calculate_fluid_quantity",
            {
                "method": "equivalent_pipe_resistance_series",
                "parameters": {
                    "pipe_count": 6,
                    "pipe_1_friction_factor": 0.02,
                    "pipe_1_length_m": 100.0,
                    "pipe_1_diameter_m": 0.2,
                },
            },
        )

        data = json.loads(result)
        self.assertEqual(data["status"], "REJECTED")
        self.assertFalse(data["validation"]["valid"])

    async def test_darcy_friction_factor_tool_passes_verification(self):
        result = await self.call_tool(
            "calculate_fluid_quantity",
            {
                "method": "darcy_friction_factor",
                "parameters": {
                    "reynolds_number": 100000.0,
                    "absolute_roughness_m": 0.00001,
                    "pipe_diameter_m": 0.1,
                },
            },
        )

        data = json.loads(result)
        self.assertEqual(data["status"], "PASS")
        self.assertTrue(data["verification"]["passed"])
        self.assertAlmostEqual(
            data["result"]["quantities"]["friction_factor"],
            0.01845244530756638,
            places=12,
        )
        self.assertEqual(
            data["result"]["quantities"]["correlation"],
            "swamee_jain_1976",
        )

    async def test_darcy_friction_factor_tool_rejects_unsupported_range(self):
        result = await self.call_tool(
            "calculate_fluid_quantity",
            {
                "method": "darcy_friction_factor",
                "parameters": {
                    "reynolds_number": 4500.0,
                    "absolute_roughness_m": 0.00001,
                    "pipe_diameter_m": 0.1,
                },
            },
        )

        data = json.loads(result)
        self.assertEqual(data["status"], "FAILED")
        self.assertIsNotNone(data["error"])

    async def test_darcy_weisbach_head_loss_tool_passes_verification(self):
        result = await self.call_tool(
            "calculate_fluid_quantity",
            {
                "method": "darcy_weisbach_head_loss",
                "parameters": {
                    "darcy_friction_factor": 0.02,
                    "pipe_length_m": 10.0,
                    "pipe_diameter_m": 0.1,
                    "velocity_m_s": 2.0,
                    "density_kg_m3": 1000.0,
                },
            },
        )

        data = json.loads(result)
        self.assertEqual(data["status"], "PASS")
        self.assertTrue(data["verification"]["passed"])
        self.assertAlmostEqual(
            data["result"]["quantities"]["friction_head_loss_m"],
            0.407885,
            places=5,
        )
        self.assertAlmostEqual(
            data["result"]["quantities"]["pressure_drop_pa"],
            4000.0,
            places=8,
        )

    async def test_minor_head_loss_tool_passes_verification(self):
        result = await self.call_tool(
            "calculate_fluid_quantity",
            {
                "method": "minor_head_loss",
                "parameters": {
                    "loss_coefficient": 2.5,
                    "velocity_m_s": 3.0,
                    "density_kg_m3": 1000.0,
                },
            },
        )

        data = json.loads(result)
        self.assertEqual(data["status"], "PASS")
        self.assertTrue(data["verification"]["passed"])
        self.assertAlmostEqual(
            data["result"]["quantities"]["minor_head_loss_m"],
            2.5 * (3.0 ** 2) / (2.0 * 9.80665),
        )
        self.assertAlmostEqual(
            data["result"]["quantities"]["pressure_drop_pa"],
            11250.0,
        )

    async def test_minor_head_loss_tool_rejects_negative_coefficient(self):
        result = await self.call_tool(
            "calculate_fluid_quantity",
            {
                "method": "minor_head_loss",
                "parameters": {
                    "loss_coefficient": -1.0,
                    "velocity_m_s": 3.0,
                    "density_kg_m3": 1000.0,
                },
            },
        )

        data = json.loads(result)
        self.assertEqual(data["status"], "REJECTED")
        self.assertFalse(data["validation"]["valid"])

    async def asyncSetUp(self):
        self.agent = serve.Agent.__new__(serve.Agent)
        self.agent.session = FakeSession()
        self.agent.mcp = {}

    async def call_tool(self, name, arguments):
        result = await self.agent.run_tool(name, arguments)
        return result

    async def test_length_unit_conversion(self):
        result = await self.call_tool(
            "convert_engineering_units",
            {"value": 2, "from_unit": "m", "to_unit": "mm"},
        )
        data = json.loads(result)
        self.assertEqual(data["converted_value"], 2000)

    async def test_temperature_conversion(self):
        result = await self.call_tool(
            "convert_engineering_units",
            {"value": 0, "from_unit": "C", "to_unit": "K"},
        )
        data = json.loads(result)
        self.assertAlmostEqual(data["converted_value"], 273.15)

    async def test_incompatible_units_rejected(self):
        result = await self.call_tool(
            "convert_engineering_units",
            {"value": 5, "from_unit": "m", "to_unit": "kg"},
        )
        self.assertTrue(result.startswith("error:"))

    async def test_boolean_conversion_rejected(self):
        result = await self.call_tool(
            "convert_engineering_units",
            {"value": True, "from_unit": "m", "to_unit": "mm"},
        )
        self.assertTrue(result.startswith("error:"))

    async def test_valid_parameters_accepted(self):
        result = await self.call_tool(
            "validate_engineering_parameters",
            {
                "parameters": {"span_m": 6.0},
                "specifications": [
                    {"name": "span_m", "numeric": True, "minimum": 0.01},
                ],
            },
        )
        data = json.loads(result)
        self.assertTrue(data["valid"])
        self.assertEqual(data["issues"], [])

    async def test_missing_parameter_detected(self):
        result = await self.call_tool(
            "validate_engineering_parameters",
            {
                "parameters": {},
                "specifications": [
                    {"name": "span_m", "numeric": True},
                ],
            },
        )
        data = json.loads(result)
        self.assertFalse(data["valid"])
        self.assertIn("missing", [issue["code"] for issue in data["issues"]])

    async def test_unknown_parameter_rejected(self):
        result = await self.call_tool(
            "validate_engineering_parameters",
            {
                "parameters": {"span_m": 6.0, "unexpected": 99},
                "specifications": [
                    {"name": "span_m", "numeric": True},
                ],
                "reject_unknown": True,
            },
        )
        data = json.loads(result)
        self.assertFalse(data["valid"])
        self.assertIn(
            "unknown_parameter",
            [issue["code"] for issue in data["issues"]],
        )

    async def test_specification_name_whitespace_rejected(self):
        result = await self.call_tool(
            "validate_engineering_parameters",
            {
                "parameters": {"span_m": 6.0},
                "specifications": [
                    {"name": " span_m ", "numeric": True},
                ],
            },
        )
        self.assertTrue(result.startswith("error:"))

    async def test_invalid_specification_rejected(self):
        result = await self.call_tool(
            "validate_engineering_parameters",
            {
                "parameters": {"span_m": 6.0},
                "specifications": [
                    {
                        "name": "span_m",
                        "numeric": True,
                        "minimum": 10,
                        "maximum": 1,
                    },
                ],
            },
        )
        self.assertTrue(result.startswith("error:"))

    async def test_beam_analysis_passes_quality_control(self):
        result = await self.call_tool(
            "analyze_simply_supported_beam",
            {
                "span_m": 6.0,
                "udl_n_per_m": 10000.0,
                "elastic_modulus_pa": 200e9,
                "second_moment_area_m4": 8e-6,
            },
        )
        data = json.loads(result)
        self.assertEqual(data["status"], "PASS")
        self.assertTrue(data["verification"]["passed"])

    async def test_rectangular_beam_design_passes(self):
        result = await self.call_tool(
            "design_rectangular_beam",
            {
                "span_m": 6.0,
                "udl_n_per_m": 10000.0,
                "elastic_modulus_pa": 200e9,
                "width_m": 0.3,
                "depth_m": 0.6,
                "allowable_bending_stress_pa": 150e6,
                "allowable_shear_stress_pa": 10e6,
                "allowable_deflection_m": 0.01,
            },
        )
        data = json.loads(result)
        self.assertEqual(data["status"], "PASS")
        self.assertTrue(data["bending_passed"])
        self.assertTrue(data["shear_passed"])
        self.assertTrue(data["deflection_passed"])
        self.assertIsNotNone(data["analysis"])

    async def test_rectangular_beam_includes_serialized_verification(self):
        result = await self.call_tool(
            "design_rectangular_beam",
            {
                "span_m": 6.0,
                "udl_n_per_m": 10000.0,
                "elastic_modulus_pa": 200e9,
                "width_m": 0.3,
                "depth_m": 0.6,
                "allowable_bending_stress_pa": 150e6,
                "allowable_shear_stress_pa": 10e6,
            },
        )

        data = json.loads(result)

        self.assertEqual(data["status"], "PASS")
        self.assertIn("verification", data)
        self.assertTrue(data["verification"]["passed"])
        self.assertGreaterEqual(len(data["verification"]["checks"]), 15)
        self.assertTrue(
            all(
                check["passed"]
                for check in data["verification"]["checks"]
            )
        )

    async def test_unsafe_design_serializes_passing_verification(self):
        result = await self.call_tool(
            "design_rectangular_beam",
            {
                "span_m": 6.0,
                "udl_n_per_m": 10000.0,
                "elastic_modulus_pa": 200e9,
                "width_m": 0.3,
                "depth_m": 0.6,
                "allowable_bending_stress_pa": 1e6,
                "allowable_shear_stress_pa": 10e6,
            },
        )

        data = json.loads(result)

        self.assertEqual(data["status"], "FAIL")
        self.assertTrue(data["verification"]["passed"])
        self.assertFalse(data["bending_passed"])

    async def test_rectangular_beam_unsafe_bending_fails(self):
        result = await self.call_tool(
            "design_rectangular_beam",
            {
                "span_m": 6.0,
                "udl_n_per_m": 10000.0,
                "elastic_modulus_pa": 200e9,
                "width_m": 0.3,
                "depth_m": 0.6,
                "allowable_bending_stress_pa": 1e6,
                "allowable_shear_stress_pa": 10e6,
            },
        )
        data = json.loads(result)
        self.assertEqual(data["status"], "FAIL")
        self.assertFalse(data["bending_passed"])
        self.assertTrue(data["shear_passed"])

    async def test_rectangular_beam_excessive_deflection_fails(self):
        result = await self.call_tool(
            "design_rectangular_beam",
            {
                "span_m": 6.0,
                "udl_n_per_m": 10000.0,
                "elastic_modulus_pa": 200e9,
                "width_m": 0.3,
                "depth_m": 0.6,
                "allowable_bending_stress_pa": 150e6,
                "allowable_shear_stress_pa": 10e6,
                "allowable_deflection_m": 0.00001,
            },
        )
        data = json.loads(result)
        self.assertEqual(data["status"], "FAIL")
        self.assertTrue(data["bending_passed"])
        self.assertTrue(data["shear_passed"])
        self.assertFalse(data["deflection_passed"])

    async def test_rectangular_beam_invalid_geometry_rejected(self):
        result = await self.call_tool(
            "design_rectangular_beam",
            {
                "span_m": 6.0,
                "udl_n_per_m": 10000.0,
                "elastic_modulus_pa": 200e9,
                "width_m": 0.0,
                "depth_m": 0.6,
                "allowable_bending_stress_pa": 150e6,
                "allowable_shear_stress_pa": 10e6,
            },
        )
        data = json.loads(result)
        self.assertEqual(data["status"], "REJECTED")
        self.assertFalse(data["validation"]["valid"])

    async def test_civil_quantity_tool_passes_independent_verification(self):
        result = await self.call_tool(
            "calculate_civil_quantity",
            {
                "method": "rectangular_prism",
                "parameters": {
                    "length_m": 5.0,
                    "width_m": 0.3,
                    "depth_m": 0.2,
                },
            },
        )
        data = json.loads(result)
        self.assertEqual(data["status"], "PASS")
        self.assertAlmostEqual(data["result"]["quantity"], 0.3)
        self.assertEqual(data["result"]["unit"], "m3")
        self.assertTrue(data["verification"]["passed"])
        self.assertTrue(
            all(check["passed"] for check in data["verification"]["checks"])
        )

    async def test_civil_reinforcement_tool_accepts_custom_density(self):
        result = await self.call_tool(
            "calculate_civil_quantity",
            {
                "method": "circular_bar_theoretical_mass",
                "parameters": {
                    "diameter_m": 0.016,
                    "length_m": 12.0,
                    "steel_density_kg_m3": 8000.0,
                },
            },
        )
        data = json.loads(result)
        self.assertEqual(data["status"], "PASS")
        self.assertEqual(data["result"]["unit"], "kg")
        self.assertTrue(data["verification"]["passed"])

    async def test_civil_invalid_quantity_is_rejected(self):
        result = await self.call_tool(
            "calculate_civil_quantity",
            {
                "method": "rectangular_prism",
                "parameters": {
                    "length_m": 5.0,
                    "width_m": 0.3,
                    "depth_m": 0.0,
                },
            },
        )
        data = json.loads(result)
        self.assertEqual(data["status"], "REJECTED")
        self.assertFalse(data["validation"]["valid"])

    async def test_civil_unknown_method_is_rejected(self):
        result = await self.call_tool(
            "calculate_civil_quantity",
            {"method": "not_a_civil_method", "parameters": {}},
        )
        data = json.loads(result)
        self.assertEqual(data["status"], "REJECTED")

    async def test_civil_tool_schema_declares_supported_methods(self):
        matches = [
            item["function"]
            for item in serve.TOOLS
            if item["function"]["name"] == "calculate_civil_quantity"
        ]
        self.assertEqual(len(matches), 1)
        schema = matches[0]["parameters"]
        self.assertEqual(schema["required"], ["method", "parameters"])
        self.assertEqual(len(schema["properties"]["method"]["enum"]), 5)

    async def test_structural_design_tool_registered_once(self):
        names = [
            item["function"]["name"]
            for item in serve.TOOLS
        ]
        self.assertEqual(names.count("design_rectangular_beam"), 1)

    async def test_engineering_tools_registered_once(self):
        names = [
            item["function"]["name"]
            for item in serve.TOOLS
        ]

        for name in (
            "convert_engineering_units",
            "validate_engineering_parameters",
            "analyze_simply_supported_beam",
            "design_rectangular_beam",
            "calculate_civil_quantity",
            "calculate_electrical_quantity",
            "calculate_mechanical_quantity",
        ):
            with self.subTest(tool=name):
                self.assertEqual(names.count(name), 1)



    async def test_mechanical_newtons_tool_passes_independent_verification(self):
        result = await self.call_tool(
            "calculate_mechanical_quantity",
            {
                "method": "newtons_second_law",
                "parameters": {
                    "mass_kg": 10.0,
                    "acceleration_m_s2": 2.0,
                },
            },
        )
        data = json.loads(result)
        self.assertEqual(data["status"], "PASS")
        self.assertTrue(data["verification"]["passed"])
        self.assertAlmostEqual(
            data["result"]["quantities"]["force_n"], 20.0
        )

    async def test_mechanical_potential_energy_default_gravity(self):
        result = await self.call_tool(
            "calculate_mechanical_quantity",
            {
                "method": "gravitational_potential_energy",
                "parameters": {
                    "mass_kg": 10.0,
                    "height_m": 5.0,
                },
            },
        )
        data = json.loads(result)
        self.assertEqual(data["status"], "PASS")
        self.assertTrue(data["verification"]["passed"])
        self.assertAlmostEqual(
            data["result"]["quantities"]["potential_energy_j"],
            10.0 * 9.80665 * 5.0,
        )

    async def test_mechanical_invalid_input_is_rejected(self):
        result = await self.call_tool(
            "calculate_mechanical_quantity",
            {
                "method": "newtons_second_law",
                "parameters": {
                    "mass_kg": 0.0,
                    "acceleration_m_s2": 2.0,
                },
            },
        )
        data = json.loads(result)
        self.assertEqual(data["status"], "REJECTED")
        self.assertFalse(data["validation"]["valid"])

    async def test_mechanical_tool_schema_declares_six_methods(self):
        matches = [
            item["function"]
            for item in serve.TOOLS
            if item["function"]["name"] == "calculate_mechanical_quantity"
        ]
        self.assertEqual(len(matches), 1)
        schema = matches[0]["parameters"]
        self.assertEqual(schema["required"], ["method", "parameters"])
        self.assertEqual(
            schema["properties"]["method"]["enum"],
            [
                "newtons_second_law",
                "work_done",
                "kinetic_energy",
                "gravitational_potential_energy",
                "rotational_torque",
                "rotational_power",
            ],
        )

    async def test_electrical_dc_tool_passes_independent_verification(self):
        result = await self.call_tool(
            "calculate_electrical_quantity",
            {
                "method": "dc_resistive_circuit",
                "parameters": {
                    "voltage_v": 12.0,
                    "resistance_ohm": 4.0,
                },
            },
        )
        data = json.loads(result)
        self.assertEqual(data["status"], "PASS")
        self.assertAlmostEqual(data["result"]["quantities"]["current_a"], 3.0)
        self.assertAlmostEqual(data["result"]["quantities"]["power_w"], 36.0)
        self.assertTrue(data["verification"]["passed"])
        self.assertTrue(
            all(check["passed"] for check in data["verification"]["checks"])
        )

    async def test_electrical_three_phase_tool_passes(self):
        result = await self.call_tool(
            "calculate_electrical_quantity",
            {
                "method": "balanced_three_phase_ac_power",
                "parameters": {
                    "line_voltage_v": 400.0,
                    "line_current_a": 10.0,
                    "power_factor": 0.8,
                },
            },
        )
        data = json.loads(result)
        self.assertEqual(data["status"], "PASS")
        self.assertTrue(data["verification"]["passed"])
        self.assertAlmostEqual(
            data["result"]["quantities"]["apparent_power_va"],
            6928.203230275509,
        )
        self.assertAlmostEqual(
            data["result"]["quantities"]["real_power_w"],
            5542.562584220407,
        )

    async def test_electrical_invalid_power_factor_is_rejected(self):
        result = await self.call_tool(
            "calculate_electrical_quantity",
            {
                "method": "single_phase_ac_power",
                "parameters": {
                    "voltage_v": 230.0,
                    "current_a": 5.0,
                    "power_factor": 1.2,
                },
            },
        )
        data = json.loads(result)
        self.assertEqual(data["status"], "REJECTED")
        self.assertFalse(data["validation"]["valid"])

    async def test_electrical_tool_schema_declares_supported_methods(self):
        matches = [
            item["function"]
            for item in serve.TOOLS
            if item["function"]["name"] == "calculate_electrical_quantity"
        ]
        self.assertEqual(len(matches), 1)
        schema = matches[0]["parameters"]
        self.assertEqual(schema["required"], ["method", "parameters"])
        self.assertEqual(
            schema["properties"]["method"]["enum"],
            [
                "dc_resistive_circuit",
                "single_phase_ac_power",
                "balanced_three_phase_ac_power",
            ],
        )

    async def test_electrical_tool_rejects_unexpected_top_level_arguments(self):
        result = await self.call_tool(
            "calculate_electrical_quantity",
            {
                "method": "dc_resistive_circuit",
                "parameters": {
                    "voltage_v": 12.0,
                    "resistance_ohm": 4.0,
                },
                "unexpected": 1,
            },
        )
        self.assertTrue(result.startswith("error:"))

    async def test_electrical_tool_registered_once(self):
        names = [
            item["function"]["name"]
            for item in serve.TOOLS
        ]
        self.assertEqual(
            names.count("calculate_electrical_quantity"),
            1,
        )

    async def test_fluid_properties_tool_passes_verification(self):
        result = await self.call_tool(
            "calculate_fluid_quantity",
            {
                "method": "fluid_properties",
                "parameters": {"density_kg_m3": 1000.0},
            },
        )
        data = json.loads(result)
        self.assertEqual(data["status"], "PASS")
        self.assertTrue(data["verification"]["passed"])
        self.assertAlmostEqual(
            data["result"]["quantities"]["specific_weight_n_m3"],
            9806.65,
        )

    async def test_hydrostatic_pressure_tool_passes_verification(self):
        result = await self.call_tool(
            "calculate_fluid_quantity",
            {
                "method": "hydrostatic_pressure",
                "parameters": {
                    "density_kg_m3": 1000.0,
                    "depth_m": 1.0,
                },
            },
        )
        data = json.loads(result)
        self.assertEqual(data["status"], "PASS")
        self.assertTrue(data["verification"]["passed"])
        self.assertAlmostEqual(
            data["result"]["quantities"]["bottom_gauge_pressure_pa"],
            9806.65,
        )

    async def test_continuity_tool_passes_verification(self):
        result = await self.call_tool(
            "calculate_fluid_quantity",
            {
                "method": "continuity",
                "parameters": {
                    "area_m2": 0.01,
                    "velocity_m_s": 2.0,
                    "density_kg_m3": 1000.0,
                },
            },
        )
        data = json.loads(result)
        self.assertEqual(data["status"], "PASS")
        self.assertTrue(data["verification"]["passed"])
        self.assertAlmostEqual(
            data["result"]["quantities"]["volumetric_flow_m3_s"],
            0.02,
        )
        self.assertAlmostEqual(
            data["result"]["quantities"]["mass_flow_kg_s"],
            20.0,
        )

    async def test_bernoulli_tool_passes_verification(self):
        result = await self.call_tool(
            "calculate_fluid_quantity",
            {
                "method": "bernoulli",
                "parameters": {
                    "pressure1_pa": 100000.0,
                    "velocity1_m_s": 2.0,
                    "elevation1_m": 0.0,
                    "velocity2_m_s": 2.0,
                    "elevation2_m": 0.0,
                    "density_kg_m3": 1000.0,
                },
            },
        )
        data = json.loads(result)
        self.assertEqual(data["status"], "PASS")
        self.assertTrue(data["verification"]["passed"])
        self.assertAlmostEqual(
            data["result"]["quantities"]["pressure2_pa"],
            100000.0,
        )
        self.assertAlmostEqual(
            data["result"]["quantities"]["energy_balance_residual_m"],
            0.0,
        )

    async def test_flow_regime_tool_passes_independent_verification(self):
        result = await self.call_tool(
            "calculate_fluid_quantity",
            {
                "method": "flow_regime",
                "parameters": {"reynolds_number": 3000.0},
            },
        )
        data = json.loads(result)
        self.assertEqual(data["status"], "PASS")
        self.assertTrue(data["verification"]["passed"])
        self.assertEqual(
            data["result"]["quantities"]["flow_regime"],
            "transitional",
        )
        self.assertEqual(
            data["result"]["quantities"]["reynolds_number"],
            3000.0,
        )

    async def test_fluid_tool_rejects_invalid_input(self):
        result = await self.call_tool(
            "calculate_fluid_quantity",
            {
                "method": "hydrostatic_pressure",
                "parameters": {
                    "density_kg_m3": 1000.0,
                    "depth_m": -1.0,
                },
            },
        )
        data = json.loads(result)
        self.assertEqual(data["status"], "REJECTED")
        self.assertFalse(data["validation"]["valid"])

    async def test_fluid_tool_rejects_unexpected_top_level_arguments(self):
        result = await self.call_tool(
            "calculate_fluid_quantity",
            {
                "method": "fluid_properties",
                "parameters": {"density_kg_m3": 1000.0},
                "unexpected": 1,
            },
        )
        self.assertTrue(result.startswith("error:"))

    async def test_fluid_tool_schema_declares_thirteen_methods(self):
        matches = [
            item["function"]
            for item in serve.TOOLS
            if item["function"]["name"] == "calculate_fluid_quantity"
        ]
        self.assertEqual(len(matches), 1)
        schema = matches[0]["parameters"]
        self.assertEqual(schema["required"], ["method", "parameters"])
        self.assertEqual(
            schema["properties"]["method"]["enum"],
            [
                "fluid_properties",
                "hydrostatic_pressure",
                "continuity",
                "bernoulli",
                "reynolds_number",
                "flow_regime",
                "darcy_friction_factor",
                "darcy_weisbach_head_loss",
                "minor_head_loss",
                "combined_pipe_head_loss",
                "pipe_network",
                "equivalent_pipe_resistance_series",
                "equivalent_pipe_resistance_parallel",
            ],
        )

        parameter_properties = schema["properties"]["parameters"]["properties"]

        self.assertIn("nodes", parameter_properties)
        self.assertIn("pipes", parameter_properties)

        node_schema = parameter_properties["nodes"]["items"]
        self.assertEqual(
            node_schema["required"],
            ["id"],
        )
        self.assertFalse(node_schema["additionalProperties"])

        pipe_schema = parameter_properties["pipes"]["items"]
        self.assertEqual(
            pipe_schema["required"],
            [
                "id",
                "start_node",
                "end_node",
                "friction_factor",
                "length_m",
                "diameter_m",
            ],
        )
        self.assertFalse(pipe_schema["additionalProperties"])

        pump_head_schema = pipe_schema["properties"]["pump_shutoff_head_m"]
        self.assertEqual(pump_head_schema["type"], "number")
        self.assertEqual(pump_head_schema["exclusiveMinimum"], 0)

        pump_coefficient_schema = pipe_schema["properties"][
            "pump_curve_coefficient_s2_per_m5"
        ]
        self.assertEqual(pump_coefficient_schema["type"], "number")
        self.assertEqual(pump_coefficient_schema["minimum"], 0)

        description = matches[0]["description"]
        self.assertIn("quadratic pump", description)
        self.assertIn("NPSH and cavitation", description)
        self.assertIn("solutions beyond the zero-pump-head", description)

    async def test_fluid_tool_registered_once(self):
        names = [
            item["function"]["name"]
            for item in serve.TOOLS
        ]
        self.assertEqual(names.count("calculate_fluid_quantity"), 1)

    async def test_thermodynamics_all_six_methods_pass_verification(self):
        cases = [
            (
                "sensible_heat",
                {
                    "mass_kg": 2.0,
                    "specific_heat_capacity_j_kg_k": 4184.0,
                    "initial_temperature_k": 300.0,
                    "final_temperature_k": 350.0,
                },
            ),
            (
                "latent_heat",
                {
                    "mass_kg": 2.0,
                    "latent_heat_j_kg": 2256000.0,
                    "direction": "absorbed",
                },
            ),
            (
                "conduction",
                {
                    "hot_temperature_k": 400.0,
                    "cold_temperature_k": 300.0,
                    "conductivity_w_m_k": 10.0,
                    "area_m2": 2.0,
                    "thickness_m": 0.1,
                },
            ),
            (
                "convection",
                {
                    "surface_temperature_k": 350.0,
                    "fluid_temperature_k": 300.0,
                    "convection_coefficient_w_m2_k": 10.0,
                    "area_m2": 2.0,
                },
            ),
            (
                "thermal_resistance",
                {
                    "hot_temperature_k": 400.0,
                    "cold_temperature_k": 300.0,
                    "resistances_k_w": [0.2, 0.3],
                },
            ),
            (
                "first_law_energy_balance",
                {
                    "heat_added_j": 500.0,
                    "work_done_by_system_j": 200.0,
                },
            ),
        ]

        for method, parameters in cases:
            with self.subTest(method=method):
                result = await self.call_tool(
                    "calculate_thermodynamics_quantity",
                    {"method": method, "parameters": parameters},
                )
                data = json.loads(result)

                self.assertEqual(data["status"], "PASS")
                self.assertTrue(data["verification"]["passed"])
                self.assertTrue(
                    all(
                        check["passed"]
                        for check in data["verification"]["checks"]
                    )
                )

    async def test_thermodynamics_rejects_invalid_latent_heat_direction(self):
        result = await self.call_tool(
            "calculate_thermodynamics_quantity",
            {
                "method": "latent_heat",
                "parameters": {
                    "mass_kg": 2.0,
                    "latent_heat_j_kg": 2256000.0,
                    "direction": "sideways",
                },
            },
        )
        data = json.loads(result)
        self.assertEqual(data["status"], "REJECTED")
        self.assertFalse(data["validation"]["valid"])

    async def test_thermodynamics_rejects_invalid_resistance_list(self):
        result = await self.call_tool(
            "calculate_thermodynamics_quantity",
            {
                "method": "thermal_resistance",
                "parameters": {
                    "hot_temperature_k": 400.0,
                    "cold_temperature_k": 300.0,
                    "resistances_k_w": [0.2, 0.0],
                },
            },
        )
        data = json.loads(result)
        self.assertEqual(data["status"], "REJECTED")
        self.assertFalse(data["validation"]["valid"])

    async def test_thermodynamics_unknown_method_is_rejected(self):
        result = await self.call_tool(
            "calculate_thermodynamics_quantity",
            {"method": "unknown_method", "parameters": {}},
        )
        data = json.loads(result)
        self.assertEqual(data["status"], "REJECTED")

    async def test_thermodynamics_rejects_unexpected_top_level_arguments(self):
        result = await self.call_tool(
            "calculate_thermodynamics_quantity",
            {
                "method": "first_law_energy_balance",
                "parameters": {
                    "heat_added_j": 500.0,
                    "work_done_by_system_j": 200.0,
                },
                "unexpected": 1,
            },
        )
        self.assertTrue(result.startswith("error:"))

    async def test_thermodynamics_tool_schema_declares_six_methods(self):
        matches = [
            item["function"]
            for item in serve.TOOLS
            if item["function"]["name"]
            == "calculate_thermodynamics_quantity"
        ]
        self.assertEqual(len(matches), 1)

        schema = matches[0]["parameters"]
        self.assertEqual(schema["required"], ["method", "parameters"])
        self.assertEqual(
            schema["properties"]["method"]["enum"],
            [
                "sensible_heat",
                "latent_heat",
                "conduction",
                "convection",
                "thermal_resistance",
                "first_law_energy_balance",
            ],
        )

        value_schema = schema["properties"]["parameters"][
            "additionalProperties"
        ]["anyOf"]
        self.assertEqual(
            [item["type"] for item in value_schema],
            ["number", "string", "array"],
        )

    async def test_thermodynamics_tool_registered_once(self):
        names = [
            item["function"]["name"]
            for item in serve.TOOLS
        ]
        self.assertEqual(
            names.count("calculate_thermodynamics_quantity"),
            1,
        )

if __name__ == "__main__":
    unittest.main()
