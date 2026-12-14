"""End-to-end tests for the PLE-AgentX model-to-tool execution loop."""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

import serve


class FakeSession:
    """Minimal task session for testing the agent without WebSocket access."""

    def __init__(self):
        self.instruction = "Convert 5 metres to millimetres."
        self.workdir = "/app"
        self.mcp_servers = []
        self.final_message = ""
        self.logs = []

    def time_left(self):
        return None

    async def log(self, message):
        self.logs.append(message)


def make_tool_reply(name, arguments, call_id):
    """Build a simulated streamed model reply containing one tool call."""
    reply = serve.Reply()
    reply.add_call(
        type(
            "ToolCallDelta",
            (),
            {
                "index": 0,
                "id": call_id,
                "function": type(
                    "FunctionDelta",
                    (),
                    {
                        "name": name,
                        "arguments": json.dumps(arguments),
                        "model_extra": {},
                    },
                )(),
                "model_extra": {},
            },
        )()
    )
    reply.finish = "tool_calls"
    return reply


class AgentLoopTests(unittest.IsolatedAsyncioTestCase):

    async def test_model_tool_execution_and_final_response(self):
        session = FakeSession()
        agent = serve.Agent(session)

        # Simulate the model requesting a real engineering unit conversion.
        tool_reply = make_tool_reply(
            "convert_engineering_units",
            {"value": 5, "from_unit": "m", "to_unit": "mm"},
            "call_conversion_1",
        )

        # Simulate the model's final response after receiving the tool result.
        final_reply = serve.Reply()
        final_reply.text = (
            "5 metres equals 5000 millimetres."
        )
        final_reply.finish = "stop"

        messages_seen_by_final_call = None
        completion_count = 0

        async def simulated_complete(**kwargs):
            nonlocal completion_count, messages_seen_by_final_call

            completion_count += 1

            if completion_count == 1:
                return tool_reply

            messages_seen_by_final_call = [
                dict(message) for message in agent.messages
            ]
            return final_reply

        agent.complete = AsyncMock(side_effect=simulated_complete)

        result = await agent.run()

        # The agent should request a tool, then request a final response.
        self.assertEqual(completion_count, 2)

        # The actual engineering tool should have produced the conversion.
        tool_messages = [
            message
            for message in agent.messages
            if message["role"] == "tool"
        ]
        self.assertEqual(len(tool_messages), 1)

        tool_result = json.loads(tool_messages[0]["content"])

        self.assertTrue(tool_result["valid"])
        self.assertEqual(tool_result["original_value"], 5)
        self.assertAlmostEqual(tool_result["converted_value"], 5000)
        self.assertEqual(tool_result["from_unit"], "m")
        self.assertEqual(tool_result["to_unit"], "mm")

        # The second model call must receive the actual tool result.
        self.assertIsNotNone(messages_seen_by_final_call)

        final_call_tool_messages = [
            message
            for message in messages_seen_by_final_call
            if message["role"] == "tool"
        ]
        self.assertEqual(len(final_call_tool_messages), 1)
        self.assertEqual(
            final_call_tool_messages[0]["tool_call_id"],
            "call_conversion_1",
        )

        # The agent must return and store the final model response.
        self.assertEqual(
            result,
            "5 metres equals 5000 millimetres.",
        )
        self.assertEqual(session.final_message, result)

        # The real tool dispatcher should have logged the invocation.
        self.assertTrue(
            any(
                "convert_engineering_units" in entry
                for entry in session.logs
            )
        )

    async def test_structural_design_tool_execution_and_final_response(self):
        session = FakeSession()
        session.instruction = (
            "Design a simply supported rectangular beam under a "
            "uniformly distributed load."
        )
        agent = serve.Agent(session)

        tool_reply = make_tool_reply(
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
            "call_structural_design_1",
        )

        final_reply = serve.Reply()
        final_reply.text = (
            "The rectangular beam design passed the engineering checks "
            "and independent verification."
        )
        final_reply.finish = "stop"

        messages_seen_by_final_call = None
        completion_count = 0

        async def simulated_complete(**kwargs):
            nonlocal completion_count, messages_seen_by_final_call

            completion_count += 1

            if completion_count == 1:
                return tool_reply

            messages_seen_by_final_call = [
                dict(message) for message in agent.messages
            ]
            return final_reply

        agent.complete = AsyncMock(side_effect=simulated_complete)

        result = await agent.run()

        self.assertEqual(completion_count, 2)

        tool_messages = [
            message
            for message in agent.messages
            if message["role"] == "tool"
        ]
        self.assertEqual(len(tool_messages), 1)
        self.assertEqual(
            tool_messages[0]["tool_call_id"],
            "call_structural_design_1",
        )

        tool_result = json.loads(tool_messages[0]["content"])
        self.assertEqual(tool_result["status"], "PASS")
        self.assertTrue(tool_result["verification"]["passed"])
        self.assertTrue(
            all(
                check["passed"]
                for check in tool_result["verification"]["checks"]
            )
        )

        self.assertIsNotNone(messages_seen_by_final_call)
        final_call_tool_messages = [
            message
            for message in messages_seen_by_final_call
            if message["role"] == "tool"
        ]
        self.assertEqual(len(final_call_tool_messages), 1)

        final_tool_result = json.loads(
            final_call_tool_messages[0]["content"]
        )
        self.assertEqual(final_tool_result["status"], "PASS")
        self.assertTrue(final_tool_result["verification"]["passed"])

        self.assertEqual(
            result,
            "The rectangular beam design passed the engineering checks "
            "and independent verification.",
        )
        self.assertEqual(session.final_message, result)
        self.assertTrue(
            any(
                "design_rectangular_beam" in entry
                for entry in session.logs
            )
        )

    async def test_civil_quantity_tool_execution_and_final_response(self):
        session = FakeSession()
        session.instruction = (
            "Calculate the concrete volume for a rectangular slab."
        )
        agent = serve.Agent(session)

        tool_reply = serve.Reply()
        tool_reply.add_call(
            SimpleNamespace(
                index=0,
                id="call_civil_quantity_1",
                function=SimpleNamespace(
                    name="calculate_civil_",
                    arguments='{"method":"rectangular_prism",',
                    model_extra={},
                ),
                model_extra={},
            )
        )
        tool_reply.add_call(
            SimpleNamespace(
                index=0,
                id=None,
                function=SimpleNamespace(
                    name="quantity",
                    arguments=(
                        '"parameters":{"length_m":5.0,'
                        '"width_m":0.3,"depth_m":0.2}}'
                    ),
                    model_extra={},
                ),
                model_extra={},
            )
        )
        tool_reply.finish = "tool_calls"

        final_reply = serve.Reply()
        final_reply.text = (
            "The rectangular slab requires 0.3 cubic metres of concrete. "
            "The quantity passed independent verification."
        )
        final_reply.finish = "stop"

        messages_seen_by_final_call = None
        completion_count = 0

        async def simulated_complete(**kwargs):
            nonlocal completion_count, messages_seen_by_final_call

            completion_count += 1

            if completion_count == 1:
                return tool_reply

            messages_seen_by_final_call = [
                dict(message) for message in agent.messages
            ]
            return final_reply

        agent.complete = AsyncMock(side_effect=simulated_complete)

        result = await agent.run()

        self.assertEqual(completion_count, 2)

        tool_messages = [
            message
            for message in agent.messages
            if message["role"] == "tool"
        ]
        self.assertEqual(len(tool_messages), 1)
        self.assertEqual(
            tool_messages[0]["tool_call_id"],
            "call_civil_quantity_1",
        )

        tool_result = json.loads(tool_messages[0]["content"])
        self.assertEqual(tool_result["status"], "PASS")
        self.assertAlmostEqual(tool_result["result"]["quantity"], 0.3)
        self.assertEqual(tool_result["result"]["unit"], "m3")
        self.assertTrue(tool_result["verification"]["passed"])
        self.assertTrue(
            all(
                check["passed"]
                for check in tool_result["verification"]["checks"]
            )
        )

        self.assertIsNotNone(messages_seen_by_final_call)

        final_tool_messages = [
            message
            for message in messages_seen_by_final_call
            if message["role"] == "tool"
        ]
        self.assertEqual(len(final_tool_messages), 1)

        final_tool_result = json.loads(
            final_tool_messages[0]["content"]
        )
        self.assertEqual(final_tool_result["status"], "PASS")
        self.assertTrue(final_tool_result["verification"]["passed"])

        self.assertEqual(
            result,
            "The rectangular slab requires 0.3 cubic metres of concrete. "
            "The quantity passed independent verification.",
        )
        self.assertEqual(session.final_message, result)

        self.assertTrue(
            any(
                "calculate_civil_quantity" in entry
                for entry in session.logs
            )
        )

    async def test_final_response_without_tool_calls(self):
        session = FakeSession()
        agent = serve.Agent(session)

        final_reply = serve.Reply()
        final_reply.text = "Task completed."
        final_reply.finish = "stop"

        agent.complete = AsyncMock(return_value=final_reply)

        result = await agent.run()

        self.assertEqual(result, "Task completed.")
        self.assertEqual(agent.complete.await_count, 1)
        self.assertEqual(session.final_message, "Task completed.")



    async def test_mechanical_tool_execution_and_final_response(self):
        session = FakeSession()
        session.instruction = (
            "Perform a mechanical calculation using Newton's second law: "
            "a 10 kg mass accelerates at 2 m/s^2."
        )
        agent = serve.Agent(session)

        tool_reply = make_tool_reply(
            "calculate_mechanical_quantity",
            {
                "method": "newtons_second_law",
                "parameters": {
                    "mass_kg": 10.0,
                    "acceleration_m_s2": 2.0,
                },
            },
            "call_mechanical_1",
        )

        final_reply = serve.Reply()
        final_reply.text = (
            "The calculated force is 20 N. "
            "The result passed independent verification."
        )
        final_reply.finish = "stop"

        completion_count = 0

        async def simulated_complete(**kwargs):
            nonlocal completion_count
            completion_count += 1
            if completion_count == 1:
                return tool_reply
            return final_reply

        agent.complete = AsyncMock(side_effect=simulated_complete)

        result = await agent.run()

        self.assertEqual(completion_count, 2)
        self.assertEqual(
            result,
            "The calculated force is 20 N. "
            "The result passed independent verification.",
        )

        tool_messages = [
            message
            for message in agent.messages
            if message["role"] == "tool"
        ]
        self.assertEqual(len(tool_messages), 1)
        self.assertEqual(
            tool_messages[0]["tool_call_id"],
            "call_mechanical_1",
        )

        tool_result = json.loads(tool_messages[0]["content"])
        self.assertEqual(tool_result["status"], "PASS")
        self.assertTrue(tool_result["verification"]["passed"])
        self.assertAlmostEqual(
            tool_result["result"]["quantities"]["force_n"],
            20.0,
        )

    async def test_electrical_tool_execution_and_final_response(self):
        session = FakeSession()
        session.instruction = (
            "Calculate the current and power in a 12 volt DC circuit "
            "with a 4 ohm resistive load."
        )
        agent = serve.Agent(session)

        tool_reply = make_tool_reply(
            "calculate_electrical_quantity",
            {
                "method": "dc_resistive_circuit",
                "parameters": {
                    "voltage_v": 12.0,
                    "resistance_ohm": 4.0,
                },
            },
            "call_electrical_1",
        )

        final_reply = serve.Reply()
        final_reply.text = (
            "The DC circuit current is 3 A and its power is 36 W. "
            "The calculation passed independent verification."
        )
        final_reply.finish = "stop"

        completion_count = 0
        messages_seen_by_final_call = None

        async def simulated_complete(**kwargs):
            nonlocal completion_count, messages_seen_by_final_call
            completion_count += 1

            if completion_count == 1:
                return tool_reply

            messages_seen_by_final_call = [
                dict(message) for message in agent.messages
            ]
            return final_reply

        agent.complete = AsyncMock(side_effect=simulated_complete)

        result = await agent.run()

        self.assertEqual(completion_count, 2)

        tool_messages = [
            message
            for message in agent.messages
            if message["role"] == "tool"
        ]
        self.assertEqual(len(tool_messages), 1)
        self.assertEqual(
            tool_messages[0]["tool_call_id"],
            "call_electrical_1",
        )

        tool_result = json.loads(tool_messages[0]["content"])
        self.assertEqual(tool_result["status"], "PASS")
        self.assertTrue(tool_result["verification"]["passed"])
        self.assertAlmostEqual(
            tool_result["result"]["quantities"]["current_a"],
            3.0,
        )
        self.assertAlmostEqual(
            tool_result["result"]["quantities"]["power_w"],
            36.0,
        )

        self.assertIsNotNone(messages_seen_by_final_call)
        final_call_tool_messages = [
            message
            for message in messages_seen_by_final_call
            if message["role"] == "tool"
        ]
        self.assertEqual(len(final_call_tool_messages), 1)
        self.assertEqual(
            final_call_tool_messages[0]["tool_call_id"],
            "call_electrical_1",
        )

        self.assertEqual(result, final_reply.text)
        self.assertEqual(session.final_message, result)


    async def test_fluid_tool_execution_and_final_response(self):
        session = FakeSession()
        session.instruction = (
            "Calculate hydrostatic pressure at one metre depth in water."
        )
        agent = serve.Agent(session)

        tool_reply = make_tool_reply(
            "calculate_fluid_quantity",
            {
                "method": "hydrostatic_pressure",
                "parameters": {
                    "density_kg_m3": 1000.0,
                    "depth_m": 1.0,
                },
            },
            "call_fluid_1",
        )

        final_reply = serve.Reply()
        final_reply.text = (
            "The bottom gauge pressure is 9806.65 Pa. "
            "The calculation passed independent verification."
        )
        final_reply.finish = "stop"

        completion_count = 0

        async def simulated_complete(**kwargs):
            nonlocal completion_count
            completion_count += 1
            if completion_count == 1:
                return tool_reply
            return final_reply

        agent.complete = AsyncMock(side_effect=simulated_complete)

        result = await agent.run()

        self.assertEqual(completion_count, 2)
        self.assertEqual(result, final_reply.text)

        tool_messages = [
            message
            for message in agent.messages
            if message["role"] == "tool"
        ]
        self.assertEqual(len(tool_messages), 1)
        self.assertEqual(
            tool_messages[0]["tool_call_id"],
            "call_fluid_1",
        )

        tool_result = json.loads(tool_messages[0]["content"])
        self.assertEqual(tool_result["status"], "PASS")
        self.assertTrue(tool_result["verification"]["passed"])
        self.assertAlmostEqual(
            tool_result["result"]["quantities"]["bottom_gauge_pressure_pa"],
            9806.65,
        )
        self.assertEqual(session.final_message, result)


    def test_materials_tool_schema_is_strict(self):
        definition = next(
            item["function"]
            for item in serve.TOOLS
            if item.get("function", {}).get("name")
            == "calculate_material_properties"
        )
        parameters = definition["parameters"]
        properties = parameters["properties"]["parameters"]

        expected = {
            "density_kg_m3",
            "youngs_modulus_pa",
            "poissons_ratio",
            "thermal_conductivity_w_m_k",
            "specific_heat_capacity_j_kg_k",
            "gravity_m_s2",
        }
        self.assertEqual(parameters["required"], ["parameters"])
        self.assertEqual(set(properties["required"]), expected)
        self.assertEqual(set(properties["properties"]), expected)
        self.assertIs(properties["additionalProperties"], False)
        self.assertEqual(
            properties["properties"]["poissons_ratio"]["exclusiveMinimum"],
            -1,
        )
        self.assertEqual(
            properties["properties"]["poissons_ratio"]["exclusiveMaximum"],
            0.5,
        )
        self.assertIn(
            "calculate_material_properties",
            serve.Agent.ENGINEERING_CALCULATION_TOOLS,
        )

    async def test_materials_tool_execution_and_final_response(self):
        session = FakeSession()
        session.instruction = (
            "Derive and independently verify the engineering properties "
            "from the supplied material data."
        )
        agent = serve.Agent(session)

        parameters = {
            "density_kg_m3": 7850.0,
            "youngs_modulus_pa": 200e9,
            "poissons_ratio": 0.3,
            "thermal_conductivity_w_m_k": 50.0,
            "specific_heat_capacity_j_kg_k": 500.0,
            "gravity_m_s2": 9.80665,
        }
        tool_reply = make_tool_reply(
            "calculate_material_properties",
            {"parameters": parameters},
            "call_materials_1",
        )

        final_reply = serve.Reply()
        final_reply.text = (
            "The material properties were derived and passed independent "
            "verification."
        )
        final_reply.finish = "stop"

        agent.complete = AsyncMock(side_effect=[tool_reply, final_reply])
        result = await agent.run()

        self.assertEqual(agent.complete.await_count, 2)
        tool_messages = [
            message
            for message in agent.messages
            if message["role"] == "tool"
        ]
        self.assertEqual(len(tool_messages), 1)
        self.assertEqual(
            tool_messages[0]["tool_call_id"],
            "call_materials_1",
        )

        report = json.loads(tool_messages[0]["content"])
        self.assertEqual(report["status"], "PASS")
        self.assertTrue(report["verification"]["passed"])
        self.assertAlmostEqual(
            report["result"]["quantities"]["shear_modulus_pa"],
            200e9 / 2.6,
        )
        self.assertEqual(session.final_message, result)
        self.assertEqual(result, final_reply.text)


    def test_truss_tool_schema_is_strict(self):
        definition = next(
            item["function"]
            for item in serve.TOOLS
            if item.get("function", {}).get("name") == "analyze_2d_truss"
        )
        parameters = definition["parameters"]["properties"]["parameters"]

        self.assertEqual(
            set(parameters["required"]),
            {"nodes", "members", "supports", "loads"},
        )
        self.assertIs(parameters["additionalProperties"], False)

        expected_fields = {
            "nodes": {"id", "x_m", "y_m"},
            "members": {
                "id", "start_node", "end_node",
                "elastic_modulus_pa", "area_m2",
            },
            "supports": {"node_id", "restrain_ux", "restrain_uy"},
            "loads": {"node_id", "fx_n", "fy_n"},
        }
        expected_limits = {
            "nodes": 30,
            "members": 60,
            "supports": 30,
            "loads": 60,
        }

        for collection, fields in expected_fields.items():
            schema = parameters["properties"][collection]
            self.assertEqual(schema["maxItems"], expected_limits[collection])
            item_schema = schema["items"]
            self.assertEqual(set(item_schema["properties"]), fields)
            self.assertEqual(set(item_schema["required"]), fields)
            self.assertIs(item_schema["additionalProperties"], False)

        self.assertIn(
            "analyze_2d_truss",
            serve.Agent.ENGINEERING_CALCULATION_TOOLS,
        )

    async def test_truss_tool_execution_and_final_response(self):
        session = FakeSession()
        session.instruction = "Analyse and independently verify this 2D truss."
        agent = serve.Agent(session)

        parameters = {
            "nodes": [
                {"id": "A", "x_m": 0.0, "y_m": 0.0},
                {"id": "B", "x_m": 4.0, "y_m": 0.0},
                {"id": "C", "x_m": 4.0, "y_m": 3.0},
            ],
            "members": [
                {
                    "id": "AB", "start_node": "A", "end_node": "B",
                    "elastic_modulus_pa": 200e9, "area_m2": 0.01,
                },
                {
                    "id": "BC", "start_node": "B", "end_node": "C",
                    "elastic_modulus_pa": 200e9, "area_m2": 0.01,
                },
                {
                    "id": "AC", "start_node": "A", "end_node": "C",
                    "elastic_modulus_pa": 200e9, "area_m2": 0.01,
                },
            ],
            "supports": [
                {"node_id": "A", "restrain_ux": True, "restrain_uy": True},
                {"node_id": "B", "restrain_ux": False, "restrain_uy": True},
            ],
            "loads": [
                {"node_id": "C", "fx_n": 500.0, "fy_n": -1000.0},
            ],
        }

        tool_reply = make_tool_reply(
            "analyze_2d_truss",
            {"parameters": parameters},
            "call_truss_1",
        )

        final_reply = serve.Reply()
        final_reply.text = (
            "The truss analysis passed independent verification."
        )
        final_reply.finish = "stop"

        agent.complete = AsyncMock(side_effect=[tool_reply, final_reply])
        result = await agent.run()

        self.assertEqual(agent.complete.await_count, 2)
        tool_messages = [
            message for message in agent.messages
            if message["role"] == "tool"
        ]
        self.assertEqual(len(tool_messages), 1)
        self.assertEqual(tool_messages[0]["tool_call_id"], "call_truss_1")

        report = json.loads(tool_messages[0]["content"])
        self.assertEqual(report["status"], "PASS")
        self.assertTrue(report["verification"]["passed"])
        self.assertIn("C", report["result"]["nodal_displacements"])
        self.assertIn("AC", report["result"]["member_forces"])
        self.assertEqual(session.final_message, result)
        self.assertEqual(result, final_reply.text)
        self.assertEqual(
            agent.guard_final_response(result),
            result,
        )


    async def test_unexpected_tool_exception_is_returned_to_model(self):
        session = FakeSession()
        agent = serve.Agent(session)

        tool_reply = make_tool_reply(
            "convert_engineering_units",
            {"value": 5, "from_unit": "m", "to_unit": "mm"},
            "call_unexpected_error",
        )

        final_reply = serve.Reply()
        final_reply.text = "The conversion tool failed; no result was verified."
        final_reply.finish = "stop"

        agent.convert_engineering_units = AsyncMock(
            side_effect=OSError("simulated tool failure")
        )
        agent.complete = AsyncMock(side_effect=[tool_reply, final_reply])

        result = await agent.run()

        self.assertEqual(agent.complete.await_count, 2)
        tool_messages = [
            message for message in agent.messages
            if message["role"] == "tool"
        ]
        self.assertEqual(len(tool_messages), 1)
        self.assertEqual(
            tool_messages[0]["tool_call_id"],
            "call_unexpected_error",
        )
        self.assertIn("OSError", tool_messages[0]["content"])
        self.assertIn("simulated tool failure", tool_messages[0]["content"])
        self.assertEqual(result, final_reply.text)


    async def test_malformed_tool_name_blocks_final_success_claim(self):
        session = FakeSession()
        session.instruction = "Calculate a civil concrete quantity."
        agent = serve.Agent(session)

        reply = serve.Reply()
        reply.add_call(type(
            "ToolCallDelta",
            (),
            {
                "index": 0,
                "id": "call_missing_name",
                "function": type(
                    "FunctionDelta",
                    (),
                    {
                        "name": None,
                        "arguments": json.dumps({
                            "operation": "concrete",
                        }),
                        "model_extra": {},
                    },
                )(),
                "model_extra": {},
            },
        )())
        reply.finish = "tool_calls"

        final_reply = serve.Reply()
        final_reply.text = (
            "The civil calculation passed verification."
        )
        final_reply.finish = "stop"

        agent.complete = AsyncMock(
            side_effect=[reply, final_reply]
        )

        result = await agent.run()

        self.assertIn("ENGINEERING VERIFICATION GUARD", result)
        self.assertIn("ERROR", result)
        self.assertNotIn(
            "The civil calculation passed verification.",
            result,
        )
        self.assertTrue(
            any(
                name == "<missing-tool-name>"
                and outcome["status"] == "ERROR"
                for (name, _), outcome in agent.engineering_outcomes.items()
            )
        )


    async def test_failed_engineering_outcome_blocks_success_claim(self):
        session = FakeSession()
        session.instruction = "Calculate a civil concrete quantity."
        agent = serve.Agent(session)

        args = {"operation": "concrete"}
        tool_reply = make_tool_reply(
            "calculate_civil_quantity", args, "call_civil_failed"
        )
        final_reply = serve.Reply()
        final_reply.text = (
            "The calculation passed independent verification."
        )
        final_reply.finish = "stop"

        agent.calculate_civil_quantity = AsyncMock(return_value=json.dumps({
            "status": "FAILED",
            "verification": {"passed": False},
            "error": "Independent verification failed.",
        }))
        agent.complete = AsyncMock(side_effect=[tool_reply, final_reply])

        result = await agent.run()

        self.assertNotIn("passed independent verification", result.lower())
        self.assertIn("FAILED", result)
        self.assertEqual(agent.complete.await_count, 2)

    async def test_successful_retry_supersedes_failed_same_calculation(self):
        session = FakeSession()
        session.instruction = "Calculate a civil concrete quantity."
        agent = serve.Agent(session)

        args = {"operation": "concrete"}
        failed_reply = make_tool_reply(
            "calculate_civil_quantity", args, "call_civil_failed"
        )
        retry_reply = make_tool_reply(
            "calculate_civil_quantity", args, "call_civil_retry"
        )
        final_reply = serve.Reply()
        final_reply.text = (
            "The calculation passed independent verification."
        )
        final_reply.finish = "stop"

        agent.calculate_civil_quantity = AsyncMock(side_effect=[
            json.dumps({
                "status": "FAILED",
                "verification": {"passed": False},
                "error": "Initial verification failed.",
            }),
            json.dumps({
                "status": "PASS",
                "verification": {"passed": True},
                "result": {"quantity": 2.5},
            }),
        ])
        agent.complete = AsyncMock(
            side_effect=[failed_reply, retry_reply, final_reply]
        )

        result = await agent.run()

        self.assertEqual(result, final_reply.text)
        self.assertEqual(agent.calculate_civil_quantity.await_count, 2)
        self.assertEqual(agent.complete.await_count, 3)

    async def test_successful_different_calculation_does_not_clear_failure(self):
        session = FakeSession()
        session.instruction = "Calculate two civil quantities."
        agent = serve.Agent(session)

        failed_args = {"operation": "concrete"}
        successful_args = {"operation": "steel"}
        failed_reply = make_tool_reply(
            "calculate_civil_quantity", failed_args, "call_civil_failed"
        )
        successful_reply = make_tool_reply(
            "calculate_civil_quantity", successful_args, "call_civil_success"
        )
        final_reply = serve.Reply()
        final_reply.text = "Both calculations passed independent verification."
        final_reply.finish = "stop"

        agent.calculate_civil_quantity = AsyncMock(side_effect=[
            json.dumps({
                "status": "FAILED",
                "verification": {"passed": False},
                "error": "Concrete verification failed.",
            }),
            json.dumps({
                "status": "PASS",
                "verification": {"passed": True},
                "result": {"quantity": 12.0},
            }),
        ])
        agent.complete = AsyncMock(
            side_effect=[failed_reply, successful_reply, final_reply]
        )

        result = await agent.run()

        self.assertNotIn("both calculations passed", result.lower())
        self.assertIn("FAILED", result)
        self.assertEqual(agent.calculate_civil_quantity.await_count, 2)
        self.assertEqual(agent.complete.await_count, 3)


    async def test_malformed_engineering_arguments_block_final_response(self):
        session = FakeSession()
        session.instruction = "Calculate a civil concrete quantity."
        agent = serve.Agent(session)

        reply = serve.Reply()
        reply.add_call(type(
            "ToolCallDelta",
            (),
            {
                "index": 0,
                "id": "call_invalid_civil_args",
                "function": type(
                    "FunctionDelta",
                    (),
                    {
                        "name": "calculate_civil_quantity",
                        "arguments": '{"operation":',
                        "model_extra": {},
                    },
                )(),
                "model_extra": {},
            },
        )())
        reply.finish = "tool_calls"

        final_reply = serve.Reply()
        final_reply.text = "The civil calculation is complete."
        final_reply.finish = "stop"
        agent.complete = AsyncMock(side_effect=[reply, final_reply])

        result = await agent.run()

        self.assertIn("ENGINEERING VERIFICATION GUARD", result)
        self.assertIn("ERROR", result)
        self.assertIn("<invalid-arguments>", result)

    async def test_pass_without_verification_blocks_final_response(self):
        session = FakeSession()
        session.instruction = "Calculate a civil concrete quantity."
        agent = serve.Agent(session)

        tool_reply = make_tool_reply(
            "calculate_civil_quantity",
            {"operation": "concrete"},
            "call_pass_without_verification",
        )
        final_reply = serve.Reply()
        final_reply.text = "The calculation is complete."
        final_reply.finish = "stop"

        agent.calculate_civil_quantity = AsyncMock(return_value=json.dumps({
            "status": "PASS",
            "result": {"quantity": 2.5},
        }))
        agent.complete = AsyncMock(side_effect=[tool_reply, final_reply])

        result = await agent.run()

        self.assertIn("ENGINEERING VERIFICATION GUARD", result)
        self.assertIn("ERROR", result)
        self.assertIn("lacked an explicit successful verification", result)

    async def test_non_boolean_verification_pass_blocks_final_response(self):
        session = FakeSession()
        session.instruction = "Calculate a civil concrete quantity."
        agent = serve.Agent(session)

        tool_reply = make_tool_reply(
            "calculate_civil_quantity",
            {"operation": "concrete"},
            "call_non_boolean_verification",
        )
        final_reply = serve.Reply()
        final_reply.text = "The calculation is complete."
        final_reply.finish = "stop"

        agent.calculate_civil_quantity = AsyncMock(return_value=json.dumps({
            "status": "PASS",
            "verification": {"passed": 1},
            "result": {"quantity": 2.5},
        }))
        agent.complete = AsyncMock(side_effect=[tool_reply, final_reply])

        result = await agent.run()

        self.assertIn("ENGINEERING VERIFICATION GUARD", result)
        self.assertIn("ERROR", result)
        self.assertIn("lacked an explicit successful verification", result)

    async def test_malformed_engineering_report_blocks_final_response(self):
        session = FakeSession()
        session.instruction = "Calculate a civil concrete quantity."
        agent = serve.Agent(session)

        tool_reply = make_tool_reply(
            "calculate_civil_quantity",
            {"operation": "concrete"},
            "call_malformed_civil_report",
        )
        final_reply = serve.Reply()
        final_reply.text = "The calculation is complete."
        final_reply.finish = "stop"

        agent.calculate_civil_quantity = AsyncMock(
            return_value='{"status":"PASS","verification":'
        )
        agent.complete = AsyncMock(side_effect=[tool_reply, final_reply])

        result = await agent.run()

        self.assertIn("ENGINEERING VERIFICATION GUARD", result)
        self.assertIn("ERROR", result)
        self.assertIn("malformed or clipped JSON", result)


    async def test_rejected_engineering_outcome_blocks_final_response(self):
        session = FakeSession()
        agent = serve.Agent(session)

        agent.record_engineering_outcome(
            "calculate_civil_quantity",
            {"operation": "concrete"},
            json.dumps({
                "status": "REJECTED",
                "error": "Unsafe input rejected.",
            }),
        )

        result = agent.guard_final_response("The task is complete.")

        self.assertIn("ENGINEERING VERIFICATION GUARD", result)
        self.assertIn("REJECTED", result)
        self.assertIn("Unsafe input rejected.", result)

    async def test_engineering_tool_error_blocks_final_response(self):
        session = FakeSession()
        agent = serve.Agent(session)

        agent.record_engineering_outcome(
            "calculate_civil_quantity",
            {"operation": "concrete"},
            "error: unexpected OSError: simulated failure",
        )

        result = agent.guard_final_response("The task is complete.")

        self.assertIn("ENGINEERING VERIFICATION GUARD", result)
        self.assertIn("ERROR", result)
        self.assertIn("OSError", result)

    async def test_unknown_engineering_status_blocks_final_response(self):
        session = FakeSession()
        agent = serve.Agent(session)

        agent.record_engineering_outcome(
            "calculate_civil_quantity",
            {"operation": "concrete"},
            json.dumps({"status": "COMPLETED"}),
        )

        result = agent.guard_final_response("The task is complete.")

        self.assertIn("ENGINEERING VERIFICATION GUARD", result)
        self.assertIn("ERROR", result)
        self.assertIn("Unknown or missing", result)

    async def test_non_engineering_tool_does_not_create_engineering_failure(self):
        session = FakeSession()
        agent = serve.Agent(session)

        agent.record_engineering_outcome(
            "convert_engineering_units",
            {"value": 5, "from_unit": "m", "to_unit": "mm"},
            "error: simulated conversion failure",
        )

        self.assertEqual(agent.engineering_outcomes, {})
        self.assertEqual(
            agent.guard_final_response("Conversion failed."),
            "Conversion failed.",
        )


    async def test_successful_retry_with_reordered_arguments_supersedes_failure(self):
        agent = serve.Agent(FakeSession())

        agent.record_engineering_outcome(
            "calculate_civil_quantity",
            {"operation": "concrete", "quantity": 2},
            json.dumps({
                "status": "FAILED",
                "verification": {"passed": False},
                "error": "Initial verification failed.",
            }),
        )

        agent.record_engineering_outcome(
            "calculate_civil_quantity",
            {"quantity": 2, "operation": "concrete"},
            json.dumps({
                "status": "PASS",
                "verification": {"passed": True},
            }),
        )

        self.assertEqual(len(agent.engineering_outcomes), 1)
        self.assertEqual(
            next(iter(agent.engineering_outcomes.values()))["status"],
            "PASS",
        )
        self.assertEqual(
            agent.guard_final_response("The calculation is complete."),
            "The calculation is complete.",
        )

    async def test_successful_different_engineering_tool_preserves_failure(self):
        agent = serve.Agent(FakeSession())
        args = {"operation": "concrete"}

        agent.record_engineering_outcome(
            "calculate_civil_quantity",
            args,
            json.dumps({
                "status": "FAILED",
                "verification": {"passed": False},
                "error": "Civil verification failed.",
            }),
        )

        agent.record_engineering_outcome(
            "calculate_mechanical_quantity",
            args,
            json.dumps({
                "status": "PASS",
                "verification": {"passed": True},
            }),
        )

        self.assertEqual(len(agent.engineering_outcomes), 2)

        result = agent.guard_final_response("All calculations passed.")

        self.assertIn("ENGINEERING VERIFICATION GUARD", result)
        self.assertIn("Civil verification failed.", result)
        self.assertIn("FAILED", result)


    async def test_failed_outcome_survives_conversation_compaction(self):
        session = FakeSession()
        agent = serve.Agent(session)

        args = {"operation": "concrete"}
        agent.record_engineering_outcome(
            "calculate_civil_quantity",
            args,
            json.dumps({
                "status": "FAILED",
                "verification": {"passed": False},
                "error": "Independent verification failed.",
            }),
        )

        original_outcomes = dict(agent.engineering_outcomes)

        # Thirteen old, already-read tool results trigger the real truncation
        # path. The twelve newer results remain unread and must be preserved.
        agent.messages = [
            {"role": "system", "content": "System prompt"},
            {"role": "user", "content": "Engineering task"},
        ]
        agent.messages.extend(
            {"role": "tool", "content": "old result " + "x" * 700}
            for _ in range(13)
        )
        agent.messages.append({
            "role": "assistant",
            "content": "I have reviewed the earlier tool results.",
        })
        agent.messages.extend(
            {"role": "tool", "content": "recent result"}
            for _ in range(12)
        )

        compacted = await agent.compact()

        self.assertTrue(compacted)
        self.assertEqual(agent.engineering_outcomes, original_outcomes)

        tool_results = [
            message for message in agent.messages
            if message["role"] == "tool"
        ]
        self.assertEqual(len(tool_results), 25)
        self.assertTrue(all(
            "[... removed to save context" in message["content"]
            for message in tool_results[:13]
        ))
        self.assertTrue(all(
            message["content"] == "recent result"
            for message in tool_results[-12:]
        ))

        result = agent.guard_final_response(
            "The calculation is complete and verified."
        )

        self.assertIn("ENGINEERING VERIFICATION GUARD", result)
        self.assertIn("FAILED", result)
        self.assertIn("Independent verification failed.", result)

    async def test_finish_path_cannot_hide_failed_engineering_outcome(self):
        session = FakeSession()
        session.instruction = "Calculate a civil concrete quantity."
        agent = serve.Agent(session)

        args = {"operation": "concrete"}
        tool_reply = make_tool_reply(
            "calculate_civil_quantity", args, "call_civil_finish"
        )
        final_reply = serve.Reply()
        final_reply.text = (
            "The calculation passed independent verification."
        )
        final_reply.finish = "stop"

        agent.calculate_civil_quantity = AsyncMock(return_value=json.dumps({
            "status": "FAILED",
            "verification": {"passed": False},
            "error": "Independent verification failed.",
        }))
        agent.complete = AsyncMock(side_effect=[tool_reply, final_reply])

        session.time_left = lambda: 100
        time_values = iter([100, 100, 100, 0, 0])
        session.time_left = lambda: next(time_values)

        result = await agent.run()

        self.assertNotIn("passed independent verification", result.lower())
        self.assertIn("FAILED", result)
        self.assertEqual(agent.complete.await_count, 2)


if __name__ == "__main__":
    unittest.main()
