"""End-to-end tests for the PLE-AgentX model-to-tool execution loop."""

import json
import unittest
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

        tool_reply = make_tool_reply(
            "calculate_civil_quantity",
            {
                "method": "rectangular_prism",
                "parameters": {
                    "length_m": 5.0,
                    "width_m": 0.3,
                    "depth_m": 0.2,
                },
            },
            "call_civil_quantity_1",
        )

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


if __name__ == "__main__":
    unittest.main()
