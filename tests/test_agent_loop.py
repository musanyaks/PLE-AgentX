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


class AgentLoopTests(unittest.IsolatedAsyncioTestCase):

    async def test_model_tool_execution_and_final_response(self):
        session = FakeSession()
        agent = serve.Agent(session)

        # Simulate the model requesting a real engineering unit conversion.
        tool_reply = serve.Reply()
        tool_reply.add_call(
            type(
                "ToolCallDelta",
                (),
                {
                    "index": 0,
                    "id": "call_conversion_1",
                    "function": type(
                        "FunctionDelta",
                        (),
                        {
                            "name": "convert_engineering_units",
                            "arguments": json.dumps({
                                "value": 5,
                                "from_unit": "m",
                                "to_unit": "mm",
                            }),
                            "model_extra": {},
                        },
                    )(),
                    "model_extra": {},
                },
            )()
        )
        tool_reply.finish = "tool_calls"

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


if __name__ == "__main__":
    unittest.main()
