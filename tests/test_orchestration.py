"""Tests for model tool-call parsing and orchestration."""

import json
import unittest
from types import SimpleNamespace

import serve


def make_delta(index=None, call_id=None, name=None, arguments=None):
    """Build a simulated streamed tool-call delta."""
    function = SimpleNamespace(
        name=name,
        arguments=arguments,
        model_extra={},
    )
    return SimpleNamespace(
        index=index,
        id=call_id,
        function=function,
        model_extra={},
    )


class ToolArgumentParsingTests(unittest.TestCase):

    def test_valid_json_arguments(self):
        call = {"arguments": '{"value": 10, "unit": "m"}'}

        result = serve.parse_arguments(call)

        self.assertEqual(result, {"value": 10, "unit": "m"})
        self.assertEqual(json.loads(call["arguments"]), result)

    def test_empty_arguments_become_empty_object(self):
        call = {"arguments": ""}

        result = serve.parse_arguments(call)

        self.assertEqual(result, {})
        self.assertEqual(call["arguments"], "{}")

    def test_malformed_json_returns_error(self):
        call = {"arguments": '{"value": 10'}

        result = serve.parse_arguments(call)

        self.assertIsInstance(result, str)
        self.assertTrue(result.startswith("error:"))
        self.assertEqual(call["arguments"], "{}")

    def test_non_object_json_rejected(self):
        call = {"arguments": '[1, 2, 3]'}

        result = serve.parse_arguments(call)

        self.assertIsInstance(result, str)
        self.assertEqual(call["arguments"], "{}")

    def test_non_string_arguments_rejected(self):
        call = {"arguments": 5}

        result = serve.parse_arguments(call)

        self.assertIsInstance(result, str)
        self.assertTrue(result.startswith("error:"))
        self.assertEqual(call["arguments"], "{}")

    def test_missing_arguments_field_rejected(self):
        call = {}

        result = serve.parse_arguments(call)

        self.assertIsInstance(result, str)
        self.assertTrue(result.startswith("error:"))
        self.assertEqual(call["arguments"], "{}")

    def test_non_standard_nan_rejected(self):
        call = {"arguments": '{"value": NaN}'}

        result = serve.parse_arguments(call)

        self.assertIsInstance(result, str)
        self.assertEqual(call["arguments"], "{}")


class ReplyAssemblyTests(unittest.TestCase):

    def test_single_tool_call(self):
        reply = serve.Reply()

        reply.add_call(
            make_delta(
                index=0,
                call_id="call_1",
                name="convert_engineering_units",
                arguments='{"value": 5}',
            )
        )

        self.assertEqual(len(reply.calls), 1)
        self.assertEqual(reply.calls[0]["id"], "call_1")
        self.assertEqual(
            reply.calls[0]["name"],
            "convert_engineering_units",
        )

    def test_fragmented_tool_name_is_reassembled(self):
        reply = serve.Reply()

        reply.add_call(
            make_delta(0, "call_1", "calculate_civil_", '{"operation":')
        )
        reply.add_call(
            make_delta(0, "call_1", "quantity", '"concrete"}')
        )

        self.assertEqual(len(reply.calls), 1)
        self.assertEqual(
            reply.calls[0]["name"],
            "calculate_civil_quantity",
        )
        self.assertEqual(
            json.loads(reply.calls[0]["arguments"]),
            {"operation": "concrete"},
        )

    def test_cumulative_tool_name_updates_are_not_duplicated(self):
        reply = serve.Reply()

        reply.add_call(
            make_delta(0, "call_1", "calculate_civil_", '{"operation":')
        )
        reply.add_call(
            make_delta(
                0,
                "call_1",
                "calculate_civil_quantity",
                '"concrete"}',
            )
        )

        self.assertEqual(len(reply.calls), 1)
        self.assertEqual(
            reply.calls[0]["name"],
            "calculate_civil_quantity",
        )

    def test_indexed_tool_name_fragments_survive_complete_arguments(self):
        reply = serve.Reply()

        reply.add_call(
            make_delta(
                0,
                None,
                "calculate_civil_",
                '{"operation": "concrete"}',
            )
        )
        reply.add_call(
            make_delta(0, None, "quantity", "")
        )

        self.assertEqual(len(reply.calls), 1)
        self.assertEqual(
            reply.calls[0]["name"],
            "calculate_civil_quantity",
        )
        self.assertEqual(
            json.loads(reply.calls[0]["arguments"]),
            {"operation": "concrete"},
        )

    def test_fragmented_tool_name_without_index_or_id(self):
        reply = serve.Reply()

        reply.add_call(
            make_delta(None, None, "calculate_civil_", '{"operation":')
        )
        reply.add_call(
            make_delta(None, None, "quantity", '"concrete"}')
        )

        self.assertEqual(len(reply.calls), 1)
        self.assertEqual(
            reply.calls[0]["name"],
            "calculate_civil_quantity",
        )
        self.assertEqual(
            json.loads(reply.calls[0]["arguments"]),
            {"operation": "concrete"},
        )

    def test_distinct_calls_without_index_or_id_remain_separate(self):
        reply = serve.Reply()

        reply.add_call(
            make_delta(None, None, "tool_one", '{"value": 1}')
        )
        reply.add_call(
            make_delta(None, None, "tool_two", '{"value": 2}')
        )

        self.assertEqual(len(reply.calls), 2)
        self.assertEqual(reply.calls[0]["name"], "tool_one")
        self.assertEqual(reply.calls[1]["name"], "tool_two")
        self.assertEqual(
            json.loads(reply.calls[1]["arguments"]),
            {"value": 2},
        )

    def test_fragmented_arguments_are_reassembled(self):
        reply = serve.Reply()

        reply.add_call(
            make_delta(0, "call_1", "convert_engineering_units", '{"value":')
        )
        reply.add_call(
            make_delta(0, "call_1", None, " 25,")
        )
        reply.add_call(
            make_delta(0, "call_1", None, ' "from_unit": "m"}')
        )

        self.assertEqual(len(reply.calls), 1)

        arguments = json.loads(reply.calls[0]["arguments"])
        self.assertEqual(arguments["value"], 25)
        self.assertEqual(arguments["from_unit"], "m")

    def test_multiple_tool_calls_are_kept_separate(self):
        reply = serve.Reply()

        reply.add_call(
            make_delta(0, "call_1", "convert_engineering_units", '{"value": 2}')
        )
        reply.add_call(
            make_delta(1, "call_2", "analyze_simply_supported_beam", '{"span_m": 5}')
        )

        self.assertEqual(len(reply.calls), 2)
        self.assertEqual(reply.calls[0]["id"], "call_1")
        self.assertEqual(reply.calls[1]["id"], "call_2")

    def test_tool_calls_without_stream_indexes(self):
        reply = serve.Reply()

        reply.add_call(
            make_delta(None, "call_1", "tool_one", '{"x": 1}')
        )
        reply.add_call(
            make_delta(None, "call_2", "tool_two", '{"y": 2}')
        )

        self.assertEqual(len(reply.calls), 2)
        self.assertEqual(reply.calls[0]["name"], "tool_one")
        self.assertEqual(reply.calls[1]["name"], "tool_two")

    def test_assistant_message_serialization(self):
        reply = serve.Reply()
        reply.text = "Running engineering calculations."

        reply.add_call(
            make_delta(
                0,
                "call_1",
                "convert_engineering_units",
                '{"value": 1000}',
            )
        )

        message = reply.message()

        self.assertEqual(message["role"], "assistant")
        self.assertEqual(
            message["content"],
            "Running engineering calculations.",
        )
        self.assertEqual(len(message["tool_calls"]), 1)
        self.assertEqual(
            message["tool_calls"][0]["function"]["name"],
            "convert_engineering_units",
        )
        self.assertEqual(
            json.loads(message["tool_calls"][0]["function"]["arguments"]),
            {"value": 1000},
        )

    def test_tool_call_message_without_text(self):
        reply = serve.Reply()

        reply.add_call(
            make_delta(0, "call_1", "tool_one", '{"x": 1}')
        )

        message = reply.message()

        self.assertIsNone(message["content"])
        self.assertEqual(len(message["tool_calls"]), 1)


if __name__ == "__main__":
    unittest.main()
