"""Tests for engineering input validation."""

import unittest

from agent.engineering.validation import (
    ParameterSpec,
    validate_parameters,
)


class EngineeringValidationTests(unittest.TestCase):

    def setUp(self):
        self.specs = (
            ParameterSpec(
                name="beam_length",
                numeric=True,
                minimum=0.001,
                maximum=100,
                unit="m",
            ),
            ParameterSpec(
                name="applied_load",
                numeric=True,
                minimum=0,
                unit="kN",
            ),
            ParameterSpec(
                name="material",
                allowed_values=("steel", "concrete"),
            ),
        )

    def test_valid_inputs(self):
        result = validate_parameters({
            "beam_length": 6.0,
            "applied_load": 25.0,
            "material": "steel",
        }, self.specs)

        self.assertTrue(result.valid)

    def test_missing_parameter(self):
        result = validate_parameters({
            "beam_length": 6.0,
            "material": "steel",
        }, self.specs)

        self.assertFalse(result.valid)
        self.assertIn("missing", [i.code for i in result.issues])

    def test_negative_length(self):
        result = validate_parameters({
            "beam_length": -2,
            "applied_load": 25,
            "material": "steel",
        }, self.specs)

        self.assertFalse(result.valid)
        self.assertIn("below_minimum", [i.code for i in result.issues])

    def test_value_above_maximum(self):
        result = validate_parameters({
            "beam_length": 120,
            "applied_load": 25,
            "material": "steel",
        }, self.specs)

        self.assertIn("above_maximum", [i.code for i in result.issues])

    def test_non_numeric_input(self):
        result = validate_parameters({
            "beam_length": "six",
            "applied_load": 25,
            "material": "steel",
        }, self.specs)

        self.assertIn("not_numeric", [i.code for i in result.issues])

    def test_boolean_rejected_as_number(self):
        result = validate_parameters({
            "beam_length": True,
            "applied_load": 25,
            "material": "steel",
        }, self.specs)

        self.assertIn("not_numeric", [i.code for i in result.issues])

    def test_infinite_value_rejected(self):
        result = validate_parameters({
            "beam_length": float("inf"),
            "applied_load": 25,
            "material": "steel",
        }, self.specs)

        self.assertIn("not_finite", [i.code for i in result.issues])

    def test_extremely_large_integer_rejected(self):
        result = validate_parameters({
            "beam_length": 10**10000,
            "applied_load": 25,
            "material": "steel",
        }, self.specs)

        self.assertFalse(result.valid)
        self.assertIn("not_finite", [i.code for i in result.issues])

    def test_invalid_material(self):
        result = validate_parameters({
            "beam_length": 6,
            "applied_load": 25,
            "material": "wood",
        }, self.specs)

        self.assertIn("invalid_choice", [i.code for i in result.issues])

    def test_unknown_parameter(self):
        result = validate_parameters({
            "beam_length": 6,
            "applied_load": 25,
            "material": "steel",
            "temperature": 25,
        }, self.specs, reject_unknown=True)

        self.assertIn(
            "unknown_parameter",
            [i.code for i in result.issues],
        )

    def test_optional_parameter(self):
        specs = (
            ParameterSpec(name="optional_load", required=False, numeric=True),
        )

        result = validate_parameters({}, specs)
        self.assertTrue(result.valid)

    def test_invalid_specification_bounds(self):
        specs = (
            ParameterSpec(name="length", numeric=True, minimum=10, maximum=1),
        )

        with self.assertRaises(ValueError):
            validate_parameters({"length": 5}, specs)

    def test_invalid_unit_specification(self):
        specs = (
            ParameterSpec(name="length", numeric=True, unit="unknown"),
        )

        with self.assertRaises(ValueError):
            validate_parameters({"length": 5}, specs)


if __name__ == "__main__":
    unittest.main()
