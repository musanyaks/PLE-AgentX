"""Independent verification of electrical calculation results."""

from dataclasses import dataclass
import math
from typing import Any

from agent.engineering.electrical import ElectricalResult
from agent.engineering.validation import (
    MAX_VERIFICATION_TOLERANCE,
    is_finite_number,
)


@dataclass(frozen=True)
class ElectricalVerificationCheck:
    name: str
    passed: bool
    actual: float | str | None
    expected: float | str | None
    residual: float | None


@dataclass(frozen=True)
class ElectricalVerificationReport:
    passed: bool
    checks: tuple[ElectricalVerificationCheck, ...]

    @property
    def failed_checks(self) -> tuple[str, ...]:
        return tuple(
            check.name for check in self.checks if not check.passed
        )


def _numeric_check(
    name: str,
    actual: Any,
    expected: float,
    tolerance: float,
) -> ElectricalVerificationCheck:
    if not is_finite_number(actual):
        return ElectricalVerificationCheck(
            name, False, None, expected, None
        )

    raw_residual = abs(actual - expected)
    residual = raw_residual if math.isfinite(raw_residual) else None

    passed = math.isclose(
        actual,
        expected,
        rel_tol=tolerance,
        abs_tol=0.0,
    )

    return ElectricalVerificationCheck(
        name, passed, actual, expected, residual
    )


def _text_check(
    name: str,
    actual: Any,
    expected: str,
) -> ElectricalVerificationCheck:
    passed = actual == expected

    return ElectricalVerificationCheck(
        name,
        passed,
        actual if isinstance(actual, str) else None,
        expected,
        None,
    )


def _key_names_check(
    name: str,
    actual_mapping: dict,
    expected_keys: set[str],
) -> ElectricalVerificationCheck:
    """Compare mapping keys without sorting malformed mixed-type keys."""
    keys = tuple(actual_mapping.keys())
    all_strings = all(isinstance(key, str) for key in keys)

    actual = ",".join(sorted(keys)) if all_strings else None
    expected = ",".join(sorted(expected_keys))

    return ElectricalVerificationCheck(
        name=name,
        passed=all_strings and set(keys) == expected_keys,
        actual=actual,
        expected=expected,
        residual=None,
    )


def verify_electrical_calculation(
    method: str,
    parameters: dict[str, Any],
    result: ElectricalResult,
    tolerance: float = 1e-8,
) -> ElectricalVerificationReport:
    """Independently recalculate and verify an electrical result."""

    if not isinstance(method, str):
        raise TypeError("method must be a string.")

    if not isinstance(parameters, dict):
        raise TypeError("parameters must be a dictionary.")

    if not isinstance(result, ElectricalResult):
        raise TypeError("result must be an ElectricalResult.")

    if (
        isinstance(tolerance, bool)
        or not is_finite_number(tolerance)
        or tolerance <= 0
        or tolerance > MAX_VERIFICATION_TOLERANCE
    ):
        raise ValueError(
            "Tolerance must be positive and no greater than 0.01."
        )

    specifications = {
        "dc_resistive_circuit": {
            "parameters": {"voltage_v", "resistance_ohm"},
            "units": {
                "voltage_v": "V",
                "resistance_ohm": "ohm",
                "current_a": "A",
                "power_w": "W",
            },
        },
        "single_phase_ac_power": {
            "parameters": {
                "voltage_v",
                "current_a",
                "power_factor",
            },
            "units": {
                "voltage_v": "V",
                "current_a": "A",
                "power_factor": "dimensionless",
                "apparent_power_va": "VA",
                "real_power_w": "W",
                "reactive_power_var": "var",
            },
        },
        "balanced_three_phase_ac_power": {
            "parameters": {
                "line_voltage_v",
                "line_current_a",
                "power_factor",
            },
            "units": {
                "line_voltage_v": "V",
                "line_current_a": "A",
                "power_factor": "dimensionless",
                "apparent_power_va": "VA",
                "real_power_w": "W",
                "reactive_power_var": "var",
            },
        },
    }

    if method not in specifications:
        raise ValueError(f"Unsupported electrical method: {method}")

    specification = specifications[method]
    expected_parameters = specification["parameters"]
    expected_units = specification["units"]

    if set(parameters) != expected_parameters:
        raise ValueError(
            f"Unexpected or missing parameters for method '{method}'."
        )

    for name, value in parameters.items():
        if not is_finite_number(value):
            raise ValueError(
                f"Parameter '{name}' must be finite and numeric."
            )

    if method == "dc_resistive_circuit":
        voltage = parameters["voltage_v"]
        resistance = parameters["resistance_ohm"]

        if voltage <= 0 or resistance <= 0:
            raise ValueError("Voltage and resistance must be positive.")

        current = voltage / resistance
        expected_quantities = {
            "voltage_v": float(voltage),
            "resistance_ohm": float(resistance),
            "current_a": current,
            "power_w": voltage * current,
        }

    elif method == "single_phase_ac_power":
        voltage = parameters["voltage_v"]
        current = parameters["current_a"]
        power_factor = parameters["power_factor"]

        if voltage <= 0 or current <= 0:
            raise ValueError("Voltage and current must be positive.")

        if not 0 <= power_factor <= 1:
            raise ValueError("Power factor must be between 0 and 1.")

        apparent = voltage * current
        expected_quantities = {
            "voltage_v": float(voltage),
            "current_a": float(current),
            "power_factor": float(power_factor),
            "apparent_power_va": apparent,
            "real_power_w": apparent * power_factor,
            "reactive_power_var": (
                apparent * math.sqrt(1.0 - power_factor * power_factor)
            ),
        }

    else:
        voltage = parameters["line_voltage_v"]
        current = parameters["line_current_a"]
        power_factor = parameters["power_factor"]

        if voltage <= 0 or current <= 0:
            raise ValueError(
                "Line voltage and line current must be positive."
            )

        if not 0 <= power_factor <= 1:
            raise ValueError("Power factor must be between 0 and 1.")

        apparent = math.sqrt(3.0) * voltage * current
        expected_quantities = {
            "line_voltage_v": float(voltage),
            "line_current_a": float(current),
            "power_factor": float(power_factor),
            "apparent_power_va": apparent,
            "real_power_w": apparent * power_factor,
            "reactive_power_var": (
                apparent * math.sqrt(1.0 - power_factor * power_factor)
            ),
        }

    if not all(
        math.isfinite(value)
        for value in expected_quantities.values()
    ):
        raise ArithmeticError(
            "Independent verification produced non-finite values."
        )

    if not isinstance(result.quantities, dict):
        raise TypeError("Result quantities must be a dictionary.")

    if not isinstance(result.units, dict):
        raise TypeError("Result units must be a dictionary.")

    checks = [
        _text_check("method", result.method, method),
        _key_names_check(
            "quantity_names",
            result.quantities,
            set(expected_quantities),
        ),
        _key_names_check(
            "unit_names",
            result.units,
            set(expected_units),
        ),
    ]

    for name, expected in expected_quantities.items():
        checks.append(
            _numeric_check(
                f"quantity:{name}",
                result.quantities.get(name),
                expected,
                tolerance,
            )
        )

    for name, expected in expected_units.items():
        checks.append(
            _text_check(
                f"unit:{name}",
                result.units.get(name),
                expected,
            )
        )

    assumptions_valid = (
        isinstance(result.assumptions, tuple)
        and bool(result.assumptions)
        and all(isinstance(item, str) and item for item in result.assumptions)
    )

    checks.append(
        ElectricalVerificationCheck(
            "assumptions",
            assumptions_valid,
            "valid" if assumptions_valid else None,
            "non-empty tuple of strings",
            None,
        )
    )

    return ElectricalVerificationReport(
        passed=all(check.passed for check in checks),
        checks=tuple(checks),
    )
