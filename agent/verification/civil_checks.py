"""Independent verification of civil engineering quantity results."""

from dataclasses import dataclass
import math
from typing import Any

from agent.engineering.civil_quantities import (
    DEFAULT_STEEL_DENSITY_KG_M3,
    QuantityResult,
)
from agent.engineering.validation import (
    MAX_VERIFICATION_TOLERANCE,
    is_finite_number,
)


@dataclass(frozen=True)
class CivilVerificationCheck:
    name: str
    passed: bool
    actual: float | str | None
    expected: float | str | None
    residual: float | None


@dataclass(frozen=True)
class CivilVerificationReport:
    passed: bool
    checks: tuple[CivilVerificationCheck, ...]

    @property
    def failed_checks(self) -> tuple[str, ...]:
        return tuple(check.name for check in self.checks if not check.passed)


def _check_numeric(
    name: str,
    actual: Any,
    expected: float,
    tolerance: float,
) -> CivilVerificationCheck:
    if not is_finite_number(actual):
        return CivilVerificationCheck(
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

    return CivilVerificationCheck(
        name, passed, actual, expected, residual
    )


def _check_text(
    name: str,
    actual: Any,
    expected: str,
) -> CivilVerificationCheck:
    passed = actual == expected
    return CivilVerificationCheck(
        name,
        passed,
        actual if isinstance(actual, str) else None,
        expected,
        None,
    )


def verify_civil_quantity(
    method: str,
    parameters: dict[str, Any],
    result: QuantityResult,
    tolerance: float = 1e-8,
) -> CivilVerificationReport:
    """Recalculate a civil quantity independently and compare its report."""

    if not isinstance(parameters, dict):
        raise TypeError("parameters must be a dictionary.")

    if not isinstance(result, QuantityResult):
        raise TypeError("result must be a QuantityResult.")

    if (
        isinstance(tolerance, bool)
        or not is_finite_number(tolerance)
        or tolerance <= 0
        or tolerance > MAX_VERIFICATION_TOLERANCE
    ):
        raise ValueError(
            "Tolerance must be positive and no greater than 0.01."
        )

    if not isinstance(method, str):
        raise TypeError("method must be a string.")

    specifications = {
        "rectangular_prism": (
            {"length_m", "width_m", "depth_m"},
            "m3",
        ),
        "right_circular_cylinder": (
            {"diameter_m", "height_m"},
            "m3",
        ),
        "rectangular_excavation": (
            {"length_m", "width_m", "depth_m"},
            "m3",
        ),
        "rectangular_beam_soffit_and_two_sides": (
            {"length_m", "width_m", "depth_m"},
            "m2",
        ),
        "circular_bar_theoretical_mass": (
            {"diameter_m", "length_m"},
            "kg",
        ),
    }

    if method not in specifications:
        raise ValueError(f"Unsupported civil quantity method: {method}")

    required, expected_unit = specifications[method]
    allowed = set(required)

    if method == "circular_bar_theoretical_mass":
        allowed.add("steel_density_kg_m3")

    if set(parameters) != required and set(parameters) != allowed:
        raise ValueError(
            f"Unexpected or missing parameters for method '{method}'."
        )

    for name, value in parameters.items():
        if not is_finite_number(value) or value <= 0:
            raise ValueError(
                f"Parameter '{name}' must be finite and greater than zero."
            )

    if method == "rectangular_prism":
        expected = (
            parameters["length_m"]
            * parameters["width_m"]
            * parameters["depth_m"]
        )
    elif method == "right_circular_cylinder":
        radius = parameters["diameter_m"] / 2.0
        expected = math.pi * radius * radius * parameters["height_m"]
    elif method == "rectangular_excavation":
        expected = (
            parameters["length_m"]
            * parameters["width_m"]
            * parameters["depth_m"]
        )
    elif method == "rectangular_beam_soffit_and_two_sides":
        expected = parameters["length_m"] * (
            parameters["width_m"] + 2.0 * parameters["depth_m"]
        )
    else:
        density = parameters.get(
            "steel_density_kg_m3",
            DEFAULT_STEEL_DENSITY_KG_M3,
        )
        expected = (
            math.pi
            * parameters["diameter_m"]
            * parameters["diameter_m"]
            / 4.0
            * parameters["length_m"]
            * density
        )

    if not math.isfinite(expected):
        raise ValueError("Independent calculation produced a non-finite result.")

    checks = (
        _check_numeric("quantity", result.quantity, expected, tolerance),
        _check_text("unit", result.unit, expected_unit),
        _check_text("method", result.method, method),
    )

    return CivilVerificationReport(
        passed=all(check.passed for check in checks),
        checks=checks,
    )
