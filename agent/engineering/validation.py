"""Reusable engineering input validation."""

from dataclasses import dataclass
import math
from typing import Any

from agent.engineering.units import UNITS


MAX_VERIFICATION_TOLERANCE = 1e-2
INDEPENDENT_VERIFICATION_REL_TOLERANCE = 1e-8


@dataclass(frozen=True)
class ParameterSpec:
    """Validation rules for one engineering parameter."""

    name: str
    required: bool = True
    numeric: bool = False
    minimum: float | None = None
    maximum: float | None = None
    allowed_values: tuple[Any, ...] = ()
    unit: str | None = None


@dataclass(frozen=True)
class ValidationIssue:
    parameter: str
    code: str
    message: str


@dataclass(frozen=True)
class ValidationReport:
    valid: bool
    issues: tuple[ValidationIssue, ...]

    @property
    def error_count(self) -> int:
        return len(self.issues)



def is_finite_number(value: Any) -> bool:
    """Safely check finite numeric values, including arbitrarily large ints."""

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False

    try:
        return math.isfinite(value)
    except (OverflowError, TypeError, ValueError):
        return False


def validate_parameters(
    parameters: dict[str, Any],
    specifications: tuple[ParameterSpec, ...],
    reject_unknown: bool = False,
) -> ValidationReport:
    """Validate supplied parameters against explicit specifications."""

    if not isinstance(parameters, dict):
        raise TypeError("parameters must be a dictionary")

    issues = []
    known_names = {spec.name for spec in specifications}

    if len(known_names) != len(specifications):
        raise ValueError("Parameter specification names must be unique")

    for spec in specifications:
        if not spec.name:
            raise ValueError("Parameter names cannot be empty")

        if spec.minimum is not None and spec.maximum is not None:
            if spec.minimum > spec.maximum:
                raise ValueError(
                    f"Invalid bounds for parameter {spec.name}"
                )

        if spec.unit is not None and spec.unit not in UNITS:
            raise ValueError(
                f"Unsupported unit in specification: {spec.unit}"
            )

        if spec.name not in parameters:
            if spec.required:
                issues.append(ValidationIssue(
                    spec.name,
                    "missing",
                    f"Required parameter '{spec.name}' is missing.",
                ))
            continue

        value = parameters[spec.name]

        if value is None:
            if spec.required:
                issues.append(ValidationIssue(
                    spec.name,
                    "null",
                    f"Required parameter '{spec.name}' cannot be null.",
                ))
            continue

        if spec.numeric:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                issues.append(ValidationIssue(
                    spec.name,
                    "not_numeric",
                    f"Parameter '{spec.name}' must be numeric.",
                ))
                continue

            if not is_finite_number(value):
                issues.append(ValidationIssue(
                    spec.name,
                    "not_finite",
                    f"Parameter '{spec.name}' must be finite.",
                ))
                continue

            if spec.minimum is not None and value < spec.minimum:
                issues.append(ValidationIssue(
                    spec.name,
                    "below_minimum",
                    f"Parameter '{spec.name}' is below {spec.minimum}.",
                ))

            if spec.maximum is not None and value > spec.maximum:
                issues.append(ValidationIssue(
                    spec.name,
                    "above_maximum",
                    f"Parameter '{spec.name}' exceeds {spec.maximum}.",
                ))

        if spec.allowed_values and value not in spec.allowed_values:
            issues.append(ValidationIssue(
                spec.name,
                "invalid_choice",
                f"Parameter '{spec.name}' must be one of "
                f"{spec.allowed_values}.",
            ))

    if reject_unknown:
        for name in parameters:
            if name not in known_names:
                issues.append(ValidationIssue(
                    str(name),
                    "unknown_parameter",
                    f"Unexpected parameter '{name}'.",
                ))

    return ValidationReport(
        valid=not issues,
        issues=tuple(issues),
    )
