"""Validated electrical calculations with independent verification."""

from dataclasses import dataclass
from typing import Any, Callable

from agent.engineering.electrical import (
    ElectricalResult,
    calculate_dc_circuit,
    calculate_single_phase_ac_power,
    calculate_three_phase_ac_power,
)
from agent.engineering.validation import (
    MAX_VERIFICATION_TOLERANCE,
    ParameterSpec,
    ValidationIssue,
    ValidationReport,
    is_finite_number,
    validate_parameters,
)
from agent.verification.electrical_checks import (
    ElectricalVerificationReport,
    verify_electrical_calculation,
)


@dataclass(frozen=True)
class ElectricalQualityReport:
    """Auditable electrical calculation and verification outcome."""

    status: str
    method: str
    validation: ValidationReport
    result: ElectricalResult | None = None
    verification: ElectricalVerificationReport | None = None
    error: str | None = None

    @property
    def passed(self) -> bool:
        return self.status == "PASS"


ELECTRICAL_SPECIFICATIONS = {
    "dc_resistive_circuit": (
        ParameterSpec("voltage_v", numeric=True, minimum=0.0),
        ParameterSpec("resistance_ohm", numeric=True, minimum=0.0),
    ),
    "single_phase_ac_power": (
        ParameterSpec("voltage_v", numeric=True, minimum=0.0),
        ParameterSpec("current_a", numeric=True, minimum=0.0),
        ParameterSpec(
            "power_factor",
            numeric=True,
            minimum=0.0,
            maximum=1.0,
        ),
    ),
    "balanced_three_phase_ac_power": (
        ParameterSpec("line_voltage_v", numeric=True, minimum=0.0),
        ParameterSpec("line_current_a", numeric=True, minimum=0.0),
        ParameterSpec(
            "power_factor",
            numeric=True,
            minimum=0.0,
            maximum=1.0,
        ),
    ),
}


ELECTRICAL_CALCULATORS: dict[
    str, Callable[..., ElectricalResult]
] = {
    "dc_resistive_circuit": calculate_dc_circuit,
    "single_phase_ac_power": calculate_single_phase_ac_power,
    "balanced_three_phase_ac_power": calculate_three_phase_ac_power,
}


def _rejected(
    method: str,
    parameter: str,
    code: str,
    message: str,
) -> ElectricalQualityReport:
    return ElectricalQualityReport(
        status="REJECTED",
        method=method,
        validation=ValidationReport(
            valid=False,
            issues=(ValidationIssue(parameter, code, message),),
        ),
    )


def calculate_electrical_quantity(
    method: str,
    parameters: dict[str, Any],
    tolerance: float = 1e-8,
) -> ElectricalQualityReport:
    """Validate, calculate and independently verify an electrical result."""

    if (
        not isinstance(method, str)
        or method not in ELECTRICAL_SPECIFICATIONS
    ):
        return _rejected(
            str(method),
            "method",
            "unsupported_method",
            f"Unsupported electrical method: {method}",
        )

    if not isinstance(parameters, dict):
        return _rejected(
            method,
            "parameters",
            "invalid_type",
            "Parameters must be supplied as a dictionary.",
        )

    specifications = ELECTRICAL_SPECIFICATIONS[method]

    validation = validate_parameters(
        parameters,
        specifications,
        reject_unknown=True,
    )

    issues = list(validation.issues)

    # Voltage, current and resistance must be strictly positive.
    # Power factor is intentionally excluded: zero is physically valid.
    strictly_positive = {
        "dc_resistive_circuit": {
            "voltage_v",
            "resistance_ohm",
        },
        "single_phase_ac_power": {
            "voltage_v",
            "current_a",
        },
        "balanced_three_phase_ac_power": {
            "line_voltage_v",
            "line_current_a",
        },
    }[method]

    for name in strictly_positive:
        value = parameters.get(name)
        if is_finite_number(value) and value <= 0:
            issues.append(
                ValidationIssue(
                    name,
                    "not_positive",
                    f"Parameter '{name}' must be greater than zero.",
                )
            )

    if isinstance(tolerance, bool) or not isinstance(
        tolerance, (int, float)
    ):
        issues.append(
            ValidationIssue(
                "tolerance",
                "not_numeric",
                "Tolerance must be numeric.",
            )
        )
    elif not is_finite_number(tolerance):
        issues.append(
            ValidationIssue(
                "tolerance",
                "not_finite",
                "Tolerance must be finite.",
            )
        )
    elif tolerance <= 0 or tolerance > MAX_VERIFICATION_TOLERANCE:
        issues.append(
            ValidationIssue(
                "tolerance",
                "invalid_tolerance",
                "Tolerance must be positive and no greater than 0.01.",
            )
        )

    validation = ValidationReport(
        valid=not issues,
        issues=tuple(issues),
    )

    if not validation.valid:
        return ElectricalQualityReport(
            status="REJECTED",
            method=method,
            validation=validation,
        )

    try:
        result = ELECTRICAL_CALCULATORS[method](**parameters)
    except (TypeError, ValueError, ArithmeticError) as exc:
        return ElectricalQualityReport(
            status="FAILED",
            method=method,
            validation=validation,
            error=f"Calculation error: {exc}",
        )

    try:
        verification = verify_electrical_calculation(
            method=method,
            parameters=parameters,
            result=result,
            tolerance=tolerance,
        )
    except (TypeError, ValueError, ArithmeticError) as exc:
        return ElectricalQualityReport(
            status="FAILED",
            method=method,
            validation=validation,
            result=result,
            error=f"Verification error: {exc}",
        )

    if not verification.passed:
        return ElectricalQualityReport(
            status="FAILED",
            method=method,
            validation=validation,
            result=result,
            verification=verification,
            error=(
                "Independent verification failed: "
                + ", ".join(verification.failed_checks)
            ),
        )

    return ElectricalQualityReport(
        status="PASS",
        method=method,
        validation=validation,
        result=result,
        verification=verification,
    )
