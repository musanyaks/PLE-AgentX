"""Validated mechanical calculations with independent verification."""

from dataclasses import dataclass
from typing import Any, Callable

from agent.engineering.mechanical import (
    MechanicalResult,
    calculate_gravitational_potential_energy,
    calculate_kinetic_energy,
    calculate_newtons_second_law,
    calculate_rotational_power,
    calculate_rotational_torque,
    calculate_work_done,
)
from agent.engineering.validation import (
    MAX_VERIFICATION_TOLERANCE,
    ParameterSpec,
    ValidationIssue,
    ValidationReport,
    is_finite_number,
    validate_parameters,
)
from agent.verification.mechanical_checks import (
    MechanicalVerificationReport,
    verify_mechanical_calculation,
)


@dataclass(frozen=True)
class MechanicalQualityReport:
    """Auditable mechanical calculation and verification outcome."""

    status: str
    method: str
    validation: ValidationReport
    result: MechanicalResult | None = None
    verification: MechanicalVerificationReport | None = None
    error: str | None = None

    @property
    def passed(self) -> bool:
        return self.status == "PASS"


MECHANICAL_SPECIFICATIONS = {
    "newtons_second_law": (
        ParameterSpec("mass_kg", numeric=True, minimum=0.0),
        ParameterSpec("acceleration_m_s2", numeric=True),
    ),
    "work_done": (
        ParameterSpec("force_n", numeric=True, minimum=0.0),
        ParameterSpec("displacement_m", numeric=True, minimum=0.0),
    ),
    "kinetic_energy": (
        ParameterSpec("mass_kg", numeric=True, minimum=0.0),
        ParameterSpec("velocity_m_s", numeric=True),
    ),
    "gravitational_potential_energy": (
        ParameterSpec("mass_kg", numeric=True, minimum=0.0),
        ParameterSpec("height_m", numeric=True, minimum=0.0),
        ParameterSpec(
            "gravity_m_s2",
            numeric=True,
            minimum=0.0,
            required=False,
        ),
    ),
    "rotational_torque": (
        ParameterSpec("force_n", numeric=True, minimum=0.0),
        ParameterSpec("moment_arm_m", numeric=True, minimum=0.0),
    ),
    "rotational_power": (
        ParameterSpec("torque_nm", numeric=True, minimum=0.0),
        ParameterSpec(
            "angular_velocity_rad_s",
            numeric=True,
            minimum=0.0,
        ),
    ),
}


MECHANICAL_CALCULATORS: dict[
    str, Callable[..., MechanicalResult]
] = {
    "newtons_second_law": calculate_newtons_second_law,
    "work_done": calculate_work_done,
    "kinetic_energy": calculate_kinetic_energy,
    "gravitational_potential_energy": (
        calculate_gravitational_potential_energy
    ),
    "rotational_torque": calculate_rotational_torque,
    "rotational_power": calculate_rotational_power,
}


def _rejected(
    method: str,
    parameter: str,
    code: str,
    message: str,
) -> MechanicalQualityReport:
    return MechanicalQualityReport(
        status="REJECTED",
        method=method,
        validation=ValidationReport(
            valid=False,
            issues=(ValidationIssue(parameter, code, message),),
        ),
    )


def calculate_mechanical_quantity(
    method: str,
    parameters: dict[str, Any],
    tolerance: float = 1e-8,
) -> MechanicalQualityReport:
    """Validate, calculate and independently verify a mechanical result."""

    if (
        not isinstance(method, str)
        or method not in MECHANICAL_SPECIFICATIONS
    ):
        return _rejected(
            str(method),
            "method",
            "unsupported_method",
            f"Unsupported mechanical method: {method}",
        )

    if not isinstance(parameters, dict):
        return _rejected(
            method,
            "parameters",
            "invalid_type",
            "Parameters must be supplied as a dictionary.",
        )

    validation = validate_parameters(
        parameters,
        MECHANICAL_SPECIFICATIONS[method],
        reject_unknown=True,
    )

    issues = list(validation.issues)

    strictly_positive = {
        "newtons_second_law": {"mass_kg"},
        "work_done": set(),
        "kinetic_energy": {"mass_kg"},
        "gravitational_potential_energy": {
            "mass_kg",
            "gravity_m_s2",
        },
        "rotational_torque": set(),
        "rotational_power": set(),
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
        return MechanicalQualityReport(
            status="REJECTED",
            method=method,
            validation=validation,
        )

    try:
        result = MECHANICAL_CALCULATORS[method](**parameters)
    except (TypeError, ValueError, ArithmeticError) as exc:
        return MechanicalQualityReport(
            status="FAILED",
            method=method,
            validation=validation,
            error=f"Calculation error: {exc}",
        )

    try:
        verification_parameters = dict(parameters)
        if method == "gravitational_potential_energy":
            verification_parameters.setdefault("gravity_m_s2", 9.80665)

        verification = verify_mechanical_calculation(
            method=method,
            parameters=verification_parameters,
            result=result,
            tolerance=tolerance,
        )
    except (TypeError, ValueError, ArithmeticError) as exc:
        return MechanicalQualityReport(
            status="FAILED",
            method=method,
            validation=validation,
            result=result,
            error=f"Verification error: {exc}",
        )

    if not verification.passed:
        return MechanicalQualityReport(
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

    return MechanicalQualityReport(
        status="PASS",
        method=method,
        validation=validation,
        result=result,
        verification=verification,
    )
