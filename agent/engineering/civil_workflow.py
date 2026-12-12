"""Validated civil quantity calculation and independent verification."""

from dataclasses import dataclass
from typing import Any, Callable

from agent.engineering.civil_quantities import (
    QuantityResult,
    cylindrical_concrete_volume,
    rectangular_beam_formwork_area,
    rectangular_concrete_volume,
    rectangular_excavation_volume,
    reinforcement_bar_mass,
)
from agent.engineering.validation import (
    ParameterSpec,
    ValidationIssue,
    ValidationReport,
    is_finite_number,
    validate_parameters,
)
from agent.verification.civil_checks import (
    CivilVerificationReport,
    verify_civil_quantity,
)


@dataclass(frozen=True)
class CivilQuantityReport:
    """Auditable civil quantity workflow outcome."""

    status: str
    method: str
    validation: ValidationReport
    result: QuantityResult | None = None
    verification: CivilVerificationReport | None = None
    error: str | None = None

    @property
    def passed(self) -> bool:
        return self.status == "PASS"


CIVIL_QUANTITY_SPECIFICATIONS = {
    "rectangular_prism": (
        ParameterSpec("length_m", numeric=True, minimum=0.0),
        ParameterSpec("width_m", numeric=True, minimum=0.0),
        ParameterSpec("depth_m", numeric=True, minimum=0.0),
    ),
    "right_circular_cylinder": (
        ParameterSpec("diameter_m", numeric=True, minimum=0.0),
        ParameterSpec("height_m", numeric=True, minimum=0.0),
    ),
    "rectangular_excavation": (
        ParameterSpec("length_m", numeric=True, minimum=0.0),
        ParameterSpec("width_m", numeric=True, minimum=0.0),
        ParameterSpec("depth_m", numeric=True, minimum=0.0),
    ),
    "rectangular_beam_soffit_and_two_sides": (
        ParameterSpec("length_m", numeric=True, minimum=0.0),
        ParameterSpec("width_m", numeric=True, minimum=0.0),
        ParameterSpec("depth_m", numeric=True, minimum=0.0),
    ),
    "circular_bar_theoretical_mass": (
        ParameterSpec("diameter_m", numeric=True, minimum=0.0),
        ParameterSpec("length_m", numeric=True, minimum=0.0),
        ParameterSpec(
            "steel_density_kg_m3",
            required=False,
            numeric=True,
            minimum=0.0,
        ),
    ),
}


CIVIL_QUANTITY_CALCULATORS: dict[str, Callable[..., QuantityResult]] = {
    "rectangular_prism": rectangular_concrete_volume,
    "right_circular_cylinder": cylindrical_concrete_volume,
    "rectangular_excavation": rectangular_excavation_volume,
    "rectangular_beam_soffit_and_two_sides": rectangular_beam_formwork_area,
    "circular_bar_theoretical_mass": reinforcement_bar_mass,
}


def calculate_civil_quantity(
    method: str,
    parameters: dict[str, Any],
) -> CivilQuantityReport:
    """Validate, calculate, and independently verify a civil quantity."""

    if (
        not isinstance(method, str)
        or method not in CIVIL_QUANTITY_SPECIFICATIONS
    ):
        validation = ValidationReport(
            valid=False,
            issues=(
                ValidationIssue(
                    "method",
                    "unsupported_method",
                    f"Unsupported civil quantity method: {method}",
                ),
            ),
        )
        return CivilQuantityReport(
            "REJECTED", str(method), validation
        )

    if not isinstance(parameters, dict):
        validation = ValidationReport(
            valid=False,
            issues=(
                ValidationIssue(
                    "parameters",
                    "invalid_type",
                    "Parameters must be supplied as a dictionary.",
                ),
            ),
        )
        return CivilQuantityReport("REJECTED", method, validation)

    validation = validate_parameters(
        parameters,
        CIVIL_QUANTITY_SPECIFICATIONS[method],
        reject_unknown=True,
    )

    issues = list(validation.issues)
    optional_names = {
        specification.name
        for specification in CIVIL_QUANTITY_SPECIFICATIONS[method]
        if not specification.required
    }
    for name in optional_names:
        if name in parameters and parameters[name] is None:
            issues.append(
                ValidationIssue(
                    name,
                    "invalid_type",
                    f"Optional parameter '{name}' cannot be null when supplied.",
                )
            )


    for name, value in parameters.items():
        if (
            is_finite_number(value)
            and value <= 0
        ):
            issues.append(
                ValidationIssue(
                    name,
                    "not_positive",
                    f"Parameter '{name}' must be greater than zero.",
                )
            )

    validation = ValidationReport(
        valid=not issues,
        issues=tuple(issues),
    )

    if not validation.valid:
        return CivilQuantityReport("REJECTED", method, validation)

    try:
        result = CIVIL_QUANTITY_CALCULATORS[method](**parameters)
    except (TypeError, ValueError, ArithmeticError) as exc:
        return CivilQuantityReport(
            "FAILED",
            method,
            validation,
            error=f"Calculation error: {exc}",
        )

    try:
        verification = verify_civil_quantity(
            method=method,
            parameters=parameters,
            result=result,
        )
    except (TypeError, ValueError, ArithmeticError) as exc:
        return CivilQuantityReport(
            "FAILED",
            method,
            validation,
            result=result,
            error=f"Verification error: {exc}",
        )

    if not verification.passed:
        return CivilQuantityReport(
            "FAILED",
            method,
            validation,
            result=result,
            verification=verification,
            error=(
                "Independent verification failed: "
                + ", ".join(verification.failed_checks)
            ),
        )

    return CivilQuantityReport(
        "PASS",
        method,
        validation,
        result=result,
        verification=verification,
    )
