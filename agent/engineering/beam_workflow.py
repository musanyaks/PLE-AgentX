"""End-to-end quality control for simply supported beams under a UDL."""

from dataclasses import dataclass
from typing import Any

from agent.engineering.beam import BeamResult, simply_supported_udl
from agent.engineering.validation import (
    MAX_VERIFICATION_TOLERANCE,
    ParameterSpec,
    ValidationIssue,
    ValidationReport,
    validate_parameters,
    is_finite_number,
)
from agent.verification.beam_checks import (
    BeamVerificationReport,
    verify_simply_supported_udl,
)


BEAM_INPUT_SPECIFICATIONS = (
    ParameterSpec("span_m", numeric=True, minimum=0.0),
    ParameterSpec("udl_n_per_m", numeric=True, minimum=0.0),
    ParameterSpec("elastic_modulus_pa", numeric=True, minimum=0.0),
    ParameterSpec("second_moment_area_m4", numeric=True, minimum=0.0),
)


@dataclass(frozen=True)
class BeamQualityReport:
    """Auditable outcome of validation, calculation, and verification."""

    status: str
    validation: ValidationReport
    result: BeamResult | None = None
    verification: BeamVerificationReport | None = None
    error: str | None = None

    @property
    def passed(self) -> bool:
        return self.status == "PASS"


def analyze_beam_with_quality_control(
    parameters: dict[str, Any],
    tolerance: float = 1e-8,
) -> BeamQualityReport:
    """Validate, solve, and independently verify a full-span UDL beam."""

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
        return BeamQualityReport(
            status="REJECTED",
            validation=validation,
        )

    validation = validate_parameters(
        parameters,
        BEAM_INPUT_SPECIFICATIONS,
        reject_unknown=True,
    )

    issues = list(validation.issues)

    for name in ("span_m", "elastic_modulus_pa", "second_moment_area_m4"):
        value = parameters.get(name)
        if (
            is_finite_number(value)
            and value <= 0
        ):
            issues.append(ValidationIssue(
                name, "not_positive",
                f"Parameter '{name}' must be greater than zero.",
            ))

    if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)):
        issues.append(ValidationIssue(
            "tolerance", "not_numeric", "Tolerance must be numeric."
        ))
    elif not is_finite_number(tolerance):
        issues.append(ValidationIssue(
            "tolerance", "not_finite", "Tolerance must be finite."
        ))
    elif tolerance <= 0 or tolerance > MAX_VERIFICATION_TOLERANCE:
        issues.append(ValidationIssue(
            "tolerance",
            "invalid_tolerance",
            "Tolerance must be positive and no greater than 0.01.",
        ))

    validation = ValidationReport(
        valid=not issues,
        issues=tuple(issues),
    )

    if not validation.valid:
        return BeamQualityReport(status="REJECTED", validation=validation)

    try:
        result = simply_supported_udl(
            span_m=parameters["span_m"],
            udl_n_per_m=parameters["udl_n_per_m"],
            elastic_modulus_pa=parameters["elastic_modulus_pa"],
            second_moment_area_m4=parameters["second_moment_area_m4"],
        )
    except (TypeError, ValueError, OverflowError) as exc:
        return BeamQualityReport(
            status="FAILED",
            validation=validation,
            error=f"Calculation error: {exc}",
        )

    try:
        verification = verify_simply_supported_udl(
            span_m=parameters["span_m"],
            udl_n_per_m=parameters["udl_n_per_m"],
            elastic_modulus_pa=parameters["elastic_modulus_pa"],
            second_moment_area_m4=parameters["second_moment_area_m4"],
            result=result,
            tolerance=tolerance,
        )
    except (TypeError, ValueError, OverflowError) as exc:
        return BeamQualityReport(
            status="FAILED",
            validation=validation,
            result=result,
            error=f"Verification error: {exc}",
        )

    passed = verification.passed

    return BeamQualityReport(
        status="PASS" if passed else "FAILED",
        validation=validation,
        result=result,
        verification=verification,
        error=None if passed else "Independent verification failed.",
    )
