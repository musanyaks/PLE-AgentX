"""Validated 2D truss analysis with independent verification."""

from dataclasses import dataclass
from typing import Any

from agent.engineering.truss import TrussResult, analyze_2d_truss
from agent.engineering.validation import ValidationIssue, ValidationReport
from agent.verification.truss_checks import (
    TrussVerificationReport,
    verify_2d_truss,
)


@dataclass(frozen=True)
class TrussQualityReport:
    """Auditable outcome of a 2D truss analysis."""

    status: str
    validation: ValidationReport
    result: TrussResult | None = None
    verification: TrussVerificationReport | None = None
    error: str | None = None

    @property
    def passed(self) -> bool:
        return self.status == "PASS"


def _rejected(message: str, parameter: str = "parameters") -> TrussQualityReport:
    return TrussQualityReport(
        status="REJECTED",
        validation=ValidationReport(
            valid=False,
            issues=(
                ValidationIssue(
                    parameter,
                    "invalid_truss_input",
                    message,
                ),
            ),
        ),
        error=message,
    )


def analyze_2d_truss_workflow(
    parameters: dict[str, Any],
) -> TrussQualityReport:
    """Analyse a truss and require independent verification before PASS."""

    if not isinstance(parameters, dict):
        return _rejected("Parameters must be supplied as a dictionary.")

    try:
        result = analyze_2d_truss(parameters)
    except (TypeError, ValueError, OverflowError) as exc:
        return _rejected(str(exc))
    except ArithmeticError as exc:
        return TrussQualityReport(
            status="FAILED",
            validation=ValidationReport(valid=True, issues=()),
            error=f"Calculation error: {exc}",
        )

    validation = ValidationReport(valid=True, issues=())

    try:
        verification = verify_2d_truss(parameters, result)
    except (TypeError, ValueError, ArithmeticError, OverflowError) as exc:
        return TrussQualityReport(
            status="FAILED",
            validation=validation,
            result=result,
            error=f"Verification error: {exc}",
        )

    if not verification.passed:
        failed_checks = ", ".join(verification.failed_checks)
        return TrussQualityReport(
            status="FAILED",
            validation=validation,
            result=result,
            verification=verification,
            error=f"Independent verification failed: {failed_checks}",
        )

    return TrussQualityReport(
        status="PASS",
        validation=validation,
        result=result,
        verification=verification,
    )
