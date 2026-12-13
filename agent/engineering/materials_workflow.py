"""Validated material-property calculations with independent verification."""

from dataclasses import dataclass
from typing import Any

from agent.engineering.materials import (
    MaterialPropertiesResult,
    derive_material_properties,
)
from agent.engineering.validation import (
    ParameterSpec,
    ValidationIssue,
    ValidationReport,
    is_finite_number,
    validate_parameters,
)
from agent.verification.materials_checks import (
    MaterialsVerificationReport,
    verify_material_properties,
)


@dataclass(frozen=True)
class MaterialsQualityReport:
    """Auditable material-property calculation outcome."""

    status: str
    validation: ValidationReport
    result: MaterialPropertiesResult | None = None
    verification: MaterialsVerificationReport | None = None
    error: str | None = None

    @property
    def passed(self) -> bool:
        return self.status == "PASS"


MATERIALS_SPECIFICATIONS = (
    ParameterSpec("density_kg_m3", numeric=True, minimum=0.0),
    ParameterSpec("youngs_modulus_pa", numeric=True, minimum=0.0),
    ParameterSpec("poissons_ratio", numeric=True, minimum=-1.0, maximum=0.5),
    ParameterSpec(
        "thermal_conductivity_w_m_k", numeric=True, minimum=0.0
    ),
    ParameterSpec(
        "specific_heat_capacity_j_kg_k", numeric=True, minimum=0.0
    ),
    ParameterSpec("gravity_m_s2", numeric=True, minimum=0.0),
)

STRICTLY_POSITIVE = (
    "density_kg_m3",
    "youngs_modulus_pa",
    "thermal_conductivity_w_m_k",
    "specific_heat_capacity_j_kg_k",
    "gravity_m_s2",
)


def calculate_material_properties(
    parameters: dict[str, Any],
) -> MaterialsQualityReport:
    """Validate, calculate and independently verify material properties."""

    if not isinstance(parameters, dict):
        return MaterialsQualityReport(
            status="REJECTED",
            validation=ValidationReport(
                valid=False,
                issues=(
                    ValidationIssue(
                        "parameters",
                        "invalid_type",
                        "Parameters must be supplied as a dictionary.",
                    ),
                ),
            ),
        )

    validation = validate_parameters(
        parameters,
        MATERIALS_SPECIFICATIONS,
        reject_unknown=True,
    )
    issues = list(validation.issues)

    for name in STRICTLY_POSITIVE:
        value = parameters.get(name)
        if is_finite_number(value) and value <= 0:
            issues.append(
                ValidationIssue(
                    name,
                    "not_positive",
                    f"Parameter '{name}' must be greater than zero.",
                )
            )

    poisson = parameters.get("poissons_ratio")
    if is_finite_number(poisson) and not -1.0 < poisson < 0.5:
        issues.append(
            ValidationIssue(
                "poissons_ratio",
                "outside_stable_range",
                "Poisson's ratio must satisfy -1 < nu < 0.5.",
            )
        )

    validation = ValidationReport(
        valid=not issues,
        issues=tuple(issues),
    )

    if not validation.valid:
        return MaterialsQualityReport(
            status="REJECTED",
            validation=validation,
        )

    effective_parameters = dict(parameters)

    try:
        result = derive_material_properties(**effective_parameters)
    except (TypeError, ValueError, ArithmeticError, OverflowError) as exc:
        return MaterialsQualityReport(
            status="FAILED",
            validation=validation,
            error=f"Calculation error: {exc}",
        )

    try:
        verification = verify_material_properties(
            effective_parameters,
            result,
        )
    except (TypeError, ValueError, ArithmeticError, OverflowError) as exc:
        return MaterialsQualityReport(
            status="FAILED",
            validation=validation,
            result=result,
            error=f"Verification error: {exc}",
        )

    if not verification.passed:
        failed_checks = ", ".join(verification.failed_checks)
        return MaterialsQualityReport(
            status="FAILED",
            validation=validation,
            result=result,
            verification=verification,
            error=f"Independent verification failed: {failed_checks}",
        )

    return MaterialsQualityReport(
        status="PASS",
        validation=validation,
        result=result,
        verification=verification,
    )
