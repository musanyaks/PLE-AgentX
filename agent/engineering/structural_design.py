"""Simplified elastic design checks for rectangular structural beams."""

from dataclasses import dataclass, replace
from typing import Any

from agent.engineering.beam_workflow import (
    analyze_beam_with_quality_control,
)
from agent.engineering.validation import (
    ParameterSpec,
    ValidationIssue,
    ValidationReport,
    is_finite_number,
    MAX_VERIFICATION_TOLERANCE,
    validate_parameters,
)


STRUCTURAL_BEAM_SPECIFICATIONS = (
    ParameterSpec("span_m", numeric=True, minimum=0.0),
    ParameterSpec("udl_n_per_m", numeric=True, minimum=0.0),
    ParameterSpec("elastic_modulus_pa", numeric=True, minimum=0.0),
    ParameterSpec("width_m", numeric=True, minimum=0.0),
    ParameterSpec("depth_m", numeric=True, minimum=0.0),
    ParameterSpec("allowable_bending_stress_pa", numeric=True, minimum=0.0),
    ParameterSpec("allowable_shear_stress_pa", numeric=True, minimum=0.0),
    ParameterSpec(
        "allowable_deflection_m",
        required=False,
        numeric=True,
        minimum=0.0,
    ),
)


@dataclass(frozen=True)
class StructuralDesignReport:
    """Auditable report for simplified rectangular beam design checks."""

    status: str
    validation: ValidationReport
    analysis: Any = None
    area_m2: float | None = None
    second_moment_area_m4: float | None = None
    section_modulus_m3: float | None = None
    bending_stress_pa: float | None = None
    shear_stress_pa: float | None = None
    bending_utilization: float | None = None
    shear_utilization: float | None = None
    allowable_deflection_m: float | None = None
    deflection_utilization: float | None = None
    bending_passed: bool | None = None
    shear_passed: bool | None = None
    deflection_passed: bool | None = None
    assumptions: tuple[str, ...] = ()
    error: str | None = None
    verification: Any = None

    @property
    def passed(self) -> bool:
        return self.status == "PASS"


def design_rectangular_beam(
    parameters: dict[str, Any],
    tolerance: float = 1e-8,
) -> StructuralDesignReport:
    """Analyse and check a rectangular beam under a full-span UDL.

    All input quantities must use SI units.

    This model assumes:
    - A simply supported, prismatic rectangular beam.
    - A uniformly distributed load over the entire span.
    - Linear-elastic material behaviour.
    - Small deflections.
    - Elementary elastic bending and rectangular-section shear theory.
    - User-supplied allowable stresses.

    This is not a substitute for a complete structural design-code check.
    """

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
        return StructuralDesignReport(
            status="REJECTED",
            validation=validation,
        )

    validation = validate_parameters(
        parameters,
        STRUCTURAL_BEAM_SPECIFICATIONS,
        reject_unknown=True,
    )

    issues = list(validation.issues)

    positive_parameters = (
        "span_m",
        "elastic_modulus_pa",
        "width_m",
        "depth_m",
        "allowable_bending_stress_pa",
        "allowable_shear_stress_pa",
        "allowable_deflection_m",
    )

    for name in positive_parameters:
        value = parameters.get(name)
        if is_finite_number(value) and value <= 0:
            issues.append(
                ValidationIssue(
                    name,
                    "not_positive",
                    f"Parameter '{name}' must be greater than zero.",
                )
            )

    if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)):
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
        return StructuralDesignReport(
            status="REJECTED",
            validation=validation,
        )

    try:
        width = parameters["width_m"]
        depth = parameters["depth_m"]
        area = width * depth
        second_moment = width * depth**3 / 12

        analysis = analyze_beam_with_quality_control(
            {
                "span_m": parameters["span_m"],
                "udl_n_per_m": parameters["udl_n_per_m"],
                "elastic_modulus_pa": parameters["elastic_modulus_pa"],
                "second_moment_area_m4": second_moment,
            },
            tolerance=tolerance,
        )

        if not analysis.passed:
            return StructuralDesignReport(
                status="FAILED",
                validation=validation,
                analysis=analysis,
                error="Beam analysis or independent verification failed.",
            )

        section_modulus = width * depth**2 / 6

        maximum_moment = analysis.result.maximum_moment_nm
        maximum_shear = analysis.result.maximum_shear_n

        bending_stress = maximum_moment / section_modulus
        shear_stress = 1.5 * maximum_shear / area

        bending_utilization = (
            bending_stress / parameters["allowable_bending_stress_pa"]
        )
        shear_utilization = (
            shear_stress / parameters["allowable_shear_stress_pa"]
        )

        maximum_deflection = analysis.result.maximum_deflection_m
        allowable_deflection = parameters.get("allowable_deflection_m")

        if allowable_deflection is None:
            deflection_utilization = None
            deflection_passed = None
        else:
            deflection_utilization = (
                maximum_deflection / allowable_deflection
            )
            deflection_passed = deflection_utilization <= 1.0

        calculated_values = {
            "area_m2": area,
            "second_moment_area_m4": second_moment,
            "section_modulus_m3": section_modulus,
            "bending_stress_pa": bending_stress,
            "shear_stress_pa": shear_stress,
            "bending_utilization": bending_utilization,
            "shear_utilization": shear_utilization,
            "maximum_deflection_m": maximum_deflection,
        }
        if deflection_utilization is not None:
            calculated_values["deflection_utilization"] = (
                deflection_utilization
            )

        for name, value in calculated_values.items():
            if not is_finite_number(value):
                raise ValueError(
                    f"Calculated {name} is not finite."
                )

        bending_passed = bending_utilization <= 1.0
        shear_passed = shear_utilization <= 1.0

        status = (
            "PASS"
            if (
                bending_passed
                and shear_passed
                and deflection_passed is not False
            )
            else "FAIL"
        )

        report = StructuralDesignReport(
            status=status,
            validation=validation,
            analysis=analysis,
            area_m2=area,
            second_moment_area_m4=second_moment,
            section_modulus_m3=section_modulus,
            bending_stress_pa=bending_stress,
            shear_stress_pa=shear_stress,
            bending_utilization=bending_utilization,
            shear_utilization=shear_utilization,
            allowable_deflection_m=allowable_deflection,
            deflection_utilization=deflection_utilization,
            bending_passed=bending_passed,
            shear_passed=shear_passed,
            deflection_passed=deflection_passed,
            assumptions=(
                "Simply supported prismatic rectangular beam.",
                "Full-span uniformly distributed load.",
                "Linear-elastic material behaviour and small deflections.",
                "Elementary elastic bending theory.",
                "Maximum rectangular-section shear stress approximated as 1.5V/A.",
                "Allowable stresses supplied directly by the user.",
                "No structural design-code compliance is asserted.",
                (
                    "User-specified deflection limit checked."
                    if allowable_deflection is not None
                    else "No allowable deflection supplied; "
                    "serviceability was not assessed."
                ),
            ),
        )

        from agent.verification.structural_checks import (
            verify_rectangular_beam_design,
        )

        try:
            verification = verify_rectangular_beam_design(
                parameters=parameters,
                design_report=report,
                tolerance=tolerance,
            )
        except (TypeError, ValueError, ArithmeticError) as exc:
            return replace(
                report,
                status="FAILED",
                error=f"Independent structural verification failed: {exc}",
            )

        if not verification.passed:
            failed_names = ", ".join(
                check.name for check in verification.failed_checks
            )
            return replace(
                report,
                status="FAILED",
                verification=verification,
                error=(
                    "Independent structural verification did not pass. "
                    f"Failed checks: {failed_names}"
                ),
            )

        return replace(report, verification=verification)

    except (TypeError, ValueError, OverflowError) as exc:
        return StructuralDesignReport(
            status="FAILED",
            validation=validation,
            error=f"Structural design calculation failed: {exc}",
        )
