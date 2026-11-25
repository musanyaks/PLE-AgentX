"""Independent verification of simplified rectangular beam design checks."""

from dataclasses import dataclass
import math
from typing import Any

from agent.engineering.validation import (
    is_finite_number,
    MAX_VERIFICATION_TOLERANCE,
)


@dataclass(frozen=True)
class StructuralVerificationCheck:
    """One independently calculated structural verification check."""

    name: str
    passed: bool
    actual: float | None
    expected: float | None
    residual: float | None


@dataclass(frozen=True)
class StructuralVerificationReport:
    """Collection of independent structural design checks."""

    passed: bool
    checks: tuple[StructuralVerificationCheck, ...]

    @property
    def failed_checks(self) -> tuple[StructuralVerificationCheck, ...]:
        return tuple(check for check in self.checks if not check.passed)


def verify_rectangular_beam_design(
    parameters: dict[str, Any],
    design_report: Any,
    tolerance: float = 1e-8,
) -> StructuralVerificationReport:
    """Independently verify rectangular beam geometry and design checks.

    This verifier checks arithmetic and report consistency. It does not
    establish compliance with a structural design code or validate the
    underlying engineering assumptions.
    """

    from agent.engineering.beam import BeamResult
    from agent.engineering.structural_design import StructuralDesignReport

    if not isinstance(parameters, dict):
        raise TypeError("parameters must be a dictionary.")

    if not isinstance(design_report, StructuralDesignReport):
        raise TypeError("design_report must be a StructuralDesignReport.")

    if design_report.status not in {"PASS", "FAIL"}:
        raise ValueError("Only completed PASS or FAIL reports can be verified.")

    if not design_report.validation.valid:
        raise ValueError("Cannot verify a report with invalid input validation.")

    required = (
        "span_m",
        "udl_n_per_m",
        "elastic_modulus_pa",
        "width_m",
        "depth_m",
        "allowable_bending_stress_pa",
        "allowable_shear_stress_pa",
    )

    for name in required:
        if name not in parameters:
            raise ValueError(f"Missing verification input: {name}.")
        if not is_finite_number(parameters[name]):
            raise ValueError(f"{name} must be a finite numeric value.")

    if "allowable_deflection_m" in parameters:
        limit = parameters["allowable_deflection_m"]
        if limit is not None and not is_finite_number(limit):
            raise ValueError("allowable_deflection_m must be finite or None.")
    else:
        limit = None

    for name in (
        "span_m",
        "elastic_modulus_pa",
        "width_m",
        "depth_m",
        "allowable_bending_stress_pa",
        "allowable_shear_stress_pa",
    ):
        if parameters[name] <= 0:
            raise ValueError(f"{name} must be positive.")

    if parameters["udl_n_per_m"] < 0:
        raise ValueError("udl_n_per_m cannot be negative.")

    if limit is not None and limit <= 0:
        raise ValueError("allowable_deflection_m must be positive.")

    if (
        isinstance(tolerance, bool)
        or not is_finite_number(tolerance)
        or tolerance <= 0
        or tolerance > MAX_VERIFICATION_TOLERANCE
    ):
        raise ValueError(
            "tolerance must be finite, positive, and no greater than 0.01."
        )

    if getattr(design_report.validation, "valid", False) is not True:
        raise ValueError("Design report input validation is not valid.")

    result = design_report.analysis
    if result is None or getattr(result, "status", None) != "PASS":
        raise ValueError("Design report has no passing beam analysis.")

    if getattr(result, "passed", False) is not True:
        raise ValueError("Beam analysis did not pass.")

    analysis_validation = getattr(result, "validation", None)
    if getattr(analysis_validation, "valid", False) is not True:
        raise ValueError("Beam analysis input validation is not valid.")

    beam_verification = getattr(result, "verification", None)
    if getattr(beam_verification, "passed", False) is not True:
        raise ValueError("Independent beam verification is missing or failed.")

    beam_result = getattr(result, "result", None)
    if not isinstance(beam_result, BeamResult):
        raise ValueError("Design report has an invalid beam result.")

    beam_result_fields = (
        "span_m",
        "total_load_n",
        "left_reaction_n",
        "right_reaction_n",
        "maximum_shear_n",
        "maximum_moment_nm",
        "maximum_deflection_m",
    )
    for name in beam_result_fields:
        value = getattr(beam_result, name, None)
        if not is_finite_number(value):
            raise ValueError(
                f"Beam result field '{name}' must be finite and numeric."
            )

    try:
        width = parameters["width_m"]
        depth = parameters["depth_m"]
        span = parameters["span_m"]
        udl = parameters["udl_n_per_m"]
        elastic_modulus = parameters["elastic_modulus_pa"]

        area = width * depth
        second_moment = width * depth**3 / 12
        section_modulus = width * depth**2 / 6

        maximum_moment = udl * span**2 / 8
        maximum_shear = udl * span / 2
        maximum_deflection = (
            5 * udl * span**4
            / (384 * elastic_modulus * second_moment)
        )

        bending_stress = maximum_moment / section_modulus
        shear_stress = 1.5 * maximum_shear / area

        bending_utilization = (
            bending_stress / parameters["allowable_bending_stress_pa"]
        )
        shear_utilization = (
            shear_stress / parameters["allowable_shear_stress_pa"]
        )

        deflection_utilization = (
            maximum_deflection / limit if limit is not None else None
        )

    except (ArithmeticError, OverflowError, ZeroDivisionError) as exc:
        raise ValueError("Verification arithmetic failed.") from exc

    expected_values = {
        "area_m2": area,
        "second_moment_area_m4": second_moment,
        "section_modulus_m3": section_modulus,
        "bending_stress_pa": bending_stress,
        "shear_stress_pa": shear_stress,
        "bending_utilization": bending_utilization,
        "shear_utilization": shear_utilization,
        "maximum_deflection_m": maximum_deflection,
        "beam_total_load_n": udl * span,
        "beam_left_reaction_n": udl * span / 2,
        "beam_right_reaction_n": udl * span / 2,
        "beam_maximum_moment_nm": maximum_moment,
        "beam_maximum_shear_n": maximum_shear,
        "beam_maximum_deflection_m": maximum_deflection,
    }

    if deflection_utilization is not None:
        expected_values["deflection_utilization"] = deflection_utilization

    for name, value in expected_values.items():
        if not is_finite_number(value):
            raise ValueError(f"Expected {name} is not finite.")

    comparisons = [
        ("area_m2", design_report.area_m2, area),
        (
            "second_moment_area_m4",
            design_report.second_moment_area_m4,
            second_moment,
        ),
        (
            "section_modulus_m3",
            design_report.section_modulus_m3,
            section_modulus,
        ),
        (
            "bending_stress_pa",
            design_report.bending_stress_pa,
            bending_stress,
        ),
        ("shear_stress_pa", design_report.shear_stress_pa, shear_stress),
        (
            "bending_utilization",
            design_report.bending_utilization,
            bending_utilization,
        ),
        (
            "shear_utilization",
            design_report.shear_utilization,
            shear_utilization,
        ),
        ("beam_span_m", beam_result.span_m, span),
        ("beam_total_load_n", beam_result.total_load_n, udl * span),
        ("beam_left_reaction_n", beam_result.left_reaction_n, udl * span / 2),
        ("beam_right_reaction_n", beam_result.right_reaction_n, udl * span / 2),
        ("beam_maximum_moment_nm", beam_result.maximum_moment_nm, maximum_moment),
        ("beam_maximum_shear_n", beam_result.maximum_shear_n, maximum_shear),
        (
            "beam_maximum_deflection_m",
            beam_result.maximum_deflection_m,
            maximum_deflection,
        ),
    ]

    if limit is not None:
        comparisons.append(
            (
                "deflection_utilization",
                design_report.deflection_utilization,
                deflection_utilization,
            )
        )
        comparisons.append(
            (
                "allowable_deflection_m",
                design_report.allowable_deflection_m,
                limit,
            )
        )

    expected_bending_passed = bending_utilization <= 1.0
    expected_shear_passed = shear_utilization <= 1.0
    expected_deflection_passed = (
        maximum_deflection <= limit if limit is not None else None
    )

    expected_status = (
        "PASS"
        if (
            expected_bending_passed
            and expected_shear_passed
            and expected_deflection_passed is not False
        )
        else "FAIL"
    )

    boolean_comparisons = (
        ("bending_passed", design_report.bending_passed, expected_bending_passed),
        ("shear_passed", design_report.shear_passed, expected_shear_passed),
        (
            "deflection_passed",
            design_report.deflection_passed,
            expected_deflection_passed,
        ),
    )

    checks = []

    for name, actual, expected in comparisons:
        actual_valid = is_finite_number(actual)

        if actual_valid:
            actual_value = float(actual)
            passed = math.isclose(
                actual_value,
                expected,
                rel_tol=tolerance,
                abs_tol=0.0,
            )
            difference = abs(actual_value - expected)
            residual = difference if math.isfinite(difference) else None
        else:
            residual = None
            passed = False
            actual_value = None

        checks.append(
            StructuralVerificationCheck(
                name=name,
                passed=passed,
                actual=actual_value,
                expected=float(expected),
                residual=residual,
            )
        )

    for name, actual, expected in boolean_comparisons:
        passed = actual is expected
        checks.append(
            StructuralVerificationCheck(
                name=name,
                passed=passed,
                actual=float(actual) if isinstance(actual, bool) else None,
                expected=float(expected) if isinstance(expected, bool) else None,
                residual=0.0 if passed else None,
            )
        )

    if limit is None:
        utilization_absent = design_report.deflection_utilization is None
        allowable_absent = design_report.allowable_deflection_m is None

        checks.append(
            StructuralVerificationCheck(
                name="deflection_utilization_absent",
                passed=utilization_absent,
                actual=None,
                expected=None,
                residual=0.0 if utilization_absent else None,
            )
        )
        checks.append(
            StructuralVerificationCheck(
                name="allowable_deflection_absent",
                passed=allowable_absent,
                actual=None,
                expected=None,
                residual=0.0 if allowable_absent else None,
            )
        )

    status_passed = design_report.status == expected_status
    checks.append(
        StructuralVerificationCheck(
            name="overall_status",
            passed=status_passed,
            actual=float(design_report.status == "PASS"),
            expected=float(expected_status == "PASS"),
            residual=0.0 if status_passed else 1.0,
        )
    )

    checks_tuple = tuple(checks)

    return StructuralVerificationReport(
        passed=all(check.passed for check in checks_tuple),
        checks=checks_tuple,
    )
