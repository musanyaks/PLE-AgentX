"""Independent verification checks for simply supported UDL beams."""

from dataclasses import dataclass
import math

from agent.engineering.beam import BeamResult
from agent.engineering.validation import (
    is_finite_number,
    MAX_VERIFICATION_TOLERANCE,
)


@dataclass(frozen=True)
class VerificationCheck:
    name: str
    passed: bool
    actual: float
    expected: float
    residual: float


@dataclass(frozen=True)
class BeamVerificationReport:
    passed: bool
    checks: tuple[VerificationCheck, ...]

    @property
    def failed_checks(self) -> tuple[VerificationCheck, ...]:
        return tuple(check for check in self.checks if not check.passed)


def verify_simply_supported_udl(
    span_m: float,
    udl_n_per_m: float,
    elastic_modulus_pa: float,
    second_moment_area_m4: float,
    result: BeamResult,
    tolerance: float = 1e-8,
) -> BeamVerificationReport:
    """Verify beam results against independently calculated theory."""

    if not isinstance(result, BeamResult):
        raise TypeError("result must be a BeamResult.")

    inputs = {
        "span_m": span_m,
        "udl_n_per_m": udl_n_per_m,
        "elastic_modulus_pa": elastic_modulus_pa,
        "second_moment_area_m4": second_moment_area_m4,
        "tolerance": tolerance,
    }

    for name, value in inputs.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} must be numeric.")

        if not is_finite_number(value):
            raise ValueError(f"{name} must be finite.")

    if span_m <= 0 or elastic_modulus_pa <= 0:
        raise ValueError("Span and elastic modulus must be positive.")

    if second_moment_area_m4 <= 0:
        raise ValueError("Second moment of area must be positive.")

    if udl_n_per_m < 0:
        raise ValueError("UDL cannot be negative.")

    if tolerance <= 0 or tolerance > MAX_VERIFICATION_TOLERANCE:
        raise ValueError(
            "Tolerance must be positive and no greater than 0.01."
        )

    try:
        total_load = udl_n_per_m * span_m
        expected_reaction = total_load / 2
        expected_moment = udl_n_per_m * span_m**2 / 8
        expected_deflection = (
            5 * udl_n_per_m * span_m**4
            / (384 * elastic_modulus_pa * second_moment_area_m4)
        )
        expected_moment_balance = total_load * span_m / 2
    except OverflowError as exc:
        raise ValueError("Verification inputs caused arithmetic overflow.") from exc

    expected_values = {
        "total_load": total_load,
        "reaction": expected_reaction,
        "moment": expected_moment,
        "deflection": expected_deflection,
        "moment_balance": expected_moment_balance,
    }

    for name, value in expected_values.items():
        if not is_finite_number(value):
            raise ValueError(
                f"Expected {name} is not finite. Check input magnitudes."
            )

    actual_vertical_balance = (
        result.left_reaction_n + result.right_reaction_n
    )
    actual_moment_balance = result.right_reaction_n * span_m

    comparisons = (
        ("span", result.span_m, span_m),
        ("total_load", result.total_load_n, total_load),
        ("vertical_equilibrium", actual_vertical_balance, total_load),
        ("moment_equilibrium", actual_moment_balance, expected_moment_balance),
        ("left_reaction", result.left_reaction_n, expected_reaction),
        ("right_reaction", result.right_reaction_n, expected_reaction),
        ("maximum_shear", result.maximum_shear_n, expected_reaction),
        ("maximum_moment", result.maximum_moment_nm, expected_moment),
        ("maximum_deflection", result.maximum_deflection_m, expected_deflection),
    )

    checks = []

    for name, actual, expected in comparisons:
        actual_is_valid = (
            not isinstance(actual, bool)
            and isinstance(actual, (int, float))
            and is_finite_number(actual)
        )

        if actual_is_valid:
            residual = abs(actual - expected)
            passed = math.isclose(actual, expected, rel_tol=tolerance, abs_tol=0.0)
            actual_value = float(actual)
        else:
            residual = math.inf
            passed = False
            actual_value = math.nan

        checks.append(
            VerificationCheck(
                name=name,
                passed=passed,
                actual=actual_value,
                expected=float(expected),
                residual=residual,
            )
        )

    checks_tuple = tuple(checks)

    return BeamVerificationReport(
        passed=all(check.passed for check in checks_tuple),
        checks=checks_tuple,
    )
