"""Validated thermodynamics calculations with independent verification."""

from dataclasses import dataclass
from typing import Any, Callable

from agent.engineering.thermodynamics import (
    ThermodynamicsResult,
    calculate_conduction,
    calculate_convection,
    calculate_first_law_energy_balance,
    calculate_latent_heat,
    calculate_sensible_heat,
    calculate_thermal_resistance,
)
from agent.engineering.validation import (
    MAX_VERIFICATION_TOLERANCE,
    ParameterSpec,
    ValidationIssue,
    ValidationReport,
    is_finite_number,
    validate_parameters,
)
from agent.verification.thermodynamics_checks import (
    ThermodynamicsVerificationReport,
    verify_thermodynamics_result,
)


@dataclass(frozen=True)
class ThermodynamicsQualityReport:
    """Auditable thermodynamics calculation and verification outcome."""

    status: str
    method: str
    validation: ValidationReport
    result: ThermodynamicsResult | None = None
    verification: ThermodynamicsVerificationReport | None = None
    error: str | None = None

    @property
    def passed(self) -> bool:
        return self.status == "PASS"


THERMODYNAMICS_SPECIFICATIONS = {
    "sensible_heat": (
        ParameterSpec("mass_kg", numeric=True, minimum=0.0),
        ParameterSpec(
            "specific_heat_capacity_j_kg_k",
            numeric=True,
            minimum=0.0,
        ),
        ParameterSpec(
            "initial_temperature_k",
            numeric=True,
            minimum=0.0,
        ),
        ParameterSpec(
            "final_temperature_k",
            numeric=True,
            minimum=0.0,
        ),
    ),
    "latent_heat": (
        ParameterSpec("mass_kg", numeric=True, minimum=0.0),
        ParameterSpec(
            "latent_heat_j_kg",
            numeric=True,
            minimum=0.0,
        ),
        ParameterSpec(
            "direction",
            allowed_values=("absorbed", "released"),
        ),
    ),
    "conduction": (
        ParameterSpec("hot_temperature_k", numeric=True, minimum=0.0),
        ParameterSpec("cold_temperature_k", numeric=True, minimum=0.0),
        ParameterSpec(
            "conductivity_w_m_k",
            numeric=True,
            minimum=0.0,
        ),
        ParameterSpec("area_m2", numeric=True, minimum=0.0),
        ParameterSpec("thickness_m", numeric=True, minimum=0.0),
    ),
    "convection": (
        ParameterSpec("surface_temperature_k", numeric=True, minimum=0.0),
        ParameterSpec("fluid_temperature_k", numeric=True, minimum=0.0),
        ParameterSpec(
            "convection_coefficient_w_m2_k",
            numeric=True,
            minimum=0.0,
        ),
        ParameterSpec("area_m2", numeric=True, minimum=0.0),
    ),
    "thermal_resistance": (
        ParameterSpec("hot_temperature_k", numeric=True, minimum=0.0),
        ParameterSpec("cold_temperature_k", numeric=True, minimum=0.0),
        ParameterSpec("resistances_k_w"),
    ),
    "first_law_energy_balance": (
        ParameterSpec("heat_added_j", numeric=True),
        ParameterSpec("work_done_by_system_j", numeric=True),
    ),
}


THERMODYNAMICS_CALCULATORS: dict[
    str, Callable[..., ThermodynamicsResult]
] = {
    "sensible_heat": calculate_sensible_heat,
    "latent_heat": calculate_latent_heat,
    "conduction": calculate_conduction,
    "convection": calculate_convection,
    "thermal_resistance": calculate_thermal_resistance,
    "first_law_energy_balance": calculate_first_law_energy_balance,
}


STRICTLY_POSITIVE = {
    "sensible_heat": {
        "mass_kg",
        "specific_heat_capacity_j_kg_k",
    },
    "latent_heat": {
        "mass_kg",
        "latent_heat_j_kg",
    },
    "conduction": {
        "conductivity_w_m_k",
        "area_m2",
        "thickness_m",
    },
    "convection": {
        "convection_coefficient_w_m2_k",
        "area_m2",
    },
    "thermal_resistance": {
    },
    "first_law_energy_balance": set(),
}


def _rejected(
    method: str,
    parameter: str,
    code: str,
    message: str,
) -> ThermodynamicsQualityReport:
    return ThermodynamicsQualityReport(
        status="REJECTED",
        method=method,
        validation=ValidationReport(
            valid=False,
            issues=(ValidationIssue(parameter, code, message),),
        ),
    )


def calculate_thermodynamics_quantity(
    method: str,
    parameters: dict[str, Any],
    tolerance: float = 1e-8,
) -> ThermodynamicsQualityReport:
    """Validate, calculate and independently verify a thermodynamics result."""

    if (
        not isinstance(method, str)
        or method not in THERMODYNAMICS_SPECIFICATIONS
    ):
        return _rejected(
            str(method),
            "method",
            "unsupported_method",
            f"Unsupported thermodynamics method: {method}",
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
        THERMODYNAMICS_SPECIFICATIONS[method],
        reject_unknown=True,
    )

    issues = list(validation.issues)

    # Validate the thermal-resistance array independently of scalar inputs.
    if method == "thermal_resistance" and "resistances_k_w" in parameters:
        resistances = parameters["resistances_k_w"]

        if not isinstance(resistances, list) or not resistances:
            issues.append(
                ValidationIssue(
                    "resistances_k_w",
                    "invalid_collection",
                    "Thermal resistances must be supplied as a non-empty list.",
                )
            )
        else:
            for index, value in enumerate(resistances):
                if not is_finite_number(value) or value <= 0:
                    issues.append(
                        ValidationIssue(
                            f"resistances_k_w[{index}]",
                            "invalid_resistance",
                            "Every thermal resistance must be finite and positive.",
                        )
                    )

    # Enforce strict positivity for quantities that cannot physically be zero.
    for name in STRICTLY_POSITIVE[method]:
        value = parameters.get(name)

        if is_finite_number(value) and value <= 0:
            issues.append(
                ValidationIssue(
                    name,
                    "not_positive",
                    f"Parameter '{name}' must be greater than zero.",
                )
            )

    # Heat-transfer direction requires the hot boundary to exceed the cold one.
    if method in {"conduction", "thermal_resistance"}:
        hot = parameters.get("hot_temperature_k")
        cold = parameters.get("cold_temperature_k")

        if (
            is_finite_number(hot)
            and is_finite_number(cold)
            and hot <= cold
        ):
            issues.append(
                ValidationIssue(
                    "hot_temperature_k",
                    "invalid_temperature_order",
                    "Hot temperature must exceed cold temperature.",
                )
            )

    # Validate the independent-verification tolerance.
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
        return ThermodynamicsQualityReport(
            status="REJECTED",
            method=method,
            validation=validation,
        )

    effective_parameters = dict(parameters)

    try:
        result = THERMODYNAMICS_CALCULATORS[method](
            **effective_parameters
        )
    except (TypeError, ValueError, ArithmeticError, OverflowError) as exc:
        return ThermodynamicsQualityReport(
            status="FAILED",
            method=method,
            validation=validation,
            error=f"Calculation error: {exc}",
        )

    try:
        verification = verify_thermodynamics_result(
            method=method,
            parameters=effective_parameters,
            result=result,
            tolerance=tolerance,
        )
    except (TypeError, ValueError, ArithmeticError, OverflowError) as exc:
        return ThermodynamicsQualityReport(
            status="FAILED",
            method=method,
            validation=validation,
            result=result,
            error=f"Verification error: {exc}",
        )

    if not verification.passed:
        failed_checks = [
            check.name
            for check in verification.checks
            if not check.passed
        ]

        return ThermodynamicsQualityReport(
            status="FAILED",
            method=method,
            validation=validation,
            result=result,
            verification=verification,
            error=(
                verification.error
                or "Independent verification failed: "
                + ", ".join(failed_checks)
            ),
        )

    return ThermodynamicsQualityReport(
        status="PASS",
        method=method,
        validation=validation,
        result=result,
        verification=verification,
    )
