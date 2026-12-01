"""Validated fluid mechanics calculations with independent verification."""

from dataclasses import dataclass
from typing import Any, Callable

from agent.engineering.fluid_mechanics import (
    FluidResult,
    STANDARD_GRAVITY_M_S2,
    REFERENCE_WATER_DENSITY_KG_M3,
    calculate_bernoulli,
    calculate_continuity,
    calculate_fluid_properties,
    calculate_hydrostatic_pressure,
    calculate_reynolds_number,
    classify_flow_regime,
    calculate_darcy_friction_factor,
    calculate_darcy_weisbach_head_loss,
    calculate_minor_head_loss,
    calculate_combined_pipe_head_loss,
    calculate_equivalent_pipe_resistance_series,
    calculate_equivalent_pipe_resistance_parallel,
)
from agent.engineering.validation import (
    MAX_VERIFICATION_TOLERANCE,
    ParameterSpec,
    ValidationIssue,
    ValidationReport,
    is_finite_number,
    validate_parameters,
)
from agent.verification.fluid_checks import (
    FluidVerificationReport,
    verify_fluid_result,
)


@dataclass(frozen=True)
class FluidQualityReport:
    """Auditable fluid mechanics calculation and verification outcome."""

    status: str
    method: str
    validation: ValidationReport
    result: FluidResult | None = None
    verification: FluidVerificationReport | None = None
    error: str | None = None

    @property
    def passed(self) -> bool:
        return self.status == "PASS"


FLUID_SPECIFICATIONS = {
    "fluid_properties": (
        ParameterSpec("density_kg_m3", numeric=True, minimum=0.0),
        ParameterSpec(
            "gravity_m_s2",
            numeric=True,
            minimum=0.0,
            required=False,
        ),
        ParameterSpec(
            "reference_density_kg_m3",
            numeric=True,
            minimum=0.0,
            required=False,
        ),
    ),
    "equivalent_pipe_resistance_series": (
        ParameterSpec("pipe_count", numeric=True, minimum=2.0, maximum=5.0),
        ParameterSpec(
            "gravity_m_s2",
            numeric=True,
            minimum=0.0,
            required=False,
        ),
    ),
    "equivalent_pipe_resistance_parallel": (
        ParameterSpec("pipe_count", numeric=True, minimum=2.0, maximum=5.0),
        ParameterSpec(
            "gravity_m_s2",
            numeric=True,
            minimum=0.0,
            required=False,
        ),
    ),
    "darcy_weisbach_head_loss": (
        ParameterSpec(
            "darcy_friction_factor",
            numeric=True,
            minimum=0.0,
        ),
        ParameterSpec("pipe_length_m", numeric=True, minimum=0.0),
        ParameterSpec("pipe_diameter_m", numeric=True, minimum=0.0),
        ParameterSpec("velocity_m_s", numeric=True, minimum=0.0),
        ParameterSpec("density_kg_m3", numeric=True, minimum=0.0),
        ParameterSpec(
            "gravity_m_s2",
            numeric=True,
            minimum=0.0,
            required=False,
        ),
    ),
    "minor_head_loss": (
        ParameterSpec("loss_coefficient", numeric=True, minimum=0.0),
        ParameterSpec("velocity_m_s", numeric=True, minimum=0.0),
        ParameterSpec("density_kg_m3", numeric=True, minimum=0.0),
        ParameterSpec(
            "gravity_m_s2",
            numeric=True,
            minimum=0.0,
            required=False,
        ),
    ),
    "combined_pipe_head_loss": (
        ParameterSpec("darcy_friction_factor", numeric=True, minimum=0.0),
        ParameterSpec("pipe_length_m", numeric=True, minimum=0.0),
        ParameterSpec("pipe_diameter_m", numeric=True, minimum=0.0),
        ParameterSpec("velocity_m_s", numeric=True, minimum=0.0),
        ParameterSpec("loss_coefficients"),
        ParameterSpec("density_kg_m3", numeric=True, minimum=0.0),
        ParameterSpec(
            "gravity_m_s2",
            numeric=True,
            minimum=0.0,
            required=False,
        ),
    ),
    "darcy_friction_factor": (
        ParameterSpec("reynolds_number", numeric=True, minimum=0.0),
        ParameterSpec("absolute_roughness_m", numeric=True, minimum=0.0),
        ParameterSpec("pipe_diameter_m", numeric=True, minimum=0.0),
    ),
    "hydrostatic_pressure": (
        ParameterSpec("density_kg_m3", numeric=True, minimum=0.0),
        ParameterSpec("depth_m", numeric=True, minimum=0.0),
        ParameterSpec(
            "gravity_m_s2",
            numeric=True,
            minimum=0.0,
            required=False,
        ),
        ParameterSpec(
            "surface_gauge_pressure_pa",
            numeric=True,
            required=False,
        ),
    ),
    "continuity": (
        ParameterSpec("area_m2", numeric=True, minimum=0.0),
        ParameterSpec("velocity_m_s", numeric=True, minimum=0.0),
        ParameterSpec("density_kg_m3", numeric=True, minimum=0.0),
    ),
    "bernoulli": (
        ParameterSpec("pressure1_pa", numeric=True),
        ParameterSpec("velocity1_m_s", numeric=True, minimum=0.0),
        ParameterSpec("elevation1_m", numeric=True),
        ParameterSpec("velocity2_m_s", numeric=True, minimum=0.0),
        ParameterSpec("elevation2_m", numeric=True),
        ParameterSpec("density_kg_m3", numeric=True, minimum=0.0),
        ParameterSpec(
            "gravity_m_s2",
            numeric=True,
            minimum=0.0,
            required=False,
        ),
        ParameterSpec(
            "pump_head_m",
            numeric=True,
            minimum=0.0,
            required=False,
        ),
        ParameterSpec(
            "turbine_head_m",
            numeric=True,
            minimum=0.0,
            required=False,
        ),
        ParameterSpec(
            "head_loss_m",
            numeric=True,
            minimum=0.0,
            required=False,
        ),
    ),
    "reynolds_number": (
        ParameterSpec("density_kg_m3", numeric=True, minimum=0.0),
        ParameterSpec("velocity_m_s", numeric=True, minimum=0.0),
        ParameterSpec(
            "characteristic_diameter_m",
            numeric=True,
            minimum=0.0,
        ),
        ParameterSpec(
            "dynamic_viscosity_pa_s",
            numeric=True,
            minimum=0.0,
        ),
    ),
    "flow_regime": (
        ParameterSpec("reynolds_number", numeric=True, minimum=0.0),
    ),
}


FLUID_CALCULATORS: dict[str, Callable[..., FluidResult]] = {
    "fluid_properties": calculate_fluid_properties,
    "equivalent_pipe_resistance_series": calculate_equivalent_pipe_resistance_series,
    "equivalent_pipe_resistance_parallel": calculate_equivalent_pipe_resistance_parallel,
    "hydrostatic_pressure": calculate_hydrostatic_pressure,
    "continuity": calculate_continuity,
    "bernoulli": calculate_bernoulli,
    "reynolds_number": calculate_reynolds_number,
    "flow_regime": classify_flow_regime,
    "darcy_friction_factor": calculate_darcy_friction_factor,
    "darcy_weisbach_head_loss": calculate_darcy_weisbach_head_loss,
    "minor_head_loss": calculate_minor_head_loss,
    "combined_pipe_head_loss": calculate_combined_pipe_head_loss,
}


FLUID_DEFAULTS = {
    "fluid_properties": {
        "gravity_m_s2": STANDARD_GRAVITY_M_S2,
        "reference_density_kg_m3": REFERENCE_WATER_DENSITY_KG_M3,
    },
    "equivalent_pipe_resistance_series": {
        "gravity_m_s2": STANDARD_GRAVITY_M_S2,
    },
    "equivalent_pipe_resistance_parallel": {
        "gravity_m_s2": STANDARD_GRAVITY_M_S2,
    },
    "minor_head_loss": {
        "gravity_m_s2": STANDARD_GRAVITY_M_S2,
    },
    "combined_pipe_head_loss": {
        "gravity_m_s2": STANDARD_GRAVITY_M_S2,
    },
    "hydrostatic_pressure": {
        "gravity_m_s2": STANDARD_GRAVITY_M_S2,
        "surface_gauge_pressure_pa": 0.0,
    },
    "darcy_weisbach_head_loss": {
        "gravity_m_s2": STANDARD_GRAVITY_M_S2,
    },
    "darcy_friction_factor": {},
    "reynolds_number": {},
    "flow_regime": {},
    "continuity": {},
    "bernoulli": {
        "gravity_m_s2": STANDARD_GRAVITY_M_S2,
        "pump_head_m": 0.0,
        "turbine_head_m": 0.0,
        "head_loss_m": 0.0,
    },
}


FLUID_STRICTLY_POSITIVE = {
    "reynolds_number": {
        "density_kg_m3",
        "characteristic_diameter_m",
        "dynamic_viscosity_pa_s",
    },
    "minor_head_loss": {
        "density_kg_m3",
        "gravity_m_s2",
    },
    "combined_pipe_head_loss": {
        "darcy_friction_factor",
        "pipe_length_m",
        "pipe_diameter_m",
        "density_kg_m3",
        "gravity_m_s2",
    },
    "darcy_weisbach_head_loss": {
        "darcy_friction_factor",
        "pipe_length_m",
        "pipe_diameter_m",
        "density_kg_m3",
        "gravity_m_s2",
    },
    "darcy_friction_factor": {
        "reynolds_number",
        "pipe_diameter_m",
    },
    "equivalent_pipe_resistance_series": {"gravity_m_s2"},
    "equivalent_pipe_resistance_parallel": {"gravity_m_s2"},
    "flow_regime": set(),
    "fluid_properties": {
        "density_kg_m3",
        "gravity_m_s2",
        "reference_density_kg_m3",
    },
    "hydrostatic_pressure": {
        "density_kg_m3",
        "gravity_m_s2",
    },
    "continuity": {
        "area_m2",
        "density_kg_m3",
    },
    "bernoulli": {
        "density_kg_m3",
        "gravity_m_s2",
    },
}


def _get_fluid_specifications(
    method: str,
    parameters: dict[str, Any],
) -> tuple[ParameterSpec, ...]:
    """Build strict parameter specifications for variable pipe counts."""

    specifications = FLUID_SPECIFICATIONS[method]

    if method not in {
        "equivalent_pipe_resistance_series",
        "equivalent_pipe_resistance_parallel",
    }:
        return specifications

    pipe_count = parameters.get("pipe_count")

    if (
        isinstance(pipe_count, bool)
        or not is_finite_number(pipe_count)
        or int(pipe_count) != pipe_count
        or not 2 <= pipe_count <= 5
    ):
        return specifications

    dynamic_specifications = tuple(
        ParameterSpec(
            f"pipe_{index}_{field}",
            numeric=True,
            minimum=0.0,
        )
        for index in range(1, int(pipe_count) + 1)
        for field in ("friction_factor", "length_m", "diameter_m")
    )

    return specifications + dynamic_specifications


def _rejected(
    method: str,
    parameter: str,
    code: str,
    message: str,
) -> FluidQualityReport:
    return FluidQualityReport(
        status="REJECTED",
        method=method,
        validation=ValidationReport(
            valid=False,
            issues=(ValidationIssue(parameter, code, message),),
        ),
    )


def calculate_fluid_quantity(
    method: str,
    parameters: dict[str, Any],
    tolerance: float = 1e-8,
) -> FluidQualityReport:
    """Validate, calculate and independently verify a fluid result."""

    if (
        not isinstance(method, str)
        or method not in FLUID_SPECIFICATIONS
    ):
        return _rejected(
            str(method),
            "method",
            "unsupported_method",
            f"Unsupported fluid mechanics method: {method}",
        )

    if not isinstance(parameters, dict):
        return _rejected(
            method,
            "parameters",
            "invalid_type",
            "Parameters must be supplied as a dictionary.",
        )

    specifications = _get_fluid_specifications(method, parameters)

    validation = validate_parameters(
        parameters,
        specifications,
        reject_unknown=True,
    )

    optional_names = {
        specification.name
        for specification in specifications
        if not specification.required
    }

    issues = list(validation.issues)
    for name in optional_names:
        if name in parameters and parameters[name] is None:
            issues.append(
                ValidationIssue(
                    name,
                    "invalid_type",
                    f"Optional parameter '{name}' cannot be null when supplied.",
                )
            )

    if method == "combined_pipe_head_loss" and "loss_coefficients" in parameters:
        coefficients = parameters["loss_coefficients"]

        if not isinstance(coefficients, list):
            issues.append(
                ValidationIssue(
                    "loss_coefficients",
                    "invalid_type",
                    "Loss coefficients must be supplied as a list of numbers.",
                )
            )
        else:
            for index, coefficient in enumerate(coefficients):
                parameter_name = f"loss_coefficients[{index}]"

                if isinstance(coefficient, bool) or not isinstance(
                    coefficient, (int, float)
                ):
                    issues.append(
                        ValidationIssue(
                            parameter_name,
                            "not_numeric",
                            f"'{parameter_name}' must be a numeric value.",
                        )
                    )
                elif not is_finite_number(coefficient):
                    issues.append(
                        ValidationIssue(
                            parameter_name,
                            "not_finite",
                            f"'{parameter_name}' must be finite.",
                        )
                    )
                elif coefficient < 0:
                    issues.append(
                        ValidationIssue(
                            parameter_name,
                            "below_minimum",
                            f"'{parameter_name}' must be non-negative.",
                        )
                    )

    for name in FLUID_STRICTLY_POSITIVE[method]:
        value = parameters.get(name)

        if is_finite_number(value) and value <= 0:
            issues.append(
                ValidationIssue(
                    name,
                    "not_positive",
                    f"Parameter '{name}' must be greater than zero.",
                )
            )


    if method in {
        "equivalent_pipe_resistance_series",
        "equivalent_pipe_resistance_parallel",
    }:
        for name, value in parameters.items():
            if name.startswith("pipe_") and (
                name.endswith("_friction_factor")
                or name.endswith("_length_m")
                or name.endswith("_diameter_m")
            ):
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
        return FluidQualityReport(
            status="REJECTED",
            method=method,
            validation=validation,
        )

    # Expand optional defaults so the calculator and verifier receive
    # precisely the same explicit inputs.
    effective_parameters = dict(FLUID_DEFAULTS[method])
    effective_parameters.update(parameters)

    try:
        result = FLUID_CALCULATORS[method](**effective_parameters)
    except (TypeError, ValueError, ArithmeticError, OverflowError) as exc:
        return FluidQualityReport(
            status="FAILED",
            method=method,
            validation=validation,
            error=f"Calculation error: {exc}",
        )

    try:
        verification = verify_fluid_result(
            method=method,
            parameters=effective_parameters,
            result=result,
            tolerance=tolerance,
        )
    except (TypeError, ValueError, ArithmeticError, OverflowError) as exc:
        return FluidQualityReport(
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

        return FluidQualityReport(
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

    return FluidQualityReport(
        status="PASS",
        method=method,
        validation=validation,
        result=result,
        verification=verification,
    )
