"""Independent verification of fluid mechanics calculations."""

from dataclasses import dataclass
import math
from typing import Any

from agent.engineering.fluid_mechanics import FluidResult
from agent.engineering.validation import (
    MAX_VERIFICATION_TOLERANCE,
    is_finite_number,
)


@dataclass(frozen=True)
class FluidVerificationCheck:
    name: str
    passed: bool
    expected: Any
    actual: Any
    residual: float | None
    message: str


@dataclass(frozen=True)
class FluidVerificationReport:
    method: str
    passed: bool
    checks: tuple[FluidVerificationCheck, ...]
    error: str | None = None


def _compare(
    name: str,
    expected: float,
    actual: Any,
    tolerance: float,
) -> FluidVerificationCheck:
    """Compare one reported quantity with an independent result."""

    if not is_finite_number(expected):
        return FluidVerificationCheck(
            name, False, expected, actual, None,
            "Independent expected value is not finite.",
        )

    if not is_finite_number(actual):
        return FluidVerificationCheck(
            name, False, expected, actual, None,
            "Reported value is missing, non-numeric or non-finite.",
        )

    residual = abs(float(actual) - float(expected))
    passed = math.isclose(
        float(actual),
        float(expected),
        rel_tol=tolerance,
        abs_tol=tolerance * 1e-12,
    )

    return FluidVerificationCheck(
        name=name,
        passed=passed,
        expected=float(expected),
        actual=float(actual),
        residual=residual,
        message=(
            "Independent calculation agrees."
            if passed
            else "Reported quantity differs from independent calculation."
        ),
    )


def _compare_categorical(
    name: str,
    expected: str,
    actual: Any,
) -> FluidVerificationCheck:
    """Compare categorical results using exact string equality."""

    if not isinstance(expected, str) or not expected.strip():
        return FluidVerificationCheck(
            name, False, expected, actual, None,
            "Independent expected category is invalid.",
        )

    if not isinstance(actual, str) or not actual.strip():
        return FluidVerificationCheck(
            name, False, expected, actual, None,
            "Reported category is missing or invalid.",
        )

    passed = actual == expected

    return FluidVerificationCheck(
        name=name,
        passed=passed,
        expected=expected,
        actual=actual,
        residual=None,
        message=(
            "Independent classification agrees."
            if passed
            else "Reported classification differs from independent classification."
        ),
    )


def _independent_positive_float_from_log(
    log_value: float,
    quantity_name: str,
) -> float:
    """Convert a log-domain result to a representable positive float."""

    minimum_positive = math.nextafter(0.0, 1.0)
    maximum_finite = float.fromhex("0x1.fffffffffffffp+1023")

    if (
        not math.isfinite(log_value)
        or log_value < math.log(minimum_positive)
        or log_value > math.log(maximum_finite)
    ):
        raise ArithmeticError(
            f"{quantity_name} is outside the representable positive float range."
        )

    value = math.exp(log_value)

    if not math.isfinite(value) or value <= 0.0:
        raise ArithmeticError(
            f"{quantity_name} is non-finite or non-positive."
        )

    return value


def _failed_report(method: str, error: str) -> FluidVerificationReport:
    return FluidVerificationReport(
        method=method,
        passed=False,
        checks=(),
        error=error,
    )


def verify_fluid_result(
    method: str,
    parameters: dict[str, Any],
    result: FluidResult,
    tolerance: float = 1e-9,
) -> FluidVerificationReport:
    """Independently verify a fluid mechanics result."""

    if not isinstance(method, str) or not method:
        return _failed_report("unknown", "Method must be a non-empty string.")

    if not isinstance(parameters, dict):
        return _failed_report(method, "Parameters must be a dictionary.")

    if (
        not is_finite_number(tolerance)
        or tolerance <= 0
        or tolerance > MAX_VERIFICATION_TOLERANCE
    ):
        return _failed_report(
            method,
            "Tolerance must be finite, positive and no greater than 0.01.",
        )

    if not isinstance(result, FluidResult):
        return _failed_report(method, "Result must be a FluidResult.")

    if result.method != method:
        return _failed_report(
            method,
            "Result method does not match requested verification method.",
        )

    if not isinstance(result.quantities, dict):
        return _failed_report(method, "Result quantities must be a dictionary.")

    if not isinstance(result.units, dict):
        return _failed_report(method, "Result units must be a dictionary.")

    if not isinstance(result.assumptions, tuple) or not result.assumptions:
        return _failed_report(
            method,
            "Result assumptions must be a non-empty tuple.",
        )

    for assumption in result.assumptions:
        if not isinstance(assumption, str) or not assumption.strip():
            return _failed_report(
                method,
                "Every assumption must be a non-empty string.",
            )

    checks: list[FluidVerificationCheck] = []

    try:
        if method == "fluid_properties":
            allowed = {
                "density_kg_m3",
                "gravity_m_s2",
                "reference_density_kg_m3",
            }
            if set(parameters) != allowed:
                return _failed_report(
                    method,
                    f"Expected exactly these parameters: {sorted(allowed)}.",
                )

            density = parameters["density_kg_m3"]
            gravity = parameters["gravity_m_s2"]
            reference = parameters["reference_density_kg_m3"]

            if not all(
                is_finite_number(value) and value > 0
                for value in (density, gravity, reference)
            ):
                return _failed_report(method, "Inputs must be finite and positive.")

            expected = {
                "density_kg_m3": float(density),
                "gravity_m_s2": float(gravity),
                "reference_density_kg_m3": float(reference),
                "specific_weight_n_m3": density * gravity,
                "specific_gravity": density / reference,
            }
            expected_units = {
                "density_kg_m3": "kg/m^3",
                "gravity_m_s2": "m/s^2",
                "reference_density_kg_m3": "kg/m^3",
                "specific_weight_n_m3": "N/m^3",
                "specific_gravity": "dimensionless",
            }

        elif method == "minor_head_loss":
            required = {
                "loss_coefficient",
                "velocity_m_s",
                "density_kg_m3",
                "gravity_m_s2",
            }

            if set(parameters) != required:
                return _failed_report(
                    method,
                    f"Expected exactly these parameters: {sorted(required)}.",
                )

            loss_coefficient = parameters["loss_coefficient"]
            velocity = parameters["velocity_m_s"]
            density = parameters["density_kg_m3"]
            gravity = parameters["gravity_m_s2"]

            if not (
                is_finite_number(loss_coefficient)
                and loss_coefficient >= 0
            ):
                return _failed_report(
                    method,
                    "Loss coefficient must be finite and non-negative.",
                )

            if not (
                is_finite_number(velocity)
                and velocity >= 0
            ):
                return _failed_report(
                    method,
                    "Mean velocity must be finite and non-negative.",
                )

            if not all(
                is_finite_number(value) and value > 0
                for value in (density, gravity)
            ):
                return _failed_report(
                    method,
                    "Density and gravity must be finite and positive.",
                )

            # Independent minor head-loss calculation.
            minor_head_loss = (
                loss_coefficient
                * (velocity ** 2)
                / (2.0 * gravity)
            )

            # Independent pressure-drop calculation.
            pressure_drop = density * gravity * minor_head_loss

            if not all(
                math.isfinite(value)
                for value in (minor_head_loss, pressure_drop)
            ):
                return _failed_report(
                    method,
                    "Independent minor head-loss or pressure-drop "
                    "result is non-finite.",
                )

            expected = {
                "loss_coefficient": float(loss_coefficient),
                "velocity_m_s": float(velocity),
                "density_kg_m3": float(density),
                "gravity_m_s2": float(gravity),
                "minor_head_loss_m": minor_head_loss,
                "pressure_drop_pa": pressure_drop,
            }

            expected_units = {
                "loss_coefficient": "dimensionless",
                "velocity_m_s": "m/s",
                "density_kg_m3": "kg/m^3",
                "gravity_m_s2": "m/s^2",
                "minor_head_loss_m": "m",
                "pressure_drop_pa": "Pa",
            }

        elif method == "hydrostatic_pressure":
            allowed = {
                "density_kg_m3",
                "depth_m",
                "gravity_m_s2",
                "surface_gauge_pressure_pa",
            }
            if set(parameters) != allowed:
                return _failed_report(
                    method,
                    f"Expected exactly these parameters: {sorted(allowed)}.",
                )

            density = parameters["density_kg_m3"]
            depth = parameters["depth_m"]
            gravity = parameters["gravity_m_s2"]
            surface = parameters["surface_gauge_pressure_pa"]

            if not all(
                is_finite_number(value) and value > 0
                for value in (density, gravity)
            ):
                return _failed_report(method, "Density and gravity must be positive.")

            if not is_finite_number(depth) or depth < 0:
                return _failed_report(method, "Depth must be finite and non-negative.")

            if not is_finite_number(surface):
                return _failed_report(method, "Surface pressure must be finite.")

            increase = density * gravity * depth
            expected = {
                "density_kg_m3": float(density),
                "depth_m": float(depth),
                "gravity_m_s2": float(gravity),
                "surface_gauge_pressure_pa": float(surface),
                "pressure_increase_pa": increase,
                "bottom_gauge_pressure_pa": surface + increase,
            }
            expected_units = {
                "density_kg_m3": "kg/m^3",
                "depth_m": "m",
                "gravity_m_s2": "m/s^2",
                "surface_gauge_pressure_pa": "Pa",
                "pressure_increase_pa": "Pa",
                "bottom_gauge_pressure_pa": "Pa",
            }

        elif method == "continuity":
            allowed = {
                "area_m2",
                "velocity_m_s",
                "density_kg_m3",
            }
            if set(parameters) != allowed:
                return _failed_report(
                    method,
                    f"Expected exactly these parameters: {sorted(allowed)}.",
                )

            area = parameters["area_m2"]
            velocity = parameters["velocity_m_s"]
            density = parameters["density_kg_m3"]

            if not all(
                is_finite_number(value) and value > 0
                for value in (area, density)
            ):
                return _failed_report(
                    method,
                    "Area and density must be finite and positive.",
                )

            if not is_finite_number(velocity) or velocity < 0:
                return _failed_report(
                    method,
                    "Velocity must be finite and non-negative.",
                )

            volume_flow = area * velocity
            mass_flow = density * volume_flow

            expected = {
                "area_m2": float(area),
                "velocity_m_s": float(velocity),
                "density_kg_m3": float(density),
                "volumetric_flow_m3_s": volume_flow,
                "mass_flow_kg_s": mass_flow,
            }
            expected_units = {
                "area_m2": "m^2",
                "velocity_m_s": "m/s",
                "density_kg_m3": "kg/m^3",
                "volumetric_flow_m3_s": "m^3/s",
                "mass_flow_kg_s": "kg/s",
            }

        elif method == "reynolds_number":
            required = {
                "density_kg_m3",
                "velocity_m_s",
                "characteristic_diameter_m",
                "dynamic_viscosity_pa_s",
            }

            if set(parameters) != required:
                return _failed_report(
                    method,
                    f"Expected exactly these parameters: {sorted(required)}.",
                )

            density = parameters["density_kg_m3"]
            velocity = parameters["velocity_m_s"]
            diameter = parameters["characteristic_diameter_m"]
            viscosity = parameters["dynamic_viscosity_pa_s"]

            if not all(
                is_finite_number(value) and value > 0
                for value in (density, diameter, viscosity)
            ):
                return _failed_report(
                    method,
                    "Density, diameter and dynamic viscosity must be finite and positive.",
                )

            if not (
                is_finite_number(velocity) and velocity >= 0
            ):
                return _failed_report(
                    method,
                    "Velocity must be finite and non-negative.",
                )

            # Independent Reynolds-number calculation.
            reynolds_number = (
                density * velocity * diameter / viscosity
            )

            expected = {
                "density_kg_m3": float(density),
                "velocity_m_s": float(velocity),
                "characteristic_diameter_m": float(diameter),
                "dynamic_viscosity_pa_s": float(viscosity),
                "reynolds_number": reynolds_number,
            }

            expected_units = {
                "density_kg_m3": "kg/m^3",
                "velocity_m_s": "m/s",
                "characteristic_diameter_m": "m",
                "dynamic_viscosity_pa_s": "Pa*s",
                "reynolds_number": "dimensionless",
            }

        elif method == "flow_regime":
            allowed = {"reynolds_number"}
            if set(parameters) != allowed:
                return _failed_report(
                    method,
                    f"Expected exactly these parameters: {sorted(allowed)}.",
                )

            reynolds_number = parameters["reynolds_number"]

            if not (
                is_finite_number(reynolds_number)
                and reynolds_number >= 0
            ):
                return _failed_report(
                    method,
                    "Reynolds number must be finite and non-negative.",
                )

            # Independent classification; do not call the production
            # classify_flow_regime() function.
            if reynolds_number < 2300:
                expected_regime = "laminar"
            elif reynolds_number <= 4000:
                expected_regime = "transitional"
            else:
                expected_regime = "turbulent"

            expected = {
                "reynolds_number": float(reynolds_number),
                "flow_regime": expected_regime,
            }

            expected_units = {
                "reynolds_number": "dimensionless",
                "flow_regime": "classification",
            }

        elif method == "darcy_friction_factor":
            required = {
                "reynolds_number",
                "absolute_roughness_m",
                "pipe_diameter_m",
            }

            if set(parameters) != required:
                return _failed_report(
                    method,
                    f"Expected exactly these parameters: {sorted(required)}.",
                )

            reynolds_number = parameters["reynolds_number"]
            absolute_roughness = parameters["absolute_roughness_m"]
            diameter = parameters["pipe_diameter_m"]

            if not (
                is_finite_number(reynolds_number)
                and reynolds_number > 0
            ):
                return _failed_report(
                    method,
                    "Reynolds number must be finite and positive.",
                )

            if not (
                is_finite_number(absolute_roughness)
                and absolute_roughness >= 0
            ):
                return _failed_report(
                    method,
                    "Absolute roughness must be finite and non-negative.",
                )

            if not (
                is_finite_number(diameter)
                and diameter > 0
            ):
                return _failed_report(
                    method,
                    "Pipe diameter must be finite and positive.",
                )

            relative_roughness = absolute_roughness / diameter

            if not math.isfinite(relative_roughness):
                return _failed_report(
                    method,
                    "Relative roughness must be finite.",
                )

            if reynolds_number < 2300:
                # Independent fully developed laminar pipe relation.
                friction_factor = 64.0 / reynolds_number
                flow_regime = "laminar"
                correlation = "laminar_64_over_re"

            elif reynolds_number <= 4000:
                return _failed_report(
                    method,
                    "Transitional flow is outside the supported model.",
                )

            else:
                if not 5000 <= reynolds_number <= 1e8:
                    return _failed_report(
                        method,
                        "Swamee-Jain requires Reynolds number "
                        "between 5000 and 100000000.",
                    )

                if not 1e-6 <= relative_roughness <= 0.05:
                    return _failed_report(
                        method,
                        "Swamee-Jain requires relative roughness "
                        "between 1e-6 and 0.05.",
                    )

                # Independent Swamee-Jain calculation.
                logarithm_argument = (
                    relative_roughness / 3.7
                    + 5.74 / (reynolds_number ** 0.9)
                )

                friction_factor = (
                    0.25 / (math.log10(logarithm_argument) ** 2)
                )

                flow_regime = "turbulent"
                correlation = "swamee_jain_1976"

            expected = {
                "reynolds_number": float(reynolds_number),
                "absolute_roughness_m": float(absolute_roughness),
                "pipe_diameter_m": float(diameter),
                "relative_roughness": relative_roughness,
                "friction_factor": friction_factor,
                "flow_regime": flow_regime,
                "correlation": correlation,
            }

            expected_units = {
                "reynolds_number": "dimensionless",
                "absolute_roughness_m": "m",
                "pipe_diameter_m": "m",
                "relative_roughness": "dimensionless",
                "friction_factor": "dimensionless",
                "flow_regime": "classification",
                "correlation": "model",
            }


        elif method == "darcy_weisbach_head_loss":
            required = {
                "darcy_friction_factor",
                "pipe_length_m",
                "pipe_diameter_m",
                "velocity_m_s",
                "density_kg_m3",
                "gravity_m_s2",
            }

            if set(parameters) != required:
                return _failed_report(
                    method,
                    f"Expected exactly these parameters: {sorted(required)}.",
                )

            friction_factor = parameters["darcy_friction_factor"]
            length = parameters["pipe_length_m"]
            diameter = parameters["pipe_diameter_m"]
            velocity = parameters["velocity_m_s"]
            density = parameters["density_kg_m3"]
            gravity = parameters["gravity_m_s2"]

            if not all(
                is_finite_number(value) and value > 0
                for value in (
                    friction_factor,
                    length,
                    diameter,
                    density,
                    gravity,
                )
            ):
                return _failed_report(
                    method,
                    "Friction factor, pipe dimensions, density and gravity "
                    "must be finite and positive.",
                )

            if not (
                is_finite_number(velocity)
                and velocity >= 0
            ):
                return _failed_report(
                    method,
                    "Mean velocity must be finite and non-negative.",
                )

            # Independent Darcy-Weisbach calculation in the log domain.
            # Handle zero velocity separately because log(0) is undefined.
            if velocity == 0:
                friction_head_loss = 0.0
                pressure_drop = 0.0
            else:
                log_velocity_squared = 2.0 * math.log(float(velocity))

                log_head_loss = (
                    math.log(float(friction_factor))
                    + math.log(float(length))
                    - math.log(float(diameter))
                    + log_velocity_squared
                    - math.log(2.0)
                    - math.log(float(gravity))
                )

                friction_head_loss = _independent_positive_float_from_log(
                    log_head_loss,
                    "Darcy-Weisbach friction head loss",
                )

                # Algebraically cancel gravity to avoid intermediate overflow.
                log_pressure_drop = (
                    math.log(float(density))
                    + math.log(float(friction_factor))
                    + math.log(float(length))
                    + log_velocity_squared
                    - math.log(2.0)
                    - math.log(float(diameter))
                )

                pressure_drop = _independent_positive_float_from_log(
                    log_pressure_drop,
                    "Darcy-Weisbach pressure drop",
                )

            if not all(
                math.isfinite(value)
                for value in (friction_head_loss, pressure_drop)
            ):
                return _failed_report(
                    method,
                    "Independent Darcy-Weisbach head-loss or "
                    "pressure-drop result is non-finite.",
                )

            expected = {
                "darcy_friction_factor": float(friction_factor),
                "pipe_length_m": float(length),
                "pipe_diameter_m": float(diameter),
                "velocity_m_s": float(velocity),
                "density_kg_m3": float(density),
                "gravity_m_s2": float(gravity),
                "friction_head_loss_m": friction_head_loss,
                "pressure_drop_pa": pressure_drop,
            }

            expected_units = {
                "darcy_friction_factor": "dimensionless",
                "pipe_length_m": "m",
                "pipe_diameter_m": "m",
                "velocity_m_s": "m/s",
                "density_kg_m3": "kg/m^3",
                "gravity_m_s2": "m/s^2",
                "friction_head_loss_m": "m",
                "pressure_drop_pa": "Pa",
            }

        elif method == "combined_pipe_head_loss":
            required = {
                "darcy_friction_factor",
                "pipe_length_m",
                "pipe_diameter_m",
                "velocity_m_s",
                "loss_coefficients",
                "density_kg_m3",
                "gravity_m_s2",
            }

            if set(parameters) != required:
                return _failed_report(
                    method,
                    f"Expected exactly these parameters: {sorted(required)}.",
                )

            friction_factor = parameters["darcy_friction_factor"]
            length = parameters["pipe_length_m"]
            diameter = parameters["pipe_diameter_m"]
            velocity = parameters["velocity_m_s"]
            coefficients = parameters["loss_coefficients"]
            density = parameters["density_kg_m3"]
            gravity = parameters["gravity_m_s2"]

            if not all(
                is_finite_number(value) and value > 0
                for value in (
                    friction_factor,
                    length,
                    diameter,
                    density,
                    gravity,
                )
            ):
                return _failed_report(
                    method,
                    "Friction factor, pipe dimensions, density and gravity "
                    "must be finite and positive.",
                )

            if not (
                is_finite_number(velocity)
                and velocity >= 0
            ):
                return _failed_report(
                    method,
                    "Mean velocity must be finite and non-negative.",
                )

            if not isinstance(coefficients, list):
                return _failed_report(
                    method,
                    "Loss coefficients must be supplied as a list.",
                )

            for index, coefficient in enumerate(coefficients):
                if isinstance(coefficient, bool) or not isinstance(
                    coefficient, (int, float)
                ):
                    return _failed_report(
                        method,
                        f"Loss coefficient at index {index} must be numeric.",
                    )

                if not math.isfinite(coefficient) or coefficient < 0:
                    return _failed_report(
                        method,
                        f"Loss coefficient at index {index} must be finite "
                        "and non-negative.",
                    )

            # Independently reconstruct the Darcy major-loss coefficient.
            log_major_coefficient = (
                math.log(float(friction_factor))
                + math.log(float(length))
                - math.log(float(diameter))
            )
            major_coefficient = _independent_positive_float_from_log(
                log_major_coefficient,
                "Major-loss coefficient",
            )

            # Sum local loss coefficients independently and accurately.
            minor_coefficient = math.fsum(
                float(value) for value in coefficients
            )
            total_coefficient = math.fsum(
                (major_coefficient, minor_coefficient)
            )

            if not all(
                math.isfinite(value) and value >= 0
                for value in (
                    major_coefficient,
                    minor_coefficient,
                    total_coefficient,
                )
            ):
                return _failed_report(
                    method,
                    "Independent loss coefficients are non-finite or invalid.",
                )

            # Independently calculate head losses. Zero velocity is handled
            # explicitly to avoid taking the logarithm of zero.
            if velocity == 0:
                major_head_loss = 0.0
                minor_head_loss = 0.0
                total_head_loss = 0.0
                pressure_drop = 0.0
            else:
                log_dynamic_head = (
                    2.0 * math.log(float(velocity))
                    - math.log(2.0)
                    - math.log(float(gravity))
                )

                major_head_loss = _independent_positive_float_from_log(
                    log_major_coefficient + log_dynamic_head,
                    "Major head loss",
                )

                if minor_coefficient == 0:
                    minor_head_loss = 0.0
                else:
                    minor_head_loss = _independent_positive_float_from_log(
                        math.log(minor_coefficient) + log_dynamic_head,
                        "Minor head loss",
                    )

                total_head_loss = _independent_positive_float_from_log(
                    math.log(total_coefficient) + log_dynamic_head,
                    "Total head loss",
                )

                # Cancel gravity algebraically in the pressure equation.
                pressure_drop = _independent_positive_float_from_log(
                    math.log(float(density))
                    + math.log(total_coefficient)
                    + 2.0 * math.log(float(velocity))
                    - math.log(2.0),
                    "Combined pressure drop",
                )

            if not all(
                math.isfinite(value)
                for value in (
                    major_head_loss,
                    minor_head_loss,
                    total_head_loss,
                    pressure_drop,
                )
            ):
                return _failed_report(
                    method,
                    "Independent combined head-loss or pressure-drop "
                    "result is non-finite.",
                )

            expected = {
                "darcy_friction_factor": float(friction_factor),
                "pipe_length_m": float(length),
                "pipe_diameter_m": float(diameter),
                "velocity_m_s": float(velocity),
                "density_kg_m3": float(density),
                "gravity_m_s2": float(gravity),
                "major_loss_coefficient": major_coefficient,
                "minor_loss_coefficient": minor_coefficient,
                "total_loss_coefficient": total_coefficient,
                "major_head_loss_m": major_head_loss,
                "minor_head_loss_m": minor_head_loss,
                "total_head_loss_m": total_head_loss,
                "pressure_drop_pa": pressure_drop,
            }

            expected_units = {
                "darcy_friction_factor": "dimensionless",
                "pipe_length_m": "m",
                "pipe_diameter_m": "m",
                "velocity_m_s": "m/s",
                "density_kg_m3": "kg/m^3",
                "gravity_m_s2": "m/s^2",
                "major_loss_coefficient": "dimensionless",
                "minor_loss_coefficient": "dimensionless",
                "total_loss_coefficient": "dimensionless",
                "major_head_loss_m": "m",
                "minor_head_loss_m": "m",
                "total_head_loss_m": "m",
                "pressure_drop_pa": "Pa",
            }

        elif method in {
            "equivalent_pipe_resistance_series",
            "equivalent_pipe_resistance_parallel",
        }:
            required_base = {"pipe_count", "gravity_m_s2"}

            pipe_count_value = parameters.get("pipe_count")

            if (
                isinstance(pipe_count_value, bool)
                or not is_finite_number(pipe_count_value)
                or int(pipe_count_value) != pipe_count_value
                or not 2 <= pipe_count_value <= 5
            ):
                return _failed_report(
                    method,
                    "Pipe count must be an integer between 2 and 5.",
                )

            pipe_count = int(pipe_count_value)

            required = required_base | {
                f"pipe_{index}_{field}"
                for index in range(1, pipe_count + 1)
                for field in (
                    "friction_factor",
                    "length_m",
                    "diameter_m",
                )
            }

            if set(parameters) != required:
                return _failed_report(
                    method,
                    f"Expected exactly these parameters: {sorted(required)}.",
                )

            gravity = parameters["gravity_m_s2"]

            if not (
                is_finite_number(gravity)
                and gravity > 0
            ):
                return _failed_report(
                    method,
                    "Gravitational acceleration must be finite and positive.",
                )

            expected = {
                "pipe_count": float(pipe_count),
                "gravity_m_s2": float(gravity),
            }

            expected_units = {
                "pipe_count": "pipes",
                "gravity_m_s2": "m/s^2",
            }

            minimum_log = math.log(math.nextafter(0.0, 1.0))
            maximum_log = math.log(
                float.fromhex("0x1.fffffffffffffp+1023")
            )

            log_resistances = []

            for index in range(1, pipe_count + 1):
                friction_factor = parameters[
                    f"pipe_{index}_friction_factor"
                ]
                length = parameters[f"pipe_{index}_length_m"]
                diameter = parameters[f"pipe_{index}_diameter_m"]

                if not all(
                    is_finite_number(value) and value > 0
                    for value in (
                        friction_factor,
                        length,
                        diameter,
                    )
                ):
                    return _failed_report(
                        method,
                        f"Pipe {index} friction factor, length and diameter "
                        "must be finite and positive.",
                    )

                # Independently calculate the logarithm of:
                # R = 8*f*L / (g*pi^2*D^5).
                log_resistance = (
                    math.log(8.0)
                    + math.log(friction_factor)
                    + math.log(length)
                    - math.log(gravity)
                    - 2.0 * math.log(math.pi)
                    - 5.0 * math.log(diameter)
                )

                if (
                    not math.isfinite(log_resistance)
                    or log_resistance < minimum_log
                    or log_resistance > maximum_log
                ):
                    return _failed_report(
                        method,
                        f"Independent resistance for pipe {index} "
                        "is outside the representable positive float range.",
                    )

                resistance = math.exp(log_resistance)

                if not math.isfinite(resistance) or resistance <= 0:
                    return _failed_report(
                        method,
                        f"Independent resistance for pipe {index} "
                        "is non-finite or non-positive.",
                    )

                log_resistances.append(log_resistance)

                expected.update(
                    {
                        f"pipe_{index}_friction_factor": float(
                            friction_factor
                        ),
                        f"pipe_{index}_length_m": float(length),
                        f"pipe_{index}_diameter_m": float(diameter),
                        f"pipe_{index}_resistance_s2_per_m5": resistance,
                    }
                )

                expected_units.update(
                    {
                        f"pipe_{index}_friction_factor": "dimensionless",
                        f"pipe_{index}_length_m": "m",
                        f"pipe_{index}_diameter_m": "m",
                        f"pipe_{index}_resistance_s2_per_m5": "s^2/m^5",
                    }
                )

            # Independent log-sum-exp implementation. This avoids
            # intermediate overflow when aggregating extreme values.
            def independent_logsumexp(log_values: list[float]) -> float:
                maximum = max(log_values)

                return maximum + math.log(
                    math.fsum(
                        math.exp(value - maximum)
                        for value in log_values
                    )
                )

            if method == "equivalent_pipe_resistance_series":
                log_equivalent_resistance = independent_logsumexp(
                    log_resistances
                )
            else:
                # Parallel pipes have equal head loss:
                # 1/sqrt(R_eq) = sum(1/sqrt(R_i)).
                log_conductance_sum = independent_logsumexp(
                    [-0.5 * value for value in log_resistances]
                )
                log_equivalent_resistance = -2.0 * log_conductance_sum

            if (
                not math.isfinite(log_equivalent_resistance)
                or log_equivalent_resistance < minimum_log
                or log_equivalent_resistance > maximum_log
            ):
                return _failed_report(
                    method,
                    "Independent equivalent resistance is outside "
                    "the representable positive float range.",
                )

            equivalent_resistance = math.exp(
                log_equivalent_resistance
            )

            if (
                not math.isfinite(equivalent_resistance)
                or equivalent_resistance <= 0
            ):
                return _failed_report(
                    method,
                    "Independent equivalent resistance is non-finite "
                    "or non-positive.",
                )

            expected["equivalent_resistance_s2_per_m5"] = (
                equivalent_resistance
            )
            expected_units["equivalent_resistance_s2_per_m5"] = (
                "s^2/m^5"
            )


        elif method == "bernoulli":
            required = {
                "pressure1_pa",
                "velocity1_m_s",
                "elevation1_m",
                "velocity2_m_s",
                "elevation2_m",
                "density_kg_m3",
                "gravity_m_s2",
                "pump_head_m",
                "turbine_head_m",
                "head_loss_m",
            }
            if set(parameters) != required:
                return _failed_report(
                    method,
                    f"Expected exactly these parameters: {sorted(required)}.",
                )

            p1 = parameters["pressure1_pa"]
            v1 = parameters["velocity1_m_s"]
            z1 = parameters["elevation1_m"]
            v2 = parameters["velocity2_m_s"]
            z2 = parameters["elevation2_m"]
            density = parameters["density_kg_m3"]
            gravity = parameters["gravity_m_s2"]
            pump = parameters["pump_head_m"]
            turbine = parameters["turbine_head_m"]
            loss = parameters["head_loss_m"]

            if not all(
                is_finite_number(value)
                for value in (p1, z1, z2)
            ):
                return _failed_report(
                    method,
                    "Pressures and elevations must be finite.",
                )

            if not all(
                is_finite_number(value) and value > 0
                for value in (density, gravity)
            ):
                return _failed_report(
                    method,
                    "Density and gravity must be finite and positive.",
                )

            if not all(
                is_finite_number(value) and value >= 0
                for value in (v1, v2, pump, turbine, loss)
            ):
                return _failed_report(
                    method,
                    "Velocities and energy heads must be non-negative.",
                )

            # Independent extended Bernoulli calculation.
            head1 = (
                p1 / (density * gravity)
                + (v1 * v1) / (2.0 * gravity)
                + z1
            )
            head2 = head1 + pump - turbine - loss
            pressure_head2 = (
                head2 - (v2 * v2) / (2.0 * gravity) - z2
            )
            p2 = pressure_head2 * density * gravity

            expected = {
                "pressure1_pa": float(p1),
                "pressure2_pa": p2,
                "velocity1_m_s": float(v1),
                "velocity2_m_s": float(v2),
                "elevation1_m": float(z1),
                "elevation2_m": float(z2),
                "density_kg_m3": float(density),
                "gravity_m_s2": float(gravity),
                "pressure_head1_m": p1 / (density * gravity),
                "pressure_head2_m": pressure_head2,
                "velocity_head1_m": (v1 * v1) / (2.0 * gravity),
                "velocity_head2_m": (v2 * v2) / (2.0 * gravity),
                "pump_head_m": float(pump),
                "turbine_head_m": float(turbine),
                "head_loss_m": float(loss),
                "total_head1_m": head1,
                "total_head2_m": (
                    pressure_head2 + (v2 * v2) / (2.0 * gravity) + z2
                ),
                "energy_balance_residual_m": (
                    head1 + pump - turbine - loss
                    - (
                        pressure_head2
                        + (v2 * v2) / (2.0 * gravity)
                        + z2
                    )
                ),
            }
            expected_units = {
                "pressure1_pa": "Pa",
                "pressure2_pa": "Pa",
                "velocity1_m_s": "m/s",
                "velocity2_m_s": "m/s",
                "elevation1_m": "m",
                "elevation2_m": "m",
                "density_kg_m3": "kg/m^3",
                "gravity_m_s2": "m/s^2",
                "pressure_head1_m": "m",
                "pressure_head2_m": "m",
                "velocity_head1_m": "m",
                "velocity_head2_m": "m",
                "pump_head_m": "m",
                "turbine_head_m": "m",
                "head_loss_m": "m",
                "total_head1_m": "m",
                "total_head2_m": "m",
                "energy_balance_residual_m": "m",
            }

        else:
            return _failed_report(method, f"Unsupported method: {method}.")

        if set(result.quantities) != set(expected):
            return _failed_report(
                method,
                "Reported quantity keys do not match the expected schema.",
            )

        if result.units != expected_units:
            return _failed_report(
                method,
                "Reported units do not match the expected SI units.",
            )

        for name, value in expected.items():
            if isinstance(value, str):
                checks.append(
                    _compare_categorical(
                        name,
                        value,
                        result.quantities.get(name),
                    )
                )
            else:
                checks.append(
                    _compare(
                        name,
                        value,
                        result.quantities.get(name),
                        float(tolerance),
                    )
                )

        return FluidVerificationReport(
            method=method,
            passed=bool(checks) and all(check.passed for check in checks),
            checks=tuple(checks),
        )

    except (ArithmeticError, OverflowError, TypeError, ValueError) as exc:
        return _failed_report(
            method,
            f"Independent verification failed safely: {exc}",
        )
