"""Core fluid mechanics calculations using SI units and explicit assumptions."""

import math
from dataclasses import dataclass
from typing import Any

from agent.engineering.validation import is_finite_number


STANDARD_GRAVITY_M_S2 = 9.80665
REFERENCE_WATER_DENSITY_KG_M3 = 1000.0
LAMINAR_REYNOLDS_MAX = 2300.0
TRANSITIONAL_REYNOLDS_MAX = 4000.0

SWAMEE_JAIN_REYNOLDS_MIN = 5000.0
SWAMEE_JAIN_REYNOLDS_MAX = 1e8

SWAMEE_JAIN_RELATIVE_ROUGHNESS_MIN = 1e-6
SWAMEE_JAIN_RELATIVE_ROUGHNESS_MAX = 0.05


@dataclass(frozen=True)
class FluidResult:
    """Structured result from a fluid mechanics calculation."""

    method: str
    quantities: dict[str, Any]
    units: dict[str, str]
    assumptions: tuple[str, ...]


def _validate_positive(**values: Any) -> None:
    """Require finite, strictly positive numeric values."""

    for name, value in values.items():
        if not is_finite_number(value) or value <= 0:
            raise ValueError(
                f"{name} must be a finite number greater than zero."
            )


def _validate_non_negative(**values: Any) -> None:
    """Require finite, non-negative numeric values."""

    for name, value in values.items():
        if not is_finite_number(value) or value < 0:
            raise ValueError(
                f"{name} must be finite and non-negative."
            )


def _validate_finite(**values: Any) -> None:
    """Require finite numeric values, allowing signed quantities."""

    for name, value in values.items():
        if not is_finite_number(value):
            raise ValueError(f"{name} must be finite and numeric.")


def _validate_result_value(name: str, value: Any) -> None:
    """Recursively validate JSON-compatible calculated result values."""

    if isinstance(value, str):
        if not value.strip():
            raise ValueError(
                f"Calculated quantity '{name}' cannot be an empty string."
            )
        return

    if isinstance(value, dict):
        for key, nested_value in value.items():
            if not isinstance(key, str) or not key.strip():
                raise ValueError(
                    f"Calculated quantity '{name}' contains an invalid "
                    "dictionary key."
                )

            _validate_result_value(
                f"{name}.{key}",
                nested_value,
            )
        return

    if isinstance(value, list):
        for index, nested_value in enumerate(value):
            _validate_result_value(
                f"{name}[{index}]",
                nested_value,
            )
        return

    if not is_finite_number(value):
        raise ArithmeticError(
            f"Calculated quantity '{name}' is not finite or "
            "JSON-compatible."
        )


def _build_result(
    method: str,
    quantities: dict[str, Any],
    units: dict[str, str],
    assumptions: tuple[str, ...],
) -> FluidResult:
    """Reject invalid scalar and nested calculated quantities."""

    for name, value in quantities.items():
        _validate_result_value(name, value)

    return FluidResult(
        method=method,
        quantities=quantities,
        units=units,
        assumptions=assumptions,
    )


def calculate_fluid_properties(
    density_kg_m3: float,
    gravity_m_s2: float = STANDARD_GRAVITY_M_S2,
    reference_density_kg_m3: float = REFERENCE_WATER_DENSITY_KG_M3,
) -> FluidResult:
    """Calculate specific weight and specific gravity from density."""

    _validate_positive(
        density_kg_m3=density_kg_m3,
        gravity_m_s2=gravity_m_s2,
        reference_density_kg_m3=reference_density_kg_m3,
    )

    specific_weight_n_m3 = density_kg_m3 * gravity_m_s2
    specific_gravity = density_kg_m3 / reference_density_kg_m3

    return _build_result(
        method="fluid_properties",
        quantities={
            "density_kg_m3": float(density_kg_m3),
            "gravity_m_s2": float(gravity_m_s2),
            "reference_density_kg_m3": float(
                reference_density_kg_m3
            ),
            "specific_weight_n_m3": specific_weight_n_m3,
            "specific_gravity": specific_gravity,
        },
        units={
            "density_kg_m3": "kg/m^3",
            "gravity_m_s2": "m/s^2",
            "reference_density_kg_m3": "kg/m^3",
            "specific_weight_n_m3": "N/m^3",
            "specific_gravity": "dimensionless",
        },
        assumptions=(
            "Fluid density is uniform for the calculation.",
            "Gravitational acceleration is constant.",
            "Specific gravity is relative to the supplied reference density.",
            "Specific weight is density multiplied by gravitational acceleration.",
        ),
    )


def calculate_hydrostatic_pressure(
    density_kg_m3: float,
    depth_m: float,
    gravity_m_s2: float = STANDARD_GRAVITY_M_S2,
    surface_gauge_pressure_pa: float = 0.0,
) -> FluidResult:
    """Calculate gauge pressure at depth in a static fluid."""

    _validate_positive(
        density_kg_m3=density_kg_m3,
        gravity_m_s2=gravity_m_s2,
    )
    _validate_non_negative(depth_m=depth_m)
    _validate_finite(
        surface_gauge_pressure_pa=surface_gauge_pressure_pa
    )

    pressure_increase_pa = (
        density_kg_m3 * gravity_m_s2 * depth_m
    )
    bottom_gauge_pressure_pa = (
        surface_gauge_pressure_pa + pressure_increase_pa
    )

    return _build_result(
        method="hydrostatic_pressure",
        quantities={
            "density_kg_m3": float(density_kg_m3),
            "depth_m": float(depth_m),
            "gravity_m_s2": float(gravity_m_s2),
            "surface_gauge_pressure_pa": float(
                surface_gauge_pressure_pa
            ),
            "pressure_increase_pa": pressure_increase_pa,
            "bottom_gauge_pressure_pa": bottom_gauge_pressure_pa,
        },
        units={
            "density_kg_m3": "kg/m^3",
            "depth_m": "m",
            "gravity_m_s2": "m/s^2",
            "surface_gauge_pressure_pa": "Pa",
            "pressure_increase_pa": "Pa",
            "bottom_gauge_pressure_pa": "Pa",
        },
        assumptions=(
            "Fluid is static and has uniform density.",
            "Gravitational acceleration is constant.",
            "Depth is measured vertically downward from the free surface.",
            "Pressures are gauge pressures relative to the same reference.",
            "Surface gauge pressure is uniform over the fluid surface.",
        ),
    )


def calculate_continuity(
    area_m2: float,
    velocity_m_s: float,
    density_kg_m3: float,
) -> FluidResult:
    """Calculate volumetric and mass flow rates for steady flow."""

    _validate_positive(
        area_m2=area_m2,
        density_kg_m3=density_kg_m3,
    )
    _validate_non_negative(velocity_m_s=velocity_m_s)

    volumetric_flow_m3_s = area_m2 * velocity_m_s
    mass_flow_kg_s = density_kg_m3 * volumetric_flow_m3_s

    return _build_result(
        method="continuity",
        quantities={
            "area_m2": float(area_m2),
            "velocity_m_s": float(velocity_m_s),
            "density_kg_m3": float(density_kg_m3),
            "volumetric_flow_m3_s": volumetric_flow_m3_s,
            "mass_flow_kg_s": mass_flow_kg_s,
        },
        units={
            "area_m2": "m^2",
            "velocity_m_s": "m/s",
            "density_kg_m3": "kg/m^3",
            "volumetric_flow_m3_s": "m^3/s",
            "mass_flow_kg_s": "kg/s",
        },
        assumptions=(
            "Flow velocity is the cross-sectional average velocity.",
            "Area is the effective flow area perpendicular to the flow.",
            "Density is uniform across the section.",
            "Flow rates are reported as non-negative magnitudes.",
            "The calculation represents steady flow at one section.",
        ),
    )


def calculate_bernoulli(
    pressure1_pa: float,
    velocity1_m_s: float,
    elevation1_m: float,
    velocity2_m_s: float,
    elevation2_m: float,
    density_kg_m3: float,
    gravity_m_s2: float = STANDARD_GRAVITY_M_S2,
    pump_head_m: float = 0.0,
    turbine_head_m: float = 0.0,
    head_loss_m: float = 0.0,
) -> FluidResult:
    """Calculate downstream pressure using the extended Bernoulli equation.

    Pressures are gauge pressures measured against the same reference.
    The energy equation is:

        p1/(rho*g) + v1^2/(2*g) + z1 + hp
        = p2/(rho*g) + v2^2/(2*g) + z2 + ht + hL
    """

    _validate_positive(
        density_kg_m3=density_kg_m3,
        gravity_m_s2=gravity_m_s2,
    )
    _validate_non_negative(
        velocity1_m_s=velocity1_m_s,
        velocity2_m_s=velocity2_m_s,
        pump_head_m=pump_head_m,
        turbine_head_m=turbine_head_m,
        head_loss_m=head_loss_m,
    )
    _validate_finite(
        pressure1_pa=pressure1_pa,
        elevation1_m=elevation1_m,
        elevation2_m=elevation2_m,
    )

    pressure_head1_m = pressure1_pa / (
        density_kg_m3 * gravity_m_s2
    )
    velocity_head1_m = velocity1_m_s**2 / (
        2.0 * gravity_m_s2
    )
    velocity_head2_m = velocity2_m_s**2 / (
        2.0 * gravity_m_s2
    )

    total_head1_m = (
        pressure_head1_m
        + velocity_head1_m
        + elevation1_m
    )

    total_head2_m = (
        total_head1_m
        + pump_head_m
        - turbine_head_m
        - head_loss_m
    )

    pressure_head2_m = (
        total_head2_m
        - velocity_head2_m
        - elevation2_m
    )

    pressure2_pa = (
        pressure_head2_m * density_kg_m3 * gravity_m_s2
    )

    energy_balance_residual_m = (
        total_head1_m
        + pump_head_m
        - turbine_head_m
        - head_loss_m
        - (
            pressure_head2_m
            + velocity_head2_m
            + elevation2_m
        )
    )

    return _build_result(
        method="bernoulli",
        quantities={
            "pressure1_pa": float(pressure1_pa),
            "pressure2_pa": pressure2_pa,
            "velocity1_m_s": float(velocity1_m_s),
            "velocity2_m_s": float(velocity2_m_s),
            "elevation1_m": float(elevation1_m),
            "elevation2_m": float(elevation2_m),
            "density_kg_m3": float(density_kg_m3),
            "gravity_m_s2": float(gravity_m_s2),
            "pressure_head1_m": pressure_head1_m,
            "pressure_head2_m": pressure_head2_m,
            "velocity_head1_m": velocity_head1_m,
            "velocity_head2_m": velocity_head2_m,
            "pump_head_m": float(pump_head_m),
            "turbine_head_m": float(turbine_head_m),
            "head_loss_m": float(head_loss_m),
            "total_head1_m": total_head1_m,
            "total_head2_m": total_head2_m,
            "energy_balance_residual_m": energy_balance_residual_m,
        },
        units={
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
        },
        assumptions=(
            "Steady flow between the two specified sections.",
            "Fluid density is constant between sections.",
            "The same gauge-pressure reference is used at both sections.",
            "Velocity values represent cross-sectional average speeds.",
            "The extended Bernoulli energy equation applies.",
            "Pump head adds energy; turbine head and head loss remove energy.",
            "No separate correction factors for non-uniform velocity profiles.",
            "A negative predicted gauge pressure is not automatically rejected.",
            "Cavitation, compressibility and multiphase effects are not assessed.",
        ),
    )


def calculate_reynolds_number(
    density_kg_m3: float,
    velocity_m_s: float,
    characteristic_diameter_m: float,
    dynamic_viscosity_pa_s: float,
) -> FluidResult:
    """Calculate Reynolds number for internal flow.

    Re = rho * V * D / mu

    The result is dimensionless. Velocity is the mean flow speed,
    diameter is the characteristic length, and viscosity is dynamic
    viscosity (not kinematic viscosity).
    """

    _validate_positive(
        density_kg_m3=density_kg_m3,
        characteristic_diameter_m=characteristic_diameter_m,
        dynamic_viscosity_pa_s=dynamic_viscosity_pa_s,
    )
    _validate_non_negative(velocity_m_s=velocity_m_s)

    reynolds_number = (
        density_kg_m3
        * velocity_m_s
        * characteristic_diameter_m
        / dynamic_viscosity_pa_s
    )

    return _build_result(
        method="reynolds_number",
        quantities={
            "density_kg_m3": float(density_kg_m3),
            "velocity_m_s": float(velocity_m_s),
            "characteristic_diameter_m": float(
                characteristic_diameter_m
            ),
            "dynamic_viscosity_pa_s": float(
                dynamic_viscosity_pa_s
            ),
            "reynolds_number": reynolds_number,
        },
        units={
            "density_kg_m3": "kg/m^3",
            "velocity_m_s": "m/s",
            "characteristic_diameter_m": "m",
            "dynamic_viscosity_pa_s": "Pa*s",
            "reynolds_number": "dimensionless",
        },
        assumptions=(
            "Density and dynamic viscosity are uniform and constant.",
            "Velocity is the cross-sectional mean flow speed.",
            "Characteristic diameter is the internal pipe diameter for circular pipe flow.",
            "The calculation uses dynamic viscosity, not kinematic viscosity.",
            "The result is a dimensionless Reynolds number.",
            "The calculation does not independently determine flow regime.",
        ),
    )


def classify_flow_regime(reynolds_number: float) -> FluidResult:
    """Classify internal circular-pipe flow using Reynolds number.

    Conventional criteria:
        Re < 2300: laminar
        2300 <= Re <= 4000: transitional
        Re > 4000: turbulent
    """

    _validate_non_negative(reynolds_number=reynolds_number)

    if reynolds_number < 2300:
        flow_regime = "laminar"
    elif reynolds_number <= 4000:
        flow_regime = "transitional"
    else:
        flow_regime = "turbulent"

    return _build_result(
        method="flow_regime",
        quantities={
            "reynolds_number": float(reynolds_number),
            "flow_regime": flow_regime,
        },
        units={
            "reynolds_number": "dimensionless",
            "flow_regime": "classification",
        },
        assumptions=(
            "Classification uses conventional internal circular-pipe flow criteria.",
            "Laminar flow occurs below Reynolds number 2300.",
            "Transitional flow occurs from Reynolds number 2300 through 4000, inclusive.",
            "Turbulent flow occurs above Reynolds number 4000.",
            "Transition thresholds are approximate and depend on disturbances, roughness, inlet conditions, and geometry.",
            "A Reynolds number of zero is classified as laminar under this three-category model.",
        ),
    )


def calculate_darcy_friction_factor(
    reynolds_number: float,
    absolute_roughness_m: float,
    pipe_diameter_m: float,
) -> FluidResult:
    """Calculate Darcy friction factor for circular pipe flow.

    Laminar flow:
        f = 64 / Re, for 0 < Re < 2300.

    Turbulent flow:
        Swamee-Jain explicit approximation, for:
            5000 <= Re <= 1e8
            1e-6 <= relative roughness <= 0.05

    Transitional flow and unsupported turbulent conditions are rejected.
    """

    _validate_positive(
        reynolds_number=reynolds_number,
        pipe_diameter_m=pipe_diameter_m,
    )
    _validate_non_negative(
        absolute_roughness_m=absolute_roughness_m,
    )

    relative_roughness = absolute_roughness_m / pipe_diameter_m

    if not math.isfinite(relative_roughness):
        raise ValueError("Relative roughness must be finite.")

    if reynolds_number < LAMINAR_REYNOLDS_MAX:
        flow_regime = "laminar"
        correlation = "laminar_64_over_re"
        friction_factor = 64.0 / reynolds_number

    elif reynolds_number <= TRANSITIONAL_REYNOLDS_MAX:
        raise ValueError(
            "Darcy friction factor is not calculated in the "
            "transitional Reynolds number range."
        )

    else:
        if not (
            SWAMEE_JAIN_REYNOLDS_MIN
            <= reynolds_number
            <= SWAMEE_JAIN_REYNOLDS_MAX
        ):
            raise ValueError(
                "Swamee-Jain correlation requires Reynolds number "
                "between 5000 and 100000000."
            )

        if not (
            SWAMEE_JAIN_RELATIVE_ROUGHNESS_MIN
            <= relative_roughness
            <= SWAMEE_JAIN_RELATIVE_ROUGHNESS_MAX
        ):
            raise ValueError(
                "Swamee-Jain correlation requires relative roughness "
                "between 1e-6 and 0.05."
            )

        logarithm_argument = (
            relative_roughness / 3.7
            + 5.74 / (reynolds_number ** 0.9)
        )

        logarithm = math.log10(logarithm_argument)

        friction_factor = 0.25 / (logarithm ** 2)
        flow_regime = "turbulent"
        correlation = "swamee_jain_1976"

    return _build_result(
        method="darcy_friction_factor",
        quantities={
            "reynolds_number": float(reynolds_number),
            "absolute_roughness_m": float(absolute_roughness_m),
            "pipe_diameter_m": float(pipe_diameter_m),
            "relative_roughness": relative_roughness,
            "friction_factor": friction_factor,
            "flow_regime": flow_regime,
            "correlation": correlation,
        },
        units={
            "reynolds_number": "dimensionless",
            "absolute_roughness_m": "m",
            "pipe_diameter_m": "m",
            "relative_roughness": "dimensionless",
            "friction_factor": "dimensionless",
            "flow_regime": "classification",
            "correlation": "model",
        },
        assumptions=(
            "Flow occurs in a circular pipe.",
            "Reynolds number represents the pipe cross-sectional mean flow.",
            "The reported friction factor is the Darcy friction factor, not the Fanning friction factor.",
            "Laminar flow uses the fully developed circular-pipe relation f = 64/Re.",
            "Transitional flow is not modelled.",
            "Turbulent flow uses the Swamee-Jain (1976) explicit approximation to the Colebrook equation.",
            "Swamee-Jain is restricted to Reynolds numbers from 5000 through 1e8.",
            "Swamee-Jain is restricted to relative roughness from 1e-6 through 0.05.",
            "Pipe roughness is uniform and represented by an equivalent absolute roughness.",
            "Entrance, fitting, and other minor losses are excluded.",
        ),
    )


def calculate_darcy_weisbach_head_loss(
    darcy_friction_factor: float,
    pipe_length_m: float,
    pipe_diameter_m: float,
    velocity_m_s: float,
    density_kg_m3: float,
    gravity_m_s2: float = STANDARD_GRAVITY_M_S2,
) -> FluidResult:
    """Calculate straight-pipe Darcy-Weisbach friction head and pressure loss.

    The Darcy friction factor is supplied by the caller. It is not
    recalculated here.

    Friction head loss:
        h_f = f_D * (L / D) * (V^2 / (2 * g))

    Pressure drop:
        delta_p = rho * g * h_f

    Entrance, fitting, and other minor losses are excluded.
    """

    _validate_positive(
        darcy_friction_factor=darcy_friction_factor,
        pipe_length_m=pipe_length_m,
        pipe_diameter_m=pipe_diameter_m,
        density_kg_m3=density_kg_m3,
        gravity_m_s2=gravity_m_s2,
    )
    _validate_non_negative(
        velocity_m_s=velocity_m_s,
    )

    if velocity_m_s == 0:
        friction_head_loss = 0.0
        pressure_drop = 0.0
    else:
        log_velocity_squared = 2.0 * math.log(velocity_m_s)

        log_head_loss = (
            math.log(darcy_friction_factor)
            + math.log(pipe_length_m)
            - math.log(pipe_diameter_m)
            + log_velocity_squared
            - math.log(2.0)
            - math.log(gravity_m_s2)
        )

        friction_head_loss = _positive_float_from_log(
            log_head_loss,
            "Darcy-Weisbach friction head loss",
        )

        # Gravity cancels algebraically in delta_p = rho * g * h_f.
        # Calculate pressure drop directly to avoid an overflowing
        # intermediate density * gravity multiplication.
        log_pressure_drop = (
            math.log(density_kg_m3)
            + math.log(darcy_friction_factor)
            + math.log(pipe_length_m)
            + log_velocity_squared
            - math.log(2.0)
            - math.log(pipe_diameter_m)
        )

        pressure_drop = _positive_float_from_log(
            log_pressure_drop,
            "Darcy-Weisbach pressure drop",
        )
    return _build_result(
        method="darcy_weisbach_head_loss",
        quantities={
            "darcy_friction_factor": float(darcy_friction_factor),
            "pipe_length_m": float(pipe_length_m),
            "pipe_diameter_m": float(pipe_diameter_m),
            "velocity_m_s": float(velocity_m_s),
            "density_kg_m3": float(density_kg_m3),
            "gravity_m_s2": float(gravity_m_s2),
            "friction_head_loss_m": friction_head_loss,
            "pressure_drop_pa": pressure_drop,
        },
        units={
            "darcy_friction_factor": "dimensionless",
            "pipe_length_m": "m",
            "pipe_diameter_m": "m",
            "velocity_m_s": "m/s",
            "density_kg_m3": "kg/m^3",
            "gravity_m_s2": "m/s^2",
            "friction_head_loss_m": "m",
            "pressure_drop_pa": "Pa",
        },
        assumptions=(
            "Flow occurs in a straight, circular, constant-diameter pipe.",
            "The supplied friction factor is the Darcy friction factor, not the Fanning friction factor.",
            "The supplied velocity is the cross-sectional mean flow velocity.",
            "The friction factor is treated as constant over the pipe length.",
            "The fluid density and gravitational acceleration are constant.",
            "The calculation represents distributed pipe friction loss only.",
            "Entrance, exit, valve, bend, fitting, and other minor losses are excluded.",
            "Elevation changes and pump or turbine effects are excluded.",
            "The flow is treated as steady and incompressible.",
        ),
    )


def calculate_minor_head_loss(
    loss_coefficient: float,
    velocity_m_s: float,
    density_kg_m3: float,
    gravity_m_s2: float = STANDARD_GRAVITY_M_S2,
) -> FluidResult:
    """Calculate minor head loss and its equivalent pressure drop.

    The loss coefficient and reference velocity are supplied by
    the caller. The coefficient may represent one fitting or an
    aggregate of fittings referenced to the same velocity.

    Minor head loss:
        h_m = K * (V^2 / (2 * g))

    Equivalent pressure drop:
        delta_p = rho * g * h_m
    """

    _validate_non_negative(
        loss_coefficient=loss_coefficient,
        velocity_m_s=velocity_m_s,
    )
    _validate_positive(
        density_kg_m3=density_kg_m3,
        gravity_m_s2=gravity_m_s2,
    )

    minor_head_loss = (
        loss_coefficient
        * (velocity_m_s * velocity_m_s)
        / (2.0 * gravity_m_s2)
    )

    pressure_drop = (
        density_kg_m3 * gravity_m_s2 * minor_head_loss
    )

    return _build_result(
        method="minor_head_loss",
        quantities={
            "loss_coefficient": float(loss_coefficient),
            "velocity_m_s": float(velocity_m_s),
            "density_kg_m3": float(density_kg_m3),
            "gravity_m_s2": float(gravity_m_s2),
            "minor_head_loss_m": minor_head_loss,
            "pressure_drop_pa": pressure_drop,
        },
        units={
            "loss_coefficient": "dimensionless",
            "velocity_m_s": "m/s",
            "density_kg_m3": "kg/m^3",
            "gravity_m_s2": "m/s^2",
            "minor_head_loss_m": "m",
            "pressure_drop_pa": "Pa",
        },
        assumptions=(
            "The supplied loss coefficient is dimensionless.",
            "The loss coefficient may represent one fitting or an aggregate of fittings.",
            "The supplied velocity is the reference mean flow velocity associated with the loss coefficient.",
            "The loss coefficient is treated as constant for the calculation.",
            "The fluid density and gravitational acceleration are constant.",
            "The flow is treated as steady and incompressible.",
            "The calculation represents localized fitting and component losses only.",
            "Distributed pipe friction, elevation changes, and pump or turbine effects are excluded.",
        ),
    )

def calculate_combined_pipe_head_loss(
    darcy_friction_factor: float,
    pipe_length_m: float,
    pipe_diameter_m: float,
    velocity_m_s: float,
    loss_coefficients: list[float],
    density_kg_m3: float,
    gravity_m_s2: float = STANDARD_GRAVITY_M_S2,
) -> FluidResult:
    """Calculate combined distributed and localized pipe-system losses."""

    _validate_positive(
        darcy_friction_factor=darcy_friction_factor,
        pipe_length_m=pipe_length_m,
        pipe_diameter_m=pipe_diameter_m,
        density_kg_m3=density_kg_m3,
        gravity_m_s2=gravity_m_s2,
    )
    _validate_non_negative(velocity_m_s=velocity_m_s)

    if not isinstance(loss_coefficients, list):
        raise TypeError("loss_coefficients must be a list of numbers.")

    validated_coefficients = []
    for index, coefficient in enumerate(loss_coefficients):
        if isinstance(coefficient, bool) or not isinstance(coefficient, (int, float)):
            raise ValueError(
                f"loss_coefficients[{index}] must be a finite number."
            )

        try:
            finite = math.isfinite(coefficient)
        except (OverflowError, TypeError, ValueError):
            finite = False

        if not finite or coefficient < 0:
            raise ValueError(
                f"loss_coefficients[{index}] must be finite and non-negative."
            )

        validated_coefficients.append(float(coefficient))

    try:
        minor_coefficient = math.fsum(validated_coefficients)
    except (OverflowError, ValueError) as exc:
        raise ArithmeticError(
            "Total minor-loss coefficient is not representable."
        ) from exc

    if not math.isfinite(minor_coefficient):
        raise ArithmeticError("Total minor-loss coefficient is not finite.")

    major_coefficient = _positive_float_from_log(
        math.log(darcy_friction_factor)
        + math.log(pipe_length_m)
        - math.log(pipe_diameter_m),
        "Major-loss coefficient",
    )

    try:
        total_coefficient = math.fsum((major_coefficient, minor_coefficient))
    except (OverflowError, ValueError) as exc:
        raise ArithmeticError(
            "Total pipe-loss coefficient is not representable."
        ) from exc

    if not math.isfinite(total_coefficient) or total_coefficient <= 0:
        raise ArithmeticError(
            "Total pipe-loss coefficient is not finite and positive."
        )

    if velocity_m_s == 0:
        major_head_loss = 0.0
        minor_head_loss = 0.0
        total_head_loss = 0.0
        pressure_drop = 0.0
    else:
        log_velocity_squared = 2.0 * math.log(velocity_m_s)
        log_dynamic_head = (
            log_velocity_squared
            - math.log(2.0)
            - math.log(gravity_m_s2)
        )

        major_head_loss = _positive_float_from_log(
            math.log(major_coefficient) + log_dynamic_head,
            "Major head loss",
        )

        minor_head_loss = (
            0.0
            if minor_coefficient == 0
            else _positive_float_from_log(
                math.log(minor_coefficient) + log_dynamic_head,
                "Minor head loss",
            )
        )

        total_head_loss = _positive_float_from_log(
            math.log(total_coefficient) + log_dynamic_head,
            "Total head loss",
        )

        # Prefer direct evaluation for normal engineering values to
        # minimize rounding error. Retain log-domain evaluation as a
        # fallback for extreme values or intermediate underflow/overflow.
        try:
            direct_pressure_drop = (
                density_kg_m3
                * total_coefficient
                * velocity_m_s**2
                / 2.0
            )
        except OverflowError:
            direct_pressure_drop = None

        if (
            direct_pressure_drop is not None
            and math.isfinite(direct_pressure_drop)
            and direct_pressure_drop > 0
        ):
            pressure_drop = direct_pressure_drop
        else:
            pressure_drop = _positive_float_from_log(
                math.log(density_kg_m3)
                + math.log(total_coefficient)
                + log_velocity_squared
                - math.log(2.0),
                "Combined pipe pressure drop",
            )

    return _build_result(
        method="combined_pipe_head_loss",
        quantities={
            "darcy_friction_factor": float(darcy_friction_factor),
            "pipe_length_m": float(pipe_length_m),
            "pipe_diameter_m": float(pipe_diameter_m),
            "velocity_m_s": float(velocity_m_s),
            "density_kg_m3": float(density_kg_m3),
            "gravity_m_s2": float(gravity_m_s2),
            "major_loss_coefficient": major_coefficient,
            "minor_loss_coefficient": minor_coefficient,
            "total_loss_coefficient": total_coefficient,
            "major_head_loss_m": major_head_loss,
            "minor_head_loss_m": minor_head_loss,
            "total_head_loss_m": total_head_loss,
            "pressure_drop_pa": pressure_drop,
        },
        units={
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
        },
        assumptions=(
            "Flow is steady and incompressible.",
            "The pipe is circular and has constant internal diameter.",
            "The supplied friction factor is the Darcy friction factor.",
            "The Darcy friction factor is constant over the pipe length.",
            "All local loss coefficients use the same reference mean velocity.",
            "The supplied loss coefficients are dimensionless and constant.",
            "Fluid density and gravitational acceleration are constant.",
            "Elevation changes and pump or turbine effects are excluded.",
        ),
    )


def _positive_float_from_log(log_value: float, quantity_name: str) -> float:
    """Convert a logarithmic positive value to float without silent underflow."""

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

    if not math.isfinite(value) or value <= 0:
        raise ArithmeticError(
            f"{quantity_name} is non-finite or non-positive."
        )

    return value


def _logsumexp(log_values: list[float]) -> float:
    """Calculate log(sum(exp(values))) without avoidable overflow."""

    maximum = max(log_values)

    return maximum + math.log(
        math.fsum(math.exp(value - maximum) for value in log_values)
    )

def _calculate_pipe_resistances(
    pipe_count: int,
    gravity_m_s2: float,
    pipe_parameters: dict[str, Any],
) -> tuple[dict[str, float], dict[str, str]]:
    """Validate pipe inputs and calculate individual Darcy resistances."""

    if (
        isinstance(pipe_count, bool)
        or not is_finite_number(pipe_count)
        or int(pipe_count) != pipe_count
        or not 2 <= pipe_count <= 5
    ):
        raise ValueError("pipe_count must be an integer between 2 and 5.")

    pipe_count = int(pipe_count)

    _validate_positive(gravity_m_s2=gravity_m_s2)

    expected_names = {
        f"pipe_{index}_{field}"
        for index in range(1, pipe_count + 1)
        for field in (
            "friction_factor",
            "length_m",
            "diameter_m",
        )
    }

    if set(pipe_parameters) != expected_names:
        raise ValueError(
            "Pipe parameters must contain exactly one friction factor, "
            "length and diameter for each declared pipe."
        )

    quantities: dict[str, float] = {
        "pipe_count": float(pipe_count),
        "gravity_m_s2": float(gravity_m_s2),
    }
    units: dict[str, str] = {
        "pipe_count": "pipes",
        "gravity_m_s2": "m/s^2",
    }

    for index in range(1, pipe_count + 1):
        friction_factor = pipe_parameters[
            f"pipe_{index}_friction_factor"
        ]
        length = pipe_parameters[f"pipe_{index}_length_m"]
        diameter = pipe_parameters[f"pipe_{index}_diameter_m"]

        _validate_positive(
            **{
                f"pipe_{index}_friction_factor": friction_factor,
                f"pipe_{index}_length_m": length,
                f"pipe_{index}_diameter_m": diameter,
            }
        )

        log_resistance = (
            math.log(8.0)
            + math.log(friction_factor)
            + math.log(length)
            - math.log(gravity_m_s2)
            - 2.0 * math.log(math.pi)
            - 5.0 * math.log(diameter)
        )

        resistance = _positive_float_from_log(
            log_resistance,
            f"Pipe {index} resistance",
        )

        resistance_name = (
            f"pipe_{index}_resistance_s2_per_m5"
        )

        quantities.update(
            {
                f"pipe_{index}_friction_factor": float(
                    friction_factor
                ),
                f"pipe_{index}_length_m": float(length),
                f"pipe_{index}_diameter_m": float(diameter),
                resistance_name: resistance,
            }
        )

        units.update(
            {
                f"pipe_{index}_friction_factor": "dimensionless",
                f"pipe_{index}_length_m": "m",
                f"pipe_{index}_diameter_m": "m",
                resistance_name: "s^2/m^5",
            }
        )

    return quantities, units


def calculate_equivalent_pipe_resistance_series(
    pipe_count: int,
    gravity_m_s2: float = STANDARD_GRAVITY_M_S2,
    **pipe_parameters: Any,
) -> FluidResult:
    """Calculate equivalent resistance for pipes connected in series.

    Assumes steady incompressible flow, fixed Darcy friction factors,
    circular pipes and a common volumetric flow rate.
    """

    quantities, units = _calculate_pipe_resistances(
        pipe_count,
        gravity_m_s2,
        pipe_parameters,
    )

    pipe_count = int(pipe_count)

    resistances = [
        quantities[f"pipe_{index}_resistance_s2_per_m5"]
        for index in range(1, pipe_count + 1)
    ]

    equivalent_resistance = _positive_float_from_log(
        _logsumexp([math.log(value) for value in resistances]),
        "Equivalent series resistance",
    )

    if (
        not math.isfinite(equivalent_resistance)
        or equivalent_resistance <= 0
    ):
        raise ArithmeticError(
            "Equivalent series resistance is non-finite or non-positive."
        )

    quantities["equivalent_resistance_s2_per_m5"] = (
        equivalent_resistance
    )
    units["equivalent_resistance_s2_per_m5"] = "s^2/m^5"

    return _build_result(
        method="equivalent_pipe_resistance_series",
        quantities=quantities,
        units=units,
        assumptions=(
            "Each pipe is circular and has a constant internal diameter.",
            "Each supplied Darcy friction factor is treated as fixed.",
            "The flow is steady and incompressible.",
            "The same volumetric flow rate passes through every series pipe.",
            "Pipe friction losses add along the series arrangement.",
            "Minor losses, elevation changes, pumps and turbines are excluded.",
        ),
    )


def calculate_equivalent_pipe_resistance_parallel(
    pipe_count: int,
    gravity_m_s2: float = STANDARD_GRAVITY_M_S2,
    **pipe_parameters: Any,
) -> FluidResult:
    """Calculate equivalent resistance for pipes connected in parallel.

    Assumes steady incompressible flow, fixed Darcy friction factors,
    circular pipes and equal head loss across all branches.
    """

    quantities, units = _calculate_pipe_resistances(
        pipe_count,
        gravity_m_s2,
        pipe_parameters,
    )

    pipe_count = int(pipe_count)

    resistances = [
        quantities[f"pipe_{index}_resistance_s2_per_m5"]
        for index in range(1, pipe_count + 1)
    ]

    log_conductance_sum = _logsumexp(
        [-0.5 * math.log(value) for value in resistances]
    )

    equivalent_resistance = _positive_float_from_log(
        -2.0 * log_conductance_sum,
        "Equivalent parallel resistance",
    )

    quantities["equivalent_resistance_s2_per_m5"] = (
        equivalent_resistance
    )
    units["equivalent_resistance_s2_per_m5"] = "s^2/m^5"

    return _build_result(
        method="equivalent_pipe_resistance_parallel",
        quantities=quantities,
        units=units,
        assumptions=(
            "Each pipe is circular and has a constant internal diameter.",
            "Each supplied Darcy friction factor is treated as fixed.",
            "The flow is steady and incompressible.",
            "All parallel branches experience the same head loss.",
            "Total volumetric flow is the sum of branch flow rates.",
            "Minor losses, elevation changes, pumps and turbines are excluded.",
        ),
    )


def calculate_pipe_network(
    nodes: list[dict[str, Any]],
    pipes: list[dict[str, Any]],
    gravity_m_s2: float = STANDARD_GRAVITY_M_S2,
    head_tolerance_m: float = 1e-8,
    flow_tolerance_m3_s: float = 1e-9,
    max_iterations: int = 10000,
) -> FluidResult:
    """Solve a steady incompressible pipe network using coordinate bisection.

    Nodes with fixed_head_m are hydraulic-head boundaries. Other nodes
    are junctions with optional external demand_m3_s (positive withdrawal,
    negative injection).

    Pump-free pipe flow is signed from start_node to end_node. Optional
    pump-equipped pipes have forward-only flow and use an idealized
    quadratic pump curve. For a positive curve coefficient, the maximum
    flow is derived from the zero-head point of that curve.

    Turbines, transient effects and automatic friction-factor iteration
    are excluded.
    """

    _validate_positive(gravity_m_s2=gravity_m_s2)
    _validate_positive(
        head_tolerance_m=head_tolerance_m,
        flow_tolerance_m3_s=flow_tolerance_m3_s,
    )

    if (
        isinstance(max_iterations, bool)
        or not isinstance(max_iterations, int)
        or max_iterations <= 0
    ):
        raise ValueError("max_iterations must be a positive integer.")

    if not isinstance(nodes, list) or len(nodes) < 2:
        raise ValueError("At least two network nodes are required.")

    if not isinstance(pipes, list) or not pipes:
        raise ValueError("At least one network pipe is required.")

    if len(nodes) > 50 or len(pipes) > 100:
        raise ValueError("Network limits are 50 nodes and 100 pipes.")

    node_data: dict[str, dict[str, Any]] = {}
    heads: dict[str, float] = {}
    demands: dict[str, float] = {}
    fixed_nodes: set[str] = set()
    junctions: list[str] = []

    for index, node in enumerate(nodes):
        if not isinstance(node, dict):
            raise ValueError(f"Node {index} must be a dictionary.")


        allowed_node_keys = {
            "id",
            "fixed_head_m",
            "demand_m3_s",
        }
        unknown_node_keys = set(node) - allowed_node_keys
        if unknown_node_keys:
            raise ValueError(
                f"Node {index} contains unsupported fields: "
                f"{unknown_node_keys!r}."
            )

        node_id = node.get("id")


        if (
            not isinstance(node_id, str)
            or not node_id.strip()
            or node_id != node_id.strip()
        ):
            raise ValueError(f"Node {index} requires a non-empty string id.")

        if node_id in node_data:
            raise ValueError(f"Duplicate node id: {node_id}.")

        has_fixed_head = "fixed_head_m" in node
        has_demand = "demand_m3_s" in node

        if has_fixed_head == has_demand:
            raise ValueError(
                f"Node {node_id} must specify exactly one of "
                "fixed_head_m or demand_m3_s."
            )

        if has_fixed_head:
            value = node["fixed_head_m"]
            _validate_finite(**{f"{node_id}.fixed_head_m": value})
            heads[node_id] = float(value)
            fixed_nodes.add(node_id)
        else:
            value = node["demand_m3_s"]
            _validate_finite(**{f"{node_id}.demand_m3_s": value})
            demands[node_id] = float(value)
            junctions.append(node_id)

        node_data[node_id] = node

    if not fixed_nodes:
        raise ValueError("At least one fixed-head boundary is required.")

    pipe_data: list[dict[str, Any]] = []
    pipe_ids: set[str] = set()
    adjacency: dict[str, list[int]] = {
        node_id: [] for node_id in node_data
    }

    for index, pipe in enumerate(pipes):
        if not isinstance(pipe, dict):
            raise ValueError(f"Pipe {index} must be a dictionary.")

        allowed_pipe_keys = {
            "id",
            "start_node",
            "end_node",
            "friction_factor",
            "length_m",
            "diameter_m",
            "loss_coefficient",
            "pump_shutoff_head_m",
            "pump_curve_coefficient_s2_per_m5",
        }
        unknown_pipe_keys = set(pipe) - allowed_pipe_keys

        if unknown_pipe_keys:
            raise ValueError(
                f"Pipe {index} contains unsupported fields: "
                f"{unknown_pipe_keys!r}."
            )
        pipe_id = pipe.get("id")
        start = pipe.get("start_node")
        end = pipe.get("end_node")

        if (
            not isinstance(pipe_id, str)
            or not pipe_id.strip()
            or pipe_id != pipe_id.strip()
        ):
            raise ValueError(f"Pipe {index} requires a non-empty string id.")

        if pipe_id in pipe_ids:
            raise ValueError(f"Duplicate pipe id: {pipe_id}.")

        if (
            not isinstance(start, str)
            or not start.strip()
            or start != start.strip()
            or not isinstance(end, str)
            or not end.strip()
            or end != end.strip()
        ):
            raise ValueError(
                f"Pipe {pipe_id} requires valid string endpoint identifiers."
            )

        if start not in node_data or end not in node_data:
            raise ValueError(
                f"Pipe {pipe_id} references an unknown node."
            )

        if start == end:
            raise ValueError(
                f"Pipe {pipe_id} cannot connect a node to itself."
            )

        friction = pipe.get("friction_factor")
        length = pipe.get("length_m")
        diameter = pipe.get("diameter_m")
        coefficient = pipe.get("loss_coefficient", 0.0)

        _validate_positive(
            **{
                f"{pipe_id}.friction_factor": friction,
                f"{pipe_id}.length_m": length,
                f"{pipe_id}.diameter_m": diameter,
            }
        )
        _validate_non_negative(
            **{f"{pipe_id}.loss_coefficient": coefficient}
        )

        pump_fields = (
            "pump_shutoff_head_m",
            "pump_curve_coefficient_s2_per_m5",
        )
        supplied_pump_fields = [
            field for field in pump_fields if field in pipe
        ]

        if supplied_pump_fields and len(supplied_pump_fields) != 2:
            raise ValueError(
                f"{pipe_id} must specify both pump fields together."
            )

        pump_shutoff_head = None
        pump_curve_coefficient = None
        pump_max_flow = None

        if supplied_pump_fields:
            pump_shutoff_head = pipe["pump_shutoff_head_m"]
            pump_curve_coefficient = pipe[
                "pump_curve_coefficient_s2_per_m5"
            ]

            _validate_positive(
                **{
                    f"{pipe_id}.pump_shutoff_head_m": pump_shutoff_head,
                }
            )
            _validate_non_negative(
                **{
                    f"{pipe_id}.pump_curve_coefficient_s2_per_m5":
                        pump_curve_coefficient,
                }
            )

            if pump_curve_coefficient > 0.0:
                pump_max_flow = _positive_float_from_log(
                    0.5 * (
                        math.log(pump_shutoff_head)
                        - math.log(pump_curve_coefficient)
                    ),
                    f"{pipe_id} maximum pump flow",
                )

        log_friction_loss = (
            math.log(friction)
            + math.log(length)
            - math.log(diameter)
        )

        log_loss_factor = log_friction_loss

        if coefficient > 0.0:
            log_minor_loss = math.log(coefficient)
            larger = max(log_friction_loss, log_minor_loss)
            smaller = min(log_friction_loss, log_minor_loss)
            log_loss_factor = (
                larger + math.log1p(math.exp(smaller - larger))
            )

        log_resistance = (
            math.log(8.0)
            - math.log(gravity_m_s2)
            - 2.0 * math.log(math.pi)
            - 4.0 * math.log(diameter)
            + log_loss_factor
        )

        resistance = _positive_float_from_log(
            log_resistance,
            f"{pipe_id} resistance",
        )

        pipe_ids.add(pipe_id)
        pipe_index = len(pipe_data)

        pipe_data.append({
            "id": pipe_id,
            "start_node": start,
            "end_node": end,
            "resistance": resistance,
            "friction_factor": float(friction),
            "length_m": float(length),
            "diameter_m": float(diameter),
            "loss_coefficient": float(coefficient),
            "pump_shutoff_head_m": (
                float(pump_shutoff_head)
                if pump_shutoff_head is not None else None
            ),
            "pump_curve_coefficient_s2_per_m5": (
                float(pump_curve_coefficient)
                if pump_curve_coefficient is not None else None
            ),
            "pump_max_flow_m3_s": (
                float(pump_max_flow)
                if pump_max_flow is not None else None
            ),
        })

        adjacency[start].append(pipe_index)
        adjacency[end].append(pipe_index)

    # Every connected component must contain a fixed-head boundary.
    visited: set[str] = set()

    for initial_node in node_data:
        if initial_node in visited:
            continue

        stack = [initial_node]
        component: set[str] = set()

        while stack:
            current = stack.pop()

            if current in visited:
                continue

            visited.add(current)
            component.add(current)

            for pipe_index in adjacency[current]:
                pipe = pipe_data[pipe_index]
                other = (
                    pipe["end_node"]
                    if pipe["start_node"] == current
                    else pipe["start_node"]
                )
                if other not in visited:
                    stack.append(other)

        if not component.intersection(fixed_nodes):
            raise ValueError(
                "Every connected network component must contain "
                "at least one fixed-head boundary."
            )

    for node_id, connected_pipes in adjacency.items():
        if not connected_pipes:
            raise ValueError(
                f"Node {node_id} is isolated and must connect to at least one pipe."
            )

    def pipe_flow(pipe: dict[str, Any]) -> float:
        delta_head = (
            heads[pipe["start_node"]] - heads[pipe["end_node"]]
        )

        if not math.isfinite(delta_head):
            raise ArithmeticError(
                f"Pipe {pipe['id']} has an unrepresentable head difference."
            )

        if pipe["pump_shutoff_head_m"] is not None:
            available_head = (
                delta_head + pipe["pump_shutoff_head_m"]
            )

            if available_head <= 0.0:
                return 0.0

            denominator = (
                pipe["resistance"]
                + pipe["pump_curve_coefficient_s2_per_m5"]
            )

            if not math.isfinite(denominator):
                raise ArithmeticError(
                    f"{pipe['id']} pump-flow resistance is not representable."
                )

            log_flow_magnitude = 0.5 * (
                math.log(available_head) - math.log(denominator)
            )
            magnitude = _positive_float_from_log(
                log_flow_magnitude,
                f"{pipe['id']} pump flow magnitude",
            )
            maximum_flow = pipe["pump_max_flow_m3_s"]
            flow = (
                min(magnitude, maximum_flow)
                if maximum_flow is not None
                else magnitude
            )
        else:
            if delta_head == 0.0:
                return 0.0

            log_flow_magnitude = 0.5 * (
                math.log(abs(delta_head))
                - math.log(pipe["resistance"])
            )

            magnitude = _positive_float_from_log(
                log_flow_magnitude,
                f"{pipe['id']} flow magnitude",
            )
            flow = math.copysign(magnitude, delta_head)

        if not math.isfinite(flow):
            raise ArithmeticError(
                f"Pipe {pipe['id']} produced a non-finite flow."
            )

        return flow

    def node_outflow(node_id: str) -> float:
        contributions = []

        for pipe_index in adjacency[node_id]:
            pipe = pipe_data[pipe_index]
            flow = pipe_flow(pipe)

            contributions.append(
                flow if pipe["start_node"] == node_id else -flow
            )

        return math.fsum(contributions)

    def junction_residual(node_id: str) -> float:
        return math.fsum([
            node_outflow(node_id),
            demands[node_id],
        ])

    # Initialize junction heads using the mean boundary head.
    initial_head = math.fsum(
        heads[node_id] for node_id in fixed_nodes
    ) / len(fixed_nodes)

    for node_id in junctions:
        heads[node_id] = initial_head

    converged = not junctions
    completed_sweeps = 0

    for sweep in (
        range(1, max_iterations + 1) if junctions else ()
    ):
        for node_id in junctions:
            current_head = heads[node_id]
            maximum_head_magnitude = max(
                abs(value) for value in heads.values()
            )
            step = max(
                1.0,
                abs(current_head) * 0.1,
                maximum_head_magnitude,
            )

            lower = current_head - step
            upper = current_head + step

            if not math.isfinite(lower) or not math.isfinite(upper):
                raise ArithmeticError(
                    f"Initial head bracket is not representable "
                    f"at junction {node_id}."
                )

            lower_residual = _junction_residual_with_head(
                node_id, lower, heads, junction_residual
            )
            upper_residual = _junction_residual_with_head(
                node_id, upper, heads, junction_residual
            )

            expansions = 0
            while lower_residual > 0.0 or upper_residual < 0.0:
                expansions += 1

                if (
                    expansions > 100
                    or step > float.fromhex("0x1.fffffffffffffp+1023") / 2.0
                ):
                    raise ArithmeticError(
                        f"Could not bracket the head at junction {node_id}."
                    )

                step *= 2.0
                lower = current_head - step
                upper = current_head + step

                if not math.isfinite(lower) or not math.isfinite(upper):
                    raise ArithmeticError(
                        f"Head bracket became non-finite "
                        f"at junction {node_id}."
                    )

                lower_residual = _junction_residual_with_head(
                    node_id, lower, heads, junction_residual
                )
                upper_residual = _junction_residual_with_head(
                    node_id, upper, heads, junction_residual
                )

            for _ in range(200):
                midpoint = lower / 2.0 + upper / 2.0

                if midpoint == lower or midpoint == upper:
                    break

                midpoint_residual = _junction_residual_with_head(
                    node_id, midpoint, heads, junction_residual
                )

                if midpoint_residual > 0.0:
                    upper = midpoint
                else:
                    lower = midpoint

                if (
                    upper / 2.0 - lower / 2.0
                    <= head_tolerance_m / 2.0
                ):
                    break

            heads[node_id] = lower / 2.0 + upper / 2.0

        completed_sweeps = sweep

        residuals = {
            node_id: junction_residual(node_id)
            for node_id in junctions
        }

        if all(
            abs(residual) <= flow_tolerance_m3_s
            for residual in residuals.values()
        ):
            converged = True
            break

    if not converged:
        raise ArithmeticError(
            "Pipe-network solver did not converge within "
            f"{max_iterations} sweeps. Maximum junction residual: "
            f"{max(abs(value) for value in residuals.values()):.6g} m^3/s."
        )

    # A capped pump flow is used only to keep the iterative flow law
    # bounded. It is not accepted as a physical solution unless the
    # converged heads independently satisfy the complete pump equation.
    for pipe in pipe_data:
        if pipe["pump_shutoff_head_m"] is None:
            continue

        flow = pipe_flow(pipe)
        delta_head = (
            heads[pipe["start_node"]] - heads[pipe["end_node"]]
        )
        shutoff_head = pipe["pump_shutoff_head_m"]

        if flow == 0.0:
            if delta_head > -shutoff_head + head_tolerance_m:
                raise ArithmeticError(
                    f"Pump {pipe['id']} has zero flow despite insufficient "
                    "shutoff head."
                )
            continue

        pump_head = (
            shutoff_head
            - pipe["pump_curve_coefficient_s2_per_m5"] * flow * flow
        )

        if pump_head < 0.0:
            raise ArithmeticError(
                f"Pump {pipe['id']} operates beyond its non-negative-head curve."
            )

        expected_delta_head = (
            pipe["resistance"] * flow * flow - pump_head
        )
        energy_tolerance = max(
            head_tolerance_m,
            1e-10 * max(
                1.0,
                abs(delta_head),
                abs(expected_delta_head),
            ),
        )

        if abs(delta_head - expected_delta_head) > energy_tolerance:
            raise ArithmeticError(
                f"Pump {pipe['id']} requires flow beyond its specified "
                "operating curve or maximum flow."
            )

    pipe_results = []
    for pipe in pipe_data:
        flow = pipe_flow(pipe)
        if flow == 0.0:
            velocity = 0.0
        else:
            log_velocity = (
                math.log(4.0)
                + math.log(abs(flow))
                - math.log(math.pi)
                - 2.0 * math.log(pipe["diameter_m"])
            )

            velocity = _positive_float_from_log(
                log_velocity,
                f"{pipe['id']} velocity",
            )

        head_loss = (
            heads[pipe["start_node"]]
            - heads[pipe["end_node"]]
        )

        if not math.isfinite(head_loss):
            raise ArithmeticError(
                f"Pipe {pipe['id']} has an unrepresentable head loss."
            )

        pipe_results.append({
            "pipe_id": pipe["id"],
            "start_node": pipe["start_node"],
            "end_node": pipe["end_node"],
            "resistance_s2_per_m5": pipe["resistance"],
            "flow_rate_m3_s": flow,
            "velocity_m_s": velocity,
            "head_loss_m": head_loss,
            "flow_direction": (
                "start_to_end"
                if flow > 0
                else "end_to_start"
                if flow < 0
                else "zero"
            ),
        })

    node_results = []

    for node_id in node_data:
        outward_flow = node_outflow(node_id)

        node_results.append({
            "node_id": node_id,
            "node_type": (
                "boundary"
                if node_id in fixed_nodes
                else "junction"
            ),
            "hydraulic_head_m": heads[node_id],
            "demand_m3_s": demands.get(node_id, 0.0),
            "boundary_supply_m3_s": (
                outward_flow if node_id in fixed_nodes else 0.0
            ),
            "continuity_residual_m3_s": (
                0.0
                if node_id in fixed_nodes
                else junction_residual(node_id)
            ),
        })

    has_pumps = any(
        pipe["pump_shutoff_head_m"] is not None
        for pipe in pipe_data
    )

    return _build_result(
        method="pipe_network",
        quantities={
            "iterations": completed_sweeps,
            "node_count": len(node_data),
            "pipe_count": len(pipe_data),
            "maximum_junction_residual_m3_s": max(
                (
                    abs(junction_residual(node_id))
                    for node_id in junctions
                ),
                default=0.0,
            ),
            "nodes": node_results,
            "pipes": pipe_results,
        },
        units={
            "iterations": "sweeps",
            "node_count": "nodes",
            "pipe_count": "pipes",
            "maximum_junction_residual_m3_s": "m^3/s",
            "nodes": "structured",
            "pipes": "structured",
        },
        assumptions=(
            "Flow is steady and incompressible.",
            "Pipes are circular with constant internal diameters.",
            "Darcy friction factors are fixed at their supplied values.",
            "Minor losses are represented by fixed loss coefficients.",
            "Hydraulic head is used as the network energy variable.",
            "Positive junction demand represents external withdrawal.",
            "Negative junction demand represents external injection.",
            "Boundary supply is calculated from the solved pipe flows.",
            (
                "Pump-equipped pipes use forward-only flow and supplied "
                "quadratic pump head curves."
                if has_pumps
                else "Pumps are not installed in this network."
            ),
            "Turbines and transient effects are excluded.",
        ),
    )


def _junction_residual_with_head(
    node_id: str,
    candidate_head: float,
    heads: dict[str, float],
    residual_function: Any,
) -> float:
    """Evaluate one junction residual at a trial hydraulic head."""

    original_head = heads[node_id]
    heads[node_id] = candidate_head

    try:
        return residual_function(node_id)
    finally:
        heads[node_id] = original_head
