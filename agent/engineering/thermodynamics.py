"""Deterministic thermodynamics and heat-transfer calculations."""

from dataclasses import dataclass
from typing import Any
import math

from agent.engineering.validation import is_finite_number


@dataclass(frozen=True)
class ThermodynamicsResult:
    """Structured result from a thermodynamics calculation."""

    method: str
    quantities: dict[str, Any]
    units: dict[str, str]
    assumptions: tuple[str, ...]


def _positive(name: str, value: Any) -> float:
    """Validate a strictly positive finite numeric input."""

    if not is_finite_number(value) or value <= 0:
        raise ValueError(f"{name} must be finite and greater than zero.")

    return float(value)


def _finite(name: str, value: Any) -> float:
    """Validate a finite numeric input, allowing signed values."""

    if not is_finite_number(value):
        raise ValueError(f"{name} must be a finite number.")

    return float(value)


def _temperature(name: str, value: Any) -> float:
    """Validate a non-negative absolute temperature expressed in Kelvin."""

    if not is_finite_number(value) or value < 0:
        raise ValueError(
            f"{name} must be finite and greater than or equal to zero."
        )

    return float(value)


def _build_result(
    method: str,
    quantities: dict[str, Any],
    units: dict[str, str],
    assumptions: tuple[str, ...],
) -> ThermodynamicsResult:
    """Reject non-finite outputs before constructing a result."""

    for name, value in quantities.items():
        if not is_finite_number(value):
            raise ArithmeticError(
                f"Calculated quantity '{name}' is not finite."
            )

    if set(quantities) != set(units):
        raise ValueError("Every reported quantity must have a unit.")

    return ThermodynamicsResult(
        method=method,
        quantities={
            name: float(value)
            for name, value in quantities.items()
        },
        units=dict(units),
        assumptions=assumptions,
    )


def calculate_sensible_heat(
    mass_kg: float,
    specific_heat_capacity_j_kg_k: float,
    initial_temperature_k: float,
    final_temperature_k: float,
) -> ThermodynamicsResult:
    """Calculate sensible heat using Q = m * cp * (T2 - T1).

    Positive heat means energy is absorbed by the system.
    Negative heat means energy is released by the system.
    """

    mass = _positive("mass_kg", mass_kg)
    specific_heat = _positive(
        "specific_heat_capacity_j_kg_k",
        specific_heat_capacity_j_kg_k,
    )
    initial = _temperature(
        "initial_temperature_k",
        initial_temperature_k,
    )
    final = _temperature(
        "final_temperature_k",
        final_temperature_k,
    )

    delta_temperature = final - initial
    heat_transfer = mass * specific_heat * delta_temperature

    return _build_result(
        method="sensible_heat",
        quantities={
            "mass_kg": mass,
            "specific_heat_capacity_j_kg_k": specific_heat,
            "initial_temperature_k": initial,
            "final_temperature_k": final,
            "temperature_change_k": delta_temperature,
            "heat_transfer_j": heat_transfer,
        },
        units={
            "mass_kg": "kg",
            "specific_heat_capacity_j_kg_k": "J/(kg*K)",
            "initial_temperature_k": "K",
            "final_temperature_k": "K",
            "temperature_change_k": "K",
            "heat_transfer_j": "J",
        },
        assumptions=(
            "Specific heat capacity is constant over the temperature interval.",
            "No phase change occurs.",
            "The system is represented by a uniform temperature.",
            "Positive heat transfer denotes energy absorbed by the system.",
        ),
    )


def calculate_latent_heat(
    mass_kg: float,
    latent_heat_j_kg: float,
    direction: str,
) -> ThermodynamicsResult:
    """Calculate phase-change heat using Q = m * L.

    Direction must be 'absorbed' or 'released'.
    """

    mass = _positive("mass_kg", mass_kg)
    latent_heat = _positive("latent_heat_j_kg", latent_heat_j_kg)

    if direction not in ("absorbed", "released"):
        raise ValueError(
            "direction must be either 'absorbed' or 'released'."
        )

    sign = 1.0 if direction == "absorbed" else -1.0
    heat_transfer = sign * mass * latent_heat

    return _build_result(
        method="latent_heat",
        quantities={
            "mass_kg": mass,
            "latent_heat_j_kg": latent_heat,
            "heat_transfer_j": heat_transfer,
        },
        units={
            "mass_kg": "kg",
            "latent_heat_j_kg": "J/kg",
            "heat_transfer_j": "J",
        },
        assumptions=(
            "The material undergoes a phase change.",
            "Specific latent heat is constant.",
            "Sensible heating and cooling are excluded.",
            "Absorption is positive and release is negative.",
        ),
    )


def calculate_conduction(
    hot_temperature_k: float,
    cold_temperature_k: float,
    conductivity_w_m_k: float,
    area_m2: float,
    thickness_m: float,
) -> ThermodynamicsResult:
    """Calculate steady-state one-dimensional plane-wall conduction."""

    hot = _temperature("hot_temperature_k", hot_temperature_k)
    cold = _temperature("cold_temperature_k", cold_temperature_k)
    conductivity = _positive(
        "conductivity_w_m_k",
        conductivity_w_m_k,
    )
    area = _positive("area_m2", area_m2)
    thickness = _positive("thickness_m", thickness_m)

    if hot <= cold:
        raise ValueError(
            "hot_temperature_k must exceed cold_temperature_k."
        )

    temperature_difference = hot - cold
    resistance = thickness / (conductivity * area)
    heat_rate = temperature_difference / resistance
    heat_flux = heat_rate / area

    return _build_result(
        method="conduction",
        quantities={
            "temperature_difference_k": temperature_difference,
            "thermal_resistance_k_w": resistance,
            "heat_transfer_rate_w": heat_rate,
            "heat_flux_w_m2": heat_flux,
        },
        units={
            "temperature_difference_k": "K",
            "thermal_resistance_k_w": "K/W",
            "heat_transfer_rate_w": "W",
            "heat_flux_w_m2": "W/m^2",
        },
        assumptions=(
            "Steady-state heat transfer.",
            "One-dimensional conduction through a plane wall.",
            "Constant thermal conductivity.",
            "Uniform wall thickness and cross-sectional area.",
            "No internal heat generation or contact resistance.",
            "Heat flows from the hotter boundary to the colder boundary.",
        ),
    )


def calculate_convection(
    surface_temperature_k: float,
    fluid_temperature_k: float,
    convection_coefficient_w_m2_k: float,
    area_m2: float,
) -> ThermodynamicsResult:
    """Calculate convective heat transfer using Newton's cooling law.

    Positive heat rate means heat flows from the surface to the fluid.
    """

    surface = _temperature(
        "surface_temperature_k",
        surface_temperature_k,
    )
    fluid = _temperature(
        "fluid_temperature_k",
        fluid_temperature_k,
    )
    coefficient = _positive(
        "convection_coefficient_w_m2_k",
        convection_coefficient_w_m2_k,
    )
    area = _positive("area_m2", area_m2)

    temperature_difference = surface - fluid
    heat_rate = coefficient * area * temperature_difference
    heat_flux = coefficient * temperature_difference

    return _build_result(
        method="convection",
        quantities={
            "temperature_difference_k": temperature_difference,
            "heat_transfer_rate_w": heat_rate,
            "heat_flux_w_m2": heat_flux,
        },
        units={
            "temperature_difference_k": "K",
            "heat_transfer_rate_w": "W",
            "heat_flux_w_m2": "W/m^2",
        },
        assumptions=(
            "Newton's law of cooling applies.",
            "Convection coefficient is uniform and constant.",
            "Heat-transfer area is constant.",
            "Radiation and other heat-transfer modes are excluded.",
            "Positive heat rate denotes transfer from the surface to the fluid.",
        ),
    )


def calculate_thermal_resistance(
    hot_temperature_k: float,
    cold_temperature_k: float,
    resistances_k_w: list[float],
) -> ThermodynamicsResult:
    """Calculate heat transfer through a series thermal-resistance network."""

    hot = _temperature("hot_temperature_k", hot_temperature_k)
    cold = _temperature("cold_temperature_k", cold_temperature_k)

    if hot <= cold:
        raise ValueError(
            "hot_temperature_k must exceed cold_temperature_k."
        )

    if not isinstance(resistances_k_w, list) or not resistances_k_w:
        raise ValueError(
            "resistances_k_w must be a non-empty list."
        )

    resistances = [
        _positive(f"resistances_k_w[{index}]", value)
        for index, value in enumerate(resistances_k_w)
    ]

    total_resistance = math.fsum(resistances)
    temperature_difference = hot - cold
    heat_rate = temperature_difference / total_resistance

    quantities = {
        "hot_temperature_k": hot,
        "cold_temperature_k": cold,
        "temperature_difference_k": temperature_difference,
        "number_of_resistances": float(len(resistances)),
        "total_thermal_resistance_k_w": total_resistance,
        "heat_transfer_rate_w": heat_rate,
    }

    for index, resistance in enumerate(resistances, start=1):
        quantities[f"resistance_{index}_k_w"] = resistance

    units = {
        name: (
            "K"
            if name.endswith("_temperature_k")
            or name == "temperature_difference_k"
            else "dimensionless"
            if name == "number_of_resistances"
            else "K/W"
            if "resistance" in name
            else "W"
            if name == "heat_transfer_rate_w"
            else "dimensionless"
        )
        for name in quantities
    }
    return _build_result(
        method="thermal_resistance",
        quantities=quantities,
        units=units,
        assumptions=(
            "Thermal resistances are connected in series.",
            "Steady-state heat transfer.",
            "The same heat-transfer rate passes through every resistance.",
            "Thermal resistances are constant.",
            "No heat is lost between resistance elements.",
            "Boundary temperatures are uniform.",
        ),
    )


def calculate_first_law_energy_balance(
    heat_added_j: float,
    work_done_by_system_j: float,
) -> ThermodynamicsResult:
    """Calculate internal-energy change using the first law.

    Delta U = Q - W.

    Heat added to the system is positive.
    Work done by the system is positive.
    """

    heat = _finite("heat_added_j", heat_added_j)
    work = _finite("work_done_by_system_j", work_done_by_system_j)

    internal_energy_change = heat - work

    return _build_result(
        method="first_law_energy_balance",
        quantities={
            "heat_added_j": heat,
            "work_done_by_system_j": work,
            "change_internal_energy_j": internal_energy_change,
        },
        units={
            "heat_added_j": "J",
            "work_done_by_system_j": "J",
            "change_internal_energy_j": "J",
        },
        assumptions=(
            "Closed-system first-law energy balance.",
            "Kinetic and potential energy changes are excluded.",
            "Heat added to the system is positive.",
            "Work done by the system is positive.",
        ),
    )