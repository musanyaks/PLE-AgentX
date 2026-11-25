"""Independent verification of thermodynamics and heat-transfer calculations."""

from dataclasses import dataclass
import math
from typing import Any

from agent.engineering.thermodynamics import ThermodynamicsResult
from agent.engineering.validation import (
    MAX_VERIFICATION_TOLERANCE,
    is_finite_number,
)


@dataclass(frozen=True)
class ThermodynamicsVerificationCheck:
    name: str
    passed: bool
    expected: Any
    actual: Any
    residual: float | None
    message: str


@dataclass(frozen=True)
class ThermodynamicsVerificationReport:
    method: str
    passed: bool
    checks: tuple[ThermodynamicsVerificationCheck, ...]
    error: str | None = None


_ASSUMPTIONS = {
    "sensible_heat": (
        "Specific heat capacity is constant over the temperature interval.",
        "No phase change occurs.",
        "The system is represented by a uniform temperature.",
        "Positive heat transfer denotes energy absorbed by the system.",
    ),
    "latent_heat": (
        "The material undergoes a phase change.",
        "Specific latent heat is constant.",
        "Sensible heating and cooling are excluded.",
        "Absorption is positive and release is negative.",
    ),
    "conduction": (
        "Steady-state heat transfer.",
        "One-dimensional conduction through a plane wall.",
        "Constant thermal conductivity.",
        "Uniform wall thickness and cross-sectional area.",
        "No internal heat generation or contact resistance.",
        "Heat flows from the hotter boundary to the colder boundary.",
    ),
    "convection": (
        "Newton's law of cooling applies.",
        "Convection coefficient is uniform and constant.",
        "Heat-transfer area is constant.",
        "Radiation and other heat-transfer modes are excluded.",
        "Positive heat rate denotes transfer from the surface to the fluid.",
    ),
    "thermal_resistance": (
        "Thermal resistances are connected in series.",
        "Steady-state heat transfer.",
        "The same heat-transfer rate passes through every resistance.",
        "Thermal resistances are constant.",
        "No heat is lost between resistance elements.",
        "Boundary temperatures are uniform.",
    ),
    "first_law_energy_balance": (
        "Closed-system first-law energy balance.",
        "Kinetic and potential energy changes are excluded.",
        "Heat added to the system is positive.",
        "Work done by the system is positive.",
    ),
}


def _failed_report(method: str, error: str) -> ThermodynamicsVerificationReport:
    return ThermodynamicsVerificationReport(
        method=method,
        passed=False,
        checks=(),
        error=error,
    )


def _compare(
    name: str,
    expected: float,
    actual: Any,
    tolerance: float,
) -> ThermodynamicsVerificationCheck:
    """Compare a reported numeric quantity against an independent value."""

    if not is_finite_number(expected):
        return ThermodynamicsVerificationCheck(
            name, False, expected, actual, None,
            "Independent expected value is not finite.",
        )

    if not is_finite_number(actual):
        return ThermodynamicsVerificationCheck(
            name, False, expected, actual, None,
            "Reported value is missing, non-numeric or non-finite.",
        )

    expected_float = float(expected)
    actual_float = float(actual)

    try:
        difference = abs(actual_float - expected_float)
        residual = difference if math.isfinite(difference) else None
        passed = math.isclose(
            actual_float,
            expected_float,
            rel_tol=tolerance,
            abs_tol=tolerance * 1e-12,
        )
    except (OverflowError, TypeError, ValueError):
        residual = None
        passed = False

    return ThermodynamicsVerificationCheck(
        name=name,
        passed=passed,
        expected=expected_float,
        actual=actual_float,
        residual=residual,
        message=(
            "Independent calculation agrees."
            if passed
            else "Reported quantity differs from independent calculation."
        ),
    )


def _metadata_check(
    name: str,
    expected: Any,
    actual: Any,
) -> ThermodynamicsVerificationCheck:
    passed = actual == expected
    return ThermodynamicsVerificationCheck(
        name=name,
        passed=passed,
        expected=expected,
        actual=actual,
        residual=None,
        message=(
            "Metadata matches the independent specification."
            if passed
            else "Reported metadata differs from the independent specification."
        ),
    )


def _positive(value: Any) -> bool:
    return is_finite_number(value) and value > 0

def _nonnegative(value: Any) -> bool:
    return is_finite_number(value) and value >= 0


def _signed_finite(value: Any) -> bool:
    return is_finite_number(value)


def verify_thermodynamics_result(
    method: str,
    parameters: dict[str, Any],
    result: ThermodynamicsResult,
    tolerance: float = 1e-9,
) -> ThermodynamicsVerificationReport:
    """Independently recompute and verify a thermodynamics result."""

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

    if not isinstance(result, ThermodynamicsResult):
        return _failed_report(
            method,
            "Result must be a ThermodynamicsResult.",
        )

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

    if any(
        not isinstance(item, str) or not item.strip()
        for item in result.assumptions
    ):
        return _failed_report(
            method,
            "Every assumption must be a non-empty string.",
        )

    checks: list[ThermodynamicsVerificationCheck] = []

    try:
        if method == "sensible_heat":
            allowed = {
                "mass_kg",
                "specific_heat_capacity_j_kg_k",
                "initial_temperature_k",
                "final_temperature_k",
            }
            if set(parameters) != allowed:
                return _failed_report(
                    method, f"Expected exactly these parameters: {sorted(allowed)}."
                )

            mass = parameters["mass_kg"]
            specific_heat = parameters["specific_heat_capacity_j_kg_k"]
            initial = parameters["initial_temperature_k"]
            final = parameters["final_temperature_k"]

            if not all(map(_positive, (mass, specific_heat))):
                return _failed_report(
                    method, "Mass and specific heat capacity must be finite and positive."
                )

            if not all(map(_nonnegative, (initial, final))):
                return _failed_report(
                    method, "Absolute temperatures must be finite and non-negative."
                )

            delta = float(final) - float(initial)
            expected = {
                "mass_kg": float(mass),
                "specific_heat_capacity_j_kg_k": float(specific_heat),
                "initial_temperature_k": float(initial),
                "final_temperature_k": float(final),
                "temperature_change_k": delta,
                "heat_transfer_j": float(mass) * float(specific_heat) * delta,
            }
            units = {
                "mass_kg": "kg",
                "specific_heat_capacity_j_kg_k": "J/(kg*K)",
                "initial_temperature_k": "K",
                "final_temperature_k": "K",
                "temperature_change_k": "K",
                "heat_transfer_j": "J",
            }

        elif method == "latent_heat":
            allowed = {"mass_kg", "latent_heat_j_kg", "direction"}
            if set(parameters) != allowed:
                return _failed_report(
                    method, f"Expected exactly these parameters: {sorted(allowed)}."
                )

            mass = parameters["mass_kg"]
            latent_heat = parameters["latent_heat_j_kg"]
            direction = parameters["direction"]

            if not _positive(mass) or not _positive(latent_heat):
                return _failed_report(method, "Mass and latent heat must be positive.")
            if direction not in ("absorbed", "released"):
                return _failed_report(
                    method, "Direction must be either 'absorbed' or 'released'."
                )

            sign = 1.0 if direction == "absorbed" else -1.0
            expected = {
                "mass_kg": float(mass),
                "latent_heat_j_kg": float(latent_heat),
                "heat_transfer_j": sign * float(mass) * float(latent_heat),
            }
            units = {
                "mass_kg": "kg",
                "latent_heat_j_kg": "J/kg",
                "heat_transfer_j": "J",
            }

        elif method == "conduction":
            allowed = {
                "hot_temperature_k",
                "cold_temperature_k",
                "conductivity_w_m_k",
                "area_m2",
                "thickness_m",
            }
            if set(parameters) != allowed:
                return _failed_report(
                    method, f"Expected exactly these parameters: {sorted(allowed)}."
                )

            hot = parameters["hot_temperature_k"]
            cold = parameters["cold_temperature_k"]
            conductivity = parameters["conductivity_w_m_k"]
            area = parameters["area_m2"]
            thickness = parameters["thickness_m"]

            if not all(map(_positive, (conductivity, area, thickness))):
                return _failed_report(
                    method, "Conductivity, area and thickness must be finite and positive."
            )

            if not all(map(_nonnegative, (hot, cold))):
                return _failed_report(
                    method, "Boundary temperatures must be finite and non-negative."
            )
            if hot <= cold:
                return _failed_report(method, "Hot temperature must exceed cold temperature.")

            delta = float(hot) - float(cold)
            resistance = float(thickness) / (float(conductivity) * float(area))
            rate = delta / resistance
            expected = {
                "temperature_difference_k": delta,
                "thermal_resistance_k_w": resistance,
                "heat_transfer_rate_w": rate,
                "heat_flux_w_m2": rate / float(area),
            }
            units = {
                "temperature_difference_k": "K",
                "thermal_resistance_k_w": "K/W",
                "heat_transfer_rate_w": "W",
                "heat_flux_w_m2": "W/m^2",
            }

        elif method == "convection":
            allowed = {
                "surface_temperature_k",
                "fluid_temperature_k",
                "convection_coefficient_w_m2_k",
                "area_m2",
            }
            if set(parameters) != allowed:
                return _failed_report(
                    method, f"Expected exactly these parameters: {sorted(allowed)}."
                )

            surface = parameters["surface_temperature_k"]
            fluid = parameters["fluid_temperature_k"]
            coefficient = parameters["convection_coefficient_w_m2_k"]
            area = parameters["area_m2"]

            if not all(map(_positive, (coefficient, area))):
                return _failed_report(
                    method, "Convection coefficient and area must be finite and positive."
            )

            if not all(map(_nonnegative, (surface, fluid))):
                return _failed_report(
                    method, "Absolute temperatures must be finite and non-negative."
            )

            delta = float(surface) - float(fluid)
            expected = {
                "temperature_difference_k": delta,
                "heat_transfer_rate_w": float(coefficient) * float(area) * delta,
                "heat_flux_w_m2": float(coefficient) * delta,
            }
            units = {
                "temperature_difference_k": "K",
                "heat_transfer_rate_w": "W",
                "heat_flux_w_m2": "W/m^2",
            }

        elif method == "thermal_resistance":
            allowed = {
                "hot_temperature_k",
                "cold_temperature_k",
                "resistances_k_w",
            }
            if set(parameters) != allowed:
                return _failed_report(
                    method, f"Expected exactly these parameters: {sorted(allowed)}."
                )

            hot = parameters["hot_temperature_k"]
            cold = parameters["cold_temperature_k"]
            resistances = parameters["resistances_k_w"]

            if not _nonnegative(hot) or not _nonnegative(cold):
                return _failed_report(
                    method, "Boundary temperatures must be finite and non-negative."
            )
            if hot <= cold:
                return _failed_report(method, "Hot temperature must exceed cold temperature.")
            if not isinstance(resistances, list) or not resistances:
                return _failed_report(
                    method, "Thermal resistances must be a non-empty list."
                )
            if not all(map(_positive, resistances)):
                return _failed_report(
                    method, "Every thermal resistance must be finite and positive."
                )

            total = math.fsum(float(value) for value in resistances)
            delta = float(hot) - float(cold)
            expected = {
                "hot_temperature_k": float(hot),
                "cold_temperature_k": float(cold),
                "temperature_difference_k": delta,
                "number_of_resistances": float(len(resistances)),
                "total_thermal_resistance_k_w": total,
                "heat_transfer_rate_w": delta / total,
            }
            units = {
                "hot_temperature_k": "K",
                "cold_temperature_k": "K",
                "temperature_difference_k": "K",
                "number_of_resistances": "dimensionless",
                "total_thermal_resistance_k_w": "K/W",
                "heat_transfer_rate_w": "W",
            }
            for index, value in enumerate(resistances, start=1):
                key = f"resistance_{index}_k_w"
                expected[key] = float(value)
                units[key] = "K/W"

        elif method == "first_law_energy_balance":
            allowed = {"heat_added_j", "work_done_by_system_j"}
            if set(parameters) != allowed:
                return _failed_report(
                    method, f"Expected exactly these parameters: {sorted(allowed)}."
                )

            heat = parameters["heat_added_j"]
            work = parameters["work_done_by_system_j"]
            if not _signed_finite(heat) or not _signed_finite(work):
                return _failed_report(method, "Heat and work must be finite numbers.")

            expected = {
                "heat_added_j": float(heat),
                "work_done_by_system_j": float(work),
                "change_internal_energy_j": float(heat) - float(work),
            }
            units = {
                "heat_added_j": "J",
                "work_done_by_system_j": "J",
                "change_internal_energy_j": "J",
            }

        else:
            return _failed_report(method, f"Unsupported thermodynamics method: {method}.")

        if set(result.quantities) != set(expected):
            return _failed_report(
                method,
                "Reported quantity keys do not match the expected quantity keys.",
            )

        checks.append(
            _metadata_check("units", units, result.units)
        )
        checks.append(
            _metadata_check("assumptions", _ASSUMPTIONS[method], result.assumptions)
        )

        for name, expected_value in expected.items():
            checks.append(
                _compare(
                    name,
                    expected_value,
                    result.quantities[name],
                    float(tolerance),
                )
            )

    except (ArithmeticError, OverflowError, TypeError, ValueError, KeyError) as exc:
        return _failed_report(
            method,
            f"Independent verification could not be completed: {exc}",
        )

    return ThermodynamicsVerificationReport(
        method=method,
        passed=bool(checks) and all(check.passed for check in checks),
        checks=tuple(checks),
    )