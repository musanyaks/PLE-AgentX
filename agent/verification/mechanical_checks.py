"""Independent verification of mechanical calculation results."""

from dataclasses import dataclass
import math
from typing import Any

from agent.engineering.mechanical import MechanicalResult
from agent.engineering.validation import (
    MAX_VERIFICATION_TOLERANCE,
    is_finite_number,
)


@dataclass(frozen=True)
class MechanicalVerificationCheck:
    name: str
    passed: bool
    actual: float | str | None
    expected: float | str | None
    residual: float | None


@dataclass(frozen=True)
class MechanicalVerificationReport:
    passed: bool
    checks: tuple[MechanicalVerificationCheck, ...]

    @property
    def failed_checks(self) -> tuple[str, ...]:
        return tuple(
            check.name for check in self.checks if not check.passed
        )


def _numeric_check(
    name: str,
    actual: Any,
    expected: float,
    tolerance: float,
) -> MechanicalVerificationCheck:
    if not is_finite_number(actual):
        return MechanicalVerificationCheck(
            name, False, None, expected, None
        )

    try:
        raw_residual = abs(actual - expected)
        residual = (
            raw_residual if math.isfinite(raw_residual) else None
        )
        passed = math.isclose(
            actual,
            expected,
            rel_tol=tolerance,
            abs_tol=0.0,
        )
    except (ArithmeticError, TypeError, ValueError):
        return MechanicalVerificationCheck(
            name, False, None, expected, None
        )

    return MechanicalVerificationCheck(
        name, passed, actual, expected, residual
    )


def _text_check(
    name: str,
    actual: Any,
    expected: str,
) -> MechanicalVerificationCheck:
    passed = actual == expected

    return MechanicalVerificationCheck(
        name,
        passed,
        actual if isinstance(actual, str) else None,
        expected,
        None,
    )


def _key_names_check(
    name: str,
    actual_mapping: dict,
    expected_keys: set[str],
) -> MechanicalVerificationCheck:
    """Compare mapping keys safely, including malformed mixed-type keys."""

    keys = tuple(actual_mapping.keys())
    all_strings = all(isinstance(key, str) for key in keys)

    actual = ",".join(sorted(keys)) if all_strings else None
    expected = ",".join(sorted(expected_keys))

    return MechanicalVerificationCheck(
        name=name,
        passed=all_strings and set(keys) == expected_keys,
        actual=actual,
        expected=expected,
        residual=None,
    )


def verify_mechanical_calculation(
    method: str,
    parameters: dict[str, Any],
    result: MechanicalResult,
    tolerance: float = 1e-8,
) -> MechanicalVerificationReport:
    """Independently recalculate and verify a mechanical result."""

    if not isinstance(method, str):
        raise TypeError("method must be a string.")

    if not isinstance(parameters, dict):
        raise TypeError("parameters must be a dictionary.")

    if not isinstance(result, MechanicalResult):
        raise TypeError("result must be a MechanicalResult.")

    if (
        isinstance(tolerance, bool)
        or not is_finite_number(tolerance)
        or tolerance <= 0
        or tolerance > MAX_VERIFICATION_TOLERANCE
    ):
        raise ValueError(
            "Tolerance must be positive and no greater than 0.01."
        )

    specifications = {
        "newtons_second_law": {
            "parameters": {"mass_kg", "acceleration_m_s2"},
            "units": {
                "mass_kg": "kg",
                "acceleration_m_s2": "m/s^2",
                "force_n": "N",
            },
        },
        "work_done": {
            "parameters": {"force_n", "displacement_m"},
            "units": {
                "force_n": "N",
                "displacement_m": "m",
                "work_j": "J",
            },
        },
        "kinetic_energy": {
            "parameters": {"mass_kg", "velocity_m_s"},
            "units": {
                "mass_kg": "kg",
                "velocity_m_s": "m/s",
                "kinetic_energy_j": "J",
            },
        },
        "gravitational_potential_energy": {
            "parameters": {
                "mass_kg",
                "height_m",
                "gravity_m_s2",
            },
            "units": {
                "mass_kg": "kg",
                "height_m": "m",
                "gravity_m_s2": "m/s^2",
                "potential_energy_j": "J",
            },
        },
        "rotational_torque": {
            "parameters": {"force_n", "moment_arm_m"},
            "units": {
                "force_n": "N",
                "moment_arm_m": "m",
                "torque_nm": "N*m",
            },
        },
        "rotational_power": {
            "parameters": {
                "torque_nm",
                "angular_velocity_rad_s",
            },
            "units": {
                "torque_nm": "N*m",
                "angular_velocity_rad_s": "rad/s",
                "power_w": "W",
            },
        },
    }

    if method not in specifications:
        raise ValueError(f"Unsupported mechanical method: {method}")

    specification = specifications[method]
    expected_parameters = specification["parameters"]
    expected_units = specification["units"]

    if set(parameters) != expected_parameters:
        raise ValueError(
            f"Unexpected or missing parameters for method '{method}'."
        )

    for name, value in parameters.items():
        if not is_finite_number(value):
            raise ValueError(
                f"Parameter '{name}' must be finite and numeric."
            )

    if method == "newtons_second_law":
        mass = parameters["mass_kg"]
        acceleration = parameters["acceleration_m_s2"]

        if mass <= 0:
            raise ValueError("Mass must be positive.")

        expected_quantities = {
            "mass_kg": float(mass),
            "acceleration_m_s2": float(acceleration),
            "force_n": mass * acceleration,
        }

    elif method == "work_done":
        force = parameters["force_n"]
        displacement = parameters["displacement_m"]

        if force < 0 or displacement < 0:
            raise ValueError(
                "Force and displacement must be non-negative."
            )

        expected_quantities = {
            "force_n": float(force),
            "displacement_m": float(displacement),
            "work_j": force * displacement,
        }

    elif method == "kinetic_energy":
        mass = parameters["mass_kg"]
        velocity = parameters["velocity_m_s"]

        if mass <= 0:
            raise ValueError("Mass must be positive.")

        expected_quantities = {
            "mass_kg": float(mass),
            "velocity_m_s": float(velocity),
            "kinetic_energy_j": 0.5 * mass * velocity**2,
        }

    elif method == "gravitational_potential_energy":
        mass = parameters["mass_kg"]
        height = parameters["height_m"]
        gravity = parameters["gravity_m_s2"]

        if mass <= 0 or gravity <= 0 or height < 0:
            raise ValueError(
                "Mass and gravity must be positive; height must "
                "be non-negative."
            )

        expected_quantities = {
            "mass_kg": float(mass),
            "height_m": float(height),
            "gravity_m_s2": float(gravity),
            "potential_energy_j": mass * gravity * height,
        }

    elif method == "rotational_torque":
        force = parameters["force_n"]
        moment_arm = parameters["moment_arm_m"]

        if force < 0 or moment_arm < 0:
            raise ValueError(
                "Force and moment arm must be non-negative."
            )

        expected_quantities = {
            "force_n": float(force),
            "moment_arm_m": float(moment_arm),
            "torque_nm": force * moment_arm,
        }

    else:
        torque = parameters["torque_nm"]
        angular_velocity = parameters["angular_velocity_rad_s"]

        if torque < 0 or angular_velocity < 0:
            raise ValueError(
                "Torque and angular velocity must be non-negative."
            )

        expected_quantities = {
            "torque_nm": float(torque),
            "angular_velocity_rad_s": float(angular_velocity),
            "power_w": torque * angular_velocity,
        }

    if not all(
        is_finite_number(value)
        for value in expected_quantities.values()
    ):
        raise ArithmeticError(
            "Independent verification produced non-finite values."
        )

    if not isinstance(result.quantities, dict):
        raise TypeError("Result quantities must be a dictionary.")

    if not isinstance(result.units, dict):
        raise TypeError("Result units must be a dictionary.")

    checks = [
        _text_check("method", result.method, method),
        _key_names_check(
            "quantity_names",
            result.quantities,
            set(expected_quantities),
        ),
        _key_names_check(
            "unit_names",
            result.units,
            set(expected_units),
        ),
    ]

    for name, expected in expected_quantities.items():
        checks.append(
            _numeric_check(
                f"quantity:{name}",
                result.quantities.get(name),
                expected,
                tolerance,
            )
        )

    for name, expected in expected_units.items():
        checks.append(
            _text_check(
                f"unit:{name}",
                result.units.get(name),
                expected,
            )
        )

    assumptions_valid = (
        isinstance(result.assumptions, tuple)
        and bool(result.assumptions)
        and all(
            isinstance(item, str) and item.strip()
            for item in result.assumptions
        )
    )

    checks.append(
        MechanicalVerificationCheck(
            "assumptions",
            assumptions_valid,
            "valid" if assumptions_valid else None,
            "non-empty tuple of non-empty strings",
            None,
        )
    )

    return MechanicalVerificationReport(
        passed=all(check.passed for check in checks),
        checks=tuple(checks),
    )
