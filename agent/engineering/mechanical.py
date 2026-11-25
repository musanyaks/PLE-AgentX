"""Core mechanical calculations using SI units and explicit assumptions."""

from dataclasses import dataclass
import math
from typing import Any

from agent.engineering.validation import is_finite_number


@dataclass(frozen=True)
class MechanicalResult:
    """Structured result from a mechanical calculation."""

    method: str
    quantities: dict[str, float]
    units: dict[str, str]
    assumptions: tuple[str, ...]


def _validate_positive(**values: Any) -> None:
    """Require all supplied values to be finite and strictly positive."""

    for name, value in values.items():
        if not is_finite_number(value) or value <= 0:
            raise ValueError(
                f"{name} must be a finite number greater than zero."
            )


def _validate_non_negative(**values: Any) -> None:
    """Require all supplied values to be finite and non-negative."""

    for name, value in values.items():
        if not is_finite_number(value) or value < 0:
            raise ValueError(
                f"{name} must be a finite number greater than or equal to zero."
            )


def _build_result(
    method: str,
    quantities: dict[str, float],
    units: dict[str, str],
    assumptions: tuple[str, ...],
) -> MechanicalResult:
    """Reject non-finite results before returning a calculation."""

    for name, value in quantities.items():
        if not math.isfinite(value):
            raise ArithmeticError(
                f"Calculated quantity '{name}' is not finite."
            )

    return MechanicalResult(
        method=method,
        quantities=quantities,
        units=units,
        assumptions=assumptions,
    )


def calculate_newtons_second_law(
    mass_kg: float,
    acceleration_m_s2: float,
) -> MechanicalResult:
    """Calculate resultant force using Newton's second law."""

    _validate_positive(mass_kg=mass_kg)

    if not is_finite_number(acceleration_m_s2):
        raise ValueError("Acceleration must be finite and numeric.")

    force_n = mass_kg * acceleration_m_s2

    return _build_result(
        method="newtons_second_law",
        quantities={
            "mass_kg": float(mass_kg),
            "acceleration_m_s2": float(acceleration_m_s2),
            "force_n": force_n,
        },
        units={
            "mass_kg": "kg",
            "acceleration_m_s2": "m/s^2",
            "force_n": "N",
        },
        assumptions=(
            "Classical Newtonian mechanics.",
            "Mass is constant.",
            "Acceleration represents the resultant acceleration.",
            "Force is the resultant net force.",
        ),
    )


def calculate_work_done(
    force_n: float,
    displacement_m: float,
) -> MechanicalResult:
    """Calculate work for a constant force parallel to displacement."""

    _validate_non_negative(
        force_n=force_n,
        displacement_m=displacement_m,
    )

    work_j = force_n * displacement_m

    return _build_result(
        method="work_done",
        quantities={
            "force_n": float(force_n),
            "displacement_m": float(displacement_m),
            "work_j": work_j,
        },
        units={
            "force_n": "N",
            "displacement_m": "m",
            "work_j": "J",
        },
        assumptions=(
            "Force is constant.",
            "Force is parallel to displacement.",
            "Work is calculated as force multiplied by displacement.",
        ),
    )


def calculate_kinetic_energy(
    mass_kg: float,
    velocity_m_s: float,
) -> MechanicalResult:
    """Calculate translational kinetic energy."""

    _validate_positive(mass_kg=mass_kg)

    if not is_finite_number(velocity_m_s):
        raise ValueError("Velocity must be finite and numeric.")

    energy_j = 0.5 * mass_kg * velocity_m_s**2

    return _build_result(
        method="kinetic_energy",
        quantities={
            "mass_kg": float(mass_kg),
            "velocity_m_s": float(velocity_m_s),
            "kinetic_energy_j": energy_j,
        },
        units={
            "mass_kg": "kg",
            "velocity_m_s": "m/s",
            "kinetic_energy_j": "J",
        },
        assumptions=(
            "Classical non-relativistic mechanics.",
            "Translational kinetic energy only.",
            "Mass is constant.",
        ),
    )


def calculate_gravitational_potential_energy(
    mass_kg: float,
    height_m: float,
    gravity_m_s2: float = 9.80665,
) -> MechanicalResult:
    """Calculate gravitational potential energy relative to a datum."""

    _validate_positive(
        mass_kg=mass_kg,
        gravity_m_s2=gravity_m_s2,
    )
    _validate_non_negative(height_m=height_m)

    energy_j = mass_kg * gravity_m_s2 * height_m

    return _build_result(
        method="gravitational_potential_energy",
        quantities={
            "mass_kg": float(mass_kg),
            "height_m": float(height_m),
            "gravity_m_s2": float(gravity_m_s2),
            "potential_energy_j": energy_j,
        },
        units={
            "mass_kg": "kg",
            "height_m": "m",
            "gravity_m_s2": "m/s^2",
            "potential_energy_j": "J",
        },
        assumptions=(
            "Uniform gravitational field.",
            "Height is measured relative to a defined datum.",
            "Gravitational acceleration is constant.",
        ),
    )


def calculate_rotational_torque(
    force_n: float,
    moment_arm_m: float,
) -> MechanicalResult:
    """Calculate torque for a perpendicular applied force."""

    _validate_non_negative(
        force_n=force_n,
        moment_arm_m=moment_arm_m,
    )

    torque_nm = force_n * moment_arm_m

    return _build_result(
        method="rotational_torque",
        quantities={
            "force_n": float(force_n),
            "moment_arm_m": float(moment_arm_m),
            "torque_nm": torque_nm,
        },
        units={
            "force_n": "N",
            "moment_arm_m": "m",
            "torque_nm": "N*m",
        },
        assumptions=(
            "Applied force is perpendicular to the moment arm.",
            "Moment arm is measured from the axis of rotation.",
            "Torque magnitude is reported.",
        ),
    )


def calculate_rotational_power(
    torque_nm: float,
    angular_velocity_rad_s: float,
) -> MechanicalResult:
    """Calculate rotational power from torque and angular velocity."""

    _validate_non_negative(
        torque_nm=torque_nm,
        angular_velocity_rad_s=angular_velocity_rad_s,
    )

    power_w = torque_nm * angular_velocity_rad_s

    return _build_result(
        method="rotational_power",
        quantities={
            "torque_nm": float(torque_nm),
            "angular_velocity_rad_s": float(angular_velocity_rad_s),
            "power_w": power_w,
        },
        units={
            "torque_nm": "N*m",
            "angular_velocity_rad_s": "rad/s",
            "power_w": "W",
        },
        assumptions=(
            "Torque and angular velocity are aligned in the direction "
            "of positive power.",
            "Torque is constant for the reported operating condition.",
            "Mechanical rotational power only.",
        ),
    )
