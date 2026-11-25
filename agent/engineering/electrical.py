"""Core electrical calculations using SI units and explicit assumptions."""

from dataclasses import dataclass
import math
from typing import Any

from agent.engineering.validation import is_finite_number


@dataclass(frozen=True)
class ElectricalResult:
    """Structured result from an electrical calculation."""

    method: str
    quantities: dict[str, float]
    units: dict[str, str]
    assumptions: tuple[str, ...]


def _validate_positive(**values: Any) -> None:
    """Require every supplied value to be finite and strictly positive."""

    for name, value in values.items():
        if not is_finite_number(value) or value <= 0:
            raise ValueError(
                f"{name} must be a finite number greater than zero."
            )


def _validate_power_factor(power_factor: Any) -> None:
    """Require power factor in the inclusive range [0, 1]."""

    if not is_finite_number(power_factor):
        raise ValueError("power_factor must be a finite number.")

    if not 0 <= power_factor <= 1:
        raise ValueError("power_factor must be between 0 and 1.")


def _build_result(
    method: str,
    quantities: dict[str, float],
    units: dict[str, str],
    assumptions: tuple[str, ...],
) -> ElectricalResult:
    """Reject non-finite calculated values before returning a result."""

    for name, value in quantities.items():
        if not math.isfinite(value):
            raise ArithmeticError(
                f"Calculated quantity '{name}' is not finite."
            )

    return ElectricalResult(
        method=method,
        quantities=quantities,
        units=units,
        assumptions=assumptions,
    )


def calculate_dc_circuit(
    voltage_v: float,
    resistance_ohm: float,
) -> ElectricalResult:
    """Calculate current and power for a resistive DC circuit.

    Model: ideal DC source and a single resistive load.
    """

    _validate_positive(
        voltage_v=voltage_v,
        resistance_ohm=resistance_ohm,
    )

    current_a = voltage_v / resistance_ohm
    power_w = voltage_v * current_a

    return _build_result(
        method="dc_resistive_circuit",
        quantities={
            "voltage_v": float(voltage_v),
            "resistance_ohm": float(resistance_ohm),
            "current_a": current_a,
            "power_w": power_w,
        },
        units={
            "voltage_v": "V",
            "resistance_ohm": "ohm",
            "current_a": "A",
            "power_w": "W",
        },
        assumptions=(
            "Ideal DC source.",
            "Single resistive load.",
            "Resistance is constant.",
            "Steady-state operation.",
        ),
    )


def calculate_single_phase_ac_power(
    voltage_v: float,
    current_a: float,
    power_factor: float,
) -> ElectricalResult:
    """Calculate apparent, real and reactive single-phase AC power.

    Voltage and current are RMS values.
    """

    _validate_positive(
        voltage_v=voltage_v,
        current_a=current_a,
    )
    _validate_power_factor(power_factor)

    apparent_va = voltage_v * current_a
    real_w = apparent_va * power_factor
    reactive_var = apparent_va * math.sqrt(
        max(0.0, 1.0 - power_factor * power_factor)
    )

    return _build_result(
        method="single_phase_ac_power",
        quantities={
            "voltage_v": float(voltage_v),
            "current_a": float(current_a),
            "power_factor": float(power_factor),
            "apparent_power_va": apparent_va,
            "real_power_w": real_w,
            "reactive_power_var": reactive_var,
        },
        units={
            "voltage_v": "V",
            "current_a": "A",
            "power_factor": "dimensionless",
            "apparent_power_va": "VA",
            "real_power_w": "W",
            "reactive_power_var": "var",
        },
        assumptions=(
            "Single-phase AC system.",
            "Voltage and current are RMS values.",
            "Power factor is the magnitude of the displacement power factor.",
            "Sinusoidal steady-state operation.",
        ),
    )


def calculate_three_phase_ac_power(
    line_voltage_v: float,
    line_current_a: float,
    power_factor: float,
) -> ElectricalResult:
    """Calculate balanced three-phase AC power.

    Voltage is line-to-line RMS voltage.
    Current is line RMS current.
    """

    _validate_positive(
        line_voltage_v=line_voltage_v,
        line_current_a=line_current_a,
    )
    _validate_power_factor(power_factor)

    apparent_va = (
        math.sqrt(3.0) * line_voltage_v * line_current_a
    )
    real_w = apparent_va * power_factor
    reactive_var = apparent_va * math.sqrt(
        max(0.0, 1.0 - power_factor * power_factor)
    )

    return _build_result(
        method="balanced_three_phase_ac_power",
        quantities={
            "line_voltage_v": float(line_voltage_v),
            "line_current_a": float(line_current_a),
            "power_factor": float(power_factor),
            "apparent_power_va": apparent_va,
            "real_power_w": real_w,
            "reactive_power_var": reactive_var,
        },
        units={
            "line_voltage_v": "V",
            "line_current_a": "A",
            "power_factor": "dimensionless",
            "apparent_power_va": "VA",
            "real_power_w": "W",
            "reactive_power_var": "var",
        },
        assumptions=(
            "Balanced three-phase AC system.",
            "Line-to-line RMS voltage.",
            "Line RMS current.",
            "Power factor is the magnitude of the displacement power factor.",
            "Sinusoidal steady-state operation.",
        ),
    )
