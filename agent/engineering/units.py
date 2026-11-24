"""Engineering unit conversion and dimensional compatibility."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Unit:
    dimension: str
    factor: float
    offset: float = 0.0


# Conversion convention:
# SI value = input value * factor + offset
UNITS = {
    # Length
    "m": Unit("length", 1.0),
    "mm": Unit("length", 0.001),
    "cm": Unit("length", 0.01),
    "km": Unit("length", 1000.0),
    "ft": Unit("length", 0.3048),
    "in": Unit("length", 0.0254),

    # Area
    "m2": Unit("area", 1.0),
    "mm2": Unit("area", 1e-6),
    "cm2": Unit("area", 1e-4),
    "ft2": Unit("area", 0.09290304),
    "in2": Unit("area", 0.00064516),

    # Volume
    "m3": Unit("volume", 1.0),
    "cm3": Unit("volume", 1e-6),
    "ft3": Unit("volume", 0.028316846592),
    "L": Unit("volume", 0.001),

    # Mass
    "kg": Unit("mass", 1.0),
    "g": Unit("mass", 0.001),
    "tonne": Unit("mass", 1000.0),
    "lb": Unit("mass", 0.45359237),

    # Time
    "s": Unit("time", 1.0),
    "min": Unit("time", 60.0),
    "h": Unit("time", 3600.0),

    # Force
    "N": Unit("force", 1.0),
    "kN": Unit("force", 1000.0),
    "MN": Unit("force", 1e6),
    "lbf": Unit("force", 4.4482216152605),

    # Pressure and stress
    "Pa": Unit("pressure", 1.0),
    "kPa": Unit("pressure", 1000.0),
    "MPa": Unit("pressure", 1e6),
    "GPa": Unit("pressure", 1e9),
    "psi": Unit("pressure", 6894.757293168),

    # Energy
    "J": Unit("energy", 1.0),
    "kJ": Unit("energy", 1000.0),
    "MJ": Unit("energy", 1e6),
    "kWh": Unit("energy", 3.6e6),

    # Power
    "W": Unit("power", 1.0),
    "kW": Unit("power", 1000.0),
    "MW": Unit("power", 1e6),

    # Temperature
    "K": Unit("temperature", 1.0),
    "C": Unit("temperature", 1.0, 273.15),
}


def compatible_units(from_unit: str, to_unit: str) -> bool:
    """Return whether two recognized units share a dimension."""
    if from_unit not in UNITS or to_unit not in UNITS:
        return False

    return UNITS[from_unit].dimension == UNITS[to_unit].dimension


def convert(value: float, from_unit: str, to_unit: str) -> float:
    """Convert a numeric value between compatible engineering units.

    Temperature conversion treats values as absolute temperatures.
    Temperature differences require a separate calculation.
    """
    if from_unit not in UNITS:
        raise ValueError(f"Unsupported source unit: {from_unit}")

    if to_unit not in UNITS:
        raise ValueError(f"Unsupported target unit: {to_unit}")

    source = UNITS[from_unit]
    target = UNITS[to_unit]

    if source.dimension != target.dimension:
        raise ValueError(
            f"Incompatible dimensions: {source.dimension} and "
            f"{target.dimension}"
        )

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("Value must be an integer or float, not a boolean.")

    if not math.isfinite(value):
        raise ValueError("Value must be finite.")

    si_value = value * source.factor + source.offset
    result = (si_value - target.offset) / target.factor

    if not math.isfinite(result):
        raise ValueError("Conversion produced a non-finite result.")

    return result
