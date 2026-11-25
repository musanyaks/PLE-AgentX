"""Deterministic civil engineering quantity calculations using SI units."""

from dataclasses import dataclass
import math
from typing import Any

from agent.engineering.validation import is_finite_number


DEFAULT_STEEL_DENSITY_KG_M3 = 7850.0


@dataclass(frozen=True)
class QuantityResult:
    """Calculated quantity with its unit and explicit assumptions."""

    quantity: float
    unit: str
    method: str
    assumptions: tuple[str, ...]


def _positive_inputs(**values: Any) -> None:
    """Require every supplied input to be finite and strictly positive."""
    for name, value in values.items():
        if not is_finite_number(value):
            raise ValueError(f"{name} must be a finite number.")
        if value <= 0:
            raise ValueError(f"{name} must be greater than zero.")


def _result(
    quantity: float,
    unit: str,
    method: str,
    assumptions: tuple[str, ...],
) -> QuantityResult:
    """Reject overflow and non-finite calculation results."""
    if not math.isfinite(quantity):
        raise ValueError("Calculation produced a non-finite result.")

    return QuantityResult(
        quantity=quantity,
        unit=unit,
        method=method,
        assumptions=assumptions,
    )


def rectangular_concrete_volume(
    length_m: float,
    width_m: float,
    depth_m: float,
) -> QuantityResult:
    """Calculate concrete volume for a rectangular prism."""
    _positive_inputs(
        length_m=length_m,
        width_m=width_m,
        depth_m=depth_m,
    )

    return _result(
        length_m * width_m * depth_m,
        "m3",
        "rectangular_prism",
        ("Constant rectangular cross-section.", "No allowance for waste."),
    )


def cylindrical_concrete_volume(
    diameter_m: float,
    height_m: float,
) -> QuantityResult:
    """Calculate concrete volume for a right circular cylinder."""
    _positive_inputs(diameter_m=diameter_m, height_m=height_m)

    radius_m = diameter_m / 2.0
    return _result(
        math.pi * radius_m**2 * height_m,
        "m3",
        "right_circular_cylinder",
        ("Constant circular cross-section.", "No allowance for waste."),
    )


def rectangular_excavation_volume(
    length_m: float,
    width_m: float,
    depth_m: float,
) -> QuantityResult:
    """Calculate in-situ volume of rectangular excavation."""
    _positive_inputs(
        length_m=length_m,
        width_m=width_m,
        depth_m=depth_m,
    )

    return _result(
        length_m * width_m * depth_m,
        "m3",
        "rectangular_excavation",
        (
            "Vertical excavation sides.",
            "Uniform excavation depth.",
            "No bulking, shrinkage, working-space, or slope allowance.",
        ),
    )


def rectangular_beam_formwork_area(
    length_m: float,
    width_m: float,
    depth_m: float,
) -> QuantityResult:
    """Calculate beam soffit and two side formwork contact areas."""
    _positive_inputs(
        length_m=length_m,
        width_m=width_m,
        depth_m=depth_m,
    )

    area = length_m * (width_m + 2.0 * depth_m)

    return _result(
        area,
        "m2",
        "rectangular_beam_soffit_and_two_sides",
        (
            "Formwork is measured on the soffit and two longitudinal sides.",
            "Beam ends are excluded.",
            "No deduction for openings or intersections.",
        ),
    )


def reinforcement_bar_mass(
    diameter_m: float,
    length_m: float,
    steel_density_kg_m3: float = DEFAULT_STEEL_DENSITY_KG_M3,
) -> QuantityResult:
    """Calculate theoretical mass of a straight circular steel bar."""
    _positive_inputs(
        diameter_m=diameter_m,
        length_m=length_m,
        steel_density_kg_m3=steel_density_kg_m3,
    )

    cross_section_area = math.pi * diameter_m * diameter_m / 4.0
    volume = cross_section_area * length_m
    mass = volume * steel_density_kg_m3

    return _result(
        mass,
        "kg",
        "circular_bar_theoretical_mass",
        (
            "Constant circular bar diameter.",
            "Straight bar with no hooks, bends, laps, or couplers.",
            "Theoretical mass based on the supplied steel density.",
        ),
    )
